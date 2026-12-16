//! Versioned manifest with compare-and-swap commit protocol.
//!
//! See [`docs/rfc/001-storage-engine.md`](../../../docs/rfc/001-storage-engine.md)
//! §"Manifest protocol" for the design.
//!
//! ## Invariants enforced here
//!
//! 1. **Write-once manifest versions.** `manifest/v<N>.json` is created with
//! `PutMode::Create` (HTTP `If-None-Match: *`). Two writers that pick the
//! same `N` cannot both succeed.
//! 2. **Create-only versioned pointer (RFC-029).** The current pointer is the
//! highest `N` in the Create-only family `manifest/pointer/p<N>.json`; each
//! file is written once with `PutMode::Create`. Two writers that pick the
//! same `N` cannot both succeed, so the pointer CAS uses the *same*
//! conditional primitive as the body — `If-None-Match: *` — and never the
//! spottily-supported `If-Match` overwrite. Losing the create yields
//! [`Error::ManifestCommitCas`] (or [`Error::Fenced`] under a higher epoch).
//! 3. **Monotonic version + epoch.** Commit refuses to write a manifest with
//! `version <= current.version`. Epoch may only increase.
//!
//! Recovery: any version `v` we created locally that did not become
//! `current` is garbage below the pointer; at `pointer + 1` it is a stalled
//! commit that [`ManifestStore::claim_writer`] repairs (publish or delete —
//! see `repair_stalled_commit`). A future janitor will delete orphan
//! manifests below the pointer.

use std::collections::{HashMap, HashSet};
#[cfg(debug_assertions)]
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use bytes::Bytes;
use chrono::{DateTime, Utc};
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload};
use serde::{Deserialize, Serialize};
use tracing::{debug, instrument, warn};
use uuid::Uuid;

use namidb_core::{LabelDictionary, Schema};

use crate::error::{Error, Result};
use crate::fence::{Epoch, WriterFence};
use crate::format::StorageFormat;
use crate::paths::NamespacePaths;
use crate::search_lsm::SearchLsmState;
use crate::sst::bloom::BloomDescriptor;
use crate::sst::stats::{DegreeHistogram, HllSketchBytes, PropertyColumnStats, StatScalar};
use crate::text::TextAnalyzer;
use crate::wal::WalSegment;

/// Top-level versioned manifest. Self-contained snapshot of every artefact
/// that belongs to the namespace at this version.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// Monotonically increasing per namespace.
    pub version: u64,
    /// Writer epoch — bumped whenever a new writer claims the namespace.
    pub epoch: Epoch,
    /// UUID of the writer process that produced this manifest. Audit only.
    pub writer_id: Uuid,
    /// UTC creation time.
    pub created_at: DateTime<Utc>,
    /// Schema snapshot.
    pub schema: Schema,
    /// All SSTs visible to readers of this version.
    #[serde(default)]
    pub ssts: Vec<SstDescriptor>,
    /// WAL segments that are still required for recovery (i.e. not fully
    /// flushed into SSTs yet).
    #[serde(default)]
    pub wal_segments: Vec<WalSegmentDescriptor>,
    /// Namespace-wide dictionary mapping every label name to a stable,
    /// compact [`LabelId`](namidb_core::LabelId). A multi-label node carries
    /// its labels on-row as packed `LabelId`s; this is the source of truth
    /// that resolves them back to names. Append-only, cloned forward on every
    /// commit. Empty for older manifests (`serde(default)` round-trips them
    /// unchanged).
    #[serde(default)]
    pub label_dict: LabelDictionary,
    /// Registered DiskANN/Vamana vector indexes (RFC-030, `vector-index`
    /// feature). `CREATE VECTOR INDEX` appends here; the compaction build hook
    /// and the query optimizer both discover indexes by matching
    /// `(label, property)`. `serde(default)` keeps pre-feature manifests
    /// loading unchanged.
    #[serde(default)]
    pub vector_indexes: Vec<VectorIndexDescriptor>,

    /// Registered full-text (BM25) indexes (`text-index` feature). The
    /// compaction build hook materializes a `TextIndex` SST per descriptor and
    /// `CALL search.bm25` discovers one by matching `(label, properties)`.
    /// `serde(default)` keeps pre-feature manifests loading unchanged.
    #[serde(default)]
    pub text_indexes: Vec<TextIndexDescriptor>,
    /// Durable record that an authoritative compaction attempted a registered
    /// search-index build at a node generation. Empty/one-point corpora and
    /// deterministic build rejection legitimately emit no `.vg`/`.ft`; this
    /// marker prevents every idle maintenance tick from rewriting the lone L1
    /// forever. Physical index availability is represented only by an SST
    /// descriptor, never by this marker.
    #[serde(default)]
    pub search_index_builds: Vec<SearchIndexBuildState>,
    /// Incremental base+delta search generations.
    ///
    /// This metadata is inert until a state is `Active` and passes
    /// [`crate::search_lsm::validate_search_lsm`]. Keeping it separate from
    /// `search_index_builds` preserves that legacy field's meaning as a
    /// full-corpus rebuild-attempt marker. Missing in pre-Search-LSM manifests
    /// and therefore empty by default.
    #[serde(default)]
    pub search_lsm: Vec<SearchLsmState>,
    /// Storage format stamp (see [`crate::format`]). `None` in manifests
    /// committed by NamiDB 3.3.1 and older; every version this build
    /// commits carries one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage_format: Option<StorageFormat>,
    /// Edge types that hold (or once held) parallel relationships: rows
    /// carrying [`crate::parallel_edges::PARALLEL_PROPERTY`]. Sorted, never
    /// shrinks. Absent from the serialised manifest while empty, so a store
    /// that never wrote a parallel relationship is unchanged. Setting it
    /// raises the format stamp so older releases refuse the namespace.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parallel_edge_types: Vec<String>,
    /// 3.6 c-edges: the flagged types whose edge SSTs carry multiplicity
    /// sidecars maintained by this build ([`crate::parallel_meta`]). Absent
    /// while empty; only ever names types in `parallel_edge_types`. A build
    /// that does not know the field drops it on rewrite, which only sends
    /// the type back through the sidecar backfill.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub parallel_edge_meta:
        std::collections::BTreeMap<String, crate::parallel_meta::ParallelEdgeMeta>,
    /// Declared relationship-property indexes
    /// (`CREATE INDEX FOR ()-[r:T]-() ON (r.p)`). Their postings are
    /// sidecars of the forward edge SSTs ([`crate::rel_index`]). Absent
    /// while empty; declaring one raises the format stamp.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relationship_indexes: Vec<RelationshipIndexDescriptor>,
}

/// One declared relationship-property equality/range index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationshipIndexDescriptor {
    pub name: String,
    pub edge_type: String,
    pub property: String,
}

impl Manifest {
    /// Whether `edge_type` may hold parallel relationship rows.
    pub fn has_parallel_edges(&self, edge_type: &str) -> bool {
        self.parallel_edge_types
            .binary_search_by(|t| t.as_str().cmp(edge_type))
            .is_ok()
    }

    /// Record that `edge_type` holds parallel relationships and raise the
    /// format stamp accordingly. Idempotent.
    pub fn mark_parallel_edges(&mut self, edge_type: &str) {
        if let Err(at) = self
            .parallel_edge_types
            .binary_search_by(|t| t.as_str().cmp(edge_type))
        {
            self.parallel_edge_types.insert(at, edge_type.to_string());
            crate::parallel_meta::note_flagged(self, edge_type);
        }
        self.require_format(crate::parallel_edges::PARALLEL_EDGES_MIN_FORMAT);
    }

    /// Whether [`Self::mark_parallel_edges`] of `edge_type` would leave this
    /// manifest unchanged (the type is flagged and the format raised).
    pub fn parallel_edges_marked(&self, edge_type: &str) -> bool {
        let format = crate::parallel_edges::PARALLEL_EDGES_MIN_FORMAT;
        self.parallel_edge_types
            .binary_search_by(|t| t.as_str().cmp(edge_type))
            .is_ok()
            && self.storage_format.as_ref().is_some_and(|stamp| {
                stamp.version >= format
                    && stamp.min_reader_version >= format
                    && stamp.min_writer_version >= format
            })
    }

    /// Raise this manifest's reader/writer requirement to at least `format`.
    pub fn require_format(&mut self, format: u32) {
        let stamp = self
            .storage_format
            .get_or_insert_with(StorageFormat::current);
        stamp.version = stamp.version.max(format);
        stamp.min_reader_version = stamp.min_reader_version.max(format);
        stamp.min_writer_version = stamp.min_writer_version.max(format);
    }

    /// The relationship index over `(edge_type, property)`, if declared.
    pub fn relationship_index(
        &self,
        edge_type: &str,
        property: &str,
    ) -> Option<&RelationshipIndexDescriptor> {
        self.relationship_indexes
            .iter()
            .find(|index| index.edge_type == edge_type && index.property == property)
    }

    /// Empty manifest at version 0 with the supplied epoch.
    pub fn empty(epoch: Epoch, writer_id: Uuid) -> Self {
        Self {
            version: 0,
            epoch,
            writer_id,
            created_at: Utc::now(),
            schema: Schema::empty(),
            ssts: Vec::new(),
            wal_segments: Vec::new(),
            label_dict: LabelDictionary::new(),
            vector_indexes: Vec::new(),
            text_indexes: Vec::new(),
            search_index_builds: Vec::new(),
            search_lsm: Vec::new(),
            storage_format: Some(StorageFormat::current()),
            parallel_edge_types: Vec::new(),
            parallel_edge_meta: std::collections::BTreeMap::new(),
            relationship_indexes: Vec::new(),
        }
    }

    /// Returns a copy of `self` with `version` incremented, `created_at`
    /// refreshed, and `writer_id` set to the caller-supplied id. Convenience
    /// helper for higher layers that mutate manifests.
    pub fn next_version(&self, writer_id: Uuid) -> Self {
        let mut next = Self {
            version: self.version + 1,
            epoch: self.epoch,
            writer_id,
            created_at: Utc::now(),
            schema: self.schema.clone(),
            ssts: self.ssts.clone(),
            wal_segments: self.wal_segments.clone(),
            label_dict: self.label_dict.clone(),
            vector_indexes: self.vector_indexes.clone(),
            text_indexes: self.text_indexes.clone(),
            search_index_builds: self.search_index_builds.clone(),
            search_lsm: self.search_lsm.clone(),
            storage_format: Some(StorageFormat::successor(self.storage_format.as_ref())),
            parallel_edge_types: self.parallel_edge_types.clone(),
            parallel_edge_meta: self.parallel_edge_meta.clone(),
            relationship_indexes: self.relationship_indexes.clone(),
        };
        // 3.6 cf-edges (PE-2): a process that writes no sidecar must not
        // pass on a claim that every SST of a type has one.
        crate::parallel_meta::drop_claims_when_disabled(&mut next);
        crate::format::stamp_feature_formats(&mut next);
        // 3.8 W10: format 5 while commits are acknowledged on the body.
        crate::format::apply_commit_ack_format(&mut next);
        next
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchIndexBuildState {
    /// Attempted index kind. This is a maintenance-generation fence, not proof
    /// that a corresponding physical SST was produced successfully.
    pub kind: SstKind,
    pub name: String,
    /// JSON signature of the catalog descriptor, so DROP+CREATE under the
    /// same name cannot inherit an old build marker.
    pub catalog_signature: String,
    pub max_node_lsn: u64,
}

/// What sits in `manifest/current.json`. Tiny on purpose: every read path
/// fetches it before doing anything else, so it must be cheap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestPointer {
    pub version: u64,
    pub epoch: Epoch,
    pub manifest_path: String,
}

/// What kind of artefact an SST contains.
///
/// RFC-002 §4.1: `Edges` was split into `EdgesFwd` and `EdgesInv` (forward
/// and inverse partner CSRs). `VectorGraph` is a DiskANN/Vamana ANN search
/// graph body (see `namidb-ann` + the `vector-index` Cargo feature).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SstKind {
    /// Property-column SST for a node label (Parquet).
    Nodes,
    /// CSR adjacency SST for an edge type, sorted by `src_id`.
    EdgesFwd,
    /// CSR adjacency SST for an edge type, sorted by `dst_id` (inverse partner).
    EdgesInv,
    /// DiskANN/Vamana ANN search-graph body for one vector index. Self-contained
    /// (vectors + graph serialized inline), built during compaction. Has no
    /// meaningful lexicographic key range, so its descriptors carry full-range
    /// `min_key/max_key` and are looked up by `(kind, scope=index_name)`.
    VectorGraph,
    /// Full-text (BM25) inverted-index body for one text index (`text-index`
    /// feature). Self-contained (postings + corpus stats serialized inline),
    /// built during compaction. Like `VectorGraph` it has no lexicographic key
    /// range and is looked up by `(kind, scope=index_name)`.
    TextIndex,
}

impl SstKind {
    /// Path tag used in the SST filename (RFC-002 §1).
    pub fn path_tag(self) -> &'static str {
        match self {
            SstKind::Nodes => "nodes",
            SstKind::EdgesFwd => "edges-fwd",
            SstKind::EdgesInv => "edges-inv",
            SstKind::VectorGraph => "vector-graph",
            SstKind::TextIndex => "text-index",
        }
    }
}

/// Level in the LSM tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SstLevel(pub u32);

impl SstLevel {
    pub const L0: SstLevel = SstLevel(0);
    pub fn as_u32(self) -> u32 {
        self.0
    }
}

/// Per-kind statistics carried alongside every `SstDescriptor`. The variant
/// must match `SstDescriptor::kind`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum KindSpecificStats {
    Nodes {
        tombstone_count: u64,
    },
    /// `degree_histogram` is boxed to keep the enum compact — Edges'
    /// histogram (~272 B) is much larger than the Nodes variant.
    Edges {
        /// Distinct keys (src for `EdgesFwd`, dst for `EdgesInv`).
        key_count: u64,
        tombstone_count: u64,
        degree_histogram: Box<DegreeHistogram>,
    },
    /// Stats for a `VectorGraph` (DiskANN/Vamana) SST. Records the build
    /// parameters and the graph shape so the read path and observability can
    /// reason about it without decoding the body.
    VectorGraph {
        /// Embedding dimensionality.
        dim: u32,
        /// Distance metric the index was built for (`"cosine"`/`"dot"`/`"euclidean"`).
        metric: String,
        /// Number of vectors (graph nodes) indexed in this SST.
        point_count: u64,
        /// Vamana max out-degree (`R`).
        r: usize,
        /// Vamana build beam (`L_build`).
        l_build: usize,
        /// Vamana α diversification.
        alpha: f32,
        /// Entry-point medoid id.
        entry_medoid: u32,
    },
    /// Stats for a `TextIndex` (BM25 inverted-index) SST. Records the corpus
    /// shape so observability can reason about it without decoding the body.
    TextIndex {
        /// Number of documents indexed in this SST.
        doc_count: u64,
        /// Distinct terms in the inverted index.
        term_count: u64,
        /// Sum of all document lengths in tokens (→ average document length).
        total_len: u64,
    },
}

/// Compact description of a single SST file (RFC-002 §4.1).
///
/// Statistics that are small and useful for query gating live here so the
/// read path can prune candidate SSTs with **zero extra GETs** beyond the
/// manifest fetch itself. The bloom filter is the one exception: it lives
/// in a side-car file (see [`BloomDescriptor`]) because its size scales
/// with `key_count` and would blow the manifest budget if inlined.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SstDescriptor {
    // ── identity ──
    pub id: Uuid,
    pub kind: SstKind,
    /// Label or edge-type name this SST belongs to.
    pub scope: String,
    pub level: SstLevel,
    /// Object-store path relative to the namespace prefix.
    pub path: String,

    // ── physical ──
    pub size_bytes: u64,
    /// Node rows or edge rows (rows in the body).
    pub row_count: u64,
    pub created_at: DateTime<Utc>,

    // ── key range (raw 16-byte bounds; JSON-encoded as base64) ──
    //
    // Nodes/edges store their physical row-key bounds. VectorGraph/TextIndex
    // store the exact NodeId bounds of their member corpus; the read-side
    // freshness gate pairs this range with the descriptor's max_lsn to prove
    // that a newer SST for another label cannot relabel/delete an indexed id.
    // Index descriptors written before this contract used 00..FF, which remains
    // a safe (fully overlapping) conservative range after upgrade.
    #[serde(with = "serde_key16")]
    pub min_key: [u8; 16],
    #[serde(with = "serde_key16")]
    pub max_key: [u8; 16],
    pub min_lsn: u64,
    pub max_lsn: u64,
    pub schema_version_min: u64,
    pub schema_version_max: u64,

    // ── stats embedded ──
    #[serde(default)]
    pub property_stats: Vec<PropertyColumnStats>,
    pub kind_specific: KindSpecificStats,

    // ── bloom side-car pointer (None when omitted per RFC-002 §4.2) ──
    #[serde(default)]
    pub bloom: Option<BloomDescriptor>,

    // ── unique-property side-car pointers (RFC-pending) ──
    //
    // For every `PropertyDef::unique == true` in the SST's label schema
    // at flush time, the writer emits a sidecar mapping
    // `value_string → NodeId`. The reader's `lookup_node_by_property`
    // loads these on demand instead of full-scanning the label.
    //
    // Empty for edge SSTs and for older manifests that pre-date the
    // sidecar emission (`serde(default)` covers backward compatibility).
    #[serde(default)]
    pub unique_property_indices: Vec<UniquePropertyIndexDescriptor>,
    // Secondary equality-index sidecars for `indexed` (non-unique)
    // properties. Same idea as `unique_property_indices`, but each value
    // maps to MANY node ids (a posting list), so the reader unions the
    // posting lists across SSTs and confirms each candidate. Empty for edge
    // SSTs and older manifests (`serde(default)`).
    #[serde(default)]
    pub equality_property_indices: Vec<EqualityIndexDescriptor>,
    /// Composite (tuple) equality posting sidecars. `serde(default)` keeps
    /// earlier manifests loading unchanged, and pre-composite readers
    /// ignore the field entirely (rollback safety).
    #[serde(default)]
    pub composite_equality_indices: Vec<CompositeEqualityIndexDescriptor>,
    // Label-index side-car pointer (multi-label nodes). Once node SSTs stop
    // being partitioned by label, `scan_label(L)` can no longer just read the
    // SSTs whose scope is `L`; instead each node SST ships one sidecar mapping
    // `LabelId → posting list of NodeIds` so the reader can union across SSTs
    // and confirm by id. `None` for edge SSTs and for legacy single-label node
    // SSTs (whose `scope` still names their one label); `serde(default)` keeps
    // older manifests loading unchanged.
    #[serde(default)]
    pub label_index: Option<LabelIndexDescriptor>,
    /// Exact physical-row locator emitted by current node SST writers.
    ///
    /// A path ending in `.nloc2` keeps the original locator as a compatible
    /// prefix and appends a range-readable exact-node-record index. Older
    /// readers ignore the suffix bytes; current point updates use them to
    /// avoid materialising a wide Parquet data page for one node.
    #[serde(default)]
    pub node_locator: Option<NodeLocatorDescriptor>,

    // Per-(label, property) statistics for id-primary node SSTs (RFC 025).
    // Because one node SST spans many labels and every property rides in a
    // single `__overflow_json` column, the per-column Parquet footer stats that
    // `property_stats` used to carry no longer exist. These are computed at
    // flush/compaction by grouping the SST's rows by their label set, and the
    // cost model folds them into `(label, property)` PropStats. Empty for edge
    // SSTs, for legacy typed-column SSTs (which still use `property_stats`), and
    // for manifests written before this field existed (`serde(default)`).
    #[serde(default)]
    pub per_label_property_stats: Vec<PerLabelPropertyStat>,

    /// 3.6.1: the property keys carried by the live rows of this node SST
    /// (declared and undeclared, any value type), recorded at
    /// flush/compaction so `db.propertyKeys()` answers from the manifest.
    /// `None` on edge SSTs, on node SSTs written before this field existed,
    /// and on SSTs rewritten by a build that does not know it (older readers
    /// ignore the unknown field and drop it on their next manifest write);
    /// readers then fall back to the per-label stats and the SST's property
    /// page catalog. Additive: no storage-format change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub property_keys: Option<SstPropertyKeys>,
}

/// Most distinct property keys one SST records in
/// [`SstDescriptor::property_keys`]; above it the set is marked truncated.
pub const SST_PROPERTY_KEYS_MAX: usize = 512;
/// Most bytes of key names one SST records; above it the set is marked
/// truncated.
pub const SST_PROPERTY_KEYS_MAX_BYTES: usize = 16 * 1024;

/// The property-key set of one node SST (see
/// [`SstDescriptor::property_keys`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SstPropertyKeys {
    /// Sorted, distinct key names. Empty when `truncated`.
    #[serde(default)]
    pub keys: Vec<String>,
    /// The SST holds more than [`SST_PROPERTY_KEYS_MAX`] keys (or
    /// [`SST_PROPERTY_KEYS_MAX_BYTES`] of names), so `keys` is not recorded
    /// and readers use the property page catalog instead.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
}

impl SstPropertyKeys {
    /// Bounded set from distinct names (any order).
    pub fn from_names<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut keys: Vec<String> = names.into_iter().map(Into::into).collect();
        keys.sort();
        keys.dedup();
        let bytes: usize = keys.iter().map(String::len).sum();
        if keys.len() > SST_PROPERTY_KEYS_MAX || bytes > SST_PROPERTY_KEYS_MAX_BYTES {
            return Self::truncated();
        }
        Self {
            keys,
            truncated: false,
        }
    }

    /// A set that exceeded the cap.
    pub fn truncated() -> Self {
        Self {
            keys: Vec::new(),
            truncated: true,
        }
    }
}

/// Deterministic exact-edge accelerator path for current forward CSR names.
///
/// The `.ep.csr` marker avoids adding a field to the public manifest structs
/// (which would break downstream Rust literals). Older readers still consume
/// the unchanged CSR body. If their janitor sweeps the unrecognised `.epidx`,
/// a newer reader treats its absence as an optional-accelerator miss and falls
/// back to that CSR.
pub(crate) fn edge_point_sidecar_path(descriptor: &SstDescriptor) -> Option<String> {
    if descriptor.kind != SstKind::EdgesFwd {
        return None;
    }
    descriptor
        .path
        .strip_suffix(".ep.csr")
        .map(|base| format!("{base}.epidx"))
}

/// Whether a node locator also carries the exact-record extension introduced
/// for point read-modify-write hydration.
///
/// The filename is the durable feature marker, mirroring `.epidx`: it avoids a
/// new public manifest field while letting compaction rewrite legacy `.nloc`
/// SSTs exactly once. The locator prefix itself stays readable by 2.0.4/2.0.5.
pub(crate) fn node_locator_has_exact_records(descriptor: &SstDescriptor) -> bool {
    descriptor.kind == SstKind::Nodes
        && descriptor
            .node_locator
            .as_ref()
            .is_some_and(|locator| locator.path.ends_with(".nloc2"))
}

/// One `(label, property)` statistics entry for an id-primary node SST
/// (RFC 025). `label_id` resolves to a name via the manifest's `label_dict`,
/// the same dictionary the label-index posting counts use.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerLabelPropertyStat {
    pub label_id: u32,
    /// Logical property name (no `prop_` prefix).
    pub property: String,
    /// Rows carrying this label for which the property is absent / null /
    /// non-scalar. The cost model derives `non_null_count` as
    /// `node_count - null_count` after the merge.
    pub null_count: u64,
    pub min: Option<StatScalar>,
    pub max: Option<StatScalar>,
    /// Serialised HLL sketch of the non-null scalar values; merged across node
    /// SSTs at read time into `PropStats::ndv`. `None` when no sketchable value
    /// was observed.
    #[serde(default)]
    pub ndv_estimate: Option<HllSketchBytes>,
}

/// Side-car pointer for a single `(SST, unique property)` pair. Current
/// writers make `path` an authoritative PagedV2 B+tree. Legacy/explicit
/// rolling-upgrade writers may keep the bincode map at `path` and advertise
/// the paged representation through `paged`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UniquePropertyIndexDescriptor {
    /// Name of the unique property this sidecar indexes (e.g. `id`
    /// for the LDBC SNB anchor pattern).
    pub property: String,
    /// Object-store path relative to the namespace prefix.
    pub path: String,
    /// On-disk size of the sidecar body. Used for budget accounting
    /// when foyer caches the body.
    pub size_bytes: u64,
    /// Number of `(value, NodeId)` entries. Mirrors the SST's
    /// non-tombstone row count modulo nulls; surfaced for diagnostics
    /// and the cache prewarm decision.
    pub entry_count: u64,
    /// Physical encoding. `BincodeV0` is the monolithic legacy map;
    /// `PagedV1` is range-readable and probes one B+tree search path.
    #[serde(default)]
    pub format: PropertyIndexFormat,
    /// Optional range-readable mirror when `path` is deliberately retained as
    /// a bounded bincode-v0 object for an explicit rolling upgrade. Direct
    /// Paged writers leave this `None`.
    #[serde(default)]
    pub paged: Option<PagedPropertyIndexDescriptor>,
    /// Legacy omission marker retained for old manifests. Current direct
    /// Paged writers fail the flush explicitly if a key cannot fit; they never
    /// omit the authoritative sidecar.
    #[serde(default)]
    pub paged_build_unsupported: bool,
}

/// Side-car pointer for a single `(SST, indexed non-unique property)` pair.
/// The sidecar body is a bincode-serialised `BTreeMap<String, Vec<NodeId>>`
/// (a posting list per value, sorted by value string). Unlike the unique
/// sidecar a value may map to several ids, so the reader unions the lists
/// across all in-scope SSTs and confirms each candidate against the node's
/// current value (which also discards tombstoned or value-changed ids).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EqualityIndexDescriptor {
    /// Name of the indexed property this sidecar covers.
    pub property: String,
    /// Object-store path relative to the namespace prefix.
    pub path: String,
    /// On-disk size of the sidecar body.
    pub size_bytes: u64,
    /// Number of distinct values in the sidecar (posting-list keys).
    pub distinct_values: u64,
    /// Encoding used by the posting-list keys. The default keeps manifests
    /// written before scalar equality indexes readable.
    #[serde(default)]
    pub key_encoding: EqualityKeyEncoding,
    /// The collector harvested every ScalarV1-compatible runtime value for
    /// this property name, including heterogeneous declarations across labels
    /// in an id-primary SST. Descriptors written before that invariant was
    /// enforced default to `false` and are rebuilt once by maintenance rather
    /// than being trusted as an authoritative (but potentially incomplete)
    /// negative-answer index.
    #[serde(default)]
    pub mixed_type_complete: bool,
    /// The collector also harvested every NUMERIC runtime value for this
    /// property, so an Integer/Float probe may be answered from the posting
    /// list instead of scanning the label.
    ///
    /// A NEW FIELD rather than a new [`EqualityKeyEncoding`] variant, and
    /// deliberately so: `key_encoding` is an externally-tagged enum, so a
    /// rolled-back reader meeting an unknown variant fails to deserialise the
    /// WHOLE manifest and cannot open the namespace. An unknown *field* is
    /// ignored. A widened sidecar is a strict superset — a pre-numeric reader
    /// probes only its String/Bool keys, which are exactly as complete as
    /// before, and leaves numeric equality on the scan route it already used.
    #[serde(default)]
    pub numeric_complete: bool,
    /// Physical encoding of the immutable posting map.
    #[serde(default)]
    pub format: PropertyIndexFormat,
    /// Optional range-readable mirror; see
    /// [`UniquePropertyIndexDescriptor::paged`].
    #[serde(default)]
    pub paged: Option<PagedPropertyIndexDescriptor>,
    /// See [`UniquePropertyIndexDescriptor::paged_build_unsupported`].
    #[serde(default)]
    pub paged_build_unsupported: bool,
}

/// One composite (tuple) equality posting sidecar over `properties` in the
/// index's DECLARATION order (the tuple key layout). A SEPARATE Vec from
/// [`SstDescriptor::equality_property_indices`] ON PURPOSE: a rolled-back
/// pre-composite reader ignores this field entirely instead of mis-probing
/// a tuple sidecar as a single-property index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeEqualityIndexDescriptor {
    /// Member properties in declaration order.
    pub properties: Vec<String>,
    /// Object-store path relative to the namespace prefix.
    pub path: String,
    /// On-disk size of the sidecar body.
    pub size_bytes: u64,
    /// Number of distinct tuples in the sidecar.
    pub distinct_values: u64,
    /// The collector harvested every row whose members were all present and
    /// indexable; rows missing a member are (correctly) absent. Mirrors
    /// [`EqualityIndexDescriptor::mixed_type_complete`]'s trust semantics.
    #[serde(default)]
    pub mixed_type_complete: bool,
    #[serde(default)]
    pub key_encoding: CompositeKeyEncoding,
    #[serde(default)]
    pub format: PropertyIndexFormat,
    #[serde(default)]
    pub paged: Option<PagedPropertyIndexDescriptor>,
    #[serde(default)]
    pub paged_build_unsupported: bool,
}

/// Composite-sidecar key format.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompositeKeyEncoding {
    /// Self-delimiting typed tuple encoded by
    /// `cache::encode_equality_tuple_key`.
    #[default]
    TupleV1,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PagedPropertyIndexDescriptor {
    pub path: String,
    pub size_bytes: u64,
}

/// Physical property-sidecar encoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropertyIndexFormat {
    /// Legacy bincode `BTreeMap`; a cold point probe decodes the whole object.
    #[default]
    BincodeV0,
    /// Fixed-page B+tree with range-readable leaves/postings. The manifest
    /// enum name is retained for compatibility; current bodies carry the
    /// checksummed `NAMIPG02` wire.
    PagedV1,
}

/// Equality-sidecar key format.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EqualityKeyEncoding {
    /// Legacy raw UTF-8 key. Only String values can be probed.
    #[default]
    StringV0,
    /// Scalar key encoded by `cache::encode_equality_property_value`.
    /// Strings remain raw/legacy-compatible; other scalar types are tagged.
    ScalarV1,
}

/// Side-car pointer for a node SST's label index. Legacy bodies are bincode
/// posting maps. Current bodies are a PagedV2 composite
/// `(LabelId big-endian, NodeId) -> ()` tree, which supports exact membership
/// and cursor/limit prefix reads without hydrating a label's complete posting.
/// It replaces the old "the SST partition IS the label index" arrangement
/// once a single node SST spans every label: the reader resolves
/// `scan_label(L)` through `L`'s key prefix and confirms each candidate by id.
/// Tombstones contribute nothing; last-LSN-wins at confirm time handles
/// removal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelIndexDescriptor {
    /// Object-store path relative to the namespace prefix.
    pub path: String,
    /// On-disk size of the sidecar body.
    pub size_bytes: u64,
    /// Number of distinct labels (posting-list keys) in the sidecar.
    pub label_count: u64,
    /// Total number of `(label, NodeId)` postings across every key.
    pub posting_count: u64,
    /// Physical membership encoding. Legacy manifests default to the
    /// monolithic bincode posting map. Current writers emit a composite-key
    /// PagedV1/V2-integrity tree directly.
    #[serde(default)]
    pub format: PropertyIndexFormat,
    /// Live posting count per `LabelId` — the length of each label's posting
    /// list in the sidecar (tombstones already excluded by the builder). Sorted
    /// by label id. Now that node SSTs are no longer partitioned by label
    /// (`scope` is empty), the cost model recovers each label's `node_count` by
    /// summing these across node SSTs and resolving the id via the manifest's
    /// `label_dict` — a manifest-only, `O(|ssts|)` derivation that needs no
    /// sidecar body read. Empty for manifests written before this field existed
    /// (`serde(default)` round-trips them unchanged).
    #[serde(default)]
    pub per_label_counts: Vec<(u32, u64)>,
}

/// Range-readable `NodeId -> physical row ordinal` index for one node SST.
///
/// The row ordinal feeds Parquet's `RowSelection`, which skips unselected
/// data pages using the offset index instead of evaluating `node_id` for
/// every row. Current `.nloc2` bodies append an exact-record B+tree after the
/// compatible locator prefix. `None` on legacy SSTs, whose reader retains the
/// conservative row-group/RowFilter fallback.
///
/// Despite its historical name this descriptor is now the access bundle for
/// one Nodes SST. New flushes attach independently ranged property pages to
/// that bundle; manifests written before those pages existed deserialize with
/// `property_pages = None` and retain the exact Parquet fallback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeLocatorDescriptor {
    pub path: String,
    pub size_bytes: u64,
    pub entry_count: u64,
    #[serde(default)]
    pub property_pages: Option<NodePropertyPagesDescriptor>,
    /// Why this SST has no property pages although it was written with them
    /// on (3.8): a row holds a property name or value the pages cannot store
    /// (acknowledged by an earlier release), or more names than their
    /// catalog holds. Readers take every property from the Parquet body, as
    /// they do for an SST written before the pages existed, and compaction
    /// does not try to add pages to this SST on its own. Absent (and not
    /// written) otherwise, so such a manifest reads as before in 3.7.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub property_pages_refused: Option<String>,
}

/// Optional, range-readable schemaless property pages bound to one Nodes SST.
///
/// `id`, `parent_sst_id`, and the UUID repeated in the sidecar header/footer
/// must all match the owning [`SstDescriptor::id`]. The duplicated manifest
/// binding makes a stale/mis-routed object fail closed before any value page is
/// trusted. This remains an accelerator: missing, incompatible, or corrupt
/// objects select the exact Parquet representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodePropertyPagesDescriptor {
    pub id: Uuid,
    pub parent_sst_id: Uuid,
    pub path: String,
    pub size_bytes: u64,
    pub format_version: u16,
    pub node_count: u64,
    pub cell_count: u64,
    pub property_count: u32,
    pub page_count: u32,
    pub content_xxh3: u64,
}

impl NodePropertyPagesDescriptor {
    /// Cheap manifest-only binding check performed before opening the object.
    pub fn is_bound_to(&self, parent: &SstDescriptor) -> bool {
        parent.kind == SstKind::Nodes
            && self.id == parent.id
            && self.parent_sst_id == parent.id
            && self.node_count == parent.row_count
            && self.size_bytes >= 272
    }
}

/// Why a Nodes SST was written without property pages, when a row held a
/// property the pages cannot store (see
/// [`NodeLocatorDescriptor::property_pages_refused`]).
pub fn node_property_pages_refused(descriptor: &SstDescriptor) -> Option<&str> {
    descriptor
        .node_locator
        .as_ref()
        .and_then(|locator| locator.property_pages_refused.as_deref())
}

/// Discover the optional property object owned by a Nodes SST.
///
/// Rollback repair uses this to require the object before publishing a
/// stalled manifest, and the janitor uses the same discovery rule to retain
/// it in the active-manifest live-set. Removing it never changes query
/// semantics because readers fall back exactly to Parquet, but it discards the
/// projection accelerator. Backup/restore adoption remains a cross-phase
/// artifact-walker concern.
pub fn node_property_pages_sidecar(
    descriptor: &SstDescriptor,
) -> Option<&NodePropertyPagesDescriptor> {
    descriptor
        .node_locator
        .as_ref()
        .and_then(|locator| locator.property_pages.as_ref())
}

/// Distance metric a vector index is built for. The build and search must use
/// the same metric; the optimizer matches it against the query's distance
/// function when deciding whether the index can serve the lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VectorMetric {
    Cosine,
    Dot,
    Euclidean,
}

impl VectorMetric {
    /// The builtin Cypher function name that computes this metric
    /// (`cosine_similarity` / `dot_product` / `euclidean_distance`), so the
    /// optimizer rewrite can match a query against the index.
    pub fn builtin_name(self) -> &'static str {
        match self {
            VectorMetric::Cosine => "cosine_similarity",
            VectorMetric::Dot => "dot_product",
            VectorMetric::Euclidean => "euclidean_distance",
        }
    }
}

/// On-disk representation of the indexed vectors inside a `.vg` body.
///
/// `None` stores full f32 vectors (recall-golden, ~`4·dim` bytes/vector).
/// `Int8` stores per-vector int8 codes + an f32 scale (~`dim+4` bytes/vector,
/// ~4× smaller) — the DiskANN-style memory/storage win for object-storage-first
/// indexes, where the whole `.vg` is fetched per search. int8 navigation and
/// scoring are cosine-only (scale-invariant, exact-in-f32 arithmetic but lossy
/// vs the original embedding), so `Int8` requires `metric: cosine`; recall is
/// slightly lower (the `namidb-ann` floor is ~0.80 vs ~0.85 at f32) and a
/// `WHERE score >= t` threshold compares against the quantized score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VectorQuantization {
    /// Full-precision f32 vectors (default).
    #[default]
    None,
    /// Per-vector int8 codes + scale (~4× smaller, cosine-only, lossy).
    Int8,
}

/// A registered DiskANN/Vamana vector index over one `(label, property)`.
///
/// `CREATE VECTOR INDEX` appends one of these to [`Manifest::vector_indexes`];
/// the compaction build hook then materializes a `SstKind::VectorGraph` body for
/// it, and the query optimizer rewrites a matching KNN pattern into a
/// `VectorSearch` when (and only when) a descriptor for `(label, property)`
/// with the right metric exists. The index's dimensionality is the source of
/// truth on the schema's `DataType::FloatVector`/`Int8Vector` for the property;
/// `dim` is recorded here for convenience and validated against the schema at
/// build time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorIndexDescriptor {
    /// Index name (unique within the namespace).
    pub name: String,
    /// Node label whose embeddings are indexed.
    pub label: String,
    /// Property holding the embedding vector.
    pub property: String,
    /// Embedding dimensionality.
    pub dim: u32,
    /// Distance metric.
    pub metric: VectorMetric,
    /// Vamana max out-degree (`R`).
    pub r: usize,
    /// Vamana build beam (`L_build`).
    pub l_build: usize,
    /// Vamana α diversification.
    pub alpha: f32,
    /// On-disk vector quantization (`#[serde(default)]` → existing manifests
    /// without the field decode as `None`).
    #[serde(default)]
    pub quantization: VectorQuantization,
}

impl VectorIndexDescriptor {
    /// `true` iff this index covers `(label, property)` with `metric`.
    pub fn matches(&self, label: &str, property: &str, metric: VectorMetric) -> bool {
        self.label == label && self.property == property && self.metric == metric
    }
}

/// A registered full-text (BM25) index over a `(label, properties)` set.
///
/// `CREATE FULLTEXT INDEX` appends one of these to [`Manifest::text_indexes`];
/// the compaction build hook materializes a `SstKind::TextIndex` body for it
/// (concatenating the listed properties per document), and `CALL search.bm25`
/// answers from the index when its `(label, properties)` match the request,
/// falling back to a flat scan otherwise.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "TextIndexDescriptorWire", into = "TextIndexDescriptorWire")]
pub struct TextIndexDescriptor {
    /// Index name (unique within the namespace).
    pub name: String,
    /// Node label whose text is indexed.
    pub label: String,
    /// Text properties concatenated (in this order) to form each document.
    /// Stored sorted so lookups are order-independent.
    pub properties: Vec<String>,
    /// The analyzer the index is built and queried with. Absent in every
    /// descriptor written before 3.5.2: such an index was built with the
    /// lowercase-only analyzer ([`TextAnalyzer::Exact`]) and keeps it until it
    /// is rebuilt with the folded one in the background. Older releases ignore
    /// the field (and drop it when they rewrite the manifest, which turns the
    /// index back into a legacy one).
    ///
    /// A language analyzer is stored as `analyzer: "folded"` plus the new
    /// `language` / `stopwords` fields (see [`TextIndexDescriptorWire`]), so
    /// that a release without language analyzers can still parse the
    /// manifest and refuse it by its storage-format stamp, never by a parse
    /// error.
    pub analyzer: Option<TextAnalyzer>,
    /// 3.8: the analyzer an `ALTER FULLTEXT INDEX … SET OPTIONS` asked for,
    /// while the background re-analysis that switches the index to it has
    /// not installed yet. The index keeps serving with [`Self::analyzer`]
    /// meanwhile; the install commit moves this value into `analyzer` and
    /// clears it. Releases before 3.8 ignore the field and drop it when they
    /// rewrite the manifest, which only cancels the pending change.
    pub pending_analyzer: Option<TextAnalyzer>,
}

/// On-disk shape of a [`TextIndexDescriptor`].
///
/// `analyzer` only ever holds a value every 3.5.2+ release can parse
/// (`exact` or `folded`); a stemming analyzer adds `language` (and
/// `stopwords` when they are dropped), fields older releases ignore. Older
/// releases never get to serve such an index: a manifest that has one
/// carries a storage-format stamp they refuse
/// ([`crate::format::TEXT_LANGUAGE_ANALYZER_FORMAT`]).
#[derive(Serialize, Deserialize)]
struct TextIndexDescriptorWire {
    name: String,
    label: String,
    properties: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    analyzer: Option<TextAnalyzer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    language: Option<TextLanguage>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    stopwords: bool,
    /// 3.6 c-text: the stop-word analyzer keeps position gaps
    /// ([`TextAnalyzer::SpanishStopwordGaps`]). Written only for such an
    /// index; absent, `stopwords: true` is the gapless analyzer it always
    /// was. A reader that ignores the field would read the index with the
    /// wrong analyzer version, which its catalog signature refuses (it
    /// rebuilds rather than mis-serves); 3.5.x never gets that far, since
    /// any language index raises the storage format past it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    stopword_gaps: bool,
    /// 3.8: see [`TextIndexDescriptor::pending_analyzer`]. Written in the
    /// analyzer's own variant name (`spanish_stopword_gaps`, …): only 3.8+
    /// reads it, and older releases ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_analyzer: Option<TextAnalyzer>,
}

/// The stemming language of a full-text index, as stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TextLanguage {
    Spanish,
    English,
}

impl From<TextIndexDescriptorWire> for TextIndexDescriptor {
    fn from(wire: TextIndexDescriptorWire) -> Self {
        let analyzer = match wire.language {
            Some(TextLanguage::Spanish) if wire.stopwords && wire.stopword_gaps => {
                Some(TextAnalyzer::SpanishStopwordGaps)
            }
            Some(TextLanguage::Spanish) if wire.stopwords => Some(TextAnalyzer::SpanishStopwords),
            Some(TextLanguage::Spanish) => Some(TextAnalyzer::Spanish),
            Some(TextLanguage::English) if wire.stopwords && wire.stopword_gaps => {
                Some(TextAnalyzer::EnglishStopwordGaps)
            }
            Some(TextLanguage::English) if wire.stopwords => Some(TextAnalyzer::EnglishStopwords),
            Some(TextLanguage::English) => Some(TextAnalyzer::English),
            None => wire.analyzer,
        };
        Self {
            name: wire.name,
            label: wire.label,
            properties: wire.properties,
            analyzer,
            pending_analyzer: wire.pending_analyzer,
        }
    }
}

impl From<TextIndexDescriptor> for TextIndexDescriptorWire {
    fn from(descriptor: TextIndexDescriptor) -> Self {
        let (analyzer, language) = match descriptor.analyzer {
            Some(
                TextAnalyzer::Spanish
                | TextAnalyzer::SpanishStopwords
                | TextAnalyzer::SpanishStopwordGaps,
            ) => (Some(TextAnalyzer::Folded), Some(TextLanguage::Spanish)),
            Some(
                TextAnalyzer::English
                | TextAnalyzer::EnglishStopwords
                | TextAnalyzer::EnglishStopwordGaps,
            ) => (Some(TextAnalyzer::Folded), Some(TextLanguage::English)),
            // Only `exact` / `folded` ever reach the `analyzer` field, which
            // every 3.5.2+ release parses.
            other => (other, None),
        };
        Self {
            name: descriptor.name,
            label: descriptor.label,
            properties: descriptor.properties,
            analyzer,
            language,
            stopwords: descriptor.analyzer.is_some_and(TextAnalyzer::stopwords),
            stopword_gaps: descriptor.analyzer.is_some_and(TextAnalyzer::stopword_gaps),
            pending_analyzer: descriptor.pending_analyzer,
        }
    }
}

impl TextIndexDescriptor {
    /// Build a descriptor with the default ([`TextAnalyzer::Folded`])
    /// analyzer, normalizing `properties` to sorted order so two descriptors
    /// (or a descriptor and a query request) over the same property set
    /// compare equal regardless of the order they were given.
    pub fn new(name: String, label: String, properties: Vec<String>) -> Self {
        Self::with_analyzer(name, label, properties, TextAnalyzer::default())
    }

    /// [`Self::new`] with an explicit analyzer.
    pub fn with_analyzer(
        name: String,
        label: String,
        mut properties: Vec<String>,
        analyzer: TextAnalyzer,
    ) -> Self {
        properties.sort();
        properties.dedup();
        Self {
            name,
            label,
            properties,
            analyzer: Some(analyzer),
            pending_analyzer: None,
        }
    }

    /// The analyzer this index's generation is built and queried with: the
    /// declared one, or [`TextAnalyzer::Exact`] for a descriptor written
    /// before analyzers existed.
    pub fn effective_analyzer(&self) -> TextAnalyzer {
        self.analyzer.unwrap_or(TextAnalyzer::Exact)
    }

    /// `true` for an index written before analyzers existed: it still uses
    /// the lowercase-only analyzer only because nobody chose otherwise, so the
    /// background analyzer migration may rebuild it with the folded one.
    pub fn is_legacy_analyzer(&self) -> bool {
        self.analyzer.is_none()
    }

    /// The analyzer a background re-analysis should rebuild this index with,
    /// if one is due: the one an `ALTER FULLTEXT INDEX` asked for
    /// ([`Self::pending_analyzer`]), or the folded analyzer for a legacy
    /// index nobody chose an analyzer for.
    pub fn reanalysis_target(&self) -> Option<TextAnalyzer> {
        match self.pending_analyzer {
            Some(target) => Some(target),
            None if self.is_legacy_analyzer() => Some(TextAnalyzer::Folded),
            None => None,
        }
    }

    /// Whether a background re-analysis is due for this index (see
    /// [`Self::reanalysis_target`]).
    pub fn needs_reanalysis(&self) -> bool {
        self.reanalysis_target().is_some()
    }

    /// `true` iff this index covers `label` over exactly the `properties` set
    /// (order-independent).
    pub fn matches(&self, label: &str, properties: &[String]) -> bool {
        if self.label != label {
            return false;
        }
        let mut req = properties.to_vec();
        req.sort();
        req.dedup();
        self.properties == req
    }
}

mod head_resolve;

/// JSON serde helper: `[u8; 16]` ↔ base64-standard string.
mod serde_key16 {
    use base64::Engine as _;
    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &[u8; 16], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&base64::engine::general_purpose::STANDARD.encode(v))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 16], D::Error> {
        let raw = String::deserialize(d)?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&raw)
            .map_err(|e| D::Error::custom(format!("base64 decode: {e}")))?;
        if bytes.len() != 16 {
            return Err(D::Error::custom(format!(
                "expected 16 bytes, got {}",
                bytes.len()
            )));
        }
        let mut out = [0u8; 16];
        out.copy_from_slice(&bytes);
        Ok(out)
    }
}

/// WAL segment that still has un-flushed records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WalSegmentDescriptor {
    pub seq: u64,
    pub path: String,
    /// Inclusive max LSN durably written in this segment.
    pub last_lsn: u64,
    /// xxh3-64 of the segment's encoded bytes. Proves, during stalled-commit
    /// repair, that the durable object at `path` is the interrupted commit's
    /// OWN segment — an lsn-range match alone can collide with a fenced peer's
    /// segment written into the same Create-once slot, and adopting foreign
    /// records would commit writes their client saw fail. `None` in manifests
    /// written before the field existed: those orphans are deleted, never
    /// adopted (only ever discarding a never-acked commit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xxh3: Option<u64>,
}

/// Wraps an [`ObjectStore`] with the manifest CAS protocol bound to a single
/// namespace.
#[derive(Clone)]
pub struct ManifestStore {
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    /// The advisory `current.json` this store has written and the one it
    /// still owes (see [`Self::cas_pointer_deferring_advisory`]).
    advisory: Arc<std::sync::Mutex<AdvisoryState>>,
    /// 3.8 W10: the pointer a body-acknowledged commit still owes (see
    /// [`crate::commit_ack`]), shared by every clone of this store.
    owed: Arc<std::sync::Mutex<OwedPointerState>>,
}

/// The owed pointer's completion: `Err` carries the reason it never landed.
type OwedPointerDone =
    futures::future::Shared<futures::future::BoxFuture<'static, std::result::Result<(), Arc<str>>>>;

#[derive(Default)]
struct OwedPointerState {
    /// The version whose pointer create is in flight, and its completion.
    owed: Option<(u64, OwedPointerDone)>,
    /// A pointer that could not be published: every later commit on this
    /// store fails (the session must be reopened; the claim publishes it).
    failed: Option<(u64, Arc<str>)>,
}

#[derive(Debug, Default)]
struct AdvisoryState {
    /// Highest pointer version this store has published to `current.json`.
    written: Option<u64>,
    /// A newer pointer whose advisory publication was deferred.
    pending: Option<(u64, Bytes)>,
}

impl std::fmt::Debug for ManifestStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ManifestStore")
            .field("paths", &self.paths)
            .finish()
    }
}

/// Whose pointer a create that answered `AlreadyExists` lost to.
enum LostPointerCreate {
    /// The durable pointer is byte-identical to ours: our commit landed.
    Ours {
        e_tag: Option<String>,
        version: Option<String>,
    },
    /// Another commit's pointer.
    Other,
}

/// Result of [`ManifestStore::load_current`].
#[derive(Debug, Clone)]
pub struct LoadedManifest {
    pub pointer: ManifestPointer,
    /// E-tag of the **pointer** object as observed during load. CAS commits
    /// must thread this back so the storage engine can detect that the
    /// canonical pointer moved underneath us.
    pub pointer_etag: Option<String>,
    /// E-tag-style version (some backends use this instead of e-tag).
    pub pointer_version: Option<String>,
    /// Immutable manifest payload paired with [`Self::index`]. Code that
    /// deliberately mutates a fixture or derived copy must construct a fresh
    /// `LoadedManifest` through [`Self::new`] before handing it to a reader.
    ///
    /// Shared behind an `Arc` (in memory only; the serialized body is
    /// unchanged): forking a write statement, building a snapshot and
    /// installing a commit only bump a reference count. A new version is
    /// always derived explicitly (`next_version`, or a deliberate
    /// `(*loaded.manifest).clone()`), never by mutating a shared one.
    pub manifest: Arc<Manifest>,
    /// Pre-computed sorted-by-min-key index over `manifest.ssts`, bucketed
    /// by `(kind, scope)`. The read path uses this to skip the linear scan
    /// every lookup used to do. Wrapped in `Arc` so cloning a
    /// `LoadedManifest` (which happens once per `Snapshot`) is cheap.
    pub index: Arc<DescriptorIndex>,
}

impl LoadedManifest {
    /// Build a `LoadedManifest` and the descriptor index over its SSTs.
    /// All three constructors in this module go through here so the index
    /// is always present and consistent with `manifest.ssts`.
    pub fn new(
        pointer: ManifestPointer,
        pointer_etag: Option<String>,
        pointer_version: Option<String>,
        manifest: impl Into<Arc<Manifest>>,
    ) -> Self {
        Self::from_shared(pointer, pointer_etag, pointer_version, manifest.into())
    }

    /// [`Self::new`] over a manifest that is already shared.
    pub fn from_shared(
        pointer: ManifestPointer,
        pointer_etag: Option<String>,
        pointer_version: Option<String>,
        manifest: Arc<Manifest>,
    ) -> Self {
        let index = Arc::new(DescriptorIndex::build(&manifest.ssts));
        Self {
            pointer,
            pointer_etag,
            pointer_version,
            manifest,
            index,
        }
    }

    /// Copy-on-write access to the manifest, for fixtures and derived
    /// copies: the first call on a shared manifest copies it, so no other
    /// holder ever sees the change. The descriptor index is NOT rebuilt; pass
    /// the result through [`Self::new`] before a reader uses changed SSTs.
    pub fn manifest_mut(&mut self) -> &mut Manifest {
        Arc::make_mut(&mut self.manifest)
    }

    /// Whether `self` and `other` share one manifest allocation (and its
    /// descriptor index): no deep copy separates them.
    pub fn shares_manifest_with(&self, other: &LoadedManifest) -> bool {
        Arc::ptr_eq(&self.manifest, &other.manifest) && Arc::ptr_eq(&self.index, &other.index)
    }
}

impl ManifestStore {
    pub fn new(store: Arc<dyn ObjectStore>, paths: NamespacePaths) -> Self {
        Self {
            store,
            paths,
            advisory: Arc::new(std::sync::Mutex::new(AdvisoryState::default())),
            owed: Arc::default(),
        }
    }

    pub fn paths(&self) -> &NamespacePaths {
        &self.paths
    }

    pub fn store(&self) -> &Arc<dyn ObjectStore> {
        &self.store
    }

    /// Initialise an empty namespace.
    ///
    /// Writes `manifest/v0.json` and `manifest/pointer/p0.json` for the first
    /// time, both with `PutMode::Create`. Fails with [`Error::Precondition`] if
    /// the pointer already exists — pointing at an already-initialised
    /// namespace. A `v0.json` without a pointer is adopted, not replaced (see
    /// below).
    #[instrument(skip(self), fields(namespace = %self.paths.namespace()))]
    pub async fn bootstrap(&self, writer_id: Uuid) -> Result<LoadedManifest> {
        let empty = Manifest::empty(Epoch::ZERO, writer_id);
        let manifest_path = self.paths.manifest_version(empty.version);
        // Body PUT: tolerate `AlreadyExists`. A prior bootstrap may have
        // written `v0.json` and then crashed BEFORE the pointer landed — the
        // half-write this method must complete rather than wedge on (without
        // this, that namespace could neither bootstrap nor load: `v0.json`
        // exists so bootstrap errored, but no pointer exists so load_current
        // returned NotFound). The pointer PUT below still guards a genuinely
        // bootstrapped namespace.
        //
        // The existing body is loaded and adopted, never assumed empty: a
        // snapshot copy (backup or restore, see `crate::backup`) that stopped
        // between its `v0.json` and its pointer leaves a non-empty v0 behind,
        // and the copy writes that body only after every object it
        // references. Handing back `Manifest::empty` would point `p0` at the
        // copied data while serving (and then committing over) nothing.
        let manifest = match self
            .put_create(&manifest_path, serde_json::to_vec(&empty)?.into())
            .await
        {
            Ok(_) => empty,
            Err(Error::ObjectStore(object_store::Error::AlreadyExists { .. })) => {
                let existing = self.load_manifest_at(empty.version).await?;
                if existing.version != empty.version {
                    return Err(Error::Corrupted {
                        path: manifest_path.as_ref().to_string(),
                        detail: format!(
                            "manifest body holds version {}, expected {}",
                            existing.version, empty.version
                        ),
                    });
                }
                existing
            }
            Err(other) => return Err(other),
        };

        let pointer = ManifestPointer {
            version: manifest.version,
            epoch: manifest.epoch,
            manifest_path: manifest_path.as_ref().to_string(),
        };
        let pointer_path = self.paths.pointer_version(manifest.version);
        let pointer_bytes: Bytes = serde_json::to_vec(&pointer)?.into();
        let put_res = self
            .put_create(&pointer_path, pointer_bytes.clone())
            .await
            .map_err(|e| match e {
                // The pointer already exists: this is a genuinely bootstrapped
                // (in-use) namespace, NOT the half-write we just recovered.
                // Refuse to hand back a v0 LoadedManifest that would shadow
                // any higher versions.
                Error::ObjectStore(object_store::Error::AlreadyExists { .. }) => {
                    Error::precondition(format!(
                        "namespace '{}' already bootstrapped: pointer {} exists",
                        self.paths.namespace(),
                        pointer_path
                    ))
                }
                other => other,
            })?;

        // Publish the advisory `current.json` for the freshly-bootstrapped
        // namespace (see `write_advisory_current`).
        self.write_advisory_current(pointer.version, pointer_bytes)
            .await?;

        Ok(LoadedManifest::new(
            pointer,
            put_res.e_tag,
            put_res.version,
            manifest,
        ))
    }

    /// Load a specific historical manifest version's immutable body
    /// (`manifest/v{version}.json`). Manifest bodies are written once per
    /// commit / flush / compaction and never mutated, so every version from
    /// genesis to current is readable. The horizon-aware sweep uses this to
    /// union the live object set across every retained version.
    pub async fn load_manifest_at(&self, version: u64) -> Result<Manifest> {
        let path = self.paths.manifest_version(version);
        let res = self.store.get(&path).await?;
        let body = res.bytes().await?;
        let manifest: Manifest = serde_json::from_slice(&body)?;
        crate::format::ensure_readable(&manifest)?;
        Ok(manifest)
    }

    /// Resolve the current pointer, then read the manifest it points at.
    #[instrument(skip(self), fields(namespace = %self.paths.namespace()))]
    pub async fn load_current(&self) -> Result<LoadedManifest> {
        Ok(self.load_current_reported().await?.0)
    }

    /// [`Self::load_current`] that also reports where the time went (see
    /// [`LoadReport`]). Resolves the pointer through the LIST of the pointer
    /// family.
    pub async fn load_current_reported(&self) -> Result<(LoadedManifest, LoadReport)> {
        let started = std::time::Instant::now();
        let (pointer, pointer_etag, pointer_version) = self.load_pointer().await?;
        let resolve = started.elapsed();
        record_pointer_resolve(PointerResolveRoute::List);

        let body_started = std::time::Instant::now();
        let manifest_path = Path::from(pointer.manifest_path.clone());
        let manifest_res = self.store.get(&manifest_path).await?;
        let manifest_body = manifest_res.bytes().await?;
        let body = body_started.elapsed();
        let parse_started = std::time::Instant::now();
        let loaded = decode_loaded_manifest(
            &manifest_path,
            &manifest_body,
            pointer,
            pointer_etag,
            pointer_version,
        )?;
        Ok((
            loaded,
            LoadReport {
                route: PointerResolveRoute::List,
                resolve,
                body,
                parse: parse_started.elapsed(),
            },
        ))
    }

    /// [`Self::load_current`] in two dependent round trips instead of a LIST
    /// of the pointer family, a forward HEAD and two GETs. For the first load
    /// of an open (a writer's or a reader's); every later load, and every
    /// reload after a lost CAS, keeps the LIST route.
    ///
    /// 1. GET the advisory `current.json`, which names a pointer version `v`.
    /// 2. In parallel: GET `p<v+1>` and HEAD `p<v+2>` (3.7; with
    ///    `NAMIDB_POINTER_RESOLVE_LOOKAHEAD=0` only a HEAD of `p<v+1>`), GET
    ///    `p<v>` and GET the manifest body the advisory names.
    ///
    /// When `p<v+1>` does not exist and `p<v>` names the same body, `v` is
    /// current: the janitor keeps every pointer at or above the version the
    /// advisory names and the family contiguous up to current, and a HEAD of
    /// a specific key is read-after-write consistent on every supported store
    /// (S3, GCS, Azure, R2, MinIO, local, memory). An advisory one or more
    /// versions behind (its PUT is deferred after commits) is followed by the
    /// forward probe. Anything else (no advisory, an unreadable one, a pointer
    /// it names that does not exist, as in a legacy namespace whose
    /// `current.json` is the only pointer) falls back to [`Self::load_current`].
    /// `NAMIDB_POINTER_RESOLVE=list` always takes the LIST route (3.5
    /// behaviour).
    pub async fn load_current_fast(&self) -> Result<LoadedManifest> {
        Ok(self.load_current_fast_reported().await?.0)
    }

    /// [`Self::load_current_fast`] that also reports where the time went.
    pub async fn load_current_fast_reported(&self) -> Result<(LoadedManifest, LoadReport)> {
        if !fast_pointer_resolve_enabled() {
            return self.load_current_reported().await;
        }
        let started = std::time::Instant::now();
        match self.try_load_from_advisory(started).await? {
            Some(found) => Ok(found),
            None => {
                record_pointer_resolve(PointerResolveRoute::Fallback);
                let (loaded, mut report) = self.load_current_reported().await?;
                report.route = PointerResolveRoute::Fallback;
                report.resolve = started.elapsed().saturating_sub(report.body + report.parse);
                Ok((loaded, report))
            }
        }
    }

    /// The advisory route of [`Self::load_current_fast`]; `Ok(None)` means
    /// "use the LIST route". Only transient store errors on the advisory
    /// route's own requests are returned as errors.
    async fn try_load_from_advisory(
        &self,
        started: std::time::Instant,
    ) -> Result<Option<(LoadedManifest, LoadReport)>> {
        let advisory = match self.store.get(&self.paths.current_pointer()).await {
            Ok(res) => res.bytes().await?,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(e) => return Err(Error::ObjectStore(e)),
        };
        let Ok(named) = serde_json::from_slice::<ManifestPointer>(&advisory) else {
            return Ok(None);
        };
        let next_path = self.paths.pointer_version(named.version.saturating_add(1));
        let after_next_path = self.paths.pointer_version(named.version.saturating_add(2));
        let pointer_path = self.paths.pointer_version(named.version);
        let body_path = Path::from(named.manifest_path.clone());
        let lookahead = advisory_lookahead_enabled();
        // 3.7: the advisory usually lags by one version (a claim or a flush
        // leaves its advisory PUT owed, and a process that stops before the
        // next flush tick never sends it). The next pointer is read instead
        // of only probed, and the one after it probed alongside, so a lag of
        // one costs one more round trip (the body) instead of three.
        let next = async {
            if lookahead {
                match self.store.get(&next_path).await {
                    Ok(res) => {
                        let etag = res.meta.e_tag.clone();
                        let version = res.meta.version.clone();
                        Ok((true, Some((res.bytes().await?, etag, version))))
                    }
                    Err(object_store::Error::NotFound { .. }) => Ok((false, None)),
                    Err(e) => Err(Error::ObjectStore(e)),
                }
            } else {
                match self.store.head(&next_path).await {
                    Ok(_) => Ok((true, None)),
                    Err(object_store::Error::NotFound { .. }) => Ok((false, None)),
                    Err(e) => Err(Error::ObjectStore(e)),
                }
            }
        };
        let after_next = async {
            if !lookahead {
                return Ok(None);
            }
            match self.store.head(&after_next_path).await {
                Ok(_) => Ok(Some(true)),
                Err(object_store::Error::NotFound { .. }) => Ok(Some(false)),
                Err(e) => Err(Error::ObjectStore(e)),
            }
        };
        let pointer = async {
            match self.store.get(&pointer_path).await {
                Ok(res) => {
                    let etag = res.meta.e_tag.clone();
                    let version = res.meta.version.clone();
                    Ok(Some((res.bytes().await?, etag, version)))
                }
                Err(object_store::Error::NotFound { .. }) => Ok(None),
                Err(e) => Err(Error::ObjectStore(e)),
            }
        };
        let body = async {
            let body_started = std::time::Instant::now();
            // A body below the retention horizon may be gone while its pointer
            // stays (a lagging advisory); that only matters when `v` is
            // current, and the current body is never reclaimed.
            let body = match self.store.get(&body_path).await {
                Ok(res) => Some(res.bytes().await),
                Err(object_store::Error::NotFound { .. }) => None,
                Err(e) => Some(Err(e)),
            };
            (body, body_started.elapsed())
        };
        let (next, after_next, pointer, (body, body_elapsed)) =
            futures::join!(next, after_next, pointer, body);
        let (next_exists, next_pointer) = next?;
        let after_next_exists: Option<bool> = after_next?;
        let Some((pointer_bytes, pointer_etag, pointer_version)) = pointer? else {
            // No pointer at the version the advisory names: a legacy
            // namespace (current.json is its pointer) or a reclaimed family.
            return Ok(None);
        };
        let Ok(pointer) = serde_json::from_slice::<ManifestPointer>(&pointer_bytes) else {
            return Ok(None);
        };
        if pointer.version != named.version {
            return Ok(None);
        }
        if next_exists {
            // The advisory lags (its PUT was deferred, or is in flight): walk
            // forward from it, then read the pointer and body it ends at.
            let in_hand = match (next_pointer, after_next_exists) {
                // `p<v+1>` exists and `p<v+2>` did not: `v+1` is the head,
                // the answer the forward probe from `v+1` gives, and its
                // pointer is already read.
                (Some(read), Some(false)) => Some(read),
                _ => None,
            };
            let (pointer_bytes, pointer_etag, pointer_version) = match in_hand {
                Some(read) => read,
                None => {
                    let n = match after_next_exists {
                        // Lookahead: the advisory lags by two or more (an
                        // idle namespace claimed on every wake whose
                        // advisory was never sent). Probe the next pointers
                        // together instead of one round trip each.
                        Some(true) => {
                            self.probe_pointer_forward_batched(named.version.saturating_add(2))
                                .await?
                        }
                        _ => {
                            self.probe_pointer_forward(named.version.saturating_add(1))
                                .await?
                        }
                    };
                    let res = self.store.get(&self.paths.pointer_version(n)).await?;
                    let pointer_etag = res.meta.e_tag.clone();
                    let pointer_version = res.meta.version.clone();
                    (res.bytes().await?, pointer_etag, pointer_version)
                }
            };
            let pointer: ManifestPointer = serde_json::from_slice(&pointer_bytes)?;
            let resolve = started.elapsed();
            let body_started = std::time::Instant::now();
            let manifest_path = Path::from(pointer.manifest_path.clone());
            let manifest_body = self.store.get(&manifest_path).await?.bytes().await?;
            let body = body_started.elapsed();
            let parse_started = std::time::Instant::now();
            let loaded = decode_loaded_manifest(
                &manifest_path,
                &manifest_body,
                pointer,
                pointer_etag,
                pointer_version,
            )?;
            record_pointer_resolve(PointerResolveRoute::AdvisoryForward);
            return Ok(Some((
                loaded,
                LoadReport {
                    route: PointerResolveRoute::AdvisoryForward,
                    resolve,
                    body,
                    parse: parse_started.elapsed(),
                },
            )));
        }
        if pointer.manifest_path != named.manifest_path {
            // The advisory and the pointer disagree on the body; never guess.
            return Ok(None);
        }
        let resolve = started.elapsed();
        let manifest_body = match body {
            Some(Ok(bytes)) => bytes,
            Some(Err(e)) => return Err(Error::ObjectStore(e)),
            // The current pointer names a missing body: let the LIST route
            // report it the way it always has.
            None => return Ok(None),
        };
        let parse_started = std::time::Instant::now();
        let loaded = decode_loaded_manifest(
            &body_path,
            &manifest_body,
            pointer,
            pointer_etag,
            pointer_version,
        )?;
        record_pointer_resolve(PointerResolveRoute::Advisory);
        Ok(Some((
            loaded,
            LoadReport {
                route: PointerResolveRoute::Advisory,
                resolve,
                body: body_elapsed,
                parse: parse_started.elapsed(),
            },
        )))
    }

    /// The newest pointer version above `known`, or `None` when `p<known+1>`
    /// does not exist. HEAD requests only, never a LIST: one HEAD when
    /// nothing was committed since `known` (the steady state of a poll), and
    /// O(log Δ) HEADs to find a head Δ versions ahead (gallop `known+2`,
    /// `known+4`, ... until a miss, then binary search between the last hit
    /// and the miss).
    ///
    /// Sound because the Create-only pointer family is contiguous above the
    /// sweep horizon (a commit creates `p<v+1>` only from a base at `v`, and
    /// the janitor reclaims pointers strictly below its horizon) and a HEAD
    /// of a specific key is read-after-write consistent on every supported
    /// store. The caller must hold `known` at or above the horizon (a writer
    /// at its own head, or a reader with a lease at or below `known`). A
    /// commit landing during the search only moves the head forward; the
    /// version returned existed and its successor did not when probed.
    ///
    /// A legacy namespace whose only pointer is `current.json` has no family
    /// to probe; its next commit creates one, so this still sees it. A
    /// namespace dropped and recreated under the same name can stay below
    /// `known`: callers that follow a namespace for long compare the e-tag of
    /// `p<known>` now and then (see [`Self::pointer_etag`]).
    pub async fn newer_pointer(&self, known: u64) -> Result<Option<u64>> {
        // Galloping past 2^40 versions ahead is not a namespace, it is a bug.
        const MAX_GALLOP_STEP: u64 = 1 << 40;
        record_newer_pointer_call();
        let first = known.saturating_add(1);
        if first == known || !self.pointer_exists(first).await? {
            return Ok(None);
        }
        let mut hit = first;
        let mut step = 1u64;
        let miss = loop {
            step = step.saturating_mul(2);
            if step > MAX_GALLOP_STEP {
                return Err(Error::PointerResolveStale);
            }
            let probe = known.saturating_add(step);
            if probe <= hit {
                // u64 saturation: nothing above `hit` can be probed.
                return Ok(Some(hit));
            }
            if self.pointer_exists(probe).await? {
                hit = probe;
            } else {
                break probe;
            }
        };
        let (mut lo, mut hi) = (hit, miss);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if self.pointer_exists(mid).await? {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(Some(lo))
    }

    /// Whether the pointer `p<version>` exists (one HEAD).
    async fn pointer_exists(&self, version: u64) -> Result<bool> {
        record_newer_pointer_head();
        match self.store.head(&self.paths.pointer_version(version)).await {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { .. }) => Ok(false),
            Err(e) => Err(Error::ObjectStore(e)),
        }
    }

    /// The e-tag of the pointer `p<version>` (one HEAD), `Ok(None)` when it
    /// does not exist. Compared with [`LoadedManifest::pointer_etag`] to tell
    /// that the pointer a follower serves is still the one it loaded (a
    /// namespace dropped and recreated under the same name writes a new
    /// object at the same key). `Some(None)` when the store reports no
    /// e-tag.
    pub async fn pointer_etag(&self, version: u64) -> Result<Option<Option<String>>> {
        record_newer_pointer_head();
        match self.store.head(&self.paths.pointer_version(version)).await {
            Ok(meta) => Ok(Some(meta.e_tag)),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(Error::ObjectStore(e)),
        }
    }

    /// Load the manifest that the pointer `p<version>` names: GET the
    /// pointer, then GET and decode its body (format checked). For a caller
    /// that found the head with [`Self::newer_pointer`].
    pub async fn load_at_pointer(&self, version: u64) -> Result<LoadedManifest> {
        let res = self.store.get(&self.paths.pointer_version(version)).await?;
        let pointer_etag = res.meta.e_tag.clone();
        let pointer_version = res.meta.version.clone();
        let pointer: ManifestPointer = serde_json::from_slice(&res.bytes().await?)?;
        let manifest_path = Path::from(pointer.manifest_path.clone());
        let manifest_body = self.store.get(&manifest_path).await?.bytes().await?;
        decode_loaded_manifest(
            &manifest_path,
            &manifest_body,
            pointer,
            pointer_etag,
            pointer_version,
        )
    }

    /// The pointer `p<version>` alone (one GET), `Ok(None)` when it does not
    /// exist. Cheap way to read the epoch of a newer version without its
    /// manifest body.
    pub async fn pointer_at(&self, version: u64) -> Result<Option<ManifestPointer>> {
        match self.store.get(&self.paths.pointer_version(version)).await {
            Ok(res) => Ok(Some(serde_json::from_slice(&res.bytes().await?)?)),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(e) => Err(Error::ObjectStore(e)),
        }
    }

    /// Resolve the current [`ManifestPointer`] and the e-tag/version of the
    /// pointer object it was read from (RFC-029).
    ///
    /// The authoritative source is the Create-only family
    /// `manifest/pointer/p<N>.json`: the current pointer is the highest `N`
    /// present. A namespace bootstrapped before the family existed (or a
    /// snapshot produced by the pre-RFC backup path) has no family and is read
    /// through the legacy `manifest/current.json`. A namespace with neither is
    /// uninitialised and surfaces the object store's `NotFound`, which
    /// `WriterSession::open` turns into a bootstrap.
    async fn load_pointer(&self) -> Result<(ManifestPointer, Option<String>, Option<String>)> {
        let path = match self.max_pointer_version().await? {
            Some(max_n) => {
                let n = self.probe_pointer_forward(max_n).await?;
                self.paths.pointer_version(n)
            }
            None => self.paths.current_pointer(),
        };
        let res = self.store.get(&path).await?;
        let etag = res.meta.e_tag.clone();
        let version = res.meta.version.clone();
        let body = res.bytes().await?;
        let pointer: ManifestPointer = serde_json::from_slice(&body)?;
        Ok((pointer, etag, version))
    }

    /// Highest `N` in the Create-only pointer family, or `None` if the family
    /// is empty (a legacy or uninitialised namespace).
    ///
    /// On eventually-consistent-LIST stores, an empty/stale LIST does **not**
    /// prove non-existence. We recover via two non-LIST probes, both using
    /// GET/HEAD of a specific key (read-after-write consistent everywhere):
    ///
    /// 1. HEAD `p0.json` — closes the window for a *fresh* namespace whose
    ///    LIST has simply not caught up to the just-created pointer.
    /// 2. GET `current.json` (the advisory) — closes the window for an *aged*
    ///    namespace where the janitor has reclaimed `p0` (and every pointer
    ///    below the retention horizon). Without this, a stale empty LIST made
    ///    the family look empty, `load_current` returned `NotFound`, and
    ///    `WriterSession::open` re-bootstrapped a live namespace (data loss).
    ///    The advisory is written on every commit/bootstrap; its `.version`
    ///    is a lower bound the forward probe then advances to true current.
    async fn max_pointer_version(&self) -> Result<Option<u64>> {
        let dir = self.paths.pointer_dir();
        let mut stream = self.store.list(Some(&dir));
        let mut max: Option<u64> = None;
        while let Some(meta) = stream.try_next().await? {
            if let Some(v) = parse_pointer_version(&meta.location) {
                max = Some(max.map_or(v, |m| m.max(v)));
            }
        }
        if max.is_none() {
            // Fresh namespace: LIST lagged behind a just-created p0.
            if self
                .store
                .head(&self.paths.pointer_version(0))
                .await
                .is_ok()
            {
                max = Some(0);
            } else if let Ok(res) = self.store.get(&self.paths.current_pointer()).await {
                // Aged namespace: p0 was reclaimed below the horizon, but the
                // advisory current.json still names a valid version. Only trust
                // it when the pointer at that version actually exists — a legacy
                // namespace has current.json but NO pointer family, and must fall
                // through to the None branch (which reads current.json directly).
                if let Ok(body) = res.bytes().await {
                    if let Ok(p) = serde_json::from_slice::<ManifestPointer>(&body) {
                        if self
                            .store
                            .head(&self.paths.pointer_version(p.version))
                            .await
                            .is_ok()
                        {
                            max = Some(p.version);
                        }
                    }
                }
            }
        }
        Ok(max)
    }

    /// [`Self::probe_pointer_forward`] that HEADs the next 16 pointers
    /// together, one round trip per 16 versions instead of one per version.
    /// The pointer family is contiguous above the sweep horizon, so the
    /// first absent pointer ends the walk where the one-at-a-time walk
    /// would.
    async fn probe_pointer_forward_batched(&self, mut n: u64) -> Result<u64> {
        const FORWARD_PROBE_BATCH: u64 = 16;
        // The one-at-a-time walk's bound, in batches.
        const MAX_BATCHES: u64 = 8192 / FORWARD_PROBE_BATCH;
        for _ in 0..MAX_BATCHES {
            let heads = (1..=FORWARD_PROBE_BATCH).map(|step| {
                let version = n.saturating_add(step);
                async move {
                    match self.store.head(&self.paths.pointer_version(version)).await {
                        Ok(_) => Ok(true),
                        Err(object_store::Error::NotFound { .. }) => Ok(false),
                        Err(e) => Err(Error::ObjectStore(e)),
                    }
                }
            });
            let found = futures::future::try_join_all(heads).await?;
            match found.iter().position(|exists| !exists) {
                Some(gap) => return Ok(n.saturating_add(gap as u64)),
                None => n = n.saturating_add(FORWARD_PROBE_BATCH),
            }
        }
        // As far as the one-at-a-time walk goes: let it report.
        self.probe_pointer_forward(n).await
    }

    /// Bounded forward HEAD probe from `n`. A LIST that has not yet caught up
    /// to a just-created `p<n+1>.json` (some S3-compatible stores are only
    /// eventually consistent for LIST, though GET/HEAD of a specific key is
    /// read-after-write consistent everywhere we target) would otherwise hand
    /// a writer a stale base. Galloping a few HEADs closes that window.
    ///
    /// **Note:** The janitor GC may delete pointers below the retention horizon,
    /// creating gaps at the low end of the sequence. A stale LIST that returns
    /// `[p5, p6, p7]` when `p3` exists (but was GC'd) can cause the forward
    /// probe to skip from `None` → `p5`, missing the true current. This is
    /// tolerated because the caller will fail the epoch check and retry; the
    /// bounded probe is a best-effort mitigation, not a guarantee. Bounded as
    /// a defensive backstop.
    async fn probe_pointer_forward(&self, mut n: u64) -> Result<u64> {
        // Higher bound to tolerate aggressive LIST staleness on high-throughput
        // namespaces. At 100 commits/sec, a 5-sec stale LIST would lag ~500
        // versions; 8192 gives significant headroom while still bounded as a
        // defensive backstop (the probe is cheap HEAD-only, no body reads).
        const MAX_PROBE: u32 = 8192;
        let start = n;
        let mut probed = 0u32;
        // Track whether we found the end of the family (a NotFound gap) vs.
        // ran out of probe budget. Distinguishing these is load-bearing: a
        // namespace whose true current sits *exactly* MAX_PROBE steps ahead
        // exits the loop on the budget guard on the same iteration it would
        // have found the gap, so `probed >= MAX_PROBE` alone would wrongly
        // fail it. We only fail when the gap was genuinely not reached.
        let mut gap_found = false;
        while probed < MAX_PROBE {
            let next = n.saturating_add(1);
            match self.store.head(&self.paths.pointer_version(next)).await {
                Ok(_) => n = next,
                Err(object_store::Error::NotFound { .. }) => {
                    gap_found = true;
                    break;
                }
                Err(e) => return Err(Error::ObjectStore(e)),
            }
            probed += 1;
        }
        if !gap_found {
            // The probe ran the full window WITHOUT finding a gap, which means
            // the true current pointer is >8192 versions ahead of the lower
            // bound (`start`) we began from. Handing back `n` would serve a
            // stale pointer (and a stale manifest). Fail closed with a
            // RETRYABLE error: by the next attempt the LIST / advisory
            // `current.json` (read-after-write consistent) has advanced the
            // lower bound close enough to current that the probe terminates.
            tracing::warn!(
                from_version = start,
                max_probe = MAX_PROBE,
                "manifest pointer forward-probe exhausted its window; returning retryable stale error"
            );
            return Err(Error::PointerResolveStale);
        }
        Ok(n)
    }

    /// Commit a new manifest version using the two-step CAS protocol:
    ///
    /// 1. `PutMode::Create` the new immutable manifest body.
    /// 2. `PutMode::Create` the pointer `manifest/pointer/p<v+1>.json`
    ///    (RFC-029) — the same conditional primitive as step 1.
    ///
    /// On a lost CAS race we return [`Error::ManifestCommitCas`]; the caller
    /// must reload, fence-check, and retry from a fresh base.
    ///
    /// Callers that need to overlap the body PUT with another
    /// independent object-store write (e.g. the WAL segment that the
    /// manifest will reference) can instead drive the two phases
    /// directly through [`Self::put_body`] + [`Self::cas_pointer`].
    #[instrument(
 skip(self, fence, new_manifest, base),
 fields(
 namespace = %self.paths.namespace(),
 base_version = base.pointer.version,
 new_version = new_manifest.version,
 )
 )]
    pub async fn commit(
        &self,
        fence: &WriterFence,
        base: &LoadedManifest,
        mut new_manifest: Manifest,
    ) -> Result<LoadedManifest> {
        // 3.7: SSTs installed after `next_version` (flush, compaction,
        // migration) may need a feature format; raise or relax the stamp here,
        // where every such commit passes.
        crate::format::stamp_feature_formats(&mut new_manifest);
        crate::format::relax_after_key_columns_gone(&mut new_manifest);
        let pointer = self.put_body(fence, base, &new_manifest).await?;
        self.cas_pointer(fence, base, new_manifest, pointer).await
    }

    /// Phase 1 of [`Self::commit`]: PUT the immutable manifest body.
    /// Returns the [`ManifestPointer`] the caller will later CAS into
    /// place via [`Self::cas_pointer`].
    ///
    /// Splitting the commit lets `WriterSession::commit_batch`
    /// pipeline the body PUT against the independent WAL segment PUT;
    /// in the common case that turns two serial round-trips into one.
    /// If the WAL append fails after this method succeeded, the body
    /// stays orphaned but harmless — the pointer never moved, and the
    /// next manifest version will overwrite the reference.
    pub async fn put_body(
        &self,
        fence: &WriterFence,
        base: &LoadedManifest,
        new_manifest: &Manifest,
    ) -> Result<ManifestPointer> {
        fence.assert_alive(base.manifest.epoch)?;
        crate::format::ensure_writable(&base.manifest)?;
        crate::format::ensure_feature_formats_stamped(new_manifest)?;
        if new_manifest.version != base.manifest.version + 1 {
            return Err(Error::invariant(format!(
                "new manifest version {} must be {} (base + 1)",
                new_manifest.version,
                base.manifest.version + 1
            )));
        }
        if new_manifest.epoch < base.manifest.epoch {
            return Err(Error::invariant(format!(
                "new epoch {} cannot regress below base epoch {}",
                new_manifest.epoch, base.manifest.epoch
            )));
        }

        let manifest_path = self.paths.manifest_version(new_manifest.version);
        let body: Bytes = serde_json::to_vec(new_manifest)?.into();
        debug!(path = %manifest_path, "writing immutable manifest body");
        match self.put_create(&manifest_path, body.clone()).await {
            Ok(_) => {}
            Err(Error::ObjectStore(object_store::Error::AlreadyExists { .. })) => {
                // `AlreadyExists` does not always mean a competitor: the
                // existing body can be OUR OWN from a prior attempt of this
                // same commit — a retry after the create landed but its
                // response was lost, or a retry after the pipelined WAL PUT
                // failed while this body PUT succeeded (see
                // `WriterSession::commit_batch`). Failing such a retry as a
                // CAS loss strands an orphan body at `base + 1` that no
                // writer can supersede (versions are Create-only), wedging
                // the namespace until `claim_writer`'s stall repair runs.
                // Adopt the body instead and proceed to the pointer CAS.
                if !self
                    .existing_body_is_ours(&manifest_path, &body, new_manifest)
                    .await?
                {
                    // A genuine competitor chose the same version. Before
                    // raising a plain CAS loss, reload to discover whether
                    // the namespace has actually advanced past our epoch —
                    // in that case we are fenced and the caller must drop
                    // this writer state, not retry. 3.6 r3: the head is
                    // found from the base and the advisory, not by a LIST of
                    // the pointer family (see `head_resolve`).
                    let head = self.resolve_head_pointer(&base.pointer).await?;
                    if head.epoch > fence.epoch {
                        return Err(Error::Fenced {
                            mine: fence.epoch.as_u64(),
                            current: head.epoch.as_u64(),
                        });
                    }
                    return Err(Error::ManifestCommitCas {
                        expected: base.pointer.version,
                        found: new_manifest.version,
                    });
                }
                debug!(
                    path = %manifest_path,
                    "manifest body already durable from a prior attempt; adopting it"
                );
            }
            Err(other) => return Err(other),
        }

        Ok(ManifestPointer {
            version: new_manifest.version,
            epoch: new_manifest.epoch,
            manifest_path: manifest_path.as_ref().to_string(),
        })
    }

    /// `true` iff the durable body at `manifest_path` is the one this writer
    /// attempted to PUT: byte-identical to `attempted`, or equal to
    /// `new_manifest` in every field except `created_at` (each retry
    /// re-stamps the timestamp; it is audit-only). Manifests embed the
    /// writer's `writer_id`, so equality modulo `created_at` proves the body
    /// is ours — no other writer can produce it.
    async fn existing_body_is_ours(
        &self,
        manifest_path: &Path,
        attempted: &Bytes,
        new_manifest: &Manifest,
    ) -> Result<bool> {
        let existing = match self.store.get(manifest_path).await {
            Ok(res) => res.bytes().await?,
            // Deleted between the failed create and this read (a concurrent
            // claim repair); report the CAS loss and let the caller retry
            // from a fresh base.
            Err(object_store::Error::NotFound { .. }) => return Ok(false),
            Err(e) => return Err(Error::ObjectStore(e)),
        };
        if existing == *attempted {
            return Ok(true);
        }
        let Ok(mut parsed) = serde_json::from_slice::<Manifest>(&existing) else {
            return Ok(false);
        };
        parsed.created_at = new_manifest.created_at;
        Ok(parsed == *new_manifest)
    }

    /// Phase 2 of [`Self::commit`]: publish the pointer for the body
    /// previously written by [`Self::put_body`] by creating
    /// `manifest/pointer/p<version>.json` with `PutMode::Create` (RFC-029).
    /// The pointer file for a version is the linearization point: whoever
    /// creates it first owns that version. Returns the freshly-loaded manifest
    /// on success.
    pub async fn cas_pointer(
        &self,
        fence: &WriterFence,
        base: &LoadedManifest,
        new_manifest: Manifest,
        pointer: ManifestPointer,
    ) -> Result<LoadedManifest> {
        self.cas_pointer_inner(fence, base, new_manifest, pointer, false)
            .await
    }

    /// [`Self::cas_pointer`] that returns as soon as the pointer create has
    /// landed, leaving the advisory `current.json` PUT owed instead of
    /// waiting a third round trip for it.
    ///
    /// The version is durable and authoritative once its pointer exists; the
    /// advisory is only a non-LIST lower bound for
    /// [`Self::max_pointer_version`], and the forward probe advances from any
    /// older advisory to the true current. The owed PUT is sent by the next
    /// commit (overlapped with its pointer create, once its body has landed),
    /// by [`Self::publish_pending_advisory`] (which every flush runs), or is
    /// superseded by a newer inline write. Meanwhile the janitor
    /// keeps every pointer at or above the version `current.json` names, so
    /// a stale advisory still resolves.
    pub async fn cas_pointer_deferring_advisory(
        &self,
        fence: &WriterFence,
        base: &LoadedManifest,
        new_manifest: Manifest,
        pointer: ManifestPointer,
    ) -> Result<LoadedManifest> {
        self.cas_pointer_inner(fence, base, new_manifest, pointer, true)
            .await
    }

    async fn cas_pointer_inner(
        &self,
        fence: &WriterFence,
        base: &LoadedManifest,
        new_manifest: Manifest,
        pointer: ManifestPointer,
        defer_advisory: bool,
    ) -> Result<LoadedManifest> {
        // 3.8 W10: `p<v>` never lands before an owed `p<v-1>` (the family
        // stays contiguous for the forward probes).
        self.settle_owed_pointer().await?;
        let pointer_path = self.paths.pointer_version(pointer.version);
        let pointer_bytes: Bytes = serde_json::to_vec(&pointer)?.into();
        let put_res = match self.put_create(&pointer_path, pointer_bytes.clone()).await {
            Ok(r) => r,
            Err(Error::ObjectStore(object_store::Error::AlreadyExists { .. })) => {
                // The pointer exists. It can be OURS: a peer's
                // `repair_stalled_commit` publishes an interrupted commit with
                // exactly the bytes this create sends (the content is
                // deterministic), and a create whose response was lost is
                // retried by the client into `AlreadyExists` too. Our commit
                // is then durable and must be reported as committed, not as a
                // CAS loss or fence (3.6 S1, outcome classification).
                let lost_to = if commit_outcome_check_enabled() {
                    self.pointer_create_lost_to(&pointer_path, &pointer, &pointer_bytes)
                        .await?
                } else {
                    LostPointerCreate::Other
                };
                match lost_to {
                    LostPointerCreate::Ours { e_tag, version } => {
                        warn!(
                            version = pointer.version,
                            "manifest pointer already published with this commit's bytes \
                             (a peer's stall repair or a retried create); the commit is durable"
                        );
                        // The publisher wrote the advisory; whatever is still
                        // owed goes out the checked way (it is dropped once a
                        // newer pointer exists), never inline over a newer one.
                        self.defer_advisory(pointer.version, pointer_bytes);
                        return Ok(LoadedManifest::new(pointer, e_tag, version, new_manifest));
                    }
                    LostPointerCreate::Other => {}
                }
                // Another writer already published this version's pointer.
                // Reload to surface the actual state. Same fence/CAS split as
                // the body branch in `put_body`: an advanced epoch means we
                // are fenced and must drop this writer, not retry. 3.6 r3:
                // no LIST of the pointer family (see `head_resolve`).
                let head = self.resolve_head_pointer(&base.pointer).await?;
                if head.epoch > fence.epoch {
                    return Err(Error::Fenced {
                        mine: fence.epoch.as_u64(),
                        current: head.epoch.as_u64(),
                    });
                }
                warn!(
                    expected = base.pointer.version,
                    found = head.version,
                    "manifest pointer create lost (version already published)"
                );
                return Err(Error::ManifestCommitCas {
                    expected: base.pointer.version,
                    found: head.version,
                });
            }
            Err(other) => return Err(other),
        };

        // Publish the advisory `current.json` so the version is findable via
        // a non-LIST read on EC stores even after the janitor reclaims `p0`.
        // See `write_advisory_current`. Inline, a failure here is a commit
        // failure: the pointer Create already succeeded (the version is
        // durable), but we surface the error rather than leave the advisory
        // behind. Deferred, the PUT is owed to the next publication instead.
        if defer_advisory {
            self.defer_advisory(pointer.version, pointer_bytes);
        } else {
            self.write_advisory_current(pointer.version, pointer_bytes)
                .await?;
        }

        Ok(LoadedManifest::new(
            pointer,
            put_res.e_tag,
            put_res.version,
            new_manifest,
        ))
    }

    /// Who owns `pointer_path` after our create of it answered
    /// `AlreadyExists`: [`LostPointerCreate::Ours`] when the durable pointer
    /// is byte-identical to the one we sent, [`LostPointerCreate::Other`]
    /// when it is not. A read that cannot tell (a store error, or the pointer
    /// vanished in between) is [`Error::CommitOutcomeUnknown`]: our commit
    /// may be the published one. Costs one GET, on the lost-create path only.
    async fn pointer_create_lost_to(
        &self,
        pointer_path: &Path,
        pointer: &ManifestPointer,
        pointer_bytes: &Bytes,
    ) -> Result<LostPointerCreate> {
        let unknown = |detail: String| Error::CommitOutcomeUnknown {
            version: pointer.version,
            detail,
        };
        let got = match self.store.get(pointer_path).await {
            Ok(got) => got,
            Err(error) => {
                return Err(unknown(format!(
                    "the pointer create answered AlreadyExists and the pointer could not be \
                     re-read ({error})"
                )))
            }
        };
        let (e_tag, version) = (got.meta.e_tag.clone(), got.meta.version.clone());
        let existing = got.bytes().await.map_err(|error| {
            unknown(format!(
                "the pointer create answered AlreadyExists and the pointer body could not be \
                 read ({error})"
            ))
        })?;
        Ok(if existing == *pointer_bytes {
            LostPointerCreate::Ours { e_tag, version }
        } else {
            LostPointerCreate::Other
        })
    }

    /// Classify a fence or CAS loss reported for a commit whose WAL segment
    /// and manifest body at `version` both landed (3.6 S1): `Ok(())` when the
    /// loss is definitive (the published pointer names another body, or the
    /// body there is another writer's), so `error` stands and a retry is
    /// safe; otherwise [`Error::CommitOutcomeUnknown`], since a pointer to our
    /// body makes our write durable. Reads only on this failure path.
    pub async fn confirm_commit_lost(
        &self,
        writer_id: Uuid,
        version: u64,
        error: &Error,
    ) -> Result<()> {
        let unknown = |detail: String| Error::CommitOutcomeUnknown {
            version,
            detail: format!("{error}, then {detail}"),
        };
        let body_path = self.paths.manifest_version(version);
        match self.store.get(&self.paths.pointer_version(version)).await {
            Ok(got) => {
                let bytes = got
                    .bytes()
                    .await
                    .map_err(|e| unknown(format!("the pointer could not be read ({e})")))?;
                match serde_json::from_slice::<ManifestPointer>(&bytes) {
                    Ok(published) if published.manifest_path != body_path.as_ref() => return Ok(()),
                    Ok(_) => {}
                    Err(e) => return Err(unknown(format!("the pointer did not parse ({e})"))),
                }
            }
            // No pointer at our version: someone else is ahead of a
            // version other than ours (a lost race resolved below by the
            // body), or the pointer is still to come from a repair.
            Err(object_store::Error::NotFound { .. }) => {}
            Err(e) => return Err(unknown(format!("the pointer could not be read ({e})"))),
        }
        let body = match self.store.get(&body_path).await {
            Ok(got) => got
                .bytes()
                .await
                .map_err(|e| unknown(format!("the manifest body could not be read ({e})")))?,
            // Our body is gone: nothing can ever publish it.
            Err(object_store::Error::NotFound { .. }) => return Ok(()),
            Err(e) => {
                return Err(unknown(format!(
                    "the manifest body could not be read ({e})"
                )))
            }
        };
        #[derive(serde::Deserialize)]
        struct Writer {
            writer_id: Uuid,
        }
        match serde_json::from_slice::<Writer>(&body) {
            Ok(found) if found.writer_id != writer_id => Ok(()),
            Ok(_) => Err(unknown(format!(
                "the manifest body at version {version} is this writer's and may be published"
            ))),
            Err(e) => Err(unknown(format!("the manifest body did not parse ({e})"))),
        }
    }

    /// Atomically bump epoch under CAS. Used by a new writer when it claims
    /// the namespace, fencing whoever was there before.
    ///
    /// Returns the loaded manifest at the new epoch alongside a fresh fence
    /// that the caller should hold for the lifetime of its writer session.
    pub async fn claim_writer(&self) -> Result<(LoadedManifest, WriterFence)> {
        self.claim_writer_unless_newer(None).await
    }

    /// [`Self::claim_writer`] that steps aside for a peer: once the current
    /// epoch is above `mine`, another writer has claimed the namespace (or
    /// is mid-claim, which the stall repair below publishes), so this
    /// returns [`Error::Fenced`] instead of claiming over it. `None` claims
    /// unconditionally.
    #[instrument(skip(self), fields(namespace = %self.paths.namespace()))]
    pub async fn claim_writer_unless_newer(
        &self,
        mine: Option<Epoch>,
    ) -> Result<(LoadedManifest, WriterFence)> {
        self.claim_writer_from(mine, None).await
    }

    /// [`Self::claim_writer_unless_newer`] starting from a manifest the
    /// caller just loaded, which saves reloading it on open. The claim is a
    /// pointer CAS against that base, so a base that went stale meanwhile
    /// only costs a retry from a fresh load.
    pub async fn claim_writer_from(
        &self,
        mine: Option<Epoch>,
        loaded: Option<LoadedManifest>,
    ) -> Result<(LoadedManifest, WriterFence)> {
        let (claimed, fence, _) = self.claim_writer_reported(mine, loaded).await?;
        Ok((claimed, fence))
    }

    /// [`Self::claim_writer_from`] that also reports where the claim spent
    /// its time (see [`ClaimReport`]).
    pub async fn claim_writer_reported(
        &self,
        mine: Option<Epoch>,
        loaded: Option<LoadedManifest>,
    ) -> Result<(LoadedManifest, WriterFence, ClaimReport)> {
        let mut report = ClaimReport::default();
        self.claim_writer_as(mine, loaded, Uuid::now_v7(), &mut report)
            .await
            .map(|(claimed, fence)| (claimed, fence, report))
    }

    /// The claim loop behind [`Self::claim_writer_reported`], committing as
    /// `writer_id`. The id is fixed for the whole claim: the claim manifest,
    /// the returned fence and every later commit of the session carry it, so
    /// the lineage a claim starts survives the session's first commit, and a
    /// claim whose pointer create landed although its response was lost
    /// recognises its own version on the reload.
    pub async fn claim_writer_as(
        &self,
        mine: Option<Epoch>,
        mut loaded: Option<LoadedManifest>,
        writer_id: Uuid,
        report: &mut ClaimReport,
    ) -> Result<(LoadedManifest, WriterFence)> {
        // A genuine concurrent claim resolves quickly: the winner advances
        // the pointer, so a reloaded base sees a higher version within a
        // couple of rounds and we make progress. A CAS loss where the
        // pointer NEVER advances is the signature of an orphan manifest
        // body at `base.version + 1` — a writer wrote the body via
        // `PutMode::Create` but crashed before the pointer CAS (e.g. a
        // transient error in `cas_pointer`, or mid-`commit_batch` between
        // the body PUT and the pointer CAS). Nobody can supersede that
        // version under `Create`, so an unbounded loop would spin forever.
        // Bound the *stall* (consecutive CAS losses at the same pointer
        // version), then run the orphan repair: publish the orphan's pointer
        // when it is a complete, durable commit, or delete it otherwise (see
        // `repair_stalled_commit` for the decision rule and its safety
        // argument). The stall rounds double as a grace period for a live
        // writer mid-commit to finish on its own.
        const MAX_STALLED_ROUNDS: usize = 8;
        // A repair can legitimately need more than one pass (fence the WAL
        // slot + delete the body, then commit fresh). If the stall persists
        // beyond a few passes, something keeps re-creating unpublishable
        // bodies — surface the terminal error instead of looping forever.
        const MAX_REPAIR_PASSES: usize = 4;
        let mut stalled_rounds = 0usize;
        let mut repair_passes = 0usize;
        let mut last_version: Option<u64> = None;
        // 3.6 r3: the base of the previous round. A round that must reload
        // resolves the head from it (and the advisory) instead of listing
        // the pointer family, whose size grows with restore-point retention.
        let mut previous: Option<LoadedManifest> = None;
        loop {
            let base = match (loaded.take(), previous.take()) {
                (Some(base), _) => base,
                (None, Some(previous)) => self.load_current_after(&previous).await?,
                (None, None) => self.load_current().await?,
            };
            if let Some(mine) = mine {
                if base.manifest.epoch > mine {
                    return Err(Error::Fenced {
                        mine: mine.as_u64(),
                        current: base.manifest.epoch.as_u64(),
                    });
                }
            }
            let fence = WriterFence::with_writer_id(base.manifest.epoch.next(), writer_id);
            let mut new_manifest = base.manifest.next_version(fence.writer_id);
            new_manifest.epoch = fence.epoch;
            let claim_version = new_manifest.version;
            // We claim the epoch with `fence.epoch == new_manifest.epoch`, so
            // the alive check inside `commit` happens against the *base*
            // epoch which is one less — that always passes.
            let pretend = WriterFence {
                epoch: base.manifest.epoch,
                writer_id: fence.writer_id,
            };
            report.rounds += 1;
            match self
                .commit_claim(&pretend, &base, new_manifest, report)
                .await
            {
                Ok(loaded) => return Ok((loaded, fence)),
                // The pointer create reports a competitor (`AlreadyExists`,
                // surfacing as a fence at the claimed epoch) also when the
                // pointer is ours: an earlier attempt landed but its response
                // was lost. Only this claim can have committed this writer id
                // at this epoch and version, so adopt it; a peer's claim at
                // the same epoch stays a fence.
                Err(Error::Fenced { current, .. }) if current == fence.epoch.as_u64() => {
                    match self.own_claim_landed(&base, &fence, claim_version).await? {
                        Some(claimed) => return Ok((claimed, fence)),
                        None => {
                            return Err(Error::Fenced {
                                mine: base.manifest.epoch.as_u64(),
                                current,
                            })
                        }
                    }
                }
                Err(Error::ManifestCommitCas { .. }) => {
                    // 3.6: ask the one key that tells whether the pointer
                    // advanced before paying a LIST of the pointer family
                    // per round (tens of seconds with a long retention).
                    // No pointer past the base after a lost create is the
                    // orphan signature: give a live writer a short grace,
                    // then repair, without reloading in between.
                    if claim_stall_probe_enabled() {
                        let next = base.pointer.version.saturating_add(1);
                        if let Err(object_store::Error::NotFound { .. }) =
                            self.store.head(&self.paths.pointer_version(next)).await
                        {
                            if last_version != Some(base.pointer.version) {
                                last_version = Some(base.pointer.version);
                                stalled_rounds = 0;
                            }
                            stalled_rounds += 1;
                            if stalled_rounds >= CLAIM_STALL_PROBE_ROUNDS {
                                if repair_passes >= MAX_REPAIR_PASSES {
                                    return Err(Error::OrphanManifestBody { version: next });
                                }
                                repair_passes += 1;
                                // 3.6 gatefix2 (stress-r2-1): an adopted
                                // orphan is the next base as published (its
                                // pointer and body are in hand), so the
                                // claim does not pay a LIST of the pointer
                                // family; anything else reloads.
                                loaded = self.repair_stalled_commit(&base).await?;
                                stalled_rounds = 0;
                                previous = Some(base);
                                continue;
                            }
                            tokio::time::sleep(CLAIM_STALL_GRACE).await;
                            loaded = Some(base);
                            continue;
                        }
                        // The pointer advanced (or the probe failed): reload
                        // as before.
                    }
                    // Reload and retry while we keep making progress (the
                    // pointer version advances). If it stalls at the same
                    // version, we are colliding with an orphan body: repair
                    // it, then keep claiming.
                    if last_version == Some(base.pointer.version) {
                        stalled_rounds += 1;
                        if stalled_rounds >= MAX_STALLED_ROUNDS {
                            if repair_passes >= MAX_REPAIR_PASSES {
                                return Err(Error::OrphanManifestBody {
                                    version: base.pointer.version.saturating_add(1),
                                });
                            }
                            repair_passes += 1;
                            loaded = self.repair_stalled_commit(&base).await?;
                            stalled_rounds = 0;
                        }
                    } else {
                        last_version = Some(base.pointer.version);
                        stalled_rounds = 0;
                    }
                    previous = Some(base);
                    continue;
                }
                Err(other) => return Err(other),
            }
        }
    }

    /// The current manifest when it is the claim `fence` attempted at
    /// `version` (same writer id and epoch), i.e. that claim landed.
    async fn own_claim_landed(
        &self,
        base: &LoadedManifest,
        fence: &WriterFence,
        version: u64,
    ) -> Result<Option<LoadedManifest>> {
        // 3.6 r3: resolved from the claim's base, not by a LIST.
        let current = self.load_current_after(base).await?;
        let ours = current.manifest.version == version
            && current.manifest.epoch == fence.epoch
            && current.manifest.writer_id == fence.writer_id;
        Ok(ours.then_some(current))
    }

    /// [`Self::commit`] for a claim, timing its body PUT, pointer create and
    /// advisory PUT into `report`.
    async fn commit_claim(
        &self,
        fence: &WriterFence,
        base: &LoadedManifest,
        new_manifest: Manifest,
        report: &mut ClaimReport,
    ) -> Result<LoadedManifest> {
        let started = std::time::Instant::now();
        let pointer = self.put_body(fence, base, &new_manifest).await?;
        report.body_put = started.elapsed();
        let started = std::time::Instant::now();
        let claimed = self
            .cas_pointer_deferring_advisory(fence, base, new_manifest, pointer)
            .await?;
        report.pointer_put = started.elapsed();
        report.advisory = std::time::Duration::ZERO;
        report.advisory_deferred = claim_defers_advisory();
        if !report.advisory_deferred {
            // The 3.5 claim: the advisory is written before the claim
            // returns, and its failure fails the claim.
            let started = std::time::Instant::now();
            self.publish_pending_advisory_unchecked().await?;
            report.advisory = started.elapsed();
        }
        Ok(claimed)
    }

    /// Repair a stalled commit at `base.pointer.version + 1`: a manifest
    /// body exists there but its pointer was never created, so every
    /// writer's Create at that version loses and the pointer can never
    /// advance — without intervention the namespace is permanently
    /// unwritable. Decision rule:
    ///
    /// - **Adopt** (publish `p<N+1>`) when the body is a well-formed
    ///   manifest extending the current lineage AND every object it
    ///   references beyond the current manifest's set is durable — for WAL
    ///   segments, durable with exactly the declared `last_lsn` (recovery
    ///   refuses a mismatch). Publishing writes the exact pointer bytes the
    ///   interrupted writer's own `cas_pointer` would have written (the
    ///   content is deterministic), so it is safe even if that writer is
    ///   still alive mid-commit: its pointer Create merely observes
    ///   `AlreadyExists` and reports a CAS loss / fence, which its contract
    ///   already maps to "drop the session and reopen". Acked data is
    ///   unaffected; the interrupted commit's unacked records become
    ///   durable, which at-least-once semantics permit.
    /// - **Delete** the body otherwise. Deletion is safe against a live
    ///   writer because it is only reached when (a) the body is not a
    ///   protocol-written manifest (no writer holds it mid-commit), or
    ///   (b) a referenced WAL slot is empty — in which case we first FENCE
    ///   the slot by Create-ing an empty segment there, so the interrupted
    ///   commit's WAL PUT can never succeed and its `cas_pointer` (which
    ///   runs only after a WAL success) can never fire — or (c) the WAL
    ///   slot's content mismatches the descriptor, which only sequential
    ///   failed attempts of an already-abandoned commit can produce (slots
    ///   are Create-once), or (d) a referenced SST is missing, which — since
    ///   flush/compaction PUT every SST strictly before the manifest body —
    ///   means the janitor swept the unpublished orphan's outputs long after
    ///   any in-flight commit window.
    ///
    /// Returns the adopted manifest, as loaded from its new pointer, when
    /// this call published it (3.6 gatefix2: the caller claims on it without
    /// resolving the pointer again); `None` when the caller must reload.
    async fn repair_stalled_commit(&self, base: &LoadedManifest) -> Result<Option<LoadedManifest>> {
        let version = base.pointer.version.saturating_add(1);
        let body_path = self.paths.manifest_version(version);

        // The stall signature is "body exists, pointer does not". Re-check
        // the pointer: if it landed while we were losing CAS rounds, the
        // namespace is advancing and there is nothing to repair.
        match self.store.head(&self.paths.pointer_version(version)).await {
            Ok(_) => return Ok(None),
            Err(object_store::Error::NotFound { .. }) => {}
            Err(e) => return Err(Error::ObjectStore(e)),
        }

        let body = match self.store.get(&body_path).await {
            Ok(res) => res.bytes().await?,
            // The orphan vanished (a concurrent repairer deleted it); the
            // claim loop's next commit attempt finds the version free.
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(e) => return Err(Error::ObjectStore(e)),
        };

        match self.orphan_ready_to_publish(base, version, &body).await? {
            Some(orphan) => {
                let pointer = ManifestPointer {
                    version,
                    epoch: orphan.epoch,
                    manifest_path: body_path.as_ref().to_string(),
                };
                let pointer_bytes: Bytes = serde_json::to_vec(&pointer)?.into();
                match self
                    .put_create(&self.paths.pointer_version(version), pointer_bytes.clone())
                    .await
                {
                    Ok(put) => {
                        warn!(
                            version,
                            "adopted orphan manifest body: published the pointer of an \
                             interrupted commit"
                        );
                        // 3.6 c-edges (FMT-7): the interrupted commit raised
                        // the format (its first parallel relationship); the
                        // stamp and the rows land together.
                        crate::parallel_meta::note_orphan_adopted(&base.manifest, &orphan);
                        self.write_advisory_current(version, pointer_bytes).await?;
                        if adopted_base_enabled() {
                            // Decoded exactly as a load of this pointer
                            // would; a body this build cannot read reloads.
                            return Ok(decode_loaded_manifest(
                                &body_path,
                                &body,
                                pointer,
                                put.e_tag,
                                put.version,
                            )
                            .ok());
                        }
                    }
                    // Someone (possibly the interrupted writer itself)
                    // published first; the pointer advances either way.
                    Err(Error::ObjectStore(object_store::Error::AlreadyExists { .. })) => {}
                    Err(e) => return Err(e),
                }
            }
            None => {
                warn!(
                    version,
                    "deleting unpublishable orphan manifest body (incomplete interrupted commit)"
                );
                match self.store.delete(&body_path).await {
                    Ok(()) => {}
                    Err(object_store::Error::NotFound { .. }) => {}
                    Err(e) => return Err(Error::ObjectStore(e)),
                }
            }
        }
        Ok(None)
    }

    /// Decide whether the orphan body at `version` is a complete commit that
    /// may be published. Returns the parsed manifest when it is; `None` when
    /// the body must be deleted instead. When a referenced WAL slot is
    /// empty, this FENCES it (Create of an empty segment) before answering,
    /// so a `None` answer guarantees the interrupted commit can never
    /// complete concurrently with the caller's deletion.
    async fn orphan_ready_to_publish(
        &self,
        base: &LoadedManifest,
        version: u64,
        body: &[u8],
    ) -> Result<Option<Manifest>> {
        // Not a manifest, or one that does not extend the current lineage:
        // no protocol writer produced it for this slot (put_body validates
        // version and epoch against the same base before writing).
        let Ok(orphan) = serde_json::from_slice::<Manifest>(body) else {
            return Ok(None);
        };
        if orphan.version != version || orphan.epoch < base.manifest.epoch {
            return Ok(None);
        }
        // An interrupted commit of a newer release: this build can judge
        // neither whether it is complete nor what it references, so it must
        // neither publish nor delete it.
        crate::format::ensure_writable(&orphan)?;

        // Every SST the orphan adds over the base must still be durable.
        // Flush/compaction PUT SSTs strictly before the manifest body, so
        // they existed when the body was created; a missing one means the
        // janitor has since swept the unpublished orphan's outputs.
        //
        // That holds for every object the SST references, not only its body:
        // the bloom, every index side-car, the label index, the node locator
        // and the edge point index are uploaded with the body, before the
        // manifest. A sweep reclaims unreferenced objects one by one, in LIST
        // order, so an orphan swept part-way can have lost a side-car while
        // its body is still there; adopting it would publish a version whose
        // lookups, label scans or restores fail on the missing object.
        // Refusing loses nothing: no pointer names the orphan, so nothing it
        // holds was acknowledged, and the base version still references the
        // WAL a flush or compaction drained.
        let base_ssts: HashSet<&str> = base.manifest.ssts.iter().map(|s| s.path.as_str()).collect();
        let base_objects = crate::janitor::manifest_object_paths(&base.manifest);
        for sst in orphan
            .ssts
            .iter()
            .filter(|s| !base_ssts.contains(s.path.as_str()))
        {
            // SST descriptor paths are relative to the namespace prefix
            // (same resolution the read path uses). The body first, then
            // every side-car the base does not already reference.
            for relative in crate::janitor::descriptor_object_paths(sst)
                .into_iter()
                .filter(|relative| *relative == sst.path || !base_objects.contains(relative))
            {
                let absolute = format!("{}/{}", self.paths.namespace_prefix().as_ref(), relative);
                match self.store.head(&Path::from(absolute)).await {
                    Ok(_) => {}
                    Err(object_store::Error::NotFound { .. }) => {
                        warn!(
                            version,
                            path = %relative,
                            "orphan manifest body references a missing object; not adopting it"
                        );
                        return Ok(None);
                    }
                    Err(e) => return Err(Error::ObjectStore(e)),
                }
            }
            if let Some(properties) = node_property_pages_sidecar(sst) {
                if !properties.is_bound_to(sst) {
                    return Ok(None);
                }
                let absolute = format!(
                    "{}/{}",
                    self.paths.namespace_prefix().as_ref(),
                    properties.path
                );
                match self.store.head(&Path::from(absolute)).await {
                    Ok(meta) if meta.size == properties.size_bytes => {}
                    Ok(_) => return Ok(None),
                    Err(object_store::Error::NotFound { .. }) => return Ok(None),
                    Err(e) => return Err(Error::ObjectStore(e)),
                }
            }
        }

        // Every WAL segment the orphan adds over the base must be durable
        // with exactly the declared `last_lsn`. `commit_batch` pipelines the
        // WAL PUT with the body PUT (and `commit_body_first` PUTs the body
        // first), so a body can exist whose WAL segment never landed —
        // publishing it would wedge recovery on a missing/mismatched
        // segment instead.
        let base_wal: HashSet<u64> = base.manifest.wal_segments.iter().map(|s| s.seq).collect();
        for seg in orphan
            .wal_segments
            .iter()
            .filter(|s| !base_wal.contains(&s.seq))
        {
            let seg_path = self.paths.wal_segment(seg.seq);
            if seg.path != seg_path.as_ref() {
                // Descriptor/path mismatch: not written by this namespace's
                // protocol. Recovery would read `seg_path` and miss.
                return Ok(None);
            }
            if !self
                .wal_slot_matches(seg.seq, seg.last_lsn, seg.xxh3, &seg_path)
                .await?
            {
                return Ok(None);
            }
        }
        Ok(Some(orphan))
    }

    /// `true` iff the WAL object at `seg_path` is durable and carries
    /// exactly the records the manifest descriptor declares (recovery
    /// matches on `last_lsn`). When the slot is empty, first fence it by
    /// Create-ing an *empty* segment there: WAL slots are Create-once, so
    /// winning that create atomically guarantees the interrupted commit's
    /// own WAL PUT — possibly still in flight — fails `AlreadyExists`, and
    /// without a WAL success it never reaches `cas_pointer`. Losing the
    /// create means the real segment just landed; re-read and re-judge. The
    /// fence sentinel is a valid empty segment (`last_lsn = 0`, which no
    /// real commit declares), so a peer repairer that reads it reaches the
    /// same "mismatch → delete" verdict, and the janitor eventually sweeps
    /// it as an unreferenced segment.
    async fn wal_slot_matches(
        &self,
        seq: u64,
        declared_last_lsn: u64,
        declared_xxh3: Option<u64>,
        seg_path: &Path,
    ) -> Result<bool> {
        loop {
            let bytes = match self.store.get(seg_path).await {
                Ok(res) => res.bytes().await?,
                Err(object_store::Error::NotFound { .. }) => {
                    let sentinel = WalSegment::new(seq).encode();
                    let opts = PutOptions::from(PutMode::Create);
                    match self
                        .store
                        .put_opts(seg_path, PutPayload::from(sentinel), opts)
                        .await
                    {
                        Ok(_) => {
                            warn!(seq, path = %seg_path, "fenced missing WAL slot of an interrupted commit");
                            return Ok(false);
                        }
                        // Raced the in-flight WAL PUT; the slot settled —
                        // re-read it and judge the real content.
                        Err(object_store::Error::AlreadyExists { .. }) => continue,
                        Err(e) => return Err(Error::ObjectStore(e)),
                    }
                }
                Err(e) => return Err(Error::ObjectStore(e)),
            };
            // Adoption requires proof the durable bytes are the interrupted
            // commit's own segment: a Create-once slot can equally hold a
            // fenced peer's segment whose lsn range coincides, and adopting
            // foreign records would commit writes their client saw fail. A
            // descriptor without a hash (pre-hash manifest) is unverifiable —
            // refuse, so the repair deletes the orphan instead (discarding
            // only a never-acked commit).
            let content_verified =
                declared_xxh3.is_some_and(|h| xxhash_rust::xxh3::xxh3_64(&bytes) == h);
            return Ok(match WalSegment::decode(seq, bytes) {
                Ok(segment) => {
                    !segment.is_empty()
                        && segment.last_lsn() == declared_last_lsn
                        && content_verified
                }
                Err(_) => false,
            });
        }
    }

    /// Helper: `put_opts(path, payload, PutMode::Create)`.
    async fn put_create(&self, path: &Path, body: Bytes) -> Result<object_store::PutResult> {
        let opts = PutOptions::from(PutMode::Create);
        Ok(self
            .store
            .put_opts(path, PutPayload::from(body), opts)
            .await?)
    }

    /// Write the advisory `current.json` carrying the same body as the
    /// just-published pointer `p<N>.json`.
    ///
    /// This is **not** part of the CAS contract — the Create-only pointer
    /// family remains authoritative. It exists to close the data-loss window
    /// in [`Self::max_pointer_version`] on eventually-consistent-LIST stores:
    /// once the janitor reclaims `p0` (and every pointer below the retention
    /// horizon), a stale empty LIST makes the family look empty. Without an
    /// authoritative non-LIST signal, `load_current` fell through to a
    /// `current.json` that post-RFC commits never wrote, returned `NotFound`,
    /// and `WriterSession::open` re-bootstrapped a **live** namespace —
    /// silent data loss on exactly the EC stores RFC-029 targets.
    ///
    /// The advisory is a plain PUT (`Overwrite`), the one universally
    /// supported write primitive (no conditional needed), so it adds no
    /// portability dependency. It is last-writer-wins and at worst slightly
    /// stale; even a stale advisory points at a valid immutable manifest
    /// body, and the forward probe in `load_pointer` then advances to the
    /// true current. Its failure is treated as a commit failure: until it is
    /// durable the version is not reliably findable on an EC store.
    async fn write_advisory_current(&self, version: u64, pointer_bytes: Bytes) -> Result<()> {
        let path = self.paths.current_pointer();
        self.store
            .put(&path, PutPayload::from(pointer_bytes))
            .await
            .map_err(Error::ObjectStore)?;
        let mut advisory = self
            .advisory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        advisory.written = Some(advisory.written.map_or(version, |w| w.max(version)));
        if advisory
            .pending
            .as_ref()
            .is_some_and(|(pending, _)| *pending <= version)
        {
            advisory.pending = None;
        }
        Ok(())
    }

    fn defer_advisory(&self, version: u64, pointer_bytes: Bytes) {
        let mut advisory = self
            .advisory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if advisory.written.is_some_and(|written| written >= version) {
            return;
        }
        if advisory
            .pending
            .as_ref()
            .is_none_or(|(pending, _)| *pending < version)
        {
            advisory.pending = Some((version, pointer_bytes));
        }
    }

    /// Whether a deferred advisory `current.json` PUT is still owed.
    pub fn has_pending_advisory(&self) -> bool {
        self.advisory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pending
            .is_some()
    }

    /// Send the advisory `current.json` PUT a deferred commit owes, if any,
    /// unless the namespace has already moved past it.
    ///
    /// The owed version is only worth publishing while it is still the
    /// newest one: a writer that was fenced (or partitioned) while it owed an
    /// advisory must not, when it next ticks, roll `current.json` back below
    /// versions its successor committed. The janitor keeps pointers at or
    /// above the advisory it reads, but one it already reclaimed under a newer
    /// advisory cannot come back, and a reader whose LIST is stale would then
    /// find an advisory that names a missing pointer. So the PUT is sent only
    /// when the next pointer does not exist yet; when it does, the owed
    /// advisory is dropped (a lagging advisory is a valid lower bound, a
    /// regressed one is not needed by anyone).
    ///
    /// A failure keeps it owed (unless a newer one was deferred meanwhile)
    /// and is returned; callers on the write path log it and carry on, since
    /// the commit it describes is already durable and discoverable.
    pub async fn publish_pending_advisory(&self) -> Result<()> {
        let Some((version, bytes)) = self.pending_advisory() else {
            return Ok(());
        };
        match self
            .store
            .head(&self.paths.pointer_version(version.saturating_add(1)))
            .await
        {
            Ok(_) => {
                self.drop_pending_advisory(version);
                return Ok(());
            }
            Err(object_store::Error::NotFound { .. }) => {}
            Err(other) => return Err(Error::ObjectStore(other)),
        }
        self.write_advisory_current(version, bytes).await
    }

    /// [`Self::publish_pending_advisory`] for a caller that has just proven
    /// the owed version is still the newest: `WriterSession::commit_batch`
    /// sends it only after its Create-only manifest body for the next version
    /// landed, which no writer could have done had anyone committed past it.
    /// It then rides in the same round trip as the pointer create.
    ///
    /// The owed version is captured when this is CALLED, not when the
    /// returned future is first polled, so a pointer create running beside
    /// it can never have its own, just-deferred advisory sent here.
    pub(crate) fn publish_pending_advisory_unchecked(
        &self,
    ) -> impl std::future::Future<Output = Result<()>> + '_ {
        let pending = self.pending_advisory();
        async move {
            match pending {
                Some((version, bytes)) => self.write_advisory_current(version, bytes).await,
                None => Ok(()),
            }
        }
    }

    /// 3.8 W10: the error every commit on this store returns once an owed
    /// pointer could not be published (`None` while none failed).
    pub(crate) fn owed_pointer_failure(&self) -> Option<Error> {
        let state = self
            .owed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .failed
            .as_ref()
            .map(|(version, reason)| owed_pointer_error(*version, reason))
    }

    /// Whether a body-acknowledged commit's pointer is still in flight.
    pub fn has_owed_pointer(&self) -> bool {
        self.owed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .owed
            .is_some()
    }

    /// 3.8 W10: wait until the pointer a body-acknowledged commit owes has
    /// landed (`Ok` at once when none is owed). Every pointer create runs it
    /// first, and the next body-acknowledged commit runs it beside its own
    /// first round. Cancel-safe: the pointer create is its own task, and the
    /// owed entry stays until a settle sees it finish.
    ///
    /// An owed pointer that could not be published fails this and every
    /// later call with [`Error::CommitOutcomeUnknown`]: the commit it belongs
    /// to is durable (its body and WAL segment landed) and the next claim's
    /// stall repair publishes it, but this session must not commit on top.
    pub async fn settle_owed_pointer(&self) -> Result<()> {
        let (version, done) = {
            let state = self
                .owed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((version, reason)) = &state.failed {
                return Err(owed_pointer_error(*version, reason));
            }
            match &state.owed {
                Some((version, done)) => (*version, done.clone()),
                None => return Ok(()),
            }
        };
        let started = std::time::Instant::now();
        let outcome = done.await;
        crate::commit_ack::note_wait(started.elapsed());
        let mut state = self
            .owed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state
            .owed
            .as_ref()
            .is_some_and(|(owed, _)| *owed == version)
        {
            state.owed = None;
        }
        match outcome {
            Ok(()) => Ok(()),
            Err(reason) => {
                if state.failed.is_none() {
                    state.failed = Some((version, reason.clone()));
                }
                Err(owed_pointer_error(version, &reason))
            }
        }
    }

    /// 3.8 W10: a body-acknowledged commit at `pointer.version` owes its
    /// pointer: create it in its own task (in the commit zone, retried, never
    /// resolved by deleting the body) and register it as owed. The caller
    /// settled the previous owed pointer and holds this version's
    /// create-only body, so the advisory still owed now (the previous
    /// version's) is proven the newest and rides beside the create, as in
    /// the 3.7 commit.
    pub(crate) fn owe_pointer(&self, pointer: &ManifestPointer) -> Result<()> {
        let bytes: Bytes = serde_json::to_vec(pointer)?.into();
        let version = pointer.version;
        let advisory = self.pending_advisory();
        let this = self.clone();
        let task = tokio::spawn(crate::store_limit::commit_zone(async move {
            let created = this.publish_owed_pointer(version, bytes.clone());
            let advisory = async {
                match advisory {
                    Some((owed, owed_bytes)) => this.write_advisory_current(owed, owed_bytes).await,
                    None => Ok(()),
                }
            };
            let (created, advisory) = tokio::join!(created, advisory);
            if let Err(error) = advisory {
                warn!(
                    error = %error,
                    "advisory current.json PUT failed; it stays owed to the next commit"
                );
            }
            created?;
            this.defer_advisory(version, bytes);
            Ok::<(), Error>(())
        }));
        let done: OwedPointerDone = futures::FutureExt::shared(Box::pin(async move {
            match task.await {
                Ok(Ok(())) => Ok(()),
                Ok(Err(error)) => Err(Arc::<str>::from(error.to_string())),
                Err(join) => Err(Arc::<str>::from(format!(
                    "the pointer task failed ({join})"
                ))),
            }
        })
            as futures::future::BoxFuture<'static, _>);
        let mut state = self
            .owed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        debug_assert!(
            state.owed.is_none(),
            "a body-acknowledged commit owes a pointer while another is still owed"
        );
        state.owed = Some((version, done));
        Ok(())
    }

    /// Create the owed pointer `p<version>` with `bytes`, retrying transport
    /// errors. `AlreadyExists` with the same bytes is success (a peer's stall
    /// repair published this commit, or an earlier attempt landed with its
    /// answer lost); with other bytes it is a terminal error (only a
    /// namespace dropped and recreated under the same name can do that).
    async fn publish_owed_pointer(&self, version: u64, bytes: Bytes) -> Result<()> {
        use crate::op_timing::{timed_commit_io, CommitIoPart};
        let path = self.paths.pointer_version(version);
        let mut backoff = crate::commit_ack::OWED_POINTER_FIRST_BACKOFF;
        let mut last: Option<Error> = None;
        for attempt in 0..crate::commit_ack::owed_pointer_attempts() {
            if attempt > 0 {
                crate::commit_ack::note_retry();
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(crate::commit_ack::OWED_POINTER_MAX_BACKOFF);
            }
            match timed_commit_io(
                CommitIoPart::PointerCas,
                self.put_create(&path, bytes.clone()),
            )
            .await
            {
                Ok(_) => {
                    crate::commit_ack::note_published(false);
                    return Ok(());
                }
                Err(Error::ObjectStore(object_store::Error::AlreadyExists { .. })) => {
                    let existing = match self.store.get(&path).await {
                        Ok(got) => got.bytes().await,
                        Err(error) => Err(error),
                    };
                    match existing {
                        Ok(existing) if existing == bytes => {
                            crate::commit_ack::note_published(true);
                            return Ok(());
                        }
                        Ok(_) => {
                            crate::commit_ack::note_failure();
                            return Err(Error::invariant(format!(
                                "the pointer p{version} of a body-acknowledged commit exists with \
                                 other bytes (was the namespace dropped and recreated?)"
                            )));
                        }
                        Err(error) => last = Some(Error::ObjectStore(error)),
                    }
                }
                Err(error) => {
                    warn!(
                        version,
                        attempt,
                        error = %error,
                        "owed manifest pointer create failed; retrying"
                    );
                    last = Some(error);
                }
            }
        }
        crate::commit_ack::note_failure();
        Err(last.unwrap_or_else(|| Error::invariant("owed pointer create never ran")))
    }

    fn pending_advisory(&self) -> Option<(u64, Bytes)> {
        self.advisory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pending
            .clone()
    }

    fn drop_pending_advisory(&self, version: u64) {
        let mut advisory = self
            .advisory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if advisory
            .pending
            .as_ref()
            .is_some_and(|(pending, _)| *pending == version)
        {
            advisory.pending = None;
        }
    }
}

/// The error for a commit whose outcome the store left ambiguous:
/// [`Error::CommitOutcomeUnknown`], or with `NAMIDB_COMMIT_OUTCOME_CHECK=0`
/// the 3.6.0 `Precondition` ("commit outcome indeterminate: ...").
pub fn commit_outcome_unknown(version: u64, detail: String) -> Error {
    if commit_outcome_check_enabled() {
        Error::CommitOutcomeUnknown { version, detail }
    } else {
        Error::precondition(format!("commit outcome indeterminate: {detail}"))
    }
}

/// 3.8 W10: the error of a commit made on a store whose owed pointer (of
/// the body-acknowledged commit at `version`) could not be published.
fn owed_pointer_error(version: u64, reason: &str) -> Error {
    Error::CommitOutcomeUnknown {
        version,
        detail: format!(
            "the pointer of the body-acknowledged commit at version {version} could not be \
             published ({reason}); that commit is durable and the next claim publishes it, but \
             this writer session must be reopened"
        ),
    }
}

/// 3.6 S1: `NAMIDB_COMMIT_OUTCOME_CHECK` (default on). A pointer create
/// that answers `AlreadyExists` reads the pointer back and is a success when
/// it holds this commit's exact bytes (a peer's stall repair published it),
/// and a fence or CAS loss after the commit's WAL segment and body landed is
/// reported as indeterminate unless the store shows another commit owns the
/// version. `0` maps both straight to the fence / CAS loss, as 3.6.0 did.
pub fn commit_outcome_check_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("NAMIDB_COMMIT_OUTCOME_CHECK")
            .is_ok_and(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
    })
}

/// 3.6 gatefix2 (stress-r2-1): whether a claim that adopted an orphan body
/// claims on it as published instead of resolving the pointer family again
/// (a LIST that grows with retention). `NAMIDB_CLAIM_ADOPTED_BASE=0`
/// reloads, as 3.6.0-rc2 did.
fn adopted_base_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("NAMIDB_CLAIM_ADOPTED_BASE")
            .is_ok_and(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
    })
}

/// Decode a manifest body read for `pointer`: parse, check that this build
/// can read its storage format and that it is the version the pointer names,
/// and build the descriptor index.
fn decode_loaded_manifest(
    manifest_path: &Path,
    manifest_body: &[u8],
    pointer: ManifestPointer,
    pointer_etag: Option<String>,
    pointer_version: Option<String>,
) -> Result<LoadedManifest> {
    let manifest: Manifest = serde_json::from_slice(manifest_body)?;
    crate::format::ensure_readable(&manifest)?;
    if manifest.version != pointer.version {
        return Err(Error::Corrupted {
            path: manifest_path.as_ref().to_string(),
            detail: format!(
                "manifest version {} does not match pointer version {}",
                manifest.version, pointer.version
            ),
        });
    }
    Ok(LoadedManifest::new(
        pointer,
        pointer_etag,
        pointer_version,
        manifest,
    ))
}

/// Whether a writer claim leaves its advisory `current.json` PUT owed instead
/// of waiting a third round trip for it, as `commit_batch` does. The owed PUT
/// is sent by the next commit or by every flush tick (even with nothing to
/// flush); until then readers, the janitor and the forward probe treat an
/// advisory one version behind as they always have.
/// `NAMIDB_CLAIM_ADVISORY=inline` writes it inside the claim (3.5 behaviour).
fn claim_defers_advisory() -> bool {
    !std::env::var("NAMIDB_CLAIM_ADVISORY")
        .is_ok_and(|value| value.trim().eq_ignore_ascii_case("inline"))
}

/// `NAMIDB_POINTER_RESOLVE_LOOKAHEAD=0`: the advisory route only probes the
/// pointer after the advisory's (3.6 behaviour) instead of reading it and
/// probing the one after.
fn advisory_lookahead_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("NAMIDB_POINTER_RESOLVE_LOOKAHEAD")
            .is_ok_and(|raw| matches!(raw.trim(), "0" | "off" | "false" | "no"))
    })
}

/// `NAMIDB_POINTER_RESOLVE=list` keeps the first load of an open on the LIST
/// route (3.5 behaviour); anything else (default `advisory`) uses
/// [`ManifestStore::load_current_fast`].
fn fast_pointer_resolve_enabled() -> bool {
    !std::env::var("NAMIDB_POINTER_RESOLVE")
        .is_ok_and(|value| value.trim().eq_ignore_ascii_case("list"))
}

/// How a load found the current manifest pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PointerResolveRoute {
    /// LIST of the pointer family, then a forward probe and the pointer GET
    /// (the only route before 3.6, and `NAMIDB_POINTER_RESOLVE=list`).
    #[default]
    List,
    /// The advisory `current.json` named the newest pointer: two dependent
    /// round trips.
    Advisory,
    /// The advisory lagged: a forward probe from the version it names.
    AdvisoryForward,
    /// The advisory could not be used (missing, unreadable, or naming a
    /// pointer that does not exist, as in a legacy namespace) and the load
    /// fell back to the LIST route.
    Fallback,
}

impl PointerResolveRoute {
    pub const ALL: [PointerResolveRoute; 4] = [
        PointerResolveRoute::List,
        PointerResolveRoute::Advisory,
        PointerResolveRoute::AdvisoryForward,
        PointerResolveRoute::Fallback,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            PointerResolveRoute::List => "list",
            PointerResolveRoute::Advisory => "advisory",
            PointerResolveRoute::AdvisoryForward => "advisory_forward",
            PointerResolveRoute::Fallback => "fallback",
        }
    }
}

static POINTER_RESOLVES: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Claim rounds lost at the same pointer version, with no pointer past it,
/// before the orphan repair runs ([`claim_stall_probe_enabled`]).
const CLAIM_STALL_PROBE_ROUNDS: usize = 2;
/// Pause between two such rounds: the grace a live writer between its body
/// PUT and its pointer create gets to finish on its own.
const CLAIM_STALL_GRACE: std::time::Duration = std::time::Duration::from_millis(250);

/// `NAMIDB_CLAIM_STALL_PROBE=0`: a lost claim reloads through the LIST of
/// the pointer family every round and repairs an orphan body after eight
/// stalled rounds (3.5.5). After a crash mid-commit that held writes for
/// 22-201 s on a namespace with a few thousand retained pointers.
fn claim_stall_probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_CLAIM_STALL_PROBE").as_deref(),
            Ok("0" | "false" | "off")
        )
    })
}

fn record_pointer_resolve(route: PointerResolveRoute) {
    POINTER_RESOLVES[route as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide count of manifest loads per [`PointerResolveRoute`], in
/// [`PointerResolveRoute::ALL`] order. A fallback load counts once as
/// `Fallback` and once as `List`.
pub fn pointer_resolve_counts() -> [(PointerResolveRoute, u64); 4] {
    PointerResolveRoute::ALL.map(|route| {
        (
            route,
            POINTER_RESOLVES[route as usize].load(std::sync::atomic::Ordering::Relaxed),
        )
    })
}

static NEWER_POINTER_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NEWER_POINTER_HEADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn record_newer_pointer_call() {
    NEWER_POINTER_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn record_newer_pointer_head() {
    NEWER_POINTER_HEADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide `(calls, HEAD requests)` of the LIST-free head check
/// ([`ManifestStore::newer_pointer`] and [`ManifestStore::pointer_etag`]).
pub fn newer_pointer_counts() -> (u64, u64) {
    (
        NEWER_POINTER_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        NEWER_POINTER_HEADS.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Where a manifest load spent its time.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadReport {
    pub route: PointerResolveRoute,
    /// Until the current pointer was known.
    pub resolve: std::time::Duration,
    /// Reading the manifest body. On the advisory route the body GET runs
    /// beside the pointer checks, so it overlaps `resolve`.
    pub body: std::time::Duration,
    /// Decoding the body and building its descriptor index.
    pub parse: std::time::Duration,
}

/// Where a writer claim spent its time.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClaimReport {
    /// Claim attempts (1 unless the base went stale or a stall was repaired).
    pub rounds: u32,
    /// The claim manifest body PUT (last round).
    pub body_put: std::time::Duration,
    /// The pointer create (last round).
    pub pointer_put: std::time::Duration,
    /// The advisory `current.json` PUT when sent inline; zero when deferred.
    pub advisory: std::time::Duration,
    /// Whether the advisory PUT was left owed to the next flush or commit.
    pub advisory_deferred: bool,
}

/// Parse `N` out of a `p<16-hex>.json` pointer filename (RFC-029). Returns
/// `None` for `current.json` (the legacy pointer) and any other key, so it is
/// safe to run over a `manifest/pointer/` LIST.
fn parse_pointer_version(location: &Path) -> Option<u64> {
    location
        .filename()
        .and_then(|f| f.strip_prefix('p'))
        .and_then(|f| f.strip_suffix(".json"))
        .and_then(|hex| u64::from_str_radix(hex, 16).ok())
}

/// Key-range index over [`Manifest::ssts`], bucketed by `(SstKind, scope)`.
///
/// Built once when a `LoadedManifest` is constructed; reused across
/// every `Snapshot` lookup on that manifest. Lets the read path skip
/// the O(N) linear scan over `Manifest::ssts` that
/// `Snapshot::lookup_node` used to do — at 100 M nodes / 10 SSTs that
/// scan cost ~1 ms per warm lookup and pushed the warm p50 over the
/// plan gate by 0.58 ms. Extrapolated to ~100 SSTs the cost is
/// ~10 ms, i.e. the entire gate consumed by descriptor iteration.
///
/// ## Layout
///
/// One bucket per `(kind, scope)` pair (e.g. `(Nodes, "Person")`). L0 is
/// indexed by a centred interval tree because flush ranges may overlap
/// arbitrarily. Every level >= 1 is indexed independently: non-overlapping
/// ranges use binary search, while a malformed/legacy level containing
/// overlaps falls back to the same interval tree. Separating levels is
/// correctness-critical because ranges from different levels overlap by
/// design even when each individual level is disjoint.
///
/// A point lookup is therefore `O(levels * log S + overlaps)` instead of
/// walking every descriptor whose `min_key` precedes the target. The latter
/// made a lookup near the end of a compacted bucket silently remain `O(S)`.
#[derive(Debug)]
pub struct DescriptorIndex {
    // Nested maps let the hot lookup borrow `scope` as `&str`; the previous
    // `(SstKind, String)` key allocated a fresh `String` on every point probe.
    buckets: HashMap<SstKind, HashMap<String, DescriptorBucket>>,
    /// Debug-only guard against mutating the public `LoadedManifest.manifest`
    /// without rebuilding this derived index.
    #[cfg(debug_assertions)]
    fingerprint: u64,
}

#[derive(Debug, Default)]
struct DescriptorBucket {
    /// Every descriptor in this `(kind, scope)` bucket, preserving the
    /// `scope_descriptors` contract (ascending `min_key`).
    all_by_min: Vec<usize>,
    l0: OverlapRangeIndex,
    /// One independently searchable index per level >= 1.
    levels: Vec<(u32, LevelRangeIndex)>,
}

#[derive(Debug, Clone, Copy)]
struct IndexedRange {
    descriptor: usize,
    min: [u8; 16],
    max: [u8; 16],
}

impl IndexedRange {
    fn new(descriptor: usize, ssts: &[SstDescriptor]) -> Self {
        let desc = &ssts[descriptor];
        Self {
            descriptor,
            min: desc.min_key,
            max: desc.max_key,
        }
    }
}

#[derive(Debug)]
enum LevelRangeIndex {
    Disjoint(Vec<IndexedRange>),
    Overlapping(OverlapRangeIndex),
}

impl LevelRangeIndex {
    fn build(mut ranges: Vec<IndexedRange>) -> Self {
        ranges.sort_by_key(|range| (range.min, range.max, range.descriptor));
        let disjoint = ranges.windows(2).all(|pair| pair[0].max < pair[1].min);
        if disjoint {
            Self::Disjoint(ranges)
        } else {
            Self::Overlapping(OverlapRangeIndex::build(ranges))
        }
    }

    fn query(&self, target: &[u8; 16], out: &mut Vec<usize>, stats: &mut CandidateLookupStats) {
        match self {
            Self::Disjoint(ranges) => {
                let after = upper_bound_min(ranges, target, stats);
                if let Some(range) = after.checked_sub(1).and_then(|idx| ranges.get(idx)) {
                    stats.record(1);
                    if range.max >= *target {
                        out.push(range.descriptor);
                    }
                }
            }
            Self::Overlapping(index) => index.query(target, out, stats),
        }
    }
}

#[derive(Debug, Default)]
struct OverlapRangeIndex {
    root: Option<Box<IntervalNode>>,
}

impl OverlapRangeIndex {
    fn build(ranges: Vec<IndexedRange>) -> Self {
        Self {
            root: IntervalNode::build(ranges),
        }
    }

    fn query(&self, target: &[u8; 16], out: &mut Vec<usize>, stats: &mut CandidateLookupStats) {
        if let Some(root) = &self.root {
            root.query(target, out, stats);
        }
    }
}

/// Centred interval tree for arbitrary inclusive descriptor ranges.
///
/// Intervals crossing `center` are held twice: ascending by `min` for a query
/// left of the centre, and descending by `max` for a query right of it. In
/// either direction one binary search identifies exactly the intervals that
/// contain the target; the other intervals live in one recursively searched
/// half. Choosing the median `min` as the centre bounds both children by half.
#[derive(Debug)]
struct IntervalNode {
    center: [u8; 16],
    by_min: Vec<IndexedRange>,
    by_max_desc: Vec<IndexedRange>,
    left: Option<Box<IntervalNode>>,
    right: Option<Box<IntervalNode>>,
}

impl IntervalNode {
    fn build(mut ranges: Vec<IndexedRange>) -> Option<Box<Self>> {
        // Reversed/invalid metadata never matched the old
        // `min <= target && max >= target` predicate. Drop it here too.
        ranges.retain(|range| range.min <= range.max);
        if ranges.is_empty() {
            return None;
        }
        ranges.sort_by_key(|range| (range.min, range.max, range.descriptor));
        let center = ranges[ranges.len() / 2].min;

        let mut left = Vec::new();
        let mut crossing = Vec::new();
        let mut right = Vec::new();
        for range in ranges {
            if range.max < center {
                left.push(range);
            } else if range.min > center {
                right.push(range);
            } else {
                crossing.push(range);
            }
        }

        let mut by_min = crossing;
        by_min.sort_by_key(|range| (range.min, range.max, range.descriptor));
        let mut by_max_desc = by_min.clone();
        by_max_desc.sort_by(|a, b| {
            b.max
                .cmp(&a.max)
                .then_with(|| a.min.cmp(&b.min))
                .then_with(|| a.descriptor.cmp(&b.descriptor))
        });

        Some(Box::new(Self {
            center,
            by_min,
            by_max_desc,
            left: Self::build(left),
            right: Self::build(right),
        }))
    }

    fn query(&self, target: &[u8; 16], out: &mut Vec<usize>, stats: &mut CandidateLookupStats) {
        stats.record(1);
        match target.cmp(&self.center) {
            std::cmp::Ordering::Less => {
                let after = upper_bound_min(&self.by_min, target, stats);
                stats.record(after);
                out.extend(self.by_min[..after].iter().map(|range| range.descriptor));
                if let Some(left) = &self.left {
                    left.query(target, out, stats);
                }
            }
            std::cmp::Ordering::Greater => {
                let after = lower_bound_max_desc(&self.by_max_desc, target, stats);
                stats.record(after);
                out.extend(
                    self.by_max_desc[..after]
                        .iter()
                        .map(|range| range.descriptor),
                );
                if let Some(right) = &self.right {
                    right.query(target, out, stats);
                }
            }
            std::cmp::Ordering::Equal => {
                stats.record(self.by_min.len());
                out.extend(self.by_min.iter().map(|range| range.descriptor));
            }
        }
    }
}

#[derive(Debug, Default)]
struct CandidateLookupStats {
    #[cfg(test)]
    range_checks: usize,
}

impl CandidateLookupStats {
    #[inline(always)]
    fn record(&mut self, count: usize) {
        #[cfg(test)]
        {
            self.range_checks += count;
        }
        #[cfg(not(test))]
        let _ = count;
    }
}

fn upper_bound_min(
    ranges: &[IndexedRange],
    target: &[u8; 16],
    stats: &mut CandidateLookupStats,
) -> usize {
    let mut lo = 0usize;
    let mut hi = ranges.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        stats.record(1);
        if ranges[mid].min <= *target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn lower_bound_max_desc(
    ranges: &[IndexedRange],
    target: &[u8; 16],
    stats: &mut CandidateLookupStats,
) -> usize {
    let mut lo = 0usize;
    let mut hi = ranges.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        stats.record(1);
        if ranges[mid].max >= *target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

impl DescriptorBucket {
    fn build(mut descriptors: Vec<usize>, ssts: &[SstDescriptor]) -> Self {
        descriptors
            .sort_by_key(|&idx| (ssts[idx].min_key, ssts[idx].max_key, ssts[idx].level, idx));

        let mut l0 = Vec::new();
        let mut by_level: HashMap<u32, Vec<IndexedRange>> = HashMap::new();
        for &idx in &descriptors {
            let range = IndexedRange::new(idx, ssts);
            let level = ssts[idx].level.as_u32();
            if level == 0 {
                l0.push(range);
            } else {
                by_level.entry(level).or_default().push(range);
            }
        }
        let mut levels: Vec<(u32, LevelRangeIndex)> = by_level
            .into_iter()
            .map(|(level, ranges)| (level, LevelRangeIndex::build(ranges)))
            .collect();
        levels.sort_by_key(|(level, _)| *level);

        Self {
            all_by_min: descriptors,
            l0: OverlapRangeIndex::build(l0),
            levels,
        }
    }

    fn query(&self, target: &[u8; 16], stats: &mut CandidateLookupStats) -> Vec<usize> {
        let mut out = Vec::new();
        self.l0.query(target, &mut out, stats);
        for (_, level) in &self.levels {
            level.query(target, &mut out, stats);
        }
        out
    }
}

impl DescriptorIndex {
    /// Bucket `ssts` by `(kind, scope)` and build the per-level range indexes.
    pub fn build(ssts: &[SstDescriptor]) -> Self {
        let mut grouped: HashMap<SstKind, HashMap<String, Vec<usize>>> = HashMap::new();
        for (idx, desc) in ssts.iter().enumerate() {
            grouped
                .entry(desc.kind)
                .or_default()
                .entry(desc.scope.clone())
                .or_default()
                .push(idx);
        }
        let buckets = grouped
            .into_iter()
            .map(|(kind, scopes)| {
                let scopes = scopes
                    .into_iter()
                    .map(|(scope, descriptors)| (scope, DescriptorBucket::build(descriptors, ssts)))
                    .collect();
                (kind, scopes)
            })
            .collect();
        Self {
            buckets,
            #[cfg(debug_assertions)]
            fingerprint: descriptor_index_fingerprint(ssts),
        }
    }

    /// Catch stale derived-index fixtures (or accidental internal mutation)
    /// at the snapshot boundary. Compiled out of release builds.
    #[cfg(debug_assertions)]
    pub fn debug_assert_consistent(&self, ssts: &[SstDescriptor]) {
        debug_assert_eq!(
            self.fingerprint,
            descriptor_index_fingerprint(ssts),
            "LoadedManifest.manifest.ssts changed without rebuilding DescriptorIndex"
        );
    }

    fn bucket(&self, kind: SstKind, scope: &str) -> Option<&DescriptorBucket> {
        self.buckets.get(&kind)?.get(scope)
    }

    #[cfg(test)]
    fn lookup_candidates_with_stats(
        &self,
        kind: SstKind,
        scope: &str,
        target: &[u8; 16],
    ) -> (Vec<usize>, CandidateLookupStats) {
        let mut stats = CandidateLookupStats::default();
        let candidates = self
            .bucket(kind, scope)
            .map(|bucket| bucket.query(target, &mut stats))
            .unwrap_or_default();
        (candidates, stats)
    }

    /// Return descriptor indices (into `ssts`) whose `(min_key, max_key)`
    /// range straddles `target` for the given `(kind, scope)`. The caller
    /// still has to bloom-probe + body-fetch to confirm.
    pub fn lookup_candidates(
        &self,
        _ssts: &[SstDescriptor],
        kind: SstKind,
        scope: &str,
        target: &[u8; 16],
    ) -> Vec<usize> {
        let mut stats = CandidateLookupStats::default();
        self.bucket(kind, scope)
            .map(|bucket| bucket.query(target, &mut stats))
            .unwrap_or_default()
    }

    /// All descriptor indices for `(kind, scope)` in ascending `min_key`
    /// order. Used by full-label scans like `Snapshot::scan_label`.
    pub fn scope_descriptors(&self, kind: SstKind, scope: &str) -> &[usize] {
        self.bucket(kind, scope)
            .map(|bucket| bucket.all_by_min.as_slice())
            .unwrap_or(&[])
    }

    /// All node-SST descriptor indices across every scope: the id-primary
    /// partition (`scope = ""`) plus any legacy per-label scopes. Now that
    /// nodes are not partitioned by label, the read path scans the union and
    /// filters by each row's decoded label set.
    pub fn node_descriptors(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .buckets
            .get(&SstKind::Nodes)
            .into_iter()
            .flat_map(|scopes| scopes.values())
            .flat_map(|bucket| bucket.all_by_min.iter().copied())
            .collect();
        out.sort_unstable();
        out
    }

    /// Node-SST candidate indices whose `(min_key, max_key)` straddles
    /// `target`, across every node scope. The scope-agnostic analogue of
    /// [`lookup_candidates`] for id-primary point lookups.
    pub fn node_candidates(&self, ssts: &[SstDescriptor], target: &[u8; 16]) -> Vec<usize> {
        let mut out = Vec::new();
        if let Some(scopes) = self.buckets.get(&SstKind::Nodes) {
            for scope in scopes.keys() {
                out.extend(self.lookup_candidates(ssts, SstKind::Nodes, scope, target));
            }
        }
        out
    }
}

#[cfg(debug_assertions)]
fn descriptor_index_fingerprint(ssts: &[SstDescriptor]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    ssts.len().hash(&mut hasher);
    for descriptor in ssts {
        descriptor.id.hash(&mut hasher);
        descriptor.kind.hash(&mut hasher);
        descriptor.scope.hash(&mut hasher);
        descriptor.level.hash(&mut hasher);
        descriptor.min_key.hash(&mut hasher);
        descriptor.max_key.hash(&mut hasher);
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use namidb_core::NamespaceId;
    use object_store::memory::InMemory;

    use super::*;

    fn store() -> (Arc<dyn ObjectStore>, NamespacePaths) {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("", NamespaceId::new("acme").unwrap());
        (store, paths)
    }

    #[tokio::test]
    async fn bootstrap_then_load() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths);
        let writer = Uuid::now_v7();
        let initial = ms.bootstrap(writer).await.unwrap();
        assert_eq!(initial.manifest.version, 0);
        assert_eq!(initial.manifest.epoch, Epoch::ZERO);

        let reloaded = ms.load_current().await.unwrap();
        assert_eq!(reloaded.manifest, initial.manifest);
        assert_eq!(reloaded.pointer, initial.pointer);
    }

    #[tokio::test]
    async fn bootstrap_is_idempotent_safe() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths);
        let w = Uuid::now_v7();
        ms.bootstrap(w).await.unwrap();
        let err = ms.bootstrap(w).await.unwrap_err();
        match err {
            Error::Precondition(_) => {}
            other => panic!("expected Precondition, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn bootstrap_recovers_from_half_written_state() {
        // Simulate a bootstrap that wrote v0.json then crashed BEFORE the
        // pointer landed (the wedge case): a later bootstrap must complete the
        // pointer rather than error "v0 exists". Before the fix this namespace
        // could neither bootstrap (v0 exists) nor load (no pointer) — wedged.
        let (store, paths) = store();
        let w = Uuid::now_v7();
        let manifest = Manifest::empty(Epoch::ZERO, w);
        let v0 = paths.manifest_version(0);
        let ms = ManifestStore::new(store, paths);
        ms.put_create(&v0, serde_json::to_vec(&manifest).unwrap().into())
            .await
            .unwrap();
        // p0.json is deliberately absent (the crash).

        let loaded = ms
            .bootstrap(w)
            .await
            .expect("bootstrap must recover a half-written state");
        assert_eq!(loaded.manifest.version, 0);

        // Pointer + advisory are now in place; load_current resolves.
        let reloaded = ms.load_current().await.unwrap();
        assert_eq!(reloaded.manifest.version, 0);
    }

    /// A snapshot copy (backup/restore) that stopped between its `v0.json`
    /// and its pointer leaves a NON-empty v0 behind. Bootstrap must adopt that
    /// body (in memory as well as through the pointer) rather than hand back
    /// `Manifest::empty`, which would serve and then commit over nothing
    /// while `p0` points at the copied data.
    #[tokio::test]
    async fn bootstrap_adopts_an_existing_v0_body() {
        let (store, paths) = store();
        let copier = Uuid::now_v7();
        let mut copied = Manifest::empty(Epoch::ZERO, copier);
        copied.wal_segments.push(WalSegmentDescriptor {
            seq: 7,
            path: paths.wal_segment(7).as_ref().to_string(),
            last_lsn: 3,
            xxh3: None,
        });
        let v0 = paths.manifest_version(0);
        let ms = ManifestStore::new(store, paths);
        ms.put_create(&v0, serde_json::to_vec(&copied).unwrap().into())
            .await
            .unwrap();

        let loaded = ms
            .bootstrap(Uuid::now_v7())
            .await
            .expect("bootstrap adopts a pointer-less v0");
        assert_eq!(
            *loaded.manifest, copied,
            "in-memory manifest is the v0 body"
        );
        assert_eq!(loaded.pointer.version, 0);
        assert_eq!(loaded.pointer.manifest_path, v0.as_ref());

        let reloaded = ms.load_current().await.unwrap();
        assert_eq!(*reloaded.manifest, copied);

        // A body that does not hold version 0 is corruption, not adopted.
        let (other_store, paths) = self::store();
        let mut wrong = Manifest::empty(Epoch::ZERO, copier);
        wrong.version = 3;
        let v0 = paths.manifest_version(0);
        let ms = ManifestStore::new(other_store, paths);
        ms.put_create(&v0, serde_json::to_vec(&wrong).unwrap().into())
            .await
            .unwrap();
        assert!(matches!(
            ms.bootstrap(Uuid::now_v7()).await,
            Err(Error::Corrupted { .. })
        ));
        assert!(matches!(
            ms.load_current().await,
            Err(Error::ObjectStore(object_store::Error::NotFound { .. }))
        ));
    }

    #[tokio::test]
    async fn happy_path_commit_chain() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths);
        let w = Uuid::now_v7();
        let mut current = ms.bootstrap(w).await.unwrap();
        let fence = WriterFence::new(current.manifest.epoch);

        for expected_version in 1u64..=5 {
            let next = current.manifest.next_version(fence.writer_id);
            current = ms.commit(&fence, &current, next).await.unwrap();
            assert_eq!(current.manifest.version, expected_version);
        }

        let reloaded = ms.load_current().await.unwrap();
        assert_eq!(reloaded.manifest.version, 5);
    }

    #[tokio::test]
    async fn cas_loss_is_reported() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths);
        let w = Uuid::now_v7();
        let base = ms.bootstrap(w).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);

        // Writer A advances to v1.
        let a_next = base.manifest.next_version(fence.writer_id);
        let _committed = ms.commit(&fence, &base, a_next).await.unwrap();

        // Writer B (another writer) still holds the stale base; its commit
        // must lose CAS.
        let b_next = base.manifest.next_version(Uuid::now_v7());
        let err = ms.commit(&fence, &base, b_next).await.unwrap_err();
        match err {
            Error::ManifestCommitCas { expected, found } => {
                assert_eq!(expected, 0);
                assert_eq!(found, 1);
            }
            other => panic!("expected ManifestCommitCas, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn claim_writer_increments_epoch_and_fences_old_writer() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths);
        let w = Uuid::now_v7();
        let base = ms.bootstrap(w).await.unwrap();
        let stale_fence = WriterFence::new(base.manifest.epoch); // e0

        let (loaded, fresh_fence) = ms.claim_writer().await.unwrap();
        assert_eq!(loaded.manifest.epoch, base.manifest.epoch.next());
        assert_eq!(fresh_fence.epoch, loaded.manifest.epoch);

        // Stale writer trying to assert against the new epoch is fenced.
        let err = stale_fence.assert_alive(loaded.manifest.epoch).unwrap_err();
        match err {
            Error::Fenced { mine, current } => {
                assert_eq!(mine, base.manifest.epoch.as_u64());
                assert_eq!(current, loaded.manifest.epoch.as_u64());
            }
            other => panic!("expected Fenced, got {other:?}"),
        }
    }

    /// Plant an orphan manifest body at `version` (Create), pointer left
    /// behind — the crash window between the body PUT and the pointer CAS.
    async fn plant_orphan_body(
        store: &Arc<dyn ObjectStore>,
        paths: &NamespacePaths,
        orphan: &Manifest,
    ) {
        store
            .put_opts(
                &paths.manifest_version(orphan.version),
                PutPayload::from(serde_json::to_vec(orphan).unwrap()),
                PutOptions::from(PutMode::Create),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn claim_writer_adopts_orphan_body_and_unwedges_namespace() {
        // Reproduce the partial-commit window: a writer wrote the manifest
        // body at version 1 via PutMode::Create but never advanced the
        // pointer (crash between the body PUT and the pointer CAS). The
        // orphan references no new WAL segment or SST, so it is a complete
        // commit — claim_writer must publish its pointer (completing the
        // interrupted commit) and then claim on top of it, instead of
        // wedging the namespace forever.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let w = Uuid::now_v7();
        let base = ms.bootstrap(w).await.unwrap();
        assert_eq!(base.manifest.version, 0);

        let orphan = base.manifest.next_version(Uuid::now_v7());
        assert_eq!(orphan.version, 1);
        plant_orphan_body(&store, &paths, &orphan).await;

        let (loaded, fence) =
            tokio::time::timeout(std::time::Duration::from_secs(5), ms.claim_writer())
                .await
                .expect("claim_writer must not hang on an orphan manifest body")
                .expect("claim_writer must repair the stalled commit");
        // The adopted orphan became v1 and the claim landed on top at v2.
        assert_eq!(loaded.manifest.version, 2);
        assert_eq!(loaded.manifest.epoch, Epoch(1));
        assert_eq!(fence.epoch, Epoch(1));
        assert!(
            store.head(&paths.pointer_version(1)).await.is_ok(),
            "adoption must publish the orphan's pointer p1"
        );
        let adopted = ms.load_manifest_at(1).await.unwrap();
        assert_eq!(adopted, orphan, "v1 must still be the orphan body");

        // The namespace is writable again.
        let next = loaded.manifest.next_version(fence.writer_id);
        let committed = ms.commit(&fence, &loaded, next).await.unwrap();
        assert_eq!(committed.manifest.version, 3);
    }

    /// The orphan repair runs after two stalled rounds probed with one HEAD
    /// each, not after eight LIST reloads: the claim lands in a few rounds.
    #[tokio::test]
    async fn claim_repairs_an_orphan_after_two_probed_rounds() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let orphan = base.manifest.next_version(Uuid::now_v7());
        plant_orphan_body(&store, &paths, &orphan).await;
        let (loaded, _fence, report) = ms.claim_writer_reported(None, None).await.unwrap();
        assert_eq!(loaded.manifest.version, 2);
        assert!(report.rounds <= 3, "{} claim rounds", report.rounds);
    }

    /// 3.6 gatefix2 (stress-r2-1): the repair hands the adopted manifest
    /// back exactly as a load of the new pointer returns it, so the claim
    /// builds on it without a LIST of the pointer family.
    #[tokio::test]
    async fn an_adopted_orphan_is_returned_as_the_next_claim_base() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let orphan = base.manifest.next_version(Uuid::now_v7());
        plant_orphan_body(&store, &paths, &orphan).await;
        let adopted = ms
            .repair_stalled_commit(&base)
            .await
            .unwrap()
            .expect("an adopted orphan is the next base");
        let reloaded = ms.load_current().await.unwrap();
        assert_eq!(adopted.manifest, reloaded.manifest);
        assert_eq!(adopted.pointer, reloaded.pointer);
        assert_eq!(adopted.manifest.version, 1);
        // A second repair finds the pointer published: reload.
        assert!(ms.repair_stalled_commit(&base).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn stalled_commit_of_a_newer_format_is_neither_published_nor_deleted() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let mut orphan = base.manifest.next_version(Uuid::now_v7());
        orphan.storage_format = Some(crate::format::StorageFormat {
            version: crate::format::NEWEST_STORAGE_FORMAT_VERSION + 1,
            min_reader_version: crate::format::NEWEST_STORAGE_FORMAT_VERSION + 1,
            min_writer_version: crate::format::NEWEST_STORAGE_FORMAT_VERSION + 1,
            written_by: "namidb 9.0.0".into(),
        });
        let body_path = paths.manifest_version(orphan.version);
        store
            .put(
                &body_path,
                Bytes::from(serde_json::to_vec(&orphan).unwrap()).into(),
            )
            .await
            .unwrap();
        let err = ms.repair_stalled_commit(&base).await.unwrap_err();
        assert!(matches!(err, Error::NewerStorageFormat { .. }), "{err}");
        assert!(store.head(&body_path).await.is_ok(), "orphan body deleted");
        assert!(
            store
                .head(&paths.pointer_version(orphan.version))
                .await
                .is_err(),
            "orphan published"
        );
    }

    #[tokio::test]
    async fn stalled_manifest_requires_bound_property_object_before_adoption() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let mut orphan = base.manifest.next_version(Uuid::now_v7());
        let mut descriptor = sample_node_descriptor();
        descriptor.path = "sst/level0/property-parent.parquet".into();
        descriptor.size_bytes = 4;
        descriptor.row_count = 1;
        descriptor.node_locator = Some(NodeLocatorDescriptor {
            path: "sst/level0/property-parent.nloc2".into(),
            size_bytes: 4,
            entry_count: 1,
            property_pages: Some(NodePropertyPagesDescriptor {
                id: descriptor.id,
                parent_sst_id: descriptor.id,
                path: "sst/level0/property-parent.npp".into(),
                size_bytes: 272,
                format_version: 1,
                node_count: 1,
                cell_count: 1,
                property_count: 1,
                page_count: 1,
                content_xxh3: 7,
            }),
            property_pages_refused: None,
        });
        orphan.ssts.push(descriptor);
        store
            .put(
                &paths.sst_object(0, "property-parent.parquet"),
                Bytes::from_static(b"body").into(),
            )
            .await
            .unwrap();
        let encoded = serde_json::to_vec(&orphan).unwrap();
        assert!(
            ms.orphan_ready_to_publish(&base, orphan.version, &encoded)
                .await
                .unwrap()
                .is_none(),
            "manifest must not publish before its property sidecar PUT"
        );

        store
            .put(
                &paths.sst_object(0, "property-parent.npp"),
                Bytes::from(vec![0; 271]).into(),
            )
            .await
            .unwrap();
        assert!(
            ms.orphan_ready_to_publish(&base, orphan.version, &encoded)
                .await
                .unwrap()
                .is_none(),
            "manifest must reject a truncated property sidecar"
        );
        store
            .put(
                &paths.sst_object(0, "property-parent.npp"),
                Bytes::from(vec![0; 272]).into(),
            )
            .await
            .unwrap();
        // G3: the node locator the descriptor names is uploaded with the
        // body too; until it is durable the orphan is not complete.
        assert!(
            ms.orphan_ready_to_publish(&base, orphan.version, &encoded)
                .await
                .unwrap()
                .is_none(),
            "manifest must not publish before its node locator PUT"
        );
        store
            .put(
                &paths.sst_object(0, "property-parent.nloc2"),
                Bytes::from_static(b"nloc").into(),
            )
            .await
            .unwrap();
        assert!(
            ms.orphan_ready_to_publish(&base, orphan.version, &encoded)
                .await
                .unwrap()
                .is_none(),
            "manifest must not publish before its bloom PUT"
        );
        store
            .put(
                &paths.sst_object(0, "0195-nodes-Person.bloom"),
                Bytes::from_static(b"bloom").into(),
            )
            .await
            .unwrap();
        assert_eq!(
            ms.orphan_ready_to_publish(&base, orphan.version, &encoded)
                .await
                .unwrap(),
            Some(orphan)
        );
    }

    #[tokio::test]
    async fn claim_writer_adopts_orphan_whose_wal_segment_is_durable() {
        // The interrupted commit's WAL PUT landed (pipelined with the body
        // PUT in commit_batch) but the pointer CAS never ran. The orphan is
        // a complete commit: adopt it, keeping the WAL segment referenced so
        // no durable records are dropped.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();

        let mut segment = crate::wal::WalSegment::new(1);
        segment.push(crate::wal::WalRecord {
            lsn: 7,
            payload: Bytes::from_static(b"payload"),
        });
        let wal_store = crate::wal::WalStore::new(store.clone(), paths.clone());
        wal_store.append_segment(&segment).await.unwrap();

        let mut orphan = base.manifest.next_version(Uuid::now_v7());
        orphan.wal_segments.push(WalSegmentDescriptor {
            seq: 1,
            path: paths.wal_segment(1).as_ref().to_string(),
            last_lsn: 7,
            xxh3: Some(xxhash_rust::xxh3::xxh3_64(&segment.encode())),
        });
        plant_orphan_body(&store, &paths, &orphan).await;

        let (loaded, _fence) = ms.claim_writer().await.unwrap();
        assert_eq!(loaded.manifest.version, 2);
        assert_eq!(loaded.manifest.epoch, Epoch(1));
        assert_eq!(
            loaded.manifest.wal_segments.len(),
            1,
            "the adopted commit's WAL segment must stay referenced"
        );
        assert_eq!(loaded.manifest.wal_segments[0].seq, 1);
        assert_eq!(loaded.manifest.wal_segments[0].last_lsn, 7);
    }

    #[tokio::test]
    async fn claim_writer_deletes_orphan_with_missing_wal_segment() {
        // The interrupted commit's pipelined WAL PUT never landed: the body
        // references a segment that does not exist. Publishing it would
        // wedge recovery on the missing segment, so the repair must fence
        // the WAL slot, delete the orphan, and let the claim proceed.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();

        let mut orphan = base.manifest.next_version(Uuid::now_v7());
        orphan.wal_segments.push(WalSegmentDescriptor {
            seq: 1,
            path: paths.wal_segment(1).as_ref().to_string(),
            last_lsn: 42,
            xxh3: None,
        });
        plant_orphan_body(&store, &paths, &orphan).await;

        let (loaded, _fence) =
            tokio::time::timeout(std::time::Duration::from_secs(5), ms.claim_writer())
                .await
                .expect("claim_writer must not hang")
                .expect("claim_writer must delete the incomplete orphan and claim");
        // The claim itself became v1 (the orphan was deleted, freeing the
        // version), and the phantom segment is NOT referenced.
        assert_eq!(loaded.manifest.version, 1);
        assert_eq!(loaded.manifest.epoch, Epoch(1));
        assert!(
            loaded.manifest.wal_segments.is_empty(),
            "the phantom WAL segment must not be published"
        );
        let body = ms.load_manifest_at(1).await.unwrap();
        assert_ne!(body, orphan, "the orphan body must have been replaced");

        // The WAL slot was fenced with a valid empty segment so the
        // interrupted commit can never complete it.
        let sentinel = store.get(&paths.wal_segment(1)).await.unwrap();
        let bytes = sentinel.bytes().await.unwrap();
        let decoded = crate::wal::WalSegment::decode(1, bytes).unwrap();
        assert!(decoded.is_empty(), "the fence sentinel must be empty");
    }

    #[tokio::test]
    async fn claim_writer_deletes_orphan_with_mismatched_wal_segment() {
        // The WAL slot holds a segment whose content does not match the
        // orphan's descriptor (a later attempt of the same seq, or a fence
        // sentinel from a crashed repairer). Recovery refuses last_lsn
        // mismatches, so the orphan must be deleted, not published.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();

        let mut segment = crate::wal::WalSegment::new(1);
        segment.push(crate::wal::WalRecord {
            lsn: 9,
            payload: Bytes::from_static(b"payload"),
        });
        let wal_store = crate::wal::WalStore::new(store.clone(), paths.clone());
        wal_store.append_segment(&segment).await.unwrap();

        let mut orphan = base.manifest.next_version(Uuid::now_v7());
        orphan.wal_segments.push(WalSegmentDescriptor {
            seq: 1,
            path: paths.wal_segment(1).as_ref().to_string(),
            last_lsn: 7, // declared 7, body carries 9
            xxh3: Some(xxhash_rust::xxh3::xxh3_64(&segment.encode())),
        });
        plant_orphan_body(&store, &paths, &orphan).await;

        let (loaded, _fence) = ms.claim_writer().await.unwrap();
        assert_eq!(loaded.manifest.version, 1);
        assert!(loaded.manifest.wal_segments.is_empty());
        // The mismatched segment itself is untouched (the janitor owns it).
        assert!(store.head(&paths.wal_segment(1)).await.is_ok());
    }

    #[tokio::test]
    async fn claim_writer_refuses_foreign_segment_with_coinciding_lsn() {
        // The Create-once WAL slot holds a FENCED PEER's segment whose
        // last_lsn coincides with the orphan's declaration (both writers at
        // the same base number their lsns identically). Adopting it would
        // commit records whose client saw the write fail — the content hash
        // must veto the adoption and the orphan must be deleted instead.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();

        // The peer's segment: same seq, same last_lsn, different records.
        let mut foreign = crate::wal::WalSegment::new(1);
        foreign.push(crate::wal::WalRecord {
            lsn: 7,
            payload: Bytes::from_static(b"the fenced peer's write"),
        });
        let wal_store = crate::wal::WalStore::new(store.clone(), paths.clone());
        wal_store.append_segment(&foreign).await.unwrap();

        // What the interrupted commit ACTUALLY tried to write (never landed).
        let mut ours = crate::wal::WalSegment::new(1);
        ours.push(crate::wal::WalRecord {
            lsn: 7,
            payload: Bytes::from_static(b"our write"),
        });

        let mut orphan = base.manifest.next_version(Uuid::now_v7());
        orphan.wal_segments.push(WalSegmentDescriptor {
            seq: 1,
            path: paths.wal_segment(1).as_ref().to_string(),
            last_lsn: 7,
            xxh3: Some(xxhash_rust::xxh3::xxh3_64(&ours.encode())),
        });
        plant_orphan_body(&store, &paths, &orphan).await;

        let (loaded, _fence) = ms.claim_writer().await.unwrap();
        assert_eq!(loaded.manifest.version, 1, "orphan deleted, not adopted");
        assert!(
            loaded.manifest.wal_segments.is_empty(),
            "the foreign segment must never be published"
        );
    }

    #[tokio::test]
    async fn claim_writer_deletes_corrupt_orphan_body() {
        // A body that does not parse as a manifest was not produced by any
        // protocol writer; it can never be completed, only removed.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let _ = ms.bootstrap(Uuid::now_v7()).await.unwrap();

        store
            .put_opts(
                &paths.manifest_version(1),
                PutPayload::from(&b"not json"[..]),
                PutOptions::from(PutMode::Create),
            )
            .await
            .unwrap();

        let (loaded, _fence) = ms.claim_writer().await.unwrap();
        assert_eq!(loaded.manifest.version, 1);
        assert_eq!(loaded.manifest.epoch, Epoch(1));
    }

    #[tokio::test]
    async fn put_body_retry_with_identical_body_adopts_existing() {
        // Retry-after-lost-response: the first put_body landed but the
        // caller never saw the success (e.g. a CAS-pointer timeout forced a
        // whole-commit retry). The second attempt writes byte-identical
        // content and must adopt the durable body instead of failing with
        // ManifestCommitCas — which would strand an orphan nobody can
        // supersede.
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths);
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);

        let next = base.manifest.next_version(fence.writer_id);
        let first = ms.put_body(&fence, &base, &next).await.unwrap();
        // Same Manifest value → byte-identical body.
        let second = ms.put_body(&fence, &base, &next).await.unwrap();
        assert_eq!(first, second);

        let committed = ms.cas_pointer(&fence, &base, next, second).await.unwrap();
        assert_eq!(committed.manifest.version, 1);
        assert_eq!(ms.load_current().await.unwrap().manifest.version, 1);
    }

    #[tokio::test]
    async fn put_body_retry_adopts_body_differing_only_in_created_at() {
        // A rebuilt retry (commit_batch re-derives the next manifest after a
        // transient WAL PUT failure) re-stamps created_at, so the bytes are
        // not identical — but the manifest is semantically the same commit
        // from the same writer. It must still be adopted.
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths);
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);

        let mut next = base.manifest.next_version(fence.writer_id);
        ms.put_body(&fence, &base, &next).await.unwrap();

        next.created_at += chrono::Duration::seconds(3);
        let pointer = ms.put_body(&fence, &base, &next).await.unwrap();
        let committed = ms.cas_pointer(&fence, &base, next, pointer).await.unwrap();
        assert_eq!(committed.manifest.version, 1);
    }

    #[tokio::test]
    async fn put_body_still_loses_cas_to_a_competitor_body() {
        // A different writer's body at the same version is NOT ours: the
        // adoption path must not fire and the CAS loss must surface.
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths);
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);

        // Competitor (different writer_id) creates v1 first.
        let competitor = base.manifest.next_version(Uuid::now_v7());
        ms.put_body(&fence, &base, &competitor).await.unwrap();

        let ours = base.manifest.next_version(fence.writer_id);
        let err = ms.put_body(&fence, &base, &ours).await.unwrap_err();
        match err {
            Error::ManifestCommitCas { expected, found } => {
                assert_eq!(expected, 0);
                assert_eq!(found, 1);
            }
            other => panic!("expected ManifestCommitCas, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn put_body_does_not_adopt_own_body_with_different_content() {
        // Same writer, same version, but the durable body references a
        // different WAL set (records were appended between attempts).
        // Adopting it would publish a manifest that disagrees with what the
        // caller is about to apply — must stay a CAS loss.
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);

        let mut first = base.manifest.next_version(fence.writer_id);
        first.wal_segments.push(WalSegmentDescriptor {
            seq: 1,
            path: paths.wal_segment(1).as_ref().to_string(),
            last_lsn: 100,
            xxh3: None,
        });
        ms.put_body(&fence, &base, &first).await.unwrap();

        let mut second = base.manifest.next_version(fence.writer_id);
        second.wal_segments.push(WalSegmentDescriptor {
            seq: 1,
            path: paths.wal_segment(1).as_ref().to_string(),
            last_lsn: 150,
            xxh3: None,
        });
        let err = ms.put_body(&fence, &base, &second).await.unwrap_err();
        assert!(
            matches!(err, Error::ManifestCommitCas { .. }),
            "expected ManifestCommitCas, got {err:?}"
        );
    }

    #[tokio::test]
    async fn version_must_be_monotonic() {
        let (store, paths) = store();
        let ms = ManifestStore::new(store, paths);
        let w = Uuid::now_v7();
        let base = ms.bootstrap(w).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);

        // Try to write the same version we already have — must error out
        // *before* hitting object storage.
        let mut bad = (*base.manifest).clone();
        bad.version = base.manifest.version; // not + 1
        let err = ms.commit(&fence, &base, bad).await.unwrap_err();
        match err {
            Error::Invariant(msg) => assert!(msg.contains("must be")),
            other => panic!("expected Invariant, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn commit_creates_versioned_pointer_family() {
        // RFC-029: each commit publishes `pointer/p<N>.json` via Create. The
        // advisory `current.json` (same body) is ALSO published so the version
        // is findable via a non-LIST read on EC stores after the janitor
        // reclaims p0 (see `max_pointer_version` / `write_advisory_current`).
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let w = Uuid::now_v7();
        let mut current = ms.bootstrap(w).await.unwrap();
        let fence = WriterFence::new(current.manifest.epoch);
        for _ in 1u64..=3 {
            let next = current.manifest.next_version(fence.writer_id);
            current = ms.commit(&fence, &current, next).await.unwrap();
        }
        for v in 0u64..=3 {
            assert!(
                store.head(&paths.pointer_version(v)).await.is_ok(),
                "pointer p{v} must exist"
            );
        }
        assert!(
            store.head(&paths.current_pointer()).await.is_ok(),
            "the advisory current.json must be published on commit"
        );
        assert_eq!(ms.load_current().await.unwrap().manifest.version, 3);
    }

    #[tokio::test]
    async fn load_current_resolves_after_p0_reclaimed_and_stale_list() {
        // Regression for the data-loss bug: once the janitor reclaims p0
        // (below the horizon) AND a LIST returns stale-empty, the family must
        // STILL resolve via the advisory current.json — not fall through to
        // NotFound and re-bootstrap a live namespace.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let w = Uuid::now_v7();
        let mut current = ms.bootstrap(w).await.unwrap();
        let fence = WriterFence::new(current.manifest.epoch);
        for _ in 1u64..=3 {
            let next = current.manifest.next_version(fence.writer_id);
            current = ms.commit(&fence, &current, next).await.unwrap();
        }
        // Simulate the janitor reclaiming p0 (and below-horizon bodies/pointers).
        store.delete(&paths.pointer_version(0)).await.unwrap();
        // current.json advisory (written on commit) still points at version 3.
        assert!(store.head(&paths.current_pointer()).await.is_ok());
        // load_current must resolve to 3 (via advisory), never NotFound.
        assert_eq!(ms.load_current().await.unwrap().manifest.version, 3);

        // Even if we also deleted the advisory, the pointer family LIST (p1..p3)
        // still resolves it the normal way; only the joint absence (p0 gone +
        // stale empty LIST + no advisory) would fall through, and that is a
        // truly uninitialised namespace, correctly bootstrapped by open.
    }

    #[tokio::test]
    async fn load_current_falls_back_to_legacy_current_json() {
        // A namespace bootstrapped before RFC-029 has manifest bodies and a
        // single `current.json` but no pointer family; load_current must still
        // resolve it through the legacy fallback.
        let (store, paths) = store();
        let manifest = Manifest::empty(Epoch::ZERO, Uuid::now_v7());
        store
            .put(
                &paths.manifest_version(0),
                PutPayload::from(serde_json::to_vec(&manifest).unwrap()),
            )
            .await
            .unwrap();
        let pointer = ManifestPointer {
            version: 0,
            epoch: Epoch::ZERO,
            manifest_path: paths.manifest_version(0).as_ref().to_string(),
        };
        store
            .put(
                &paths.current_pointer(),
                PutPayload::from(serde_json::to_vec(&pointer).unwrap()),
            )
            .await
            .unwrap();

        let ms = ManifestStore::new(store, paths);
        let loaded = ms.load_current().await.unwrap();
        assert_eq!(loaded.manifest.version, 0);
    }

    #[tokio::test]
    async fn cas_pointer_create_conflict_is_cas_loss() {
        // Exercises cas_pointer's AlreadyExists branch directly: PUT the body,
        // let a competitor publish the pointer first, then our create loses.
        // The competitor here claimed the namespace (a newer epoch), so its
        // pointer bytes differ from ours: a loss, never our commit.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let w = Uuid::now_v7();
        let base = ms.bootstrap(w).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);

        let next = base.manifest.next_version(fence.writer_id);
        let pointer = ms.put_body(&fence, &base, &next).await.unwrap();

        let mut competitor = pointer.clone();
        competitor.epoch = Epoch(base.manifest.epoch.as_u64() + 1);
        store
            .put_opts(
                &paths.pointer_version(1),
                PutPayload::from(serde_json::to_vec(&competitor).unwrap()),
                PutOptions::from(PutMode::Create),
            )
            .await
            .unwrap();

        let err = ms
            .cas_pointer(&fence, &base, next, pointer)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Fenced { .. } | Error::ManifestCommitCas { .. }),
            "a pointer another writer published is a loss, got {err:?}"
        );
    }

    #[tokio::test]
    async fn cas_pointer_create_conflict_with_our_bytes_is_our_commit() {
        // 3.6 S1: the pointer already holds exactly the bytes this create
        // sends (a peer's stall repair published our body, or a retried
        // create): the commit is durable and is reported as committed.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let w = Uuid::now_v7();
        let base = ms.bootstrap(w).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);

        let next = base.manifest.next_version(fence.writer_id);
        let pointer = ms.put_body(&fence, &base, &next).await.unwrap();
        store
            .put_opts(
                &paths.pointer_version(1),
                PutPayload::from(serde_json::to_vec(&pointer).unwrap()),
                PutOptions::from(PutMode::Create),
            )
            .await
            .unwrap();

        let loaded = ms.cas_pointer(&fence, &base, next, pointer).await.unwrap();
        assert_eq!(loaded.manifest.version, 1);
        assert_eq!(loaded.manifest.writer_id, fence.writer_id);
        assert_eq!(ms.load_current().await.unwrap().manifest.version, 1);
    }

    #[tokio::test]
    async fn forward_probe_advances_past_stale_list_max() -> Result<()> {
        // Simulates a stale LIST on an eventually-consistent store: create
        // pointers p0-p5, then add p6-p10. A stale LIST that only saw p0-p5 would
        // return max=5, but the forward probe should discover p6-p10 via HEAD.
        let (store, paths) = store();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let w = Uuid::now_v7();
        let mut current = ms.bootstrap(w).await?;
        let fence = WriterFence::new(current.manifest.epoch);

        // Create p0-p5 (bootstrap gives us p0, advance to p5)
        for _ in 0..5 {
            let next = current.manifest.next_version(fence.writer_id);
            current = ms.commit(&fence, &current, next).await?;
        }
        assert_eq!(current.manifest.version, 5);

        // Simulate a stale LIST by manually constructing a max that only sees p5:
        // the forward probe should discover p6-p10 via HEAD and land on p10.
        let max_from_stale_list = 5u64;
        let probed = ms.probe_pointer_forward(max_from_stale_list).await?;
        assert_eq!(
            probed, 5,
            "forward probe from stale max should stay at 5 until more commits"
        );

        // Now create p6-p10; forward probe from 5 should discover them.
        for _ in 0..5 {
            let next = current.manifest.next_version(fence.writer_id);
            current = ms.commit(&fence, &current, next).await?;
        }
        assert_eq!(current.manifest.version, 10);

        // Forward probe from stale max=5 should now discover up to p10.
        let probed = ms.probe_pointer_forward(5).await?;
        assert_eq!(
            probed, 10,
            "forward probe should advance from stale max to actual current"
        );

        Ok(())
    }

    fn sample_node_descriptor() -> SstDescriptor {
        SstDescriptor {
            id: Uuid::now_v7(),
            kind: SstKind::Nodes,
            scope: "Person".into(),
            level: SstLevel::L0,
            path: "sst/level0/0195-nodes-Person.parquet".into(),
            size_bytes: 4 * 1024 * 1024,
            row_count: 12_345,
            created_at: Utc::now(),
            min_key: [0x01u8; 16],
            max_key: [0xFEu8; 16],
            min_lsn: 100,
            max_lsn: 150,
            schema_version_min: 3,
            schema_version_max: 3,
            property_stats: vec![PropertyColumnStats {
                name: "prop_age".into(),
                null_count: 2,
                min: Some(crate::sst::stats::StatScalar::Int32(18)),
                max: Some(crate::sst::stats::StatScalar::Int32(90)),
                ndv_estimate: None,
            }],
            kind_specific: KindSpecificStats::Nodes { tombstone_count: 4 },
            bloom: Some(BloomDescriptor {
                path: "sst/level0/0195-nodes-Person.bloom".into(),
                size_bytes: 250_036,
                key_count: 12_345,
                bits_per_key: 10,
                block_count: 482,
                xxhash3_64: 0xDEADBEEFCAFEBABE,
            }),
            unique_property_indices: Vec::new(),
            equality_property_indices: Vec::new(),
            composite_equality_indices: Vec::new(),
            label_index: None,
            node_locator: None,
            per_label_property_stats: Vec::new(),
            property_keys: None,
        }
    }

    fn sample_edge_descriptor() -> SstDescriptor {
        let mut h = DegreeHistogram::empty();
        for d in [1u64, 2, 4, 1024] {
            h.observe(d);
        }
        SstDescriptor {
            id: Uuid::now_v7(),
            kind: SstKind::EdgesFwd,
            scope: "KNOWS".into(),
            level: SstLevel::L0,
            path: "sst/level0/0195-edges-fwd-KNOWS.csr".into(),
            size_bytes: 2 * 1024 * 1024,
            row_count: 50_000,
            created_at: Utc::now(),
            min_key: [0; 16],
            max_key: [0xFF; 16],
            min_lsn: 1,
            max_lsn: 999,
            schema_version_min: 1,
            schema_version_max: 2,
            property_stats: vec![],
            kind_specific: KindSpecificStats::Edges {
                key_count: 4,
                tombstone_count: 0,
                degree_histogram: Box::new(h),
            },
            bloom: None, // small SST → no side-car
            unique_property_indices: Vec::new(),
            equality_property_indices: Vec::new(),
            composite_equality_indices: Vec::new(),
            label_index: None,
            node_locator: None,
            per_label_property_stats: Vec::new(),
            property_keys: None,
        }
    }

    fn ranged_edge_descriptor(level: u32, min: u128, max: u128) -> SstDescriptor {
        let mut desc = sample_edge_descriptor();
        desc.level = SstLevel(level);
        desc.min_key = min.to_be_bytes();
        desc.max_key = max.to_be_bytes();
        desc.path = format!("sst/level{level}/{min:032x}-{max:032x}.csr");
        desc
    }

    fn matrix_descriptor(
        kind: SstKind,
        scope: &str,
        level: u32,
        min: u128,
        max: u128,
        ordinal: usize,
    ) -> SstDescriptor {
        // DescriptorIndex only routes on these fields. Reusing the edge fixture
        // keeps the differential test focused on point-candidate selection.
        let mut desc = ranged_edge_descriptor(level, min, max);
        desc.id = Uuid::from_bytes(((ordinal as u128) + 1).to_be_bytes());
        desc.kind = kind;
        desc.scope = scope.to_owned();
        desc.path = format!("sst/level{level}/matrix-{ordinal:04}-{min:032x}-{max:032x}");
        desc
    }

    #[test]
    fn descriptor_index_binary_searches_disjoint_l1_ranges() {
        const RANGE_COUNT: usize = 256;
        let ssts: Vec<SstDescriptor> = (0..RANGE_COUNT)
            .map(|i| {
                let min = (i as u128) * 10;
                ranged_edge_descriptor(1, min, min + 4)
            })
            .collect();
        let index = DescriptorIndex::build(&ssts);

        // A target in the final range used to execute the reverse loop over
        // all 256 preceding descriptors after `partition_point`. The explicit
        // comparison counter proves this remains logarithmic, rather than
        // merely asserting the (already-correct) candidate set.
        let target = (((RANGE_COUNT - 1) as u128) * 10 + 2).to_be_bytes();
        let (candidates, stats) =
            index.lookup_candidates_with_stats(SstKind::EdgesFwd, "KNOWS", &target);
        assert_eq!(candidates, vec![RANGE_COUNT - 1]);
        assert!(
            stats.range_checks <= 12,
            "final-range lookup examined {} ranges for {RANGE_COUNT} disjoint descriptors",
            stats.range_checks
        );

        // A gap at the end is also a logarithmic negative lookup.
        let gap = (((RANGE_COUNT - 2) as u128) * 10 + 8).to_be_bytes();
        let (candidates, stats) =
            index.lookup_candidates_with_stats(SstKind::EdgesFwd, "KNOWS", &gap);
        assert!(candidates.is_empty());
        assert!(
            stats.range_checks <= 12,
            "negative lookup examined {} ranges for {RANGE_COUNT} disjoint descriptors",
            stats.range_checks
        );
    }

    #[test]
    fn descriptor_index_reports_overlapping_l0_and_each_leveled_candidate() {
        let ssts = vec![
            ranged_edge_descriptor(0, 0, 100),
            ranged_edge_descriptor(0, 25, 75),
            ranged_edge_descriptor(0, 200, 300),
            // Deliberately overlapping ranges inside L1 exercise the safe
            // interval-tree fallback for a legacy/malformed manifest.
            ranged_edge_descriptor(1, 40, 60),
            ranged_edge_descriptor(1, 45, 55),
            // A different level may overlap by design and must contribute its
            // own candidate even when each level is internally disjoint.
            ranged_edge_descriptor(2, 50, 90),
        ];
        let index = DescriptorIndex::build(&ssts);
        let target = 50u128.to_be_bytes();
        let mut candidates = index.lookup_candidates(&ssts, SstKind::EdgesFwd, "KNOWS", &target);
        candidates.sort_unstable();
        assert_eq!(candidates, vec![0, 1, 3, 4, 5]);

        assert_eq!(
            index.scope_descriptors(SstKind::EdgesFwd, "KNOWS").len(),
            ssts.len(),
            "the point index must not change full-scope descriptor enumeration"
        );
    }

    #[test]
    fn descriptor_index_matches_linear_scan_across_deterministic_range_matrix() {
        const BUCKETS: &[(SstKind, &str)] = &[
            (SstKind::Nodes, ""),
            (SstKind::Nodes, "Person"),
            (SstKind::EdgesFwd, "KNOWS"),
            (SstKind::EdgesFwd, "LIKES"),
            (SstKind::EdgesInv, "KNOWS"),
            (SstKind::EdgesInv, "LIKES"),
            (SstKind::VectorGraph, "embedding-a"),
            (SstKind::VectorGraph, "embedding-b"),
            (SstKind::TextIndex, "body-a"),
            (SstKind::TextIndex, "body-b"),
        ];
        const SHAPES: &[(u32, u128, u128)] = &[
            // L0 is intentionally overlapping, nested, and partially
            // overlapping. Its final singleton is separated by a gap.
            (0, 0, 30),
            (0, 10, 20),
            (0, 25, 55),
            (0, 60, 60),
            // Ordinary leveled data: disjoint ranges with visible gaps.
            (1, 0, 4),
            (1, 8, 12),
            (1, 16, 20),
            (1, 24, 28),
            // Legacy/malformed leveled data: nested and boundary-touching
            // overlaps must use the safe overlap index.
            (2, 2, 18),
            (2, 5, 9),
            (2, 9, 24),
            (2, 30, 35),
            // A second disjoint level verifies per-level candidate union.
            (3, 40, 44),
            (3, 48, 52),
        ];

        let mut ssts = Vec::new();
        for (bucket_no, &(kind, scope)) in BUCKETS.iter().enumerate() {
            // Different key regions per scope make accidental cross-scope
            // routing visible instead of producing coincidentally equal sets.
            let base = (bucket_no as u128) * 1_000 + 100;
            for &(level, start, end) in SHAPES {
                let ordinal = ssts.len();
                ssts.push(matrix_descriptor(
                    kind,
                    scope,
                    level,
                    base + start,
                    base + end,
                    ordinal,
                ));
            }
        }

        // Also exercise the numeric ends of the encoded key space. They are
        // disjoint from the structured ranges in their respective levels.
        let ordinal = ssts.len();
        ssts.push(matrix_descriptor(
            SstKind::Nodes,
            "",
            0,
            u128::MIN,
            u128::MIN,
            ordinal,
        ));
        let ordinal = ssts.len();
        ssts.push(matrix_descriptor(
            SstKind::Nodes,
            "",
            1,
            u128::MAX,
            u128::MAX,
            ordinal,
        ));

        let index = DescriptorIndex::build(&ssts);
        for (bucket_no, &(kind, scope)) in BUCKETS.iter().enumerate() {
            let base = (bucket_no as u128) * 1_000 + 100;
            let mut probes = std::collections::BTreeSet::new();

            // Dense probes guarantee that every overlap and every gap is
            // checked, while explicit neighbours pin inclusive boundaries.
            probes.extend((0..=70).map(|offset| base + offset));
            for desc in ssts
                .iter()
                .filter(|desc| desc.kind == kind && desc.scope == scope)
            {
                let min = u128::from_be_bytes(desc.min_key);
                let max = u128::from_be_bytes(desc.max_key);
                probes.insert(min);
                probes.insert(max);
                if let Some(before) = min.checked_sub(1) {
                    probes.insert(before);
                }
                if let Some(after) = max.checked_add(1) {
                    probes.insert(after);
                }
            }

            for target in probes {
                let target_key = target.to_be_bytes();
                let mut expected: Vec<usize> = ssts
                    .iter()
                    .enumerate()
                    .filter(|(_, desc)| {
                        desc.kind == kind
                            && desc.scope == scope
                            && desc.min_key <= target_key
                            && target_key <= desc.max_key
                    })
                    .map(|(position, _)| position)
                    .collect();
                let mut actual = index.lookup_candidates(&ssts, kind, scope, &target_key);
                expected.sort_unstable();
                actual.sort_unstable();
                assert_eq!(
                    actual, expected,
                    "candidate mismatch for kind={kind:?}, scope={scope:?}, target={target}"
                );
            }
        }

        // Missing buckets are part of the routing contract as well.
        for &(kind, _) in BUCKETS {
            assert!(
                index
                    .lookup_candidates(&ssts, kind, "missing-scope", &100u128.to_be_bytes())
                    .is_empty(),
                "unexpected candidates for missing scope of kind={kind:?}"
            );
        }
    }

    #[test]
    fn descriptor_index_node_candidates_union_scopes_only() {
        let mut person = sample_node_descriptor();
        person.scope = "Person".into();
        person.level = SstLevel(1);
        person.min_key = 0u128.to_be_bytes();
        person.max_key = 100u128.to_be_bytes();

        let mut company = sample_node_descriptor();
        company.scope = "Company".into();
        company.level = SstLevel(2);
        company.min_key = 25u128.to_be_bytes();
        company.max_key = 75u128.to_be_bytes();

        let edge = ranged_edge_descriptor(1, 0, 100);
        let ssts = vec![person, company, edge];
        let index = DescriptorIndex::build(&ssts);
        let target = 50u128.to_be_bytes();
        let mut candidates = index.node_candidates(&ssts, &target);
        candidates.sort_unstable();
        assert_eq!(candidates, vec![0, 1]);
        assert_eq!(index.scope_descriptors(SstKind::Nodes, "Person"), &[0],);
        assert_eq!(index.scope_descriptors(SstKind::Nodes, "Company"), &[1],);
    }

    #[test]
    #[should_panic(
        expected = "LoadedManifest.manifest.ssts changed without rebuilding DescriptorIndex"
    )]
    fn descriptor_index_debug_guard_rejects_stale_metadata() {
        let mut ssts = vec![ranged_edge_descriptor(1, 0, 100)];
        let index = DescriptorIndex::build(&ssts);
        // `scope` participates in bucket routing; mutating it behind a loaded
        // index would otherwise turn a point lookup into a silent false miss.
        ssts[0].scope = "CHANGED".into();
        index.debug_assert_consistent(&ssts);
    }

    #[test]
    fn sst_descriptor_round_trips_through_json_nodes() {
        let mut d = sample_node_descriptor();
        d.node_locator = Some(NodeLocatorDescriptor {
            path: "sst/level0/0195-nodes.nloc2".into(),
            size_bytes: 4096,
            entry_count: d.row_count,
            property_pages: Some(NodePropertyPagesDescriptor {
                id: d.id,
                parent_sst_id: d.id,
                path: "sst/level0/0195-nodes.npp".into(),
                size_bytes: 8192,
                format_version: 1,
                node_count: d.row_count,
                cell_count: 24_690,
                property_count: 3,
                page_count: 6,
                content_xxh3: 0xA11C_E55A_1234_5678,
            }),
            property_pages_refused: None,
        });
        let s = serde_json::to_string(&d).unwrap();
        let back: SstDescriptor = serde_json::from_str(&s).unwrap();
        assert_eq!(d, back);
        assert!(node_property_pages_sidecar(&back)
            .unwrap()
            .is_bound_to(&back));
        // JSON encodes [u8; 16] as base64 string of length 24.
        assert!(s.contains("\"min_key\":\""));
        assert!(s.contains("\"max_key\":\""));
    }

    #[test]
    fn legacy_node_locator_without_property_pages_defaults_to_none() {
        let mut descriptor = sample_node_descriptor();
        descriptor.node_locator = Some(NodeLocatorDescriptor {
            path: "sst/level0/0195-nodes.nloc2".into(),
            size_bytes: 4096,
            entry_count: descriptor.row_count,
            property_pages: None,
            property_pages_refused: None,
        });
        let mut value = serde_json::to_value(descriptor).unwrap();
        value["node_locator"]
            .as_object_mut()
            .unwrap()
            .remove("property_pages");
        let legacy: SstDescriptor = serde_json::from_value(value).unwrap();
        assert!(legacy
            .node_locator
            .as_ref()
            .unwrap()
            .property_pages
            .is_none());
    }

    #[test]
    fn sst_descriptor_round_trips_through_json_edges_with_no_bloom() {
        let d = sample_edge_descriptor();
        let s = serde_json::to_string(&d).unwrap();
        let back: SstDescriptor = serde_json::from_str(&s).unwrap();
        assert_eq!(d, back);
        // bloom = None serialises as JSON null.
        assert!(s.contains("\"bloom\":null"));
        // kind_specific is internally-tagged via `tag = "kind"`.
        assert!(s.contains("\"kind_specific\":{\"kind\":\"Edges\""));
    }

    #[test]
    fn sst_descriptor_rejects_wrong_key_length_in_json() {
        let mut s = serde_json::to_string(&sample_node_descriptor()).unwrap();
        // Tamper with min_key: replace the 24-char base64 with a too-short one.
        let needle = "\"min_key\":\"";
        let pos = s.find(needle).unwrap() + needle.len();
        let end = s[pos..].find('"').unwrap() + pos;
        s.replace_range(pos..end, "AAAA"); // 4 chars → decodes to 3 bytes
        let err = serde_json::from_str::<SstDescriptor>(&s).unwrap_err();
        assert!(err.to_string().contains("expected 16 bytes"));
    }

    #[test]
    fn manifest_with_sst_round_trips() {
        // A full Manifest carrying one node SST descriptor must round-trip
        // through serde_json (the on-disk format we PUT to object storage).
        let mut m = Manifest::empty(Epoch::ZERO, Uuid::now_v7());
        m.ssts.push(sample_node_descriptor());
        let bytes = serde_json::to_vec(&m).unwrap();
        let back: Manifest = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(m, back);
    }

    #[test]
    fn manifest_without_multilabel_fields_loads_with_defaults() {
        // Back-compat contract of the inert prep step: a manifest written
        // before multi-label has no top-level `label_dict`, and its SST
        // descriptors have no `label_index`. Both must default cleanly (empty
        // dict / None) via `serde(default)` so existing namespaces keep
        // loading unchanged.
        let mut m = Manifest::empty(Epoch::ZERO, Uuid::now_v7());
        m.ssts.push(sample_node_descriptor());
        let mut value = serde_json::to_value(&m).unwrap();
        let obj = value.as_object_mut().unwrap();
        obj.remove("label_dict");
        for sst in obj["ssts"].as_array_mut().unwrap() {
            sst.as_object_mut().unwrap().remove("label_index");
        }
        let back: Manifest = serde_json::from_value(value).unwrap();
        assert!(
            back.label_dict.is_empty(),
            "missing label_dict must default empty"
        );
        assert!(
            back.ssts[0].label_index.is_none(),
            "missing label_index must default to None"
        );
    }

    #[test]
    fn equality_descriptor_without_key_encoding_loads_as_legacy_string() {
        let descriptor = EqualityIndexDescriptor {
            property: "key".into(),
            path: "sst/L0/key.eqidx.bin".into(),
            size_bytes: 42,
            distinct_values: 2,
            key_encoding: EqualityKeyEncoding::ScalarV1,
            mixed_type_complete: true,
            numeric_complete: false,
            format: PropertyIndexFormat::PagedV1,
            paged: None,
            paged_build_unsupported: false,
        };
        let mut value = serde_json::to_value(descriptor).unwrap();
        value.as_object_mut().unwrap().remove("key_encoding");
        value.as_object_mut().unwrap().remove("mixed_type_complete");
        value.as_object_mut().unwrap().remove("format");
        value.as_object_mut().unwrap().remove("paged");
        value
            .as_object_mut()
            .unwrap()
            .remove("paged_build_unsupported");
        let legacy: EqualityIndexDescriptor = serde_json::from_value(value).unwrap();
        assert_eq!(legacy.key_encoding, EqualityKeyEncoding::StringV0);
        assert!(
            !legacy.mixed_type_complete,
            "pre-fix descriptors must schedule one coverage rebuild"
        );
        assert_eq!(legacy.format, PropertyIndexFormat::BincodeV0);
        assert!(!legacy.paged_build_unsupported);
    }

    #[test]
    fn sst_kind_path_tag_matches_rfc() {
        assert_eq!(SstKind::Nodes.path_tag(), "nodes");
        assert_eq!(SstKind::EdgesFwd.path_tag(), "edges-fwd");
        assert_eq!(SstKind::EdgesInv.path_tag(), "edges-inv");
    }

    /// 3.7: the batched forward walk stops where the one-at-a-time walk
    /// stops, on every shape of pointer family: contiguous runs of any
    /// length (batch edges included), holes right after the start, holes in
    /// the middle of a batch, and pointers present beyond a hole (which the
    /// walk must never jump to). Only HEADs are made, so the pointers are
    /// empty objects.
    #[tokio::test]
    async fn the_batched_pointer_walk_stops_where_the_linear_walk_stops() {
        let mut state = 0x7e57_ba7c_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        };
        for case in 0..300u64 {
            let (store, paths) = store();
            let ms = ManifestStore::new(Arc::clone(&store), paths.clone());
            let start = 1 + next() % 50;
            let run = match case % 5 {
                0 => next() % 3,
                1 => 15 + next() % 3,
                2 => 31 + next() % 3,
                3 => 1 + next() % 200,
                _ => next() % 40,
            };
            let mut present: Vec<u64> = (start..=start + run).collect();
            // Pointers past the first hole: a reclaimed one in the middle,
            // or a stray far ahead.
            let hole = start + run + 1;
            for _ in 0..next() % 4 {
                present.push(hole + 1 + next() % 40);
            }
            for version in &present {
                store
                    .put(
                        &paths.pointer_version(*version),
                        PutPayload::from_static(b"{}"),
                    )
                    .await
                    .unwrap();
            }
            let linear = ms.probe_pointer_forward(start).await.unwrap();
            let batched = ms.probe_pointer_forward_batched(start).await.unwrap();
            assert_eq!(linear, start + run, "case {case}");
            assert_eq!(
                batched, linear,
                "case {case}: start {start} run {run} {present:?}"
            );
        }
    }
}
