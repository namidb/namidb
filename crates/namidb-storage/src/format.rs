//! Storage format versioning.
//!
//! Every manifest version carries a [`StorageFormat`] stamp: the on-disk
//! format the committing writer used, the oldest format a reader must
//! understand to read that version, and the oldest format a writer must
//! understand to commit on top of it. This module defines the format numbers,
//! enforces the stamp on load and claim, and inspects stores written before
//! the stamp existed.
//!
//! ## Format numbers
//!
//! | Format | Written by | What changed |
//! |--------|------------|--------------|
//! | 1 | NamiDB 2.x | node SSTs keep every ad-hoc property, embeddings included, in the `__overflow_json` text column |
//! | 2 | NamiDB 3.x | node SSTs carry numeric arrays and byte strings in `__binary_props`; exact node records are binary |
//! | 3 | NamiDB 3.6 | only once used: a full-text index with a language (stemming) analyzer, parallel relationship rows ([`crate::parallel_edges`]) or relationship-property index sidecars ([`crate::rel_index`]) |
//! | 4 | NamiDB 3.7 | only once present: a node SST whose property pages carry typed key columns (`.npp` format 2, [`crate::sst::nodes::key_columns`]) |
//! | 5 | NamiDB 3.8 | only while a writer acknowledges commits on the manifest body (`NAMIDB_COMMIT_ACK=body`, [`crate::commit_ack`]); a writer with the setting off lowers it at its claim ([`apply_commit_ack_format`]) |
//!
//! Format 3 is a **feature** format: this build still stamps every manifest
//! with format 2 ([`STORAGE_FORMAT_VERSION`]) and raises a manifest to 3 only
//! once the namespace uses one of the format-3 features
//! ([`stamp_feature_formats`], [`Manifest::require_format`]), so a namespace
//! that never used them stays readable and writable by 3.5.x. Once used,
//! `min_reader_version` / `min_writer_version` become 3 and a 3.5.x binary
//! refuses the namespace with its `NewerStorageFormat` error instead of
//! mis-serving it. Dropping the last language-analyzer full-text index
//! lowers the stamp again when nothing else needs format 3
//! ([`relax_after_language_index_drop`]), so a rollback to 3.5.x can serve
//! the namespace after `DROP INDEX`; a raise for parallel relationships or a
//! relationship index (whose sidecars outlive its `DROP INDEX`) stays.
//! `NAMIDB_STORAGE_FORMAT_RELAX=0` keeps every raise (sticky). A feature
//! that 3.6 reads but 3.5.x does not must be named in
//! [`required_feature_format`], or that drop could lower its stamp.
//!
//! A manifest without a stamp was written by NamiDB 3.3.1 or older. Its
//! format is inferred from the data it references (see
//! [`infer_unstamped_format`]): format 1 when nothing in it needs a 3.x
//! reader, format 2 otherwise.
//!
//! ## Rules
//!
//! - A manifest whose `min_reader_version` is above [`STORAGE_FORMAT_VERSION`]
//!   is refused on load ([`Error::NewerStorageFormat`]), so nothing reads,
//!   compacts or sweeps data it does not understand.
//! - A writer refuses to claim a manifest whose `min_writer_version` is above
//!   [`STORAGE_FORMAT_VERSION`]: re-serialising it would drop the fields it
//!   does not know.
//! - Opening an older-format namespace for writing upgrades it the moment
//!   anything new is written. [`FormatUpgrade::Refuse`] makes that an explicit
//!   choice ([`Error::StorageFormatUpgradeRequired`]); rewriting the existing
//!   SSTs into the current layout is a separate, explicit migration (see
//!   [`crate::compact::CompactionBasis::prepare_node_layout_migration`]).

use std::sync::Arc;

use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::manifest::{Manifest, SstKind};
use crate::paths::NamespacePaths;

/// The storage format this build writes for a namespace that uses no
/// feature format (see the table above).
pub const STORAGE_FORMAT_VERSION: u32 = 2;

/// The newest storage format this build reads and writes.
pub const NEWEST_STORAGE_FORMAT_VERSION: u32 = 5;

/// 3.8 W10: format of every manifest a writer commits while it acknowledges
/// commits on the manifest body ([`crate::commit_ack`]). Such a namespace can
/// hold an acknowledged commit whose pointer is not created yet; a release
/// that does not know that (3.7 and older) must refuse it rather than act on
/// a pointer one commit behind. Format 5 means nothing else: no data layout
/// changes with it.
pub const BODY_ACK_COMMIT_FORMAT: u32 = 5;

/// Format required by a namespace with a node SST whose property pages carry
/// key columns (`.npp` format 2). 3.6.x reads format 1 pages only, so it must
/// refuse such a namespace instead of opening it.
pub const NODE_KEY_COLUMNS_FORMAT: u32 = 4;

/// The format a node SST written by this process now raises a namespace to:
/// [`NODE_KEY_COLUMNS_FORMAT`] while new node property pages carry key
/// columns (`NAMIDB_NODE_KEY_COLUMNS`, default on), [`STORAGE_FORMAT_VERSION`]
/// otherwise. What `/v0/version` reports as `build_writes_storage_format`.
pub fn node_sst_write_format() -> u32 {
    if crate::sst::nodes::property_pages::node_property_pages_write_version()
        == crate::sst::nodes::property_pages::NODE_PROPERTY_PAGES_KEY_COLUMNS_VERSION
    {
        NODE_KEY_COLUMNS_FORMAT
    } else {
        STORAGE_FORMAT_VERSION
    }
}

/// Format required by a namespace with a full-text index whose analyzer
/// stems ([`crate::text::TextAnalyzer::is_language`]).
pub const TEXT_LANGUAGE_ANALYZER_FORMAT: u32 = 3;

/// The NamiDB 2.x format: embeddings and other numeric arrays inside the
/// node SSTs' overflow JSON.
pub const LEGACY_STORAGE_FORMAT_VERSION: u32 = 1;

/// Oldest format able to read what this build writes.
const MIN_READER_FOR_WRITES: u32 = 2;

/// Oldest format allowed to commit on top of what this build writes.
const MIN_WRITER_FOR_WRITES: u32 = 2;

/// Format stamp carried by every manifest version this build commits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageFormat {
    /// Format the writer of this manifest version wrote with.
    pub version: u32,
    /// Oldest format a reader must support to read this manifest version and
    /// everything it references.
    pub min_reader_version: u32,
    /// Oldest format a writer must support to commit a successor of this
    /// manifest version.
    pub min_writer_version: u32,
    /// Release that committed this version, for operators (`namidb 3.4.0`).
    #[serde(default)]
    pub written_by: String,
}

impl StorageFormat {
    /// The stamp of a fresh namespace written by this build. `version` is
    /// the format the data is actually in: format 2 until a format-3
    /// feature is used ([`crate::manifest::Manifest::require_format`]), so a
    /// namespace that never used one is stamped exactly as 3.5.5 stamped it.
    pub fn current() -> Self {
        Self {
            version: MIN_READER_FOR_WRITES,
            min_reader_version: MIN_READER_FOR_WRITES,
            min_writer_version: MIN_WRITER_FOR_WRITES,
            written_by: written_by(),
        }
    }

    /// The stamp of a manifest this build commits on top of one stamped
    /// `prev`. Requirements only grow: a newer writer's data stays in the
    /// namespace after this build commits next to it.
    pub fn successor(prev: Option<&StorageFormat>) -> Self {
        let mut next = Self::current();
        if let Some(prev) = prev {
            next.min_reader_version = next.min_reader_version.max(prev.min_reader_version);
            next.min_writer_version = next.min_writer_version.max(prev.min_writer_version);
            next.version = next.version.max(next.min_reader_version);
        }
        next
    }
}

fn written_by() -> String {
    concat!("namidb ", env!("CARGO_PKG_VERSION")).to_string()
}

fn describe_writer(format: &StorageFormat) -> String {
    if format.written_by.is_empty() {
        "a newer NamiDB release".to_string()
    } else {
        format.written_by.clone()
    }
}

/// Refuse a manifest this build cannot read.
pub fn ensure_readable(manifest: &Manifest) -> Result<()> {
    ensure_readable_by(manifest, NEWEST_STORAGE_FORMAT_VERSION)
}

/// Refuse to commit on top of a manifest this build cannot write.
pub fn ensure_writable(manifest: &Manifest) -> Result<()> {
    ensure_writable_by(manifest, NEWEST_STORAGE_FORMAT_VERSION)
}

/// [`ensure_readable`] for a build that supports formats up to `supported`
/// (3.6 c-edges: lets tests state what an older release, e.g. 3.5.5 at
/// format 2, decides on a manifest this build writes).
pub fn ensure_readable_by(manifest: &Manifest, supported: u32) -> Result<()> {
    let Some(format) = &manifest.storage_format else {
        return Ok(());
    };
    if format.min_reader_version > supported {
        return Err(Error::NewerStorageFormat {
            found: format.version,
            required: format.min_reader_version,
            supported,
            written_by: describe_writer(format),
            access: "read",
        });
    }
    Ok(())
}

/// [`ensure_writable`] for a build that supports formats up to `supported`.
pub fn ensure_writable_by(manifest: &Manifest, supported: u32) -> Result<()> {
    ensure_readable_by(manifest, supported)?;
    let Some(format) = &manifest.storage_format else {
        return Ok(());
    };
    if format.min_writer_version > supported {
        return Err(Error::NewerStorageFormat {
            found: format.version,
            required: format.min_writer_version,
            supported,
            written_by: describe_writer(format),
            access: "write",
        });
    }
    Ok(())
}

/// The feature format `manifest`'s contents need, or `0` when the base
/// format covers them.
pub fn required_feature_format(manifest: &Manifest) -> u32 {
    let mut required = 0;
    if manifest
        .text_indexes
        .iter()
        .any(|index| index.effective_analyzer().is_language())
    {
        required = required.max(TEXT_LANGUAGE_ANALYZER_FORMAT);
    }
    // 3.6 fedge: parallel relationship rows and relationship-property
    // index sidecars (both lists only ever name features in use).
    if !manifest.parallel_edge_types.is_empty() {
        required = required.max(crate::parallel_edges::PARALLEL_EDGES_MIN_FORMAT);
    }
    if !manifest.relationship_indexes.is_empty() {
        required = required.max(crate::rel_index::REL_INDEX_MIN_FORMAT);
    }
    if has_node_key_columns(manifest) {
        required = required.max(NODE_KEY_COLUMNS_FORMAT);
    }
    required
}

/// Whether any node SST of `manifest` has property pages with key columns.
pub fn has_node_key_columns(manifest: &Manifest) -> bool {
    manifest.ssts.iter().any(|sst| {
        crate::manifest::node_property_pages_sidecar(sst).is_some_and(|pages| {
            pages.format_version
                >= crate::sst::nodes::property_pages::NODE_PROPERTY_PAGES_KEY_COLUMNS_VERSION
        })
    })
}

/// Every manifest commit: lower a format-4 stamp when no node SST has key
/// columns any more (every SST rewritten with `NAMIDB_NODE_KEY_COLUMNS=0`,
/// e.g. by `namidb migrate`), so a rollback to 3.6.x can open the namespace
/// again. Only an exact `4/4/4` stamp is lowered, to what the remaining
/// contents need ([`required_feature_format`]); format 4 means nothing but key
/// columns, so nothing an older release would mis-serve is left.
/// `NAMIDB_STORAGE_FORMAT_RELAX=0` keeps the raise.
pub fn relax_after_key_columns_gone(next: &mut Manifest) {
    if !relax_enabled() {
        return;
    }
    let Some(stamp) = next.storage_format.as_ref() else {
        return;
    };
    if stamp.min_reader_version != NODE_KEY_COLUMNS_FORMAT
        || stamp.min_writer_version != NODE_KEY_COLUMNS_FORMAT
        || stamp.version != NODE_KEY_COLUMNS_FORMAT
    {
        return;
    }
    let required = required_feature_format(next);
    if required >= NODE_KEY_COLUMNS_FORMAT {
        return;
    }
    restamp_from_contents(next);
}

/// Replace `next`'s stamp with what its contents need: the base format, the
/// feature formats ([`stamp_feature_formats`]) and the format-3 floor of
/// sidecars that outlive their feature.
fn restamp_from_contents(next: &mut Manifest) {
    next.storage_format = Some(StorageFormat::current());
    stamp_feature_formats(next);
    // Relationship-index and parallel-relationship sidecars outlive the
    // features that wrote them (`required_feature_format` does not see them),
    // and a 3.5.x compaction must not see them: keep format 3 while any is
    // left, as `relax_after_language_index_drop` does.
    if has_format3_sidecars(next) {
        let floor = crate::rel_index::REL_INDEX_MIN_FORMAT
            .max(crate::parallel_edges::PARALLEL_EDGES_MIN_FORMAT);
        let stamp = next
            .storage_format
            .get_or_insert_with(StorageFormat::current);
        stamp.version = stamp.version.max(floor);
        stamp.min_reader_version = stamp.min_reader_version.max(floor);
        stamp.min_writer_version = stamp.min_writer_version.max(floor);
    }
}

/// 3.8 W10, every new manifest version ([`Manifest::next_version`]): while
/// this process acknowledges commits on the manifest body, raise the stamp to
/// [`BODY_ACK_COMMIT_FORMAT`]; with the setting off, lower an exact `5/5/5`
/// stamp to what the contents need. Lowering is safe at any commit of a
/// writer with the setting off: it claimed the namespace first, and its
/// claim's stall repair published every body a body-acknowledging writer
/// left without a pointer (a body above the claim's base makes the claim
/// lose its create until the repair ran), and it never owes a pointer itself.
/// `NAMIDB_STORAGE_FORMAT_RELAX=0` keeps the raise.
pub fn apply_commit_ack_format(next: &mut Manifest) {
    if crate::commit_ack::body_ack_enabled() {
        next.require_format(BODY_ACK_COMMIT_FORMAT);
        return;
    }
    if !relax_enabled() {
        return;
    }
    let Some(stamp) = next.storage_format.as_ref() else {
        return;
    };
    if stamp.min_reader_version != BODY_ACK_COMMIT_FORMAT
        || stamp.min_writer_version != BODY_ACK_COMMIT_FORMAT
        || stamp.version != BODY_ACK_COMMIT_FORMAT
    {
        return;
    }
    restamp_from_contents(next);
}

/// Whether any SST of `manifest` still carries a relationship-index or
/// parallel-relationship multiplicity sidecar (format-3 data that can outlive
/// its feature's entry in the manifest).
fn has_format3_sidecars(manifest: &Manifest) -> bool {
    manifest.ssts.iter().any(|sst| {
        sst.equality_property_indices.iter().any(|index| {
            crate::rel_index::is_descriptor_property(&index.property)
                // 3.6 c-edges: parallel-relationship multiplicity sidecars.
                || crate::parallel_meta::is_descriptor_property(&index.property)
        })
    })
}

/// Raise `manifest`'s stamp to the feature format its contents need, so a
/// release that cannot serve them refuses the namespace instead of reading
/// it wrongly. Readers and writers alike: an older writer would drop the
/// fields it does not know when it rewrites the manifest.
pub fn stamp_feature_formats(manifest: &mut Manifest) {
    let required = required_feature_format(manifest);
    if required == 0 {
        return;
    }
    let stamp = manifest
        .storage_format
        .get_or_insert_with(StorageFormat::current);
    stamp.version = stamp.version.max(required);
    stamp.min_reader_version = stamp.min_reader_version.max(required);
    stamp.min_writer_version = stamp.min_writer_version.max(required);
}

/// `NAMIDB_STORAGE_FORMAT_RELAX` (default on): `0` keeps a format-3 raise
/// after the last feature that needed it is gone (3.6.0 before this switch).
pub const STORAGE_FORMAT_RELAX_ENV: &str = "NAMIDB_STORAGE_FORMAT_RELAX";

fn relax_enabled() -> bool {
    !crate::background::env_flag_off(STORAGE_FORMAT_RELAX_ENV)
}

/// The commit that drops a language-analyzer full-text index
/// ([`crate::WriterSession::drop_text_index`]): lower a format-3 stamp back
/// to the base format when nothing left in `next` needs format 3. The
/// index's descriptor, build states, Search-LSM generations and `.ft` SSTs
/// leave the manifest in that same commit, so nothing a 3.5.x reader would
/// mis-serve is left, and a rollback to 3.5.x can serve the namespace again.
/// Kept: a stamp above format 3 (a newer writer's requirement this build
/// cannot judge), any remaining format-3 feature
/// ([`required_feature_format`]), and relationship-index sidecars still in
/// SSTs after their index was dropped (they stay until compaction rewrites
/// those SSTs; a 3.5.x compaction must not see them). Only this commit
/// lowers a stamp: a raise for any other reason is never undone.
pub fn relax_after_language_index_drop(next: &mut Manifest) {
    if !relax_enabled() || required_feature_format(next) != 0 {
        return;
    }
    let Some(stamp) = next.storage_format.as_ref() else {
        return;
    };
    if stamp.min_reader_version != TEXT_LANGUAGE_ANALYZER_FORMAT
        || stamp.min_writer_version != TEXT_LANGUAGE_ANALYZER_FORMAT
        || stamp.version != TEXT_LANGUAGE_ANALYZER_FORMAT
    {
        return;
    }
    if has_format3_sidecars(next) {
        return;
    }
    next.storage_format = Some(StorageFormat::current());
}

/// Refuse to write a manifest whose stamp does not cover its contents: a
/// commit path that skipped [`stamp_feature_formats`] would publish data an
/// older release reads wrongly.
pub fn ensure_feature_formats_stamped(manifest: &Manifest) -> Result<()> {
    let required = required_feature_format(manifest);
    if required == 0 {
        return Ok(());
    }
    let covered = manifest.storage_format.as_ref().is_some_and(|stamp| {
        stamp.min_reader_version >= required && stamp.min_writer_version >= required
    });
    if covered {
        Ok(())
    } else {
        Err(Error::invariant(format!(
            "manifest v{} needs storage format {required} but its stamp does not require it",
            manifest.version
        )))
    }
}

/// What a writer does when the namespace it opens holds older-format data
/// that its first write would make unreadable to the release that wrote it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FormatUpgrade {
    /// Open it; new writes use the current format. The behaviour of
    /// [`crate::WriterSession::open`].
    #[default]
    Allow,
    /// Fail with [`Error::StorageFormatUpgradeRequired`] before claiming the
    /// namespace, leaving it untouched.
    Refuse,
}

/// Layout of one node SST, as its Parquet footer records it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NodeSstLayout {
    pub id: Uuid,
    /// Object path relative to the namespace prefix.
    pub path: String,
    pub level: u32,
    pub scope: String,
    pub row_count: u64,
    pub size_bytes: u64,
    /// `true` for the 2.x layout (no `__binary_props` column).
    pub legacy: bool,
    /// Format of the SST's node-property pages (`None`: it has none): 1, or
    /// 2 with key columns (3.7).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub property_pages_version: Option<u16>,
    /// The flush or compaction that wrote it left the property pages out
    /// because a row holds a value an earlier release acknowledged that the
    /// pages cannot store (see
    /// [`crate::manifest::node_property_pages_refused`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub property_pages_refused: bool,
}

impl NodeSstLayout {
    /// Whether `namidb migrate` rewrites this SST: the 2.x layout, no
    /// property pages, or property pages in a format other than the one this
    /// process writes (`NAMIDB_NODE_KEY_COLUMNS`), in either direction. An
    /// SST written without pages because a row holds a value the pages cannot
    /// store is in the current layout: a rewrite would leave the pages out
    /// again, so `namidb migrate` would never finish.
    pub fn needs_rewrite(&self) -> bool {
        if self.property_pages_refused && !self.legacy {
            return false;
        }
        self.legacy
            || self.property_pages_version
                != Some(crate::sst::nodes::property_pages::node_property_pages_write_version())
    }
}

/// What [`inspect_storage_format`] found in one manifest version.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FormatInspection {
    pub manifest_version: u64,
    /// The manifest's stamp; `None` when an older release committed it.
    pub stamp: Option<StorageFormat>,
    /// Every node SST the manifest references.
    pub node_ssts: Vec<NodeSstLayout>,
    /// WAL segments the manifest references that a 2.x reader can decode.
    pub legacy_wal_segments: usize,
    /// WAL segments the manifest references that need a 3.x reader.
    pub current_wal_segments: usize,
}

impl FormatInspection {
    /// Node SSTs still in the 2.x layout.
    pub fn legacy_node_ssts(&self) -> impl Iterator<Item = &NodeSstLayout> {
        self.node_ssts.iter().filter(|sst| sst.legacy)
    }

    /// Node SSTs `namidb migrate` rewrites ([`NodeSstLayout::needs_rewrite`]).
    pub fn rewrite_node_ssts(&self) -> impl Iterator<Item = &NodeSstLayout> {
        self.node_ssts.iter().filter(|sst| sst.needs_rewrite())
    }

    /// The oldest format that can read the data: the stamp's
    /// `min_reader_version`, or for an unstamped manifest the format inferred
    /// from its SSTs and WAL (`0` for a namespace with neither).
    pub fn effective_format(&self) -> u32 {
        if let Some(stamp) = &self.stamp {
            return stamp.min_reader_version;
        }
        infer_from_counts(
            self.node_ssts.iter().any(|sst| !sst.legacy) || self.current_wal_segments > 0,
            !self.node_ssts.is_empty() || self.legacy_wal_segments > 0,
        )
    }
}

fn infer_from_counts(any_current: bool, any_data: bool) -> u32 {
    if any_current {
        MIN_READER_FOR_WRITES
    } else if any_data {
        LEGACY_STORAGE_FORMAT_VERSION
    } else {
        0
    }
}

/// Whether the node SST at `desc` uses the 2.x layout. Reads only the
/// Parquet footer.
pub async fn node_sst_is_legacy(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    desc: &crate::manifest::SstDescriptor,
) -> Result<bool> {
    let path = Path::from(format!(
        "{}/{}",
        paths.namespace_prefix().as_ref(),
        desc.path
    ));
    let metadata =
        crate::sst::nodes::load_node_sst_metadata_async(store.clone(), path, desc.size_bytes)
            .await?;
    let schema = metadata.file_metadata().schema_descr();
    Ok(!schema
        .root_schema()
        .get_fields()
        .iter()
        .any(|field| field.name() == crate::sst::nodes::BINARY_PROPS))
}

/// WAL format version of the segment at `path` (a full object path, as a
/// [`crate::manifest::WalSegmentDescriptor`] records it), from its six-byte
/// header.
async fn wal_segment_version(store: &Arc<dyn ObjectStore>, path: &str) -> Result<u16> {
    let path = Path::from(path);
    let header = store.get_range(&path, 0..6).await?;
    crate::wal::header_format_version(&header).ok_or_else(|| Error::Corrupted {
        path: path.as_ref().to_string(),
        detail: "WAL segment header is not readable".into(),
    })
}

/// WAL segments from the version that started binary node payloads (3.1)
/// cannot be read by 2.x.
const FIRST_CURRENT_WAL_VERSION: u16 = 2;

/// Inspect every node SST footer and WAL header the manifest references.
pub async fn inspect_storage_format(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    manifest: &Manifest,
) -> Result<FormatInspection> {
    let mut node_ssts = Vec::new();
    for desc in manifest.ssts.iter().filter(|d| d.kind == SstKind::Nodes) {
        node_ssts.push(NodeSstLayout {
            id: desc.id,
            path: desc.path.clone(),
            level: desc.level.as_u32(),
            scope: desc.scope.clone(),
            row_count: desc.row_count,
            size_bytes: desc.size_bytes,
            legacy: node_sst_is_legacy(store, paths, desc).await?,
            property_pages_version: crate::manifest::node_property_pages_sidecar(desc)
                .filter(|pages| pages.is_bound_to(desc))
                .map(|pages| pages.format_version),
            property_pages_refused: crate::manifest::node_property_pages_refused(desc).is_some(),
        });
    }
    let mut legacy_wal_segments = 0;
    let mut current_wal_segments = 0;
    for segment in &manifest.wal_segments {
        if wal_segment_version(store, &segment.path).await? >= FIRST_CURRENT_WAL_VERSION {
            current_wal_segments += 1;
        } else {
            legacy_wal_segments += 1;
        }
    }
    Ok(FormatInspection {
        manifest_version: manifest.version,
        stamp: manifest.storage_format.clone(),
        node_ssts,
        legacy_wal_segments,
        current_wal_segments,
    })
}

/// The format of an unstamped manifest's data, reading as little as it can:
/// it stops at the first WAL segment or node SST that needs a 3.x reader.
/// Newer node SSTs sit in the shallower levels, so those are probed first.
pub async fn infer_unstamped_format(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    manifest: &Manifest,
) -> Result<u32> {
    for segment in &manifest.wal_segments {
        if wal_segment_version(store, &segment.path).await? >= FIRST_CURRENT_WAL_VERSION {
            return Ok(MIN_READER_FOR_WRITES);
        }
    }
    let mut nodes: Vec<_> = manifest
        .ssts
        .iter()
        .filter(|d| d.kind == SstKind::Nodes)
        .collect();
    nodes.sort_by_key(|d| (d.level, std::cmp::Reverse(d.max_lsn)));
    for desc in &nodes {
        if !node_sst_is_legacy(store, paths, desc).await? {
            return Ok(MIN_READER_FOR_WRITES);
        }
    }
    Ok(infer_from_counts(
        false,
        !manifest.ssts.is_empty() || !manifest.wal_segments.is_empty(),
    ))
}

/// Apply `policy` to the namespace a writer is about to claim. With
/// [`FormatUpgrade::Refuse`], a manifest whose data a 2.x reader can still
/// read fails with [`Error::StorageFormatUpgradeRequired`].
pub async fn check_upgrade(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    manifest: &Manifest,
    policy: FormatUpgrade,
) -> Result<()> {
    ensure_writable(manifest)?;
    if policy == FormatUpgrade::Allow {
        return Ok(());
    }
    let effective = match &manifest.storage_format {
        Some(stamp) => stamp.min_reader_version,
        None => infer_unstamped_format(store, paths, manifest).await?,
    };
    if effective != 0 && effective < MIN_READER_FOR_WRITES {
        return Err(Error::StorageFormatUpgradeRequired {
            found: effective,
            // What a write stores: format 2 until a format-3 feature is used.
            current: MIN_READER_FOR_WRITES,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamped(min_reader: u32, min_writer: u32) -> Manifest {
        let mut m = Manifest::empty(crate::fence::Epoch::ZERO, Uuid::nil());
        m.storage_format = Some(StorageFormat {
            version: min_reader.max(min_writer),
            min_reader_version: min_reader,
            min_writer_version: min_writer,
            written_by: "namidb 9.0.0".into(),
        });
        m
    }

    /// 3.8 W10: with the body acknowledgement off (the default), the next
    /// version of an exact format-5 stamp needs only what its contents
    /// need; any other stamp (a newer release's) is kept.
    #[test]
    fn a_body_ack_stamp_is_lowered_when_the_setting_is_off() {
        if crate::commit_ack::body_ack_enabled() {
            return;
        }
        let next =
            stamped(BODY_ACK_COMMIT_FORMAT, BODY_ACK_COMMIT_FORMAT).next_version(Uuid::nil());
        let stamp = next.storage_format.unwrap();
        assert_eq!(stamp.min_reader_version, MIN_READER_FOR_WRITES);
        assert_eq!(stamp.min_writer_version, MIN_WRITER_FOR_WRITES);
        let newer = stamped(BODY_ACK_COMMIT_FORMAT + 1, BODY_ACK_COMMIT_FORMAT + 1)
            .next_version(Uuid::nil());
        assert_eq!(
            newer.storage_format.unwrap().min_reader_version,
            BODY_ACK_COMMIT_FORMAT + 1
        );
        let mixed =
            stamped(BODY_ACK_COMMIT_FORMAT, NODE_KEY_COLUMNS_FORMAT).next_version(Uuid::nil());
        assert_eq!(
            mixed.storage_format.unwrap().min_reader_version,
            BODY_ACK_COMMIT_FORMAT
        );
    }

    #[test]
    fn new_manifests_carry_the_current_stamp() {
        let m = Manifest::empty(crate::fence::Epoch::ZERO, Uuid::nil());
        assert_eq!(m.storage_format, Some(StorageFormat::current()));
        let next = m.next_version(Uuid::nil());
        assert_eq!(next.storage_format, Some(StorageFormat::current()));
    }

    #[test]
    fn successor_keeps_a_newer_writers_requirements() {
        let prev = stamped(NEWEST_STORAGE_FORMAT_VERSION + 1, STORAGE_FORMAT_VERSION);
        let next = prev.next_version(Uuid::nil());
        let stamp = next.storage_format.unwrap();
        // The data is in the format its readers need.
        assert_eq!(stamp.version, NEWEST_STORAGE_FORMAT_VERSION + 1);
        assert_eq!(stamp.min_reader_version, NEWEST_STORAGE_FORMAT_VERSION + 1);
        assert_eq!(stamp.min_writer_version, STORAGE_FORMAT_VERSION);
    }

    #[test]
    fn newer_reader_requirement_is_refused() {
        let err = ensure_readable(&stamped(
            NEWEST_STORAGE_FORMAT_VERSION + 1,
            NEWEST_STORAGE_FORMAT_VERSION + 1,
        ))
        .unwrap_err();
        let text = err.to_string();
        assert!(matches!(
            err,
            Error::NewerStorageFormat { access: "read", .. }
        ));
        assert!(text.contains("namidb 9.0.0"), "{text}");
        assert!(text.contains("upgrade"), "{text}");
    }

    #[test]
    fn newer_writer_requirement_allows_reads_only() {
        let m = stamped(STORAGE_FORMAT_VERSION, NEWEST_STORAGE_FORMAT_VERSION + 1);
        ensure_readable(&m).unwrap();
        assert!(matches!(
            ensure_writable(&m),
            Err(Error::NewerStorageFormat {
                access: "write",
                ..
            })
        ));
    }

    #[test]
    fn unstamped_manifests_pass_the_stamp_checks() {
        let mut m = Manifest::empty(crate::fence::Epoch::ZERO, Uuid::nil());
        m.storage_format = None;
        ensure_writable(&m).unwrap();
    }

    // ── Sessions over 2.x-layout data ───────────────────────────────────

    use std::collections::BTreeMap;

    use namidb_core::{NamespaceId, NodeId, Value};
    use object_store::memory::InMemory;

    use crate::fence::WriterFence;
    use crate::flush::NodeWriteRecord;
    use crate::ingest::WriterSession;
    use crate::manifest::ManifestStore;
    use crate::sst::nodes::LegacyNodeLayout;

    fn ns(name: &str) -> (Arc<dyn ObjectStore>, NamespacePaths) {
        (
            Arc::new(InMemory::new()),
            NamespacePaths::new("t", NamespaceId::new(name).unwrap()),
        )
    }

    fn embedding(seed: u64) -> Value {
        // Whole numbers survive the JSON layout bit for bit.
        Value::List(
            (0..32)
                .map(|j| Value::F64((seed * 100 + j) as f64))
                .collect(),
        )
    }

    fn doc(i: u64) -> NodeWriteRecord {
        NodeWriteRecord {
            properties: BTreeMap::from([
                ("name".to_string(), Value::Str(format!("doc{i}"))),
                ("n".to_string(), Value::I64(i as i64)),
                ("embedding".to_string(), embedding(i)),
            ]),
            schema_version: 0,
            labels: Vec::new(),
        }
    }

    /// Write `batches` flushed batches of `per` docs each, then commit a
    /// manifest without a stamp, the way NamiDB 3.3.1 and older left it.
    async fn write_store(
        store: &Arc<dyn ObjectStore>,
        paths: &NamespacePaths,
        legacy: bool,
        batches: u64,
        per: u64,
    ) -> Vec<NodeId> {
        let mut ids = Vec::new();
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        for b in 0..batches {
            // An older release wrote these: no key columns either way.
            let _pages = crate::sst::nodes::Format1Pages::on();
            let _layout = legacy.then(LegacyNodeLayout::on);
            for i in 0..per {
                let id = NodeId::new();
                session.upsert_node("Doc", id, &doc(b * per + i)).unwrap();
                ids.push(id);
            }
            session.commit_batch().await.unwrap();
            let schema = session.snapshot().manifest().manifest.schema.clone();
            session.flush(schema).await.unwrap();
        }
        drop(session);
        unstamp(store, paths).await;
        ids
    }

    async fn unstamp(store: &Arc<dyn ObjectStore>, paths: &NamespacePaths) {
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.load_current().await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);
        let mut next = base.manifest.next_version(Uuid::now_v7());
        next.storage_format = None;
        ms.commit(&fence, &base, next).await.unwrap();
    }

    async fn stamp_with(
        store: &Arc<dyn ObjectStore>,
        paths: &NamespacePaths,
        stamp: StorageFormat,
    ) {
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.load_current().await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);
        let mut next = base.manifest.next_version(Uuid::now_v7());
        next.storage_format = Some(stamp);
        ms.commit(&fence, &base, next).await.unwrap();
    }

    async fn current(store: &Arc<dyn ObjectStore>, paths: &NamespacePaths) -> Manifest {
        // Read the body directly: `load_current` refuses newer formats.
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let mut version = 0;
        while store
            .head(&paths.pointer_version(version + 1))
            .await
            .is_ok()
        {
            version += 1;
        }
        let body = store
            .get(&paths.manifest_version(version))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let _ = ms;
        serde_json::from_slice(&body).unwrap()
    }

    async fn docs(session: &WriterSession) -> Vec<(NodeId, BTreeMap<String, Value>)> {
        let mut rows: Vec<_> = session
            .snapshot()
            .scan_label("Doc")
            .await
            .unwrap()
            .into_iter()
            .map(|view| (view.id, BTreeMap::from(view.properties)))
            .collect();
        rows.sort_by_key(|(id, _)| *id);
        rows
    }

    /// Rewriting the key columns away lowers a 4/4/4 stamp, but never below
    /// format 3 while relationship-index sidecars outlive their index (a
    /// 3.5.x compaction must not see them).
    #[tokio::test]
    async fn key_columns_gone_keep_format_3_for_leftover_rel_sidecars() {
        let (store, paths) = ns("kc-relax-sidecars");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        session.upsert_node("Doc", NodeId::new(), &doc(1)).unwrap();
        session.commit_batch().await.unwrap();
        let schema = session.snapshot().manifest().manifest.schema.clone();
        // Key columns are on by default.
        session.flush(schema).await.unwrap();
        drop(session);
        let with_columns = current(&store, &paths).await;
        assert!(has_node_key_columns(&with_columns));
        let stamp = with_columns.storage_format.clone().unwrap();
        assert_eq!(
            (
                stamp.version,
                stamp.min_reader_version,
                stamp.min_writer_version
            ),
            (4, 4, 4)
        );
        // As if every SST were rewritten without key columns.
        let mut gone = with_columns.clone();
        for sst in &mut gone.ssts {
            if let Some(pages) = sst
                .node_locator
                .as_mut()
                .and_then(|locator| locator.property_pages.as_mut())
            {
                pages.format_version =
                    crate::sst::nodes::property_pages::NODE_PROPERTY_PAGES_FORMAT_VERSION;
            }
        }
        assert!(!has_node_key_columns(&gone));
        let mut plain = gone.clone();
        relax_after_key_columns_gone(&mut plain);
        assert_eq!(plain.storage_format.as_ref().unwrap().min_reader_version, 2);
        assert_eq!(plain.storage_format.as_ref().unwrap().min_writer_version, 2);

        // A relationship-index sidecar left behind by a dropped index.
        let sidecar: crate::manifest::EqualityIndexDescriptor =
            serde_json::from_value(serde_json::json!({
                "property": crate::rel_index::descriptor_property("w"),
                "path": "sst/level0/x.eqidx",
                "size_bytes": 1,
                "distinct_values": 1,
            }))
            .unwrap();
        let mut with_sidecar = gone.clone();
        with_sidecar.ssts[0].equality_property_indices.push(sidecar);
        assert_eq!(required_feature_format(&with_sidecar), 0);
        relax_after_key_columns_gone(&mut with_sidecar);
        let stamp = with_sidecar.storage_format.clone().unwrap();
        assert_eq!(
            (
                stamp.version,
                stamp.min_reader_version,
                stamp.min_writer_version
            ),
            (3, 3, 3)
        );
        // 3.6.x (format 3) opens it; 3.5.x (format 2) still refuses it.
        ensure_writable_by(&with_sidecar, 3).unwrap();
        assert!(ensure_readable_by(&with_sidecar, 2).is_err());
    }

    #[tokio::test]
    async fn a_2x_namespace_is_not_upgraded_without_opt_in() {
        let (store, paths) = ns("legacy-open");
        write_store(&store, &paths, true, 2, 20).await;
        let before = current(&store, &paths).await;
        assert_eq!(before.storage_format, None);
        assert_eq!(
            infer_unstamped_format(&store, &paths, &before)
                .await
                .unwrap(),
            LEGACY_STORAGE_FORMAT_VERSION
        );

        let Err(err) = WriterSession::open_with_options(
            store.clone(),
            paths.clone(),
            crate::ingest::SessionCaches::shared(),
            FormatUpgrade::Refuse,
        )
        .await
        else {
            panic!("a 2.x namespace must not open for writing without opt-in");
        };
        assert!(
            matches!(
                err,
                Error::StorageFormatUpgradeRequired {
                    found: 1,
                    current: 2
                }
            ),
            "{err}"
        );
        assert!(err.to_string().contains("upgrade=True"), "{err}");
        // Nothing was claimed or committed.
        assert_eq!(current(&store, &paths).await, before);

        // Read-only access needs no opt-in.
        crate::reader::ReaderSession::open(store.clone(), paths.clone(), None)
            .await
            .unwrap();

        let session = WriterSession::open_with_options(
            store.clone(),
            paths.clone(),
            crate::ingest::SessionCaches::shared(),
            FormatUpgrade::Allow,
        )
        .await
        .unwrap();
        assert_eq!(docs(&session).await.len(), 40);
        drop(session);
        let after = current(&store, &paths).await;
        assert_eq!(after.storage_format, Some(StorageFormat::current()));
        // Claiming stamped the manifest; it did not rewrite any SST.
        assert_eq!(after.ssts, before.ssts);
    }

    #[tokio::test]
    async fn a_3x_namespace_without_a_stamp_opens_without_opt_in() {
        let (store, paths) = ns("current-open");
        write_store(&store, &paths, false, 1, 10).await;
        let manifest = current(&store, &paths).await;
        assert_eq!(manifest.storage_format, None);
        assert_eq!(
            infer_unstamped_format(&store, &paths, &manifest)
                .await
                .unwrap(),
            MIN_READER_FOR_WRITES
        );
        WriterSession::open_with_options(
            store.clone(),
            paths.clone(),
            crate::ingest::SessionCaches::shared(),
            FormatUpgrade::Refuse,
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn an_unflushed_3x_namespace_is_inferred_from_its_wal() {
        let (store, paths) = ns("wal-only");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        session.upsert_node("Doc", NodeId::new(), &doc(1)).unwrap();
        session.commit_batch().await.unwrap();
        drop(session);
        unstamp(&store, &paths).await;
        let manifest = current(&store, &paths).await;
        assert!(manifest.ssts.is_empty());
        assert_eq!(manifest.wal_segments.len(), 1);
        let inspection = inspect_storage_format(&store, &paths, &manifest)
            .await
            .unwrap();
        assert_eq!(inspection.current_wal_segments, 1);
        assert_eq!(inspection.effective_format(), MIN_READER_FOR_WRITES);
        assert_eq!(
            infer_unstamped_format(&store, &paths, &manifest)
                .await
                .unwrap(),
            MIN_READER_FOR_WRITES
        );
        WriterSession::open_with_options(
            store.clone(),
            paths.clone(),
            crate::ingest::SessionCaches::shared(),
            FormatUpgrade::Refuse,
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn a_namespace_from_a_newer_format_is_refused() {
        let (store, paths) = ns("newer-format");
        write_store(&store, &paths, false, 1, 5).await;
        stamp_with(
            &store,
            &paths,
            StorageFormat {
                version: NEWEST_STORAGE_FORMAT_VERSION + 1,
                min_reader_version: NEWEST_STORAGE_FORMAT_VERSION + 1,
                min_writer_version: NEWEST_STORAGE_FORMAT_VERSION + 1,
                written_by: "namidb 9.0.0".into(),
            },
        )
        .await;
        let before = current(&store, &paths).await;
        let err = WriterSession::open(store.clone(), paths.clone())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(err, Error::NewerStorageFormat { access: "read", .. }),
            "{err}"
        );
        let err = crate::reader::ReaderSession::open(store.clone(), paths.clone(), None)
            .await
            .err()
            .unwrap();
        assert!(matches!(err, Error::NewerStorageFormat { .. }), "{err}");
        // Not claimed, not rewritten: the newer release's stamp survives.
        assert_eq!(current(&store, &paths).await, before);
    }

    #[tokio::test]
    async fn a_newer_writer_format_still_opens_read_only() {
        let (store, paths) = ns("newer-writer");
        write_store(&store, &paths, false, 1, 5).await;
        stamp_with(
            &store,
            &paths,
            StorageFormat {
                version: NEWEST_STORAGE_FORMAT_VERSION + 1,
                min_reader_version: STORAGE_FORMAT_VERSION,
                min_writer_version: NEWEST_STORAGE_FORMAT_VERSION + 1,
                written_by: "namidb 9.0.0".into(),
            },
        )
        .await;
        let before = current(&store, &paths).await;
        let err = WriterSession::open(store.clone(), paths.clone())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(
                err,
                Error::NewerStorageFormat {
                    access: "write",
                    ..
                }
            ),
            "{err}"
        );
        assert_eq!(current(&store, &paths).await, before);
        let reader = crate::reader::ReaderSession::open(store.clone(), paths.clone(), None)
            .await
            .unwrap();
        let snapshot = reader.snapshot();
        assert_eq!(snapshot.borrow().scan_label("Doc").await.unwrap().len(), 5);
    }

    #[tokio::test]
    async fn layout_migration_rewrites_2x_ssts_and_keeps_every_row() {
        let (store, paths) = ns("migrate");
        write_store(&store, &paths, true, 3, 25).await;
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let before_rows = docs(&session).await;
        assert_eq!(before_rows.len(), 75);
        let before = session.snapshot().manifest().manifest.clone();
        let legacy = session.compaction_basis().legacy_node_ssts().await.unwrap();
        assert_eq!(legacy.len(), 3);

        // A rewrite that is prepared but never installed (a crash before
        // its commit) changes nothing; the migration simply resumes.
        let (_abandoned, _) = session
            .compaction_basis()
            .prepare_node_layout_migration(legacy[0].id)
            .await
            .unwrap();
        assert_eq!(session.snapshot().manifest().manifest.ssts, before.ssts);

        for sst in &legacy {
            let (prepared, migration) = session
                .compaction_basis()
                .prepare_node_layout_migration(sst.id)
                .await
                .unwrap();
            assert_eq!(migration.rows, sst.row_count);
            assert_eq!(migration.level, sst.level);
            session.install_prepared_compaction(prepared).await.unwrap();
            assert_eq!(docs(&session).await, before_rows);
        }
        assert!(session
            .compaction_basis()
            .legacy_node_ssts()
            .await
            .unwrap()
            .is_empty());
        let after = session.snapshot().manifest().manifest.clone();
        let levels = |m: &Manifest| {
            let mut levels: Vec<_> = m
                .ssts
                .iter()
                .filter(|d| d.kind == SstKind::Nodes)
                .map(|d| (d.level, d.min_key, d.max_key, d.max_lsn, d.row_count))
                .collect();
            levels.sort();
            levels
        };
        assert_eq!(levels(&after), levels(&before));
        drop(session);

        // A fresh session reads the same rows from the rewritten SSTs.
        let session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        assert_eq!(docs(&session).await, before_rows);
        let inspection =
            inspect_storage_format(&store, &paths, &session.snapshot().manifest().manifest)
                .await
                .unwrap();
        assert_eq!(inspection.legacy_node_ssts().count(), 0);
        // 3.7: the rewritten SSTs carry key columns, which need format 4.
        assert_eq!(inspection.rewrite_node_ssts().count(), 0);
        assert_eq!(inspection.effective_format(), NODE_KEY_COLUMNS_FORMAT);
    }

    /// A 2.x tombstone SST above older live rows keeps shadowing them after
    /// its rewrite, and writes flushed between prepare and install survive
    /// the install.
    #[tokio::test]
    async fn layout_migration_keeps_tombstones_and_concurrent_flushes() {
        let (store, paths) = ns("migrate-tombstones");
        let ids = write_store(&store, &paths, true, 2, 10).await;
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        {
            // A third 2.x SST holding only tombstones for five live rows.
            let _layout = LegacyNodeLayout::on();
            for id in &ids[..5] {
                session.tombstone_node("Doc", *id).unwrap();
            }
            session.commit_batch().await.unwrap();
            let schema = session.snapshot().manifest().manifest.schema.clone();
            session.flush(schema).await.unwrap();
        }
        let expected = docs(&session).await;
        assert_eq!(expected.len(), 15);
        let legacy = session.compaction_basis().legacy_node_ssts().await.unwrap();
        assert_eq!(legacy.len(), 3);

        for sst in &legacy {
            let (prepared, _) = session
                .compaction_basis()
                .prepare_node_layout_migration(sst.id)
                .await
                .unwrap();
            // A write lands and flushes while the rewrite waits to install.
            session
                .upsert_node("Doc", NodeId::new(), &doc(1000))
                .unwrap();
            session.commit_batch().await.unwrap();
            let schema = session.snapshot().manifest().manifest.schema.clone();
            session.flush(schema).await.unwrap();
            session.install_prepared_compaction(prepared).await.unwrap();
        }
        assert!(session
            .compaction_basis()
            .legacy_node_ssts()
            .await
            .unwrap()
            .is_empty());
        let after = docs(&session).await;
        assert_eq!(after.len(), 15 + legacy.len());
        let old: Vec<_> = after
            .iter()
            .filter(|(_, props)| props.get("n") != Some(&Value::I64(1000)))
            .cloned()
            .collect();
        assert_eq!(old, expected);
        for id in &ids[..5] {
            assert!(after.iter().all(|(row, _)| row != id), "tombstone lost");
        }
        drop(session);
        let session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        assert_eq!(docs(&session).await, after);
    }

    #[tokio::test]
    async fn a_migration_step_whose_sst_was_compacted_away_is_refused() {
        let (store, paths) = ns("migrate-race");
        write_store(&store, &paths, true, 2, 10).await;
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let legacy = session.compaction_basis().legacy_node_ssts().await.unwrap();
        let (prepared, _) = session
            .compaction_basis()
            .prepare_node_layout_migration(legacy[0].id)
            .await
            .unwrap();
        // Rewrite the same SST first, then try to install the stale step.
        let (first, _) = session
            .compaction_basis()
            .prepare_node_layout_migration(legacy[0].id)
            .await
            .unwrap();
        session.install_prepared_compaction(first).await.unwrap();
        let err = session
            .install_prepared_compaction(prepared)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err}");
        let err = session
            .compaction_basis()
            .prepare_node_layout_migration(legacy[0].id)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err}");
    }

    #[test]
    fn stamp_round_trips_and_old_manifests_load_without_it() {
        let m = stamped(2, 2);
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains("\"storage_format\""), "{json}");
        let back: Manifest = serde_json::from_str(&json).unwrap();
        assert_eq!(back, m);

        let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
        value.as_object_mut().unwrap().remove("storage_format");
        let old: Manifest = serde_json::from_value(value).unwrap();
        assert_eq!(old.storage_format, None);
    }
}
