//! Node SST writer and reader (Parquet body).
//!
//! Defined by [RFC-002](../../../../docs/rfc/002-sst-format.md) §2.
//!
//! The writer takes a stream of `RecordBatch`es matching the canonical
//! node-SST schema and emits a Parquet body through a disk-backed spool; the
//! caller is responsible for PUTting the body to object_store and for
//! committing the resulting `NodeSstStats` to a new manifest version.
//!
//! ## Schema
//!
//! For a `LabelDef` with declared properties `p_1: T_1, …, p_k: T_k`:
//!
//! | Column | Arrow type | Nullable |
//! |---------------------|------------------------|----------|
//! | `node_id` | `FixedSizeBinary(16)` | no |
//! | `tombstone` | `Boolean` | no |
//! | `lsn` | `UInt64` | no |
//! | `prop_<p_i>` | `<T_i>` | per def |
//! | `__overflow_json` | `Utf8` | yes |
//! | `__schema_version` | `UInt64` | no |
//! | `__binary_props` | `Binary` | yes |
//!
//! `__binary_props` holds the numeric arrays and byte strings that would
//! otherwise ride in the overflow JSON as text (embeddings above all), as one
//! canonical `Value::Map` per row. SSTs written before 3.0 lack the column
//! and keep those values in `__overflow_json`; readers accept both layouts.
//!
//! The writer enforces:
//!
//! - Row order: `node_id` strictly ascending.
//! - All non-nullable columns have non-null values.
//! - The batch's schema is exactly the canonical schema built from `LabelDef`.

pub mod key_columns;
pub mod property_pages;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::File;
use std::io::Write;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{
    Array, BinaryArray, BooleanArray, Date32Array, FixedSizeBinaryArray, Float32Array,
    Float64Array, Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
    TimestampMicrosecondArray, UInt64Array,
};
use arrow_schema::{
    ArrowError, DataType as ArrowDataType, Field, Schema as ArrowSchema, SchemaRef,
};
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use memmap2::MmapOptions;
use object_store::path::Path as ObjectPath;
use object_store::ObjectStore;
use parquet::arrow::arrow_reader::{
    ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder, RowFilter, RowSelection, RowSelector,
};
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::arrow::{ArrowWriter, ParquetRecordBatchStreamBuilder, ProjectionMask};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::errors::ParquetError;
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::file::statistics::Statistics as ParquetStatistics;

use namidb_core::{DataType, LabelDef, PropertyDef, Value};

use crate::error::{Error, Result};
use crate::range_cache::PinnedObjectRangeSource;
use crate::sst::bloom::{BloomFilter, DEFAULT_BITS_PER_KEY};
use crate::sst::hll::{hash_bytes, Hll, DEFAULT_PRECISION as HLL_PRECISION};
use crate::sst::predicates::{eval_row_group, RowGroupVerdict, ScanPredicate};
use crate::sst::stats::{HllSketchBytes, PropertyColumnStats, StatScalar};

/// Canonical column names.
pub const COL_NODE_ID: &str = "node_id";
pub const COL_TOMBSTONE: &str = "tombstone";
pub const COL_LSN: &str = "lsn";
/// Always-present column for properties the schema did not declare.
pub const OVERFLOW_JSON: &str = "__overflow_json";
/// Always-present column carrying the schema version this row was written under.
pub const SCHEMA_VERSION: &str = "__schema_version";
/// Always-present column carrying the node's label set as a `List<UInt32>` of
/// [`LabelId`](namidb_core::LabelId) values (multi-label nodes). Legacy
/// single-label SSTs predate this column; [`NodeSstReader::open`] tolerates its
/// absence and the read path then derives the label set from the SST scope.
pub const COL_LABELS: &str = "__labels";
/// Trailing column carrying vector-like ad-hoc properties in binary. Absent in
/// SSTs written before 3.0.
pub const BINARY_PROPS: &str = "__binary_props";
/// Footer key listing, as a JSON array, every property name that appears in
/// [`BINARY_PROPS`] anywhere in the SST. A projection that names none of them
/// never reads the column.
const BINARY_PROPS_KEYS_METADATA: &str = "namidb.binary_props";

/// Tuning knobs for `NodeSstWriter`.
#[derive(Debug, Clone)]
pub struct NodeSstWriterOptions {
    pub compression: Compression,
    pub row_group_target_rows: usize,
    /// Close the open row group once its encoded size reaches this many
    /// bytes, whatever its row count (`0` = rows only). See
    /// [`node_sst_row_group_max_bytes`].
    pub row_group_max_bytes: usize,
    pub data_page_size: usize,
    pub write_batch_size: usize,
    pub bits_per_key: u8,
    pub expected_keys: u64,
    pub schema_version: u64,
}

/// Row-group row target for node SST writers. Reads
/// `NAMIDB_NODE_SST_ROW_GROUP_ROWS`; falls back to 128 Ki rows. Small
/// values force multi-row-group SSTs — used by row-group-pruning tests
/// so they don't have to write 128 k+ rows per fixture.
pub fn node_sst_row_group_target_rows() -> usize {
    std::env::var("NAMIDB_NODE_SST_ROW_GROUP_ROWS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(128 * 1024)
}

/// Default byte bound of an open node row group.
pub const DEFAULT_NODE_SST_ROW_GROUP_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Byte bound of an open node row group: `NAMIDB_NODE_SST_ROW_GROUP_MAX_BYTES`,
/// default [`DEFAULT_NODE_SST_ROW_GROUP_MAX_BYTES`]; `0` closes row groups by
/// row count only (3.5.4). The writer keeps the open row group's encoded
/// pages in memory, and with wide rows (embeddings, long texts) the 128 Ki
/// row target alone let one row group of a flush or a merge reach hundreds
/// of MiB. Readers take row-group boundaries from the footer, so the bound
/// changes no format.
pub fn node_sst_row_group_max_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("NAMIDB_NODE_SST_ROW_GROUP_MAX_BYTES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_NODE_SST_ROW_GROUP_MAX_BYTES)
    })
}

static BYTE_BOUNDED_ROW_GROUPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Node row groups closed by the byte bound since start.
pub fn byte_bounded_row_groups() -> u64 {
    BYTE_BOUNDED_ROW_GROUPS.load(std::sync::atomic::Ordering::Relaxed)
}

impl Default for NodeSstWriterOptions {
    fn default() -> Self {
        Self {
            compression: Compression::ZSTD(ZstdLevel::try_new(6).unwrap()),
            row_group_target_rows: node_sst_row_group_target_rows(),
            row_group_max_bytes: node_sst_row_group_max_bytes(),
            data_page_size: 1024 * 1024,
            write_batch_size: 8192,
            bits_per_key: DEFAULT_BITS_PER_KEY,
            expected_keys: 0,
            schema_version: 0,
        }
    }
}

/// Build the canonical Arrow schema for a node label.
///
/// Column order: `node_id, tombstone, lsn, __labels, prop_*, __overflow_json,
/// __schema_version`. Production node SSTs are built with an empty `LabelDef`
/// (no `prop_*` columns; every property rides in `__overflow_json`), but the
/// schema stays parameterised so the writer/reader remain general.
pub fn node_arrow_schema(label: &LabelDef) -> SchemaRef {
    let mut fields = Vec::with_capacity(label.properties.len() + 6);
    fields.push(Field::new(
        COL_NODE_ID,
        ArrowDataType::FixedSizeBinary(16),
        false,
    ));
    fields.push(Field::new(COL_TOMBSTONE, ArrowDataType::Boolean, false));
    fields.push(Field::new(COL_LSN, ArrowDataType::UInt64, false));
    fields.push(Field::new(
        COL_LABELS,
        // `item` nullable matches what `ListBuilder<UInt32Builder>` emits, so
        // the built RecordBatch's column type equals this field exactly.
        ArrowDataType::List(Arc::new(Field::new("item", ArrowDataType::UInt32, true))),
        false,
    ));
    for p in &label.properties {
        fields.push(prop_field(p));
    }
    fields.push(Field::new(OVERFLOW_JSON, ArrowDataType::Utf8, true));
    fields.push(Field::new(SCHEMA_VERSION, ArrowDataType::UInt64, false));
    fields.push(Field::new(BINARY_PROPS, ArrowDataType::Binary, true));
    Arc::new(ArrowSchema::new(fields))
}

/// The schema new node SSTs are written with: [`node_arrow_schema`], or the
/// 2.x layout under the test switch [`LegacyNodeLayout`].
pub(crate) fn writer_node_arrow_schema(label: &LabelDef) -> SchemaRef {
    let schema = node_arrow_schema(label);
    if !legacy_node_layout() {
        return schema;
    }
    let fields = &schema.fields()[..schema.fields().len() - 1];
    Arc::new(ArrowSchema::new(fields.to_vec()))
}

// Test switch: write node SSTs the way 2.x did, every ad-hoc property in the
// overflow JSON and no `__binary_props` column, to test reading old stores.
// It is per thread so parallel tests never see each other's layout; the
// blocking pools of flush and compaction carry it over with
// `with_legacy_node_layout`. Flip it through `LegacyNodeLayout`.
#[cfg(test)]
thread_local! {
    static LEGACY_NODE_LAYOUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Writes the 2.x node layout on this thread until dropped, even on panic.
#[cfg(test)]
pub(crate) struct LegacyNodeLayout(());

#[cfg(test)]
impl LegacyNodeLayout {
    pub(crate) fn on() -> Self {
        LEGACY_NODE_LAYOUT.with(|f| f.set(true));
        Self(())
    }
}

#[cfg(test)]
impl Drop for LegacyNodeLayout {
    fn drop(&mut self) {
        LEGACY_NODE_LAYOUT.with(|f| f.set(false));
    }
}

#[cfg(test)]
pub(crate) fn legacy_node_layout() -> bool {
    LEGACY_NODE_LAYOUT.with(|f| f.get())
}

// Test switch: write node-property pages in format 1 (no key columns), as
// 3.6 did, on this thread until dropped; carried to the flush and compaction
// pools with the legacy layout. The 2.x layout implies it.
#[cfg(test)]
thread_local! {
    static FORMAT1_PAGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Writes format-1 node-property pages on this thread until dropped.
#[cfg(test)]
pub(crate) struct Format1Pages(());

#[cfg(test)]
impl Format1Pages {
    pub(crate) fn on() -> Self {
        FORMAT1_PAGES.with(|f| f.set(true));
        Self(())
    }
}

#[cfg(test)]
impl Drop for Format1Pages {
    fn drop(&mut self) {
        FORMAT1_PAGES.with(|f| f.set(false));
    }
}

/// Whether this thread writes format-1 node-property pages regardless of
/// `NAMIDB_NODE_KEY_COLUMNS` (test switches only).
#[cfg(test)]
pub(crate) fn format1_pages_forced() -> bool {
    legacy_node_layout() || FORMAT1_PAGES.with(|f| f.get())
}

#[cfg(not(test))]
pub(crate) fn format1_pages_forced() -> bool {
    false
}

/// Wrap a closure bound for another thread so it sees this thread's layout.
#[cfg(test)]
pub(crate) fn with_legacy_node_layout<T>(f: impl FnOnce() -> T) -> impl FnOnce() -> T {
    let legacy = legacy_node_layout();
    let format1 = FORMAT1_PAGES.with(|f| f.get());
    move || {
        let _layout = legacy.then(LegacyNodeLayout::on);
        let _pages = format1.then(Format1Pages::on);
        f()
    }
}

#[cfg(not(test))]
pub(crate) fn with_legacy_node_layout<T>(f: impl FnOnce() -> T) -> impl FnOnce() -> T {
    f
}

#[cfg(not(test))]
pub(crate) fn legacy_node_layout() -> bool {
    false
}

/// Whether `got` is the node SST schema for `label`, either current or as
/// written before [`BINARY_PROPS`] existed.
pub(crate) fn check_node_schema(got: &ArrowSchema, label: &LabelDef) -> Result<()> {
    let expected = node_arrow_schema(label);
    let fields = got.fields();
    let legacy = fields.len() + 1 == expected.fields().len();
    if !(legacy || fields.len() == expected.fields().len())
        || fields
            .iter()
            .zip(expected.fields().iter())
            .any(|(got, want)| got.name() != want.name() || got.data_type() != want.data_type())
    {
        return Err(Error::Corrupted {
            path: "<node-sst>".into(),
            detail: format!(
                "node SST schema {:?} does not match the declared node schema",
                fields.iter().map(|f| f.name()).collect::<Vec<_>>()
            ),
        });
    }
    Ok(())
}

/// Whether `value` is stored in [`BINARY_PROPS`] rather than the overflow
/// JSON: vectors, byte strings and lists of numbers, whose JSON text is
/// several times their binary size and slow to parse.
pub(crate) fn is_binary_property_value(value: &Value) -> bool {
    match value {
        Value::Vec(_) | Value::VecI8 { .. } | Value::Bytes(_) => true,
        Value::List(items) => {
            !items.is_empty()
                && items
                    .iter()
                    .all(|item| matches!(item, Value::F64(_) | Value::I64(_)))
        }
        _ => false,
    }
}

/// Encode the binary half of a row's ad-hoc properties for [`BINARY_PROPS`].
pub(crate) fn encode_binary_properties(properties: BTreeMap<String, Value>) -> Result<Vec<u8>> {
    property_pages::encode_canonical_value(&Value::Map(properties))
}

/// Decode one [`BINARY_PROPS`] cell.
pub(crate) fn decode_binary_properties(bytes: &[u8]) -> Result<BTreeMap<String, Value>> {
    #[cfg(test)]
    BINARY_PROPS_DECODES.with(|n| n.set(n.get() + 1));
    match property_pages::decode_canonical_value(bytes)? {
        Value::Map(map) => Ok(map),
        _ => Err(Error::Corrupted {
            path: "<node-sst>".into(),
            detail: "__binary_props cell is not a map".into(),
        }),
    }
}

// Test counter: [`BINARY_PROPS`] cells decoded on this thread.
#[cfg(test)]
thread_local! {
    pub(crate) static BINARY_PROPS_DECODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Ad-hoc properties of node row `row`: the overflow JSON plus, when the SST
/// carries it, the binary column, kept to `keep` when set. A column that the
/// projection mask left out is simply absent here. Under a projection the
/// JSON parser skips every other key without building it.
pub(crate) fn decode_node_extra_properties(
    batch: &RecordBatch,
    row: usize,
    keep: Option<&BTreeSet<&str>>,
) -> Result<BTreeMap<String, Value>> {
    let mut out = BTreeMap::new();
    if let Some(json) = batch
        .column_by_name(OVERFLOW_JSON)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .filter(|c| !c.is_null(row))
    {
        out = match keep {
            None => serde_json::from_str(json.value(row))?,
            Some(keep) => decode_selected_json(json.value(row), keep)?,
        };
    }
    if let Some(binary) = batch
        .column_by_name(BINARY_PROPS)
        .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
        .filter(|c| !c.is_null(row))
    {
        let decoded = decode_binary_properties(binary.value(row))?;
        match keep {
            None => out.extend(decoded),
            Some(keep) => out.extend(
                decoded
                    .into_iter()
                    .filter(|(name, _)| keep.contains(name.as_str())),
            ),
        }
    }
    Ok(out)
}

/// Whether node row `row` holds a non-null `property`, without building its
/// value: a declared column answers from its validity, the overflow JSON is
/// walked with every value skipped (only `null` is told apart), and so is the
/// binary property cell. A presence count over a vector property therefore
/// never materialises a vector.
pub(crate) fn row_has_property(
    batch: &RecordBatch,
    row: usize,
    label_def: &LabelDef,
    property: &str,
) -> Result<bool> {
    if let Some(def) = label_def.properties.iter().find(|p| p.name == property) {
        if batch
            .column_by_name(&prop_column_name(def))
            .is_some_and(|column| column.is_valid(row))
        {
            return Ok(true);
        }
    }
    if let Some(json) = batch
        .column_by_name(OVERFLOW_JSON)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .filter(|c| !c.is_null(row))
    {
        if json_has_non_null_key(json.value(row), property)? {
            return Ok(true);
        }
    }
    if let Some(binary) = batch
        .column_by_name(BINARY_PROPS)
        .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
        .filter(|c| !c.is_null(row))
    {
        if property_pages::canonical_map_has_non_null(binary.value(row), property)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the overflow JSON object has `key` with a non-null value. Every
/// value is skipped as `IgnoredAny`; nothing is built.
fn json_has_non_null_key(json: &str, key: &str) -> Result<bool> {
    use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};

    struct HasKey<'k>(&'k str);

    impl<'de> Visitor<'de> for HasKey<'_> {
        type Value = bool;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an overflow JSON object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<bool, A::Error> {
            let mut found = false;
            while let Some(name) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                if name.as_ref() == self.0 {
                    found |= map.next_value::<Option<IgnoredAny>>()?.is_some();
                } else {
                    map.next_value::<IgnoredAny>()?;
                }
            }
            Ok(found)
        }
    }

    let mut deserializer = serde_json::Deserializer::from_str(json);
    let found = deserializer.deserialize_map(HasKey(key))?;
    deserializer.end()?;
    Ok(found)
}

/// Parse only the `keep` entries of an overflow JSON object. The others are
/// skipped as `IgnoredAny`, which never builds a `Value` for them.
fn decode_selected_json(json: &str, keep: &BTreeSet<&str>) -> Result<BTreeMap<String, Value>> {
    use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};

    struct Selected<'a, 'k>(&'a BTreeSet<&'k str>);

    impl<'de> Visitor<'de> for Selected<'_, '_> {
        type Value = BTreeMap<String, Value>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an overflow JSON object")
        }

        fn visit_map<A: MapAccess<'de>>(
            self,
            mut map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                if self.0.contains(key.as_ref()) {
                    out.insert(key.into_owned(), map.next_value::<Value>()?);
                } else {
                    map.next_value::<IgnoredAny>()?;
                }
            }
            Ok(out)
        }
    }

    impl<'de> DeserializeSeed<'de> for Selected<'_, '_> {
        type Value = BTreeMap<String, Value>;

        fn deserialize<D: Deserializer<'de>>(
            self,
            d: D,
        ) -> std::result::Result<Self::Value, D::Error> {
            d.deserialize_map(self)
        }
    }

    let mut de = serde_json::Deserializer::from_str(json);
    let out = Selected(keep).deserialize(&mut de)?;
    de.end()?;
    Ok(out)
}

/// Arrow field name for a declared property (with the `prop_` prefix).
pub fn prop_column_name(p: &PropertyDef) -> String {
    format!("prop_{}", p.name)
}

/// The SST-level field for a property is **always nullable**, even if the
/// `PropertyDef` is declared `nullable = false`. Tombstone rows carry `null`
/// in every property column by definition (RFC-002 §2.4), so non-null
/// declarations are enforced at the ingest layer, not at the SST layer.
fn prop_field(p: &PropertyDef) -> Field {
    Field::new(prop_column_name(p), p.data_type.to_arrow(), true)
}

/// Result of finalising a [`NodeSstWriter`].
#[derive(Debug)]
pub struct NodeSstFinish {
    pub body: Bytes,
    pub stats: NodeSstStats,
    pub bloom: Option<BloomFilter>,
}

/// Per-SST stats embedded in the manifest's `SstDescriptor` (RFC-002 §2.5).
#[derive(Debug, Clone, PartialEq)]
pub struct NodeSstStats {
    pub row_count: u64,
    pub tombstone_count: u64,
    pub min_node_id: [u8; 16],
    pub max_node_id: [u8; 16],
    pub min_lsn: u64,
    pub max_lsn: u64,
    pub property_stats: Vec<PropertyColumnStats>,
    pub schema_version_min: u64,
    pub schema_version_max: u64,
}

/// Disk-backed streaming writer for a node SST.
pub struct NodeSstWriter {
    label: LabelDef,
    schema: SchemaRef,
    inner: ArrowWriter<File>,
    row_group_max_bytes: usize,
    bloom: BloomFilter,
    // running stats
    row_count: u64,
    tombstone_count: u64,
    min_node_id: Option<[u8; 16]>,
    max_node_id: Option<[u8; 16]>,
    min_lsn: u64,
    max_lsn: u64,
    last_node_id: Option<[u8; 16]>,
    schema_version_min: u64,
    schema_version_max: u64,
    /// One HLL sketch per declared property column (`prop_<name>` → Hll).
    /// Populated during [`write_batch`] by hashing each non-null value;
    /// serialised into [`PropertyColumnStats::ndv_estimate`] at `finish()`.
    /// Vector / JSON columns are skipped (HLL on vector embeddings has
    /// no meaningful interpretation).
    property_hlls: BTreeMap<String, Hll>,
    /// Every name seen in [`BINARY_PROPS`], recorded in the footer.
    binary_keys: BTreeSet<String>,
}

impl std::fmt::Debug for NodeSstWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeSstWriter")
            .field("label", &self.label.name)
            .field("row_count", &self.row_count)
            .finish()
    }
}

impl NodeSstWriter {
    pub fn new(label: LabelDef, options: NodeSstWriterOptions) -> Result<Self> {
        // Re-validate the property names against the v1 reserved namespace.
        for p in &label.properties {
            PropertyDef::new(&p.name, p.data_type.clone(), p.nullable).map_err(|e| {
                Error::Invariant(format!(
                    "label '{}' contains invalid property '{}': {e}",
                    label.name, p.name
                ))
            })?;
        }

        let schema = writer_node_arrow_schema(&label);
        let writer_props = build_writer_properties(&options);
        let spool = crate::sst::paged_index::create_spool_file().map_err(|e| {
            Error::Io(std::io::Error::new(
                e.kind(),
                format!("node SST spool create: {e}"),
            ))
        })?;
        let inner = ArrowWriter::try_new(spool, schema.clone(), Some(writer_props))
            .map_err(|e| Error::invariant(format!("parquet writer init: {e}")))?;

        let bloom =
            BloomFilter::with_capacity(options.expected_keys.max(1), options.bits_per_key.max(1));

        let mut property_hlls = BTreeMap::new();
        for p in &label.properties {
            if hll_supported_for_datatype(&p.data_type) {
                property_hlls.insert(prop_column_name(p), Hll::new(HLL_PRECISION));
            }
        }

        Ok(Self {
            label,
            schema,
            inner,
            row_group_max_bytes: options.row_group_max_bytes,
            bloom,
            row_count: 0,
            tombstone_count: 0,
            min_node_id: None,
            max_node_id: None,
            min_lsn: u64::MAX,
            max_lsn: 0,
            last_node_id: None,
            schema_version_min: u64::MAX,
            schema_version_max: 0,
            property_hlls,
            binary_keys: BTreeSet::new(),
        })
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Write one batch of rows. The batch's schema must equal `self.schema()`.
    pub fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        let mut binary_keys = BTreeSet::new();
        if let Some(binary) = batch
            .column_by_name(BINARY_PROPS)
            .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
        {
            for i in (0..binary.len()).filter(|&i| !binary.is_null(i)) {
                binary_keys.extend(decode_binary_properties(binary.value(i))?.into_keys());
            }
        }
        self.write_batch_with_binary_keys(batch, binary_keys)
    }

    /// [`Self::write_batch`] for a caller that already knows the property
    /// names in the batch's [`BINARY_PROPS`] cells, so they need no decode.
    pub(crate) fn write_batch_with_binary_keys(
        &mut self,
        batch: &RecordBatch,
        binary_keys: BTreeSet<String>,
    ) -> Result<()> {
        if batch.schema() != self.schema {
            return Err(Error::invariant(format!(
                "node SST batch schema mismatch: expected {:?}, got {:?}",
                self.schema,
                batch.schema()
            )));
        }
        if batch.num_rows() == 0 {
            return Ok(());
        }

        let node_id_col = batch
            .column_by_name(COL_NODE_ID)
            .ok_or_else(|| Error::invariant("missing node_id column"))?
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .ok_or_else(|| Error::invariant("node_id column has wrong array type"))?;

        let tombstone_col = batch
            .column_by_name(COL_TOMBSTONE)
            .ok_or_else(|| Error::invariant("missing tombstone column"))?
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| Error::invariant("tombstone column has wrong array type"))?;

        let lsn_col = batch
            .column_by_name(COL_LSN)
            .ok_or_else(|| Error::invariant("missing lsn column"))?
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| Error::invariant("lsn column has wrong array type"))?;

        let schema_version_col = batch
            .column_by_name(SCHEMA_VERSION)
            .ok_or_else(|| Error::invariant("missing __schema_version column"))?
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| Error::invariant("__schema_version column has wrong array type"))?;

        for i in 0..batch.num_rows() {
            if node_id_col.is_null(i) {
                return Err(Error::invariant("node_id may not be null"));
            }
            let nid: [u8; 16] = node_id_col
                .value(i)
                .try_into()
                .map_err(|_| Error::invariant("node_id row length != 16"))?;

            if let Some(prev) = self.last_node_id {
                if nid <= prev {
                    return Err(Error::invariant(format!(
                        "node SST rows must be sorted by node_id ascending; \
 observed {} after {} at row {}",
                        hex_short(&nid),
                        hex_short(&prev),
                        i
                    )));
                }
            }
            self.last_node_id = Some(nid);
            if self.min_node_id.is_none() {
                self.min_node_id = Some(nid);
            }
            self.max_node_id = Some(nid);
            self.bloom.insert(&nid);

            let is_tomb = tombstone_col.value(i);
            if is_tomb {
                self.tombstone_count += 1;
            }

            let lsn = lsn_col.value(i);
            self.min_lsn = self.min_lsn.min(lsn);
            self.max_lsn = self.max_lsn.max(lsn);

            let sv = schema_version_col.value(i);
            self.schema_version_min = self.schema_version_min.min(sv);
            self.schema_version_max = self.schema_version_max.max(sv);

            self.row_count += 1;
        }

        update_property_hlls(&self.label, &mut self.property_hlls, batch)?;
        self.binary_keys.extend(binary_keys);

        self.inner
            .write(batch)
            .map_err(|e| Error::invariant(format!("parquet write: {e}")))?;
        if self.row_group_max_bytes > 0 && self.inner.in_progress_size() >= self.row_group_max_bytes
        {
            self.inner
                .flush()
                .map_err(|e| Error::invariant(format!("parquet row group flush: {e}")))?;
            BYTE_BOUNDED_ROW_GROUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    /// Close the Parquet body and return everything the flush path needs
    /// to build a `SstDescriptor` and a bloom side-car.
    pub fn finish(mut self) -> Result<NodeSstFinish> {
        if self.row_count == 0 {
            // Empty-SST case: the flush path may decide to skip such files,
            // but the writer should not enforce that policy. Coerce
            // sentinel-MAX into 0 so stats are interpretable.
            self.min_lsn = 0;
            self.schema_version_min = 0;
        }

        self.inner
            .append_key_value_metadata(parquet::file::metadata::KeyValue::new(
                BINARY_PROPS_KEYS_METADATA.to_string(),
                serde_json::to_string(&self.binary_keys)?,
            ));
        let mut spool = self
            .inner
            .into_inner()
            .map_err(|e| Error::invariant(format!("parquet close: {e}")))?;
        spool.flush().map_err(|e| {
            Error::Io(std::io::Error::new(
                e.kind(),
                format!("node SST spool flush: {e}"),
            ))
        })?;
        // Make the spool reclaimable before the immutable mapping is read by
        // property-stat collection and object upload. Merely flushing the
        // `File` exposes the bytes but may leave a corpus-sized dirty page
        // cache charged to the process cgroup on a slow disk. It also defers
        // delayed-allocation failures until after the SST is being published.
        spool.sync_data().map_err(|e| {
            Error::Io(std::io::Error::new(
                e.kind(),
                format!("node SST spool sync: {e}"),
            ))
        })?;
        let body_len_u64 = spool
            .metadata()
            .map_err(|e| {
                Error::Io(std::io::Error::new(
                    e.kind(),
                    format!("node SST spool metadata: {e}"),
                ))
            })?
            .len();
        if body_len_u64 == 0 {
            return Err(Error::invariant(
                "parquet close produced an empty node SST spool",
            ));
        }
        let body_len = usize::try_from(body_len_u64)
            .map_err(|_| Error::invariant("node SST spool exceeds addressable memory"))?;
        // SAFETY: `into_inner` has closed the Parquet writer, `flush` has
        // completed, and metadata above proves that the immutable anonymous
        // file owns at least `body_len` bytes. `Mmap` owns the mapping after
        // the file handle is dropped, and `Bytes::from_owner` keeps it alive
        // for every clone sent through the existing upload/read APIs.
        let mapped = unsafe {
            MmapOptions::new().len(body_len).map(&spool).map_err(|e| {
                Error::Io(std::io::Error::new(
                    e.kind(),
                    format!("node SST spool mmap: {e}"),
                ))
            })?
        };
        if mapped.len() != body_len {
            return Err(Error::invariant(
                "node SST mmap length disagrees with spool metadata",
            ));
        }
        let body = Bytes::from_owner(mapped);

        let property_stats = compute_property_stats(&self.label, &body, &self.property_hlls)?;

        let stats = NodeSstStats {
            row_count: self.row_count,
            tombstone_count: self.tombstone_count,
            min_node_id: self.min_node_id.unwrap_or([0u8; 16]),
            max_node_id: self.max_node_id.unwrap_or([0u8; 16]),
            min_lsn: self.min_lsn,
            max_lsn: self.max_lsn,
            property_stats,
            schema_version_min: self.schema_version_min,
            schema_version_max: self.schema_version_max,
        };

        let bloom = if body.len() as u64 >= crate::sst::bloom::BLOOM_OMIT_THRESHOLD_BYTES {
            Some(self.bloom)
        } else {
            None
        };

        Ok(NodeSstFinish { body, stats, bloom })
    }
}

/// Reader for a node SST. We accept the full body in memory because that is
/// the simplest path; ranged-GET / row-group skipping lands in
/// the read-path RFC.
#[derive(Debug)]
pub struct NodeSstReader {
    body: Bytes,
    schema: SchemaRef,
    label: LabelDef,
}

impl NodeSstReader {
    /// Open a reader from an in-memory Parquet body.
    pub fn open(label: LabelDef, body: Bytes) -> Result<Self> {
        let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(
            body.clone(),
            ArrowReaderOptions::new().with_page_index(true),
        )
        .map_err(|e| Error::invariant(format!("parquet open: {e}")))?;
        let schema = builder.schema().clone();

        // Sanity-check: every expected column is present.
        check_node_schema(&schema, &label)?;
        Ok(Self {
            body,
            schema,
            label,
        })
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub fn label(&self) -> &LabelDef {
        &self.label
    }

    /// Read every row group sequentially. Cheap.
    /// Equivalent to `scan_with_predicates_and_projection(&[], None)`.
    pub fn scan(&self) -> Result<Vec<RecordBatch>> {
        self.scan_with_predicates_and_projection(&[], None)
    }

    /// Row-group-pruned scan (RFC-013). Equivalent to
    /// `scan_with_predicates_and_projection(predicates, None)`.
    pub fn scan_with_predicates(&self, predicates: &[ScanPredicate]) -> Result<Vec<RecordBatch>> {
        self.scan_with_predicates_and_projection(predicates, None)
    }

    /// Row-group-pruned + column-projected scan (RFC-015).
    /// Composes the row-group skipping with a Parquet
    /// `ProjectionMask` so the decoded `RecordBatch`es only contain
    /// the requested property columns (plus the engine columns that
    /// every reader needs: `node_id`, `tombstone`, `lsn`,
    /// `__schema_version`, `__overflow_json`).
    ///
    /// When `projection.is_none()` the reader behaves exactly like
    /// `scan_with_predicates`. When `projection.is_some(&[])` it
    /// reads the engine columns ONLY — useful for COUNT(*) / EXISTS
    /// shapes where no property is needed.
    pub fn scan_with_predicates_and_projection(
        &self,
        predicates: &[ScanPredicate],
        projection: Option<&[String]>,
    ) -> Result<Vec<RecordBatch>> {
        let reader = self.scan_iter_with_predicates_and_projection(predicates, projection)?;
        reader
            .map(|batch| batch.map_err(|e| Error::invariant(format!("parquet read: {e}"))))
            .collect()
    }

    /// Lazy in-memory counterpart to
    /// [`Self::scan_with_predicates_and_projection`].
    ///
    /// The ordinary full scan collects this iterator for backwards
    /// compatibility. A capped query consumes it only through the batch that
    /// contains its final match, avoiding Arrow decode work for the remaining
    /// batches when the immutable SST body is already cached.
    pub fn scan_iter_with_predicates_and_projection(
        &self,
        predicates: &[ScanPredicate],
        projection: Option<&[String]>,
    ) -> Result<ParquetRecordBatchReader> {
        self.scan_iter_after(predicates, projection, None)
    }

    /// [`Self::scan_iter_with_predicates_and_projection`] without the leading
    /// row groups that hold only ids at or below `after`.
    pub fn scan_iter_after(
        &self,
        predicates: &[ScanPredicate],
        projection: Option<&[String]>,
        after: Option<[u8; 16]>,
    ) -> Result<ParquetRecordBatchReader> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(self.body.clone())
            .map_err(|e| Error::invariant(format!("parquet open: {e}")))?;
        let md = builder.metadata().clone();
        let (mut keep, projection_mask) = node_scan_plan(&md, &self.label, predicates, projection);
        let (skipped, _) = row_groups_through(&md, after)?;
        keep.retain(|rg| *rg >= skipped);

        // Optimisation: full row-group set + no projection ⇒ avoid the
        // overhead of `with_row_groups` / `with_projection`.
        let all_row_groups = keep.len() == md.row_groups().len();
        let mut builder = builder;
        if !all_row_groups {
            builder = builder.with_row_groups(keep);
        }
        if let Some(mask) = projection_mask {
            builder = builder.with_projection(mask);
        }
        builder
            .build()
            .map_err(|e| Error::invariant(format!("parquet build: {e}")))
    }

    /// Decode only the row groups whose `node_id` column min/max stats
    /// straddle `target`. The writer enforces strict ascending `node_id`
    /// across the whole SST, so at most one row group matches — bringing
    /// the per-lookup decode cost from `O(rows_in_sst)` down to
    /// `O(rows_per_row_group)`.
    ///
    /// Falls back to a full scan for row groups that ship no stats
    /// (defensive — every writer path we control emits `EnabledStatistics::Chunk`).
    pub fn targeted_scan(&self, target: &[u8; 16]) -> Result<Vec<RecordBatch>> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(self.body.clone())
            .map_err(|e| Error::invariant(format!("parquet open: {e}")))?;
        let md = builder.metadata().clone();

        let leaf_idx = md
            .file_metadata()
            .schema_descr()
            .columns()
            .iter()
            .position(|c| c.name() == COL_NODE_ID)
            .ok_or_else(|| Error::invariant("node_id column not in parquet schema"))?;

        let mut keep: Vec<usize> = Vec::new();
        for (rg_idx, rg) in md.row_groups().iter().enumerate() {
            let cc = rg.column(leaf_idx);
            let in_range = match cc.statistics() {
                Some(stats) => match (stats.min_bytes_opt(), stats.max_bytes_opt()) {
                    (Some(min), Some(max)) => target.as_slice() >= min && target.as_slice() <= max,
                    _ => true,
                },
                None => true,
            };
            if in_range {
                keep.push(rg_idx);
            }
        }

        if keep.is_empty() {
            return Ok(Vec::new());
        }

        let reader = builder
            .with_row_groups(keep)
            .build()
            .map_err(|e| Error::invariant(format!("parquet build: {e}")))?;
        let mut batches: Vec<RecordBatch> = Vec::new();
        for b in reader {
            batches.push(b.map_err(|e| Error::invariant(format!("parquet read: {e}")))?);
        }
        Ok(batches)
    }

    /// Decode exactly `row_groups` (ascending footer indices), in order.
    /// The caller has already done the pruning — typically via
    /// [`row_groups_for_keys`] against cached footer metadata.
    pub fn scan_row_groups(&self, row_groups: Vec<usize>) -> Result<Vec<RecordBatch>> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(self.body.clone())
            .map_err(|e| Error::invariant(format!("parquet open: {e}")))?;
        let reader = builder
            .with_row_groups(row_groups)
            .build()
            .map_err(|e| Error::invariant(format!("parquet build: {e}")))?;
        let mut batches: Vec<RecordBatch> = Vec::new();
        for b in reader {
            batches.push(b.map_err(|e| Error::invariant(format!("parquet read: {e}")))?);
        }
        Ok(batches)
    }

    /// Decode each of `row_groups` into its own batch vector, reusing the
    /// caller's parsed footer `md` (no per-group footer re-parse).
    ///
    /// Unlike [`Self::scan_row_groups`] — where the sync arrow reader
    /// streams the selected groups contiguously and a batch can span two
    /// of them, sharing decode buffers across the boundary — this decodes
    /// one group per reader, so every returned vector owns right-sized
    /// buffers. That matters for the decoded row-group cache: entries
    /// must not pin each other's memory, and their byte weights must
    /// reflect what eviction actually frees.
    pub fn scan_row_groups_each(
        &self,
        md: &Arc<ParquetMetaData>,
        row_groups: &[usize],
    ) -> Result<Vec<(usize, Vec<RecordBatch>)>> {
        let meta = ArrowReaderMetadata::try_new(md.clone(), ArrowReaderOptions::new())
            .map_err(|e| Error::invariant(format!("parquet metadata reuse: {e}")))?;
        let mut out: Vec<(usize, Vec<RecordBatch>)> = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let reader =
                ParquetRecordBatchReaderBuilder::new_with_metadata(self.body.clone(), meta.clone())
                    .with_row_groups(vec![rg])
                    .build()
                    .map_err(|e| Error::invariant(format!("parquet build: {e}")))?;
            let mut batches: Vec<RecordBatch> = Vec::new();
            for b in reader {
                batches.push(b.map_err(|e| Error::invariant(format!("parquet read: {e}")))?);
            }
            out.push((rg, batches));
        }
        Ok(out)
    }

    /// Decode complete node rows only for `keys` inside `row_groups`.
    ///
    /// Parquet evaluates the `node_id` predicate before materialising the
    /// wide property/overflow columns. This is the sparse-batch counterpart
    /// to [`Self::scan_row_groups_each`]: a MERGE replay that probes 2,000
    /// UUIDs spread across a 700k-row compacted SST scans the narrow sorted id
    /// stream, but allocates/decodes only the requested node payloads instead
    /// of every row in every touched group.
    pub fn scan_row_groups_for_keys(
        &self,
        md: &Arc<ParquetMetaData>,
        row_groups: &[usize],
        keys: Arc<HashSet<[u8; 16]>>,
    ) -> Result<Vec<RecordBatch>> {
        let meta = ArrowReaderMetadata::try_new(
            md.clone(),
            ArrowReaderOptions::new().with_page_index(true),
        )
        .map_err(|e| Error::invariant(format!("parquet metadata reuse: {e}")))?;
        let filter = node_id_row_filter(md, keys)?;
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(self.body.clone(), meta)
            .with_row_groups(row_groups.to_vec())
            .with_row_filter(filter)
            .build()
            .map_err(|e| Error::invariant(format!("parquet sparse batch build: {e}")))?;
        let mut batches = Vec::new();
        for batch in reader {
            batches.push(
                batch.map_err(|e| Error::invariant(format!("parquet sparse batch read: {e}")))?,
            );
        }
        Ok(batches)
    }

    /// Decode exact physical row ordinals using Parquet's offset index.
    ///
    /// Unlike a `node_id` RowFilter this never evaluates the id column across
    /// the SST: unselected data pages are skipped before decode.
    pub fn scan_rows_by_ordinals(
        &self,
        md: &Arc<ParquetMetaData>,
        ordinals: &[u64],
    ) -> Result<Vec<RecordBatch>> {
        let total_rows = md.file_metadata().num_rows() as u64;
        let selection = row_selection_for_ordinals(total_rows, ordinals)?;
        let meta = ArrowReaderMetadata::try_new(
            md.clone(),
            ArrowReaderOptions::new().with_page_index(true),
        )
        .map_err(|e| Error::invariant(format!("parquet metadata reuse: {e}")))?;
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(self.body.clone(), meta)
            .with_row_selection(selection)
            .build()
            .map_err(|e| Error::invariant(format!("parquet ordinal batch build: {e}")))?;
        reader
            .map(|batch| {
                batch.map_err(|e| Error::invariant(format!("parquet ordinal batch read: {e}")))
            })
            .collect()
    }
}

/// Build the row-group and column plan shared by the in-memory and ranged
/// node scanners. Row-group statistics are conservative: an undeclared
/// property (the normal id-primary layout stores it in overflow JSON) keeps
/// the group so row-level evaluation can decide.
fn node_scan_plan(
    md: &ParquetMetaData,
    label: &LabelDef,
    predicates: &[ScanPredicate],
    projection: Option<&[String]>,
) -> (Vec<usize>, Option<ProjectionMask>) {
    let schema_descr = md.file_metadata().schema_descr();
    let keep = if predicates.is_empty() {
        (0..md.row_groups().len()).collect::<Vec<_>>()
    } else {
        let mut col_lookup: BTreeMap<&str, Option<(usize, &PropertyDef)>> = BTreeMap::new();
        for pred in predicates {
            let col = pred.column();
            if col_lookup.contains_key(col) {
                continue;
            }
            let prop = label.properties.iter().find(|p| p.name == col);
            let resolved = prop.and_then(|p| {
                let parquet_name = prop_column_name(p);
                schema_descr
                    .columns()
                    .iter()
                    .position(|c| c.name() == parquet_name)
                    .map(|idx| (idx, p))
            });
            col_lookup.insert(col, resolved);
        }

        let mut keep = Vec::new();
        for (rg_idx, rg) in md.row_groups().iter().enumerate() {
            let absent = predicates.iter().any(|pred| {
                let col = pred.column();
                let resolved = col_lookup.get(col).and_then(|value| value.as_ref());
                let synthetic = match resolved {
                    Some((leaf_idx, prop)) => {
                        let chunk = rg.column(*leaf_idx);
                        synthesize_property_stats(col, &prop.data_type, chunk.statistics())
                    }
                    None => PropertyColumnStats::empty(col),
                };
                eval_row_group(pred, &synthetic) == RowGroupVerdict::Absent
            });
            if !absent {
                keep.push(rg_idx);
            }
        }
        keep
    };

    // Match top-level paths because `__labels` is a List whose leaf is named
    // `element`. Engine columns stay available even for an empty property
    // projection.
    let projection_mask = projection.map(|cols| {
        let root_of = |column: &parquet::schema::types::ColumnDescriptor| -> Option<String> {
            column.path().parts().first().cloned()
        };
        let mut leaves = Vec::with_capacity(cols.len() + 6);
        for engine in [
            COL_NODE_ID,
            COL_TOMBSTONE,
            COL_LSN,
            SCHEMA_VERSION,
            COL_LABELS,
        ] {
            if let Some(idx) = schema_descr
                .columns()
                .iter()
                .position(|column| root_of(column).as_deref() == Some(engine))
            {
                leaves.push(idx);
            }
        }
        // `__overflow_json` is often the widest column in an id-primary SST:
        // it may contain text and 1,024-dimensional embeddings.  Keeping it
        // in every projected scan made an id-only COUNT/Expand fetch those
        // Parquet pages even though the decoder deliberately discarded them.
        //
        // A declared property has its own physical column.  Overflow is
        // therefore required only when a projected/predicate property has no
        // physical column (the normal representation for ad-hoc properties).
        // `projection == None` still bypasses the mask and reads the complete
        // row exactly as before.
        let has_physical_property = |name: &str| {
            label
                .properties
                .iter()
                .find(|property| property.name == name)
                .map(prop_column_name)
                .is_some_and(|parquet_name| {
                    schema_descr
                        .columns()
                        .iter()
                        .any(|column| column.name() == parquet_name)
                })
        };
        let needs_overflow = cols.iter().any(|column| !has_physical_property(column))
            || predicates
                .iter()
                .any(|predicate| !has_physical_property(predicate.column()));
        if needs_overflow {
            if let Some(idx) = schema_descr
                .columns()
                .iter()
                .position(|column| root_of(column).as_deref() == Some(OVERFLOW_JSON))
            {
                leaves.push(idx);
            }
        }
        // The binary column holds the embeddings, so it is read only when a
        // needed name is one the footer says it carries. Without that list
        // (no writer omits it, but be safe) it is read like the JSON.
        let binary_keys: Option<BTreeSet<String>> = md
            .file_metadata()
            .key_value_metadata()
            .and_then(|kv| kv.iter().find(|kv| kv.key == BINARY_PROPS_KEYS_METADATA))
            .and_then(|kv| serde_json::from_str(kv.value.as_deref()?).ok());
        let needs_binary = cols
            .iter()
            .map(String::as_str)
            .chain(predicates.iter().map(|predicate| predicate.column()))
            .any(|name| {
                !has_physical_property(name)
                    && binary_keys.as_ref().is_none_or(|keys| keys.contains(name))
            });
        if needs_binary {
            if let Some(idx) = schema_descr
                .columns()
                .iter()
                .position(|column| root_of(column).as_deref() == Some(BINARY_PROPS))
            {
                leaves.push(idx);
            }
        }
        for col in cols {
            let Some(prop) = label.properties.iter().find(|prop| prop.name == *col) else {
                continue;
            };
            let parquet_name = prop_column_name(prop);
            if let Some(idx) = schema_descr
                .columns()
                .iter()
                .position(|column| column.name() == parquet_name)
            {
                leaves.push(idx);
            }
        }
        ProjectionMask::leaves(schema_descr, leaves)
    });

    (keep, projection_mask)
}

fn row_selection_for_ordinals(total_rows: u64, ordinals: &[u64]) -> Result<RowSelection> {
    let mut sorted = ordinals.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.last().is_some_and(|row| *row >= total_rows) {
        return Err(Error::invariant("node locator row ordinal exceeds SST"));
    }
    let mut selectors = Vec::with_capacity(sorted.len().saturating_mul(2));
    let mut cursor = 0u64;
    let mut idx = 0usize;
    while idx < sorted.len() {
        let start = sorted[idx];
        if start > cursor {
            selectors.push(RowSelector::skip((start - cursor) as usize));
        }
        let mut end = start + 1;
        idx += 1;
        while idx < sorted.len() && sorted[idx] == end {
            end += 1;
            idx += 1;
        }
        selectors.push(RowSelector::select((end - start) as usize));
        cursor = end;
    }
    Ok(RowSelection::from(selectors))
}

fn node_id_row_filter(md: &ParquetMetaData, keys: Arc<HashSet<[u8; 16]>>) -> Result<RowFilter> {
    let schema = md.file_metadata().schema_descr();
    let leaf_idx = schema
        .columns()
        .iter()
        .position(|column| column.name() == COL_NODE_ID)
        .ok_or_else(|| Error::invariant("node_id column not in parquet schema"))?;
    let projection = ProjectionMask::leaves(schema, [leaf_idx]);
    let predicate = ArrowPredicateFn::new(projection, move |batch| {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .ok_or_else(|| {
                ArrowError::SchemaError(
                    "node_id sparse predicate expected FixedSizeBinary(16)".into(),
                )
            })?;
        Ok(BooleanArray::from_iter((0..ids.len()).map(|row| {
            let id: Option<[u8; 16]> = ids.value(row).try_into().ok();
            Some(id.is_some_and(|id| keys.contains(&id)))
        })))
    });
    Ok(RowFilter::new(vec![Box::new(predicate)]))
}

/// How many leading row groups, and rows in them, hold only ids at or below
/// `after`. `node_id` ascends across the SST, so those row groups are a
/// leading run; one without stats ends it.
fn row_groups_through(md: &ParquetMetaData, after: Option<[u8; 16]>) -> Result<(usize, u64)> {
    let Some(after) = after else {
        return Ok((0, 0));
    };
    let leaf_idx = md
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|c| c.name() == COL_NODE_ID)
        .ok_or_else(|| Error::invariant("node_id column not in parquet schema"))?;
    let skipped = md
        .row_groups()
        .iter()
        .take_while(|rg| {
            rg.column(leaf_idx)
                .statistics()
                .and_then(|stats| stats.max_bytes_opt())
                .is_some_and(|max| max <= after.as_slice())
        })
        .count();
    let rows = md.row_groups()[..skipped]
        .iter()
        .map(|rg| rg.num_rows() as u64)
        .sum();
    Ok((skipped, rows))
}

/// Row groups whose `node_id` min/max range can contain at least one of
/// `sorted_keys` (ascending). The writer keeps `node_id` strictly
/// ascending across the SST, so per-row-group stats partition the key
/// space and a sorted probe set resolves each row group with one
/// binary search. Row groups without stats are admitted (defensive —
/// every writer path we control emits `EnabledStatistics::Chunk`),
/// matching [`NodeSstReader::targeted_scan`].
pub fn row_groups_for_keys(md: &ParquetMetaData, sorted_keys: &[[u8; 16]]) -> Result<Vec<usize>> {
    let leaf_idx = md
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|c| c.name() == COL_NODE_ID)
        .ok_or_else(|| Error::invariant("node_id column not in parquet schema"))?;
    let mut keep: Vec<usize> = Vec::new();
    for (rg_idx, rg) in md.row_groups().iter().enumerate() {
        let cc = rg.column(leaf_idx);
        let in_range = match cc.statistics() {
            Some(stats) => match (stats.min_bytes_opt(), stats.max_bytes_opt()) {
                (Some(min), Some(max)) => {
                    let start = sorted_keys.partition_point(|k| k.as_slice() < min);
                    start < sorted_keys.len() && sorted_keys[start].as_slice() <= max
                }
                _ => true,
            },
            None => true,
        };
        if in_range {
            keep.push(rg_idx);
        }
    }
    Ok(keep)
}

/// Partition `batches` (decoded from `row_groups`, in order) back into
/// per-row-group vectors using the footer's per-row-group row counts.
/// The arrow readers never emit a batch spanning two row groups, but the
/// split slices defensively (zero-copy) rather than relying on that, and
/// errors out on any row-count mismatch so a partial decode can never be
/// cached as a complete row group.
pub fn split_batches_by_row_group(
    md: &ParquetMetaData,
    row_groups: &[usize],
    batches: Vec<RecordBatch>,
) -> Result<Vec<(usize, Vec<RecordBatch>)>> {
    let mut out: Vec<(usize, Vec<RecordBatch>)> =
        row_groups.iter().map(|&rg| (rg, Vec::new())).collect();
    let mut slot = 0usize;
    let mut remaining: usize = match out.first() {
        Some((rg, _)) => md.row_group(*rg).num_rows() as usize,
        None => 0,
    };
    for batch in batches {
        let mut rest = batch;
        while rest.num_rows() > 0 {
            while remaining == 0 {
                slot += 1;
                if slot >= out.len() {
                    return Err(Error::invariant(
                        "row-group split: decoded more rows than the footer declares",
                    ));
                }
                remaining = md.row_group(out[slot].0).num_rows() as usize;
            }
            let take = rest.num_rows().min(remaining);
            out[slot].1.push(rest.slice(0, take));
            remaining -= take;
            rest = rest.slice(take, rest.num_rows() - take);
        }
    }
    if !out.is_empty() && (slot != out.len() - 1 || remaining != 0) {
        return Err(Error::invariant(
            "row-group split: decoded fewer rows than the footer declares",
        ));
    }
    Ok(out)
}

/// Parse the footer + page index of an in-memory node SST body into the
/// same `Arc<ParquetMetaData>` shape the ranged path produces, so both
/// can share one entry in [`crate::cache::SstCache`]'s metadata map.
pub fn parse_node_sst_metadata(body: &Bytes) -> Result<Arc<ParquetMetaData>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(
        body.clone(),
        ArrowReaderOptions::new().with_page_index(true),
    )
    .map_err(|e| Error::invariant(format!("parquet open: {e}")))?;
    Ok(builder.metadata().clone())
}

/// Fetch the footer + page index of a node SST over ranged GETs, without
/// pulling the body. Used by `Snapshot::batch_lookup_nodes` when ranged
/// reads are in effect and the body is not cached.
pub async fn load_node_sst_metadata_async(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    file_size: u64,
) -> Result<Arc<ParquetMetaData>> {
    let mut reader = ObjectStoreRangedReader::open(store, path.clone(), file_size, None).await?;
    AsyncFileReader::get_metadata(&mut reader, None)
        .await
        .map_err(|e| async_parquet_error("metadata", &path, e))
}

/// Thin `parquet::AsyncFileReader` wrapper around the common
/// generation-pinned range source. Exists because `parquet 55`'s bundled
/// `ParquetObjectReader` is wired against `object_store 0.12`, while
/// our workspace pins `object_store 0.13`; the two `ObjectStore` trait
/// objects are not interchangeable. Implementing `AsyncFileReader`
/// directly against our store crate side-steps the version split
/// without adding a parallel object_store dependency.
///
/// Construction performs one HEAD, validates the descriptor size, and pins
/// the create-only object generation. Every later range is served through the
/// shared RAM/NVMe page cache and carries a version/If-Match precondition on a
/// physical miss.
///
/// `cached_metadata` short-circuits the footer + page-index round-trip
/// when the caller has it from a previous warm lookup on the same SST
/// (RFC-003 §"Cache integration"). Bypasses `get_metadata` entirely.
#[derive(Debug, Default)]
pub struct RangedNodeScanStats {
    source: Option<PinnedObjectRangeSource>,
}

impl RangedNodeScanStats {
    fn new(source: PinnedObjectRangeSource) -> Self {
        Self {
            source: Some(source),
        }
    }

    /// Exact bytes returned to Parquet after slicing aligned cache pages.
    pub fn bytes_read(&self) -> u64 {
        self.source
            .as_ref()
            .map(|source| source.stats().logical_bytes)
            .unwrap_or(0)
    }

    pub fn requests(&self) -> u64 {
        self.source
            .as_ref()
            .map(|source| source.stats().logical_requests)
            .unwrap_or(0)
    }

    /// Physical bytes fetched from the authoritative store. This remains zero
    /// on a fully warm RAM/NVMe cache hit and may exceed logical bytes because
    /// misses fetch aligned pages.
    pub fn remote_bytes_read(&self) -> u64 {
        self.source
            .as_ref()
            .map(|source| source.stats().remote_bytes)
            .unwrap_or(0)
    }

    pub fn remote_requests(&self) -> u64 {
        self.source
            .as_ref()
            .map(|source| source.stats().remote_requests)
            .unwrap_or(0)
    }
}

struct ObjectStoreRangedReader {
    source: PinnedObjectRangeSource,
    cached_metadata: Option<Arc<ParquetMetaData>>,
}

/// The error of a failed async parquet stage over ranged reads. A ranged
/// read that stopped because its statement was interrupted (a deadline, a
/// cancel, the memory limit; see `NAMIDB_RANGE_CACHE_INTERRUPTIBLE_READS`)
/// reaches parquet as an external error: report that interrupt, so the
/// statement answers with a timeout or a cancel, not an internal error.
fn async_parquet_error(stage: &str, path: &ObjectPath, error: ParquetError) -> Error {
    match crate::store_limit::interrupt_in_chain(&error) {
        Some(interrupt) => crate::range_cache::interrupt_error(interrupt),
        None => Error::invariant(format!("parquet {stage} async {path}: {error}")),
    }
}

impl ObjectStoreRangedReader {
    async fn open(
        store: Arc<dyn ObjectStore>,
        path: ObjectPath,
        expected_size: u64,
        cached_metadata: Option<Arc<ParquetMetaData>>,
    ) -> Result<Self> {
        let source = pin_node_sst_source(store, path, expected_size).await?;
        Ok(Self {
            source,
            cached_metadata,
        })
    }

    fn from_source(
        source: PinnedObjectRangeSource,
        cached_metadata: Option<Arc<ParquetMetaData>>,
    ) -> Self {
        Self {
            source,
            cached_metadata,
        }
    }
}

async fn pin_node_sst_source(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    expected_size: u64,
) -> Result<PinnedObjectRangeSource> {
    let meta = crate::range_cache::head_create_only(&store, &path).await?;
    if meta.location != path {
        return Err(Error::Corrupted {
            path: path.to_string(),
            detail: format!(
                "node SST HEAD returned metadata for unexpected location {}",
                meta.location
            ),
        });
    }
    if meta.size != expected_size {
        return Err(Error::Corrupted {
            path: path.to_string(),
            detail: format!(
                "node SST object size {} differs from descriptor size {expected_size}",
                meta.size
            ),
        });
    }
    PinnedObjectRangeSource::from_create_only_meta(store, meta).await
}

impl AsyncFileReader for ObjectStoreRangedReader {
    fn get_bytes(
        &mut self,
        range: Range<u64>,
    ) -> BoxFuture<'_, std::result::Result<Bytes, ParquetError>> {
        let source = self.source.clone();
        async move {
            source
                .read_range(range)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))
        }
        .boxed()
    }

    /// Batch through the common source. It preserves input order, limits
    /// physical concurrency to sixteen, and coalesces overlaps through
    /// identical aligned cache-page keys.
    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, std::result::Result<Vec<Bytes>, ParquetError>> {
        let source = self.source.clone();
        async move {
            source
                .read_ranges(&ranges)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        _options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, std::result::Result<Arc<ParquetMetaData>, ParquetError>> {
        // Cache hit: serve the metadata without round-tripping. RFC-003
        // §"Cache integration" — the warm ranged-read path skips the
        // footer + page-index fetch entirely.
        if let Some(meta) = self.cached_metadata.clone() {
            return async move { Ok(meta) }.boxed();
        }
        let file_size = self.source.object_size();
        async move {
            // Prefetch hint: ask the metadata reader to pull 256 KiB
            // off the tail of the file in one GET instead of doing a
            // narrow footer probe (~8 KiB) followed by another GET for
            // the page index. On R2 from a laptop, each round-trip is
            // ~150–250 ms; saving even one of them is worth more than
            // the extra ~250 KiB on the wire.
            let metadata = ParquetMetaDataReader::new()
                .with_column_indexes(true)
                .with_offset_indexes(true)
                .with_prefetch_hint(Some(256 * 1024))
                .load_and_finish(self, file_size)
                .await?;
            Ok(Arc::new(metadata))
        }
        .boxed()
    }
}

/// Lazy ranged node scan. Parquet fetches one row group's selected pages when
/// [`Self::next_row_group`] is awaited; dropping this value prevents every
/// later row group from issuing object-store reads.
pub struct RangedNodeBatchStream {
    inner: parquet::arrow::async_reader::ParquetRecordBatchStream<ObjectStoreRangedReader>,
    stats: Arc<RangedNodeScanStats>,
    /// Rows in the leading row groups an `after` bound skipped, so the
    /// physical ordinal of the first row this stream yields.
    skipped_rows: u64,
}

impl std::fmt::Debug for RangedNodeBatchStream {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RangedNodeBatchStream")
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl RangedNodeBatchStream {
    pub async fn next_row_group(&mut self) -> Result<Option<ParquetRecordBatchReader>> {
        self.inner
            .next_row_group()
            .await
            .map_err(|e| match crate::store_limit::interrupt_in_chain(&e) {
                Some(interrupt) => crate::range_cache::interrupt_error(interrupt),
                None => Error::invariant(format!("parquet ranged row group: {e}")),
            })
    }

    pub fn stats(&self) -> &Arc<RangedNodeScanStats> {
        &self.stats
    }

    pub fn skipped_rows(&self) -> u64 {
        self.skipped_rows
    }
}

/// Open a row-group-pruned, column-projected node scan over byte-range GETs.
///
/// Unlike the collecting ranged helpers used by point probes, this returns the
/// Parquet row-group stream itself. A LIMIT caller can therefore stop after
/// the batch containing its final live match without fetching any later row
/// group. `cached_metadata` avoids a footer round trip but never changes the
/// selected rows.
pub async fn scan_with_predicates_and_projection_async(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    file_size: u64,
    label: &LabelDef,
    predicates: &[ScanPredicate],
    projection: Option<&[String]>,
    cached_metadata: Option<Arc<ParquetMetaData>>,
) -> Result<(RangedNodeBatchStream, Arc<ParquetMetaData>)> {
    scan_after_async(
        store,
        path,
        file_size,
        label,
        predicates,
        projection,
        cached_metadata,
        None,
    )
    .await
}

/// [`scan_with_predicates_and_projection_async`] that also skips the leading
/// row groups whose `node_id` stats prove every row is at or below `after`,
/// so a scan resumed after an id does not read its prefix again. Rows at or
/// below `after` in the first kept row group are still yielded.
#[allow(clippy::too_many_arguments)]
pub async fn scan_after_async(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    file_size: u64,
    label: &LabelDef,
    predicates: &[ScanPredicate],
    projection: Option<&[String]>,
    cached_metadata: Option<Arc<ParquetMetaData>>,
    after: Option<[u8; 16]>,
) -> Result<(RangedNodeBatchStream, Arc<ParquetMetaData>)> {
    let source = pin_node_sst_source(store, path.clone(), file_size).await?;
    let stats = Arc::new(RangedNodeScanStats::new(source.clone()));
    let reader = ObjectStoreRangedReader::from_source(source, cached_metadata);
    let builder = ParquetRecordBatchStreamBuilder::new_with_options(
        reader,
        ArrowReaderOptions::new().with_page_index(true),
    )
    .await
    .map_err(|e| async_parquet_error("limited open", &path, e))?;
    let md = builder.metadata().clone();

    check_node_schema(builder.schema(), label)?;

    let (mut keep, projection_mask) = node_scan_plan(&md, label, predicates, projection);
    let (skipped, skipped_rows) = row_groups_through(&md, after)?;
    keep.retain(|rg| *rg >= skipped);
    let all_row_groups = keep.len() == md.row_groups().len();
    let mut builder = builder;
    if !all_row_groups {
        builder = builder.with_row_groups(keep);
    }
    if let Some(mask) = projection_mask {
        builder = builder.with_projection(mask);
    }
    let inner = builder
        .build()
        .map_err(|e| async_parquet_error("limited build", &path, e))?;
    Ok((
        RangedNodeBatchStream {
            inner,
            stats,
            skipped_rows,
        },
        md,
    ))
}

/// Ranged-read variant of [`NodeSstReader::targeted_scan`] (RFC-003).
///
/// Instead of consuming a `Bytes` body that the caller has already
/// fetched in full, this driver builds an `AsyncFileReader` over
/// `(store, path)` and lets the parquet stream builder issue
/// **byte-ranged** GETs against the object store:
///
/// 1. **Footer fetch.** The metadata reader reads the trailing
/// ~8 KB to parse the footer + column-chunk metadata. One round
/// trip, ~8 KB transferred.
/// 2. **Row-group pruning.** Same `(min_key, max_key)` per-row-group
/// filter the sync `targeted_scan` does — pick the single row
/// group that straddles `target`.
/// 3. **Page index + column reads.** With `with_page_index(true)`
/// the builder also fetches the offset + column index for the
/// chosen row group; subsequent `next()` calls on the stream
/// issue one ranged GET per column page that the row group
/// decoder needs. For a `Person`-shaped SST that's ~8 narrow
/// GETs of 1–8 KB each (typically coalesced).
///
/// Total wire footprint for a cold lookup: ~50–100 KB (vs the
/// full-body GET which is 7 MiB for 1 M nodes / ~70 MiB for 10 M).
/// On real-WAN S3 from a laptop this drops cold p50 by ~50× per the
/// R2 doc.
///
/// `file_size` is the manifest descriptor's SST body length. The reader still
/// performs one HEAD to pin the immutable generation and rejects a size
/// mismatch before Parquet sees any bytes. `label` is the declared schema used
/// to instantiate the right column projection (same as the sync path).
pub async fn targeted_scan_async(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    file_size: u64,
    label: &LabelDef,
    target: &[u8; 16],
    cached_metadata: Option<Arc<ParquetMetaData>>,
) -> Result<(Vec<RecordBatch>, Arc<ParquetMetaData>)> {
    // Row-group prune by min/max stats on node_id. Same logic as
    // `targeted_scan`.
    let target = *target;
    ranged_scan_selected_row_groups(
        store,
        path,
        file_size,
        label,
        cached_metadata,
        None,
        move |md| row_groups_for_keys(md, std::slice::from_ref(&target)),
    )
    .await
}

/// Ranged-read decode of caller-selected row groups (no pruning of its
/// own — pair with [`row_groups_for_keys`] against cached metadata).
/// Used by `Snapshot::batch_lookup_nodes` so a multi-id probe over a
/// large SST fetches only the column pages of the row groups that can
/// contain a probe id.
pub async fn scan_row_groups_async(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    file_size: u64,
    label: &LabelDef,
    row_groups: Vec<usize>,
    cached_metadata: Option<Arc<ParquetMetaData>>,
) -> Result<Vec<RecordBatch>> {
    let (batches, _md) = ranged_scan_selected_row_groups(
        store,
        path,
        file_size,
        label,
        cached_metadata,
        None,
        move |_| Ok(row_groups),
    )
    .await?;
    Ok(batches)
}

/// Ranged counterpart to [`NodeSstReader::scan_row_groups_for_keys`].
/// The object-store reader first fetches/decodes the narrow `node_id` pages;
/// wide node payload pages are selected only for matching rows.
pub async fn scan_row_groups_for_keys_async(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    file_size: u64,
    label: &LabelDef,
    row_groups: Vec<usize>,
    keys: Arc<HashSet<[u8; 16]>>,
    cached_metadata: Option<Arc<ParquetMetaData>>,
) -> Result<Vec<RecordBatch>> {
    let (batches, _md) = ranged_scan_selected_row_groups(
        store,
        path,
        file_size,
        label,
        cached_metadata,
        Some(keys),
        move |_| Ok(row_groups),
    )
    .await?;
    Ok(batches)
}

/// Ranged counterpart to [`NodeSstReader::scan_rows_by_ordinals`].
///
/// Offset-index page pruning happens before any column is decoded, so work is
/// proportional to selected payload pages rather than total SST rows.
pub async fn scan_rows_by_ordinals_async(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    file_size: u64,
    label: &LabelDef,
    ordinals: Vec<u64>,
    cached_metadata: Option<Arc<ParquetMetaData>>,
) -> Result<Vec<RecordBatch>> {
    let reader =
        ObjectStoreRangedReader::open(store, path.clone(), file_size, cached_metadata).await?;
    let builder = ParquetRecordBatchStreamBuilder::new_with_options(
        reader,
        ArrowReaderOptions::new().with_page_index(true),
    )
    .await
    .map_err(|e| async_parquet_error("ordinal open", &path, e))?;
    check_node_schema(builder.schema(), label)?;
    let total_rows = builder.metadata().file_metadata().num_rows() as u64;
    let selection = row_selection_for_ordinals(total_rows, &ordinals)?;
    let stream = builder
        .with_row_selection(selection)
        .build()
        .map_err(|e| async_parquet_error("ordinal build", &path, e))?;
    stream
        .try_collect()
        .await
        .map_err(|e| async_parquet_error("ordinal collect", &path, e))
}

/// Shared driver for the ranged-read scans: open the stream builder over
/// byte-ranged GETs, sanity-check the schema, let `select` pick the row
/// groups from the footer metadata, and collect the decoded batches.
async fn ranged_scan_selected_row_groups(
    store: Arc<dyn ObjectStore>,
    path: ObjectPath,
    file_size: u64,
    label: &LabelDef,
    cached_metadata: Option<Arc<ParquetMetaData>>,
    filter_keys: Option<Arc<HashSet<[u8; 16]>>>,
    select: impl FnOnce(&ParquetMetaData) -> Result<Vec<usize>>,
) -> Result<(Vec<RecordBatch>, Arc<ParquetMetaData>)> {
    let reader =
        ObjectStoreRangedReader::open(store, path.clone(), file_size, cached_metadata).await?;
    let builder = ParquetRecordBatchStreamBuilder::new_with_options(
        reader,
        ArrowReaderOptions::new().with_page_index(true),
    )
    .await
    .map_err(|e| async_parquet_error("open", &path, e))?;
    let md = builder.metadata().clone();

    // Same schema sanity check the sync `open()` does. The async reader
    // wouldn't necessarily catch a column rename until decode time.
    check_node_schema(builder.schema(), label)?;

    let keep = select(&md)?;
    if keep.is_empty() {
        return Ok((Vec::new(), md));
    }

    let builder = builder.with_row_groups(keep);
    let builder = if let Some(keys) = filter_keys {
        builder.with_row_filter(node_id_row_filter(&md, keys)?)
    } else {
        builder
    };
    let stream = builder
        .build()
        .map_err(|e| async_parquet_error("build", &path, e))?;

    // One decoded batch at a time, probing the query's guards between them:
    // a wide row group decodes for a second or more, and a path walk issues
    // one of these per node it reaches.
    let mut stream = stream;
    let mut batches: Vec<RecordBatch> = Vec::new();
    while let Some(batch) = stream.next().await {
        batches.push(batch.map_err(|e| async_parquet_error("stream collect", &path, e))?);
        crate::cancel::check()?;
    }
    Ok((batches, md))
}

fn build_writer_properties(opts: &NodeSstWriterOptions) -> WriterProperties {
    WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(opts.compression)
        .set_max_row_group_size(opts.row_group_target_rows)
        .set_data_page_size_limit(opts.data_page_size)
        .set_write_batch_size(opts.write_batch_size)
        .set_dictionary_enabled(true)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_encoding(Encoding::PLAIN)
        .build()
}

/// Aggregate Parquet column statistics from every row group into the
/// per-property [`PropertyColumnStats`] that the manifest carries.
///
/// `EnabledStatistics::Chunk` is configured in [`build_writer_properties`],
/// so the writer emits per-row-group `min`/`max`/`null_count` for free.
/// This function reads the footer and merges them into one value per
/// declared property.
///
/// Defensive: a property with no matching Parquet column, no statistics,
/// or a type mismatch between the declared `DataType` and the Parquet
/// physical type falls back to [`PropertyColumnStats::empty`]. The
/// optimizer treats `min: None` / `max: None` as "no stats" and uses
/// its folklore fallbacks (RFC-010 §2).
fn compute_property_stats(
    label: &LabelDef,
    body: &Bytes,
    hlls: &BTreeMap<String, Hll>,
) -> Result<Vec<PropertyColumnStats>> {
    if label.properties.is_empty() {
        return Ok(Vec::new());
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(body.clone())
        .map_err(|e| Error::invariant(format!("parquet open for stats: {e}")))?;
    let md = builder.metadata().clone();
    let schema_descr = md.file_metadata().schema_descr();

    let mut out = Vec::with_capacity(label.properties.len());
    for prop in &label.properties {
        let col_name = prop_column_name(prop);
        let leaf_idx = schema_descr
            .columns()
            .iter()
            .position(|c| c.name() == col_name);
        let Some(leaf_idx) = leaf_idx else {
            out.push(PropertyColumnStats::empty(col_name));
            continue;
        };

        let mut null_count: u64 = 0;
        let mut acc_min: Option<StatScalar> = None;
        let mut acc_max: Option<StatScalar> = None;
        for rg in md.row_groups() {
            let cc = rg.column(leaf_idx);
            let Some(stats) = cc.statistics() else {
                continue;
            };
            null_count = null_count.saturating_add(stats.null_count_opt().unwrap_or(0));
            if let Some(s) = parquet_stat_to_min(stats, &prop.data_type) {
                acc_min = match acc_min {
                    Some(prev) => Some(min_scalar(prev, s)),
                    None => Some(s),
                };
            }
            if let Some(s) = parquet_stat_to_max(stats, &prop.data_type) {
                acc_max = match acc_max {
                    Some(prev) => Some(max_scalar(prev, s)),
                    None => Some(s),
                };
            }
        }
        // The HLL sketch is populated incrementally during `write_batch`
        // (only for supported scalar types — vectors / JSON columns are
        // skipped because cardinality estimates over them are not
        // meaningful for the optimizer). Empty sketches still serialise
        // — `Hll::estimate()` returns 0 — but a `None` is what the
        // optimizer expects when there's no useful signal.
        let ndv_estimate = hlls.get(&col_name).and_then(|h| {
            if h.is_empty() {
                None
            } else {
                Some(HllSketchBytes(h.to_bytes()))
            }
        });
        out.push(PropertyColumnStats {
            name: col_name,
            null_count,
            min: acc_min,
            max: acc_max,
            ndv_estimate,
        });
    }
    Ok(out)
}

/// Should the writer accumulate an HLL sketch for a column of the
/// given declared `DataType`? Vector embeddings and JSON columns don't
/// expose a meaningful ordering / equality for cardinality purposes;
/// the optimizer would not benefit from `ndv` estimates on them.
fn hll_supported_for_datatype(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Bool
            | DataType::Int32
            | DataType::Int64
            | DataType::Float32
            | DataType::Float64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Binary
            | DataType::Date32
            | DataType::TimestampMicrosUtc
    )
}

/// Walk each declared property column of `batch` and feed non-null
/// values into the corresponding HLL sketch. Defensive: an empty
/// column, a missing array, or a downcast failure simply skips that
/// column without erroring — the optimizer falls back to the eq
/// fallback if `ndv_estimate` is `None`.
fn update_property_hlls(
    label: &LabelDef,
    hlls: &mut BTreeMap<String, Hll>,
    batch: &RecordBatch,
) -> Result<()> {
    for prop in &label.properties {
        let col_name = prop_column_name(prop);
        let Some(hll) = hlls.get_mut(&col_name) else {
            continue;
        };
        let Some(column) = batch.column_by_name(&col_name) else {
            continue;
        };
        feed_column_into_hll(hll, column.as_ref(), &prop.data_type);
    }
    Ok(())
}

fn feed_column_into_hll(hll: &mut Hll, array: &dyn Array, dt: &DataType) {
    match dt {
        DataType::Bool => {
            if let Some(a) = array.as_any().downcast_ref::<BooleanArray>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    let byte = if a.value(i) { 1u8 } else { 0u8 };
                    hll.add_hash(hash_bytes(&[byte]));
                }
            }
        }
        DataType::Int32 => {
            if let Some(a) = array.as_any().downcast_ref::<Int32Array>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    hll.add_hash(hash_bytes(&a.value(i).to_le_bytes()));
                }
            }
        }
        DataType::Int64 => {
            if let Some(a) = array.as_any().downcast_ref::<Int64Array>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    hll.add_hash(hash_bytes(&a.value(i).to_le_bytes()));
                }
            }
        }
        DataType::Float32 => {
            if let Some(a) = array.as_any().downcast_ref::<Float32Array>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    let v = a.value(i);
                    let normalized = if v.is_nan() { f32::NAN } else { v };
                    hll.add_hash(hash_bytes(&normalized.to_le_bytes()));
                }
            }
        }
        DataType::Float64 => {
            if let Some(a) = array.as_any().downcast_ref::<Float64Array>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    let v = a.value(i);
                    let normalized = if v.is_nan() { f64::NAN } else { v };
                    hll.add_hash(hash_bytes(&normalized.to_le_bytes()));
                }
            }
        }
        DataType::Utf8 => {
            if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    hll.add_hash(hash_bytes(a.value(i).as_bytes()));
                }
            }
        }
        DataType::LargeUtf8 => {
            if let Some(a) = array.as_any().downcast_ref::<LargeStringArray>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    hll.add_hash(hash_bytes(a.value(i).as_bytes()));
                }
            }
        }
        DataType::Binary => {
            if let Some(a) = array.as_any().downcast_ref::<BinaryArray>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    hll.add_hash(hash_bytes(a.value(i)));
                }
            }
        }
        DataType::Date32 => {
            if let Some(a) = array.as_any().downcast_ref::<Date32Array>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    hll.add_hash(hash_bytes(&a.value(i).to_le_bytes()));
                }
            }
        }
        DataType::TimestampMicrosUtc => {
            if let Some(a) = array.as_any().downcast_ref::<TimestampMicrosecondArray>() {
                for i in 0..a.len() {
                    if a.is_null(i) {
                        continue;
                    }
                    hll.add_hash(hash_bytes(&a.value(i).to_le_bytes()));
                }
            }
        }
        // FixedSizeBinary (vector embeddings) and JSON are not fed into
        // HLL — they are filtered out at construction time by
        // `hll_supported_for_datatype`. This match arm is defensive in
        // case the schema declares an unsupported type but the writer
        // still tries to feed it.
        _ => {}
    }
}

/// Build a per-row-group `PropertyColumnStats` view from chunk-level
/// Parquet statistics. Used by `scan_with_predicates` (RFC-013).
/// Returns an empty `PropertyColumnStats` when stats are absent or the
/// scalar types don't match the declared `DataType` — the predicate
/// evaluator interprets those defensively as `MaybePresent`.
fn synthesize_property_stats(
    column_name: &str,
    dt: &DataType,
    parquet_stats: Option<&ParquetStatistics>,
) -> PropertyColumnStats {
    let Some(stats) = parquet_stats else {
        return PropertyColumnStats::empty(column_name);
    };
    let null_count = stats.null_count_opt().unwrap_or(0);
    let min = parquet_stat_to_min(stats, dt);
    let max = parquet_stat_to_max(stats, dt);
    PropertyColumnStats {
        name: column_name.to_string(),
        null_count,
        min,
        max,
        ndv_estimate: None,
    }
}

fn parquet_stat_to_min(stats: &ParquetStatistics, dt: &DataType) -> Option<StatScalar> {
    parquet_stat_to_scalar(stats, dt, ParquetStatBound::Min)
}

fn parquet_stat_to_max(stats: &ParquetStatistics, dt: &DataType) -> Option<StatScalar> {
    parquet_stat_to_scalar(stats, dt, ParquetStatBound::Max)
}

#[derive(Copy, Clone)]
enum ParquetStatBound {
    Min,
    Max,
}

fn parquet_stat_to_scalar(
    stats: &ParquetStatistics,
    dt: &DataType,
    bound: ParquetStatBound,
) -> Option<StatScalar> {
    match (stats, dt) {
        (ParquetStatistics::Boolean(s), DataType::Bool) => {
            extract_bool(s, bound).map(StatScalar::Bool)
        }
        (ParquetStatistics::Int32(s), DataType::Int32) => {
            extract_i32(s, bound).map(StatScalar::Int32)
        }
        (ParquetStatistics::Int32(s), DataType::Date32) => {
            extract_i32(s, bound).map(StatScalar::Date32)
        }
        (ParquetStatistics::Int64(s), DataType::Int64) => {
            extract_i64(s, bound).map(StatScalar::Int64)
        }
        (ParquetStatistics::Int64(s), DataType::TimestampMicrosUtc) => {
            extract_i64(s, bound).map(StatScalar::TimestampMicrosUtc)
        }
        (ParquetStatistics::Float(s), DataType::Float32) => {
            extract_f32(s, bound).map(StatScalar::Float32)
        }
        (ParquetStatistics::Double(s), DataType::Float64) => {
            extract_f64(s, bound).map(StatScalar::Float64)
        }
        (ParquetStatistics::ByteArray(s), DataType::Utf8) => {
            extract_byte_array(s, bound).and_then(|bytes| {
                std::str::from_utf8(&bytes)
                    .ok()
                    .map(|s| StatScalar::Utf8(s.to_string()))
            })
        }
        (ParquetStatistics::ByteArray(s), DataType::LargeUtf8) => extract_byte_array(s, bound)
            .and_then(|bytes| {
                std::str::from_utf8(&bytes)
                    .ok()
                    .map(|s| StatScalar::LargeUtf8(s.to_string()))
            }),
        (ParquetStatistics::ByteArray(s), DataType::Binary)
        | (ParquetStatistics::ByteArray(s), DataType::Json) => {
            extract_byte_array(s, bound).map(StatScalar::Binary)
        }
        // FixedLenByteArray (vector embeddings) does not surface stats
        // we know how to compare lex/numerically — skip.
        _ => None,
    }
}

fn extract_bool(
    s: &parquet::file::statistics::ValueStatistics<bool>,
    bound: ParquetStatBound,
) -> Option<bool> {
    match bound {
        ParquetStatBound::Min => s.min_opt().copied(),
        ParquetStatBound::Max => s.max_opt().copied(),
    }
}

fn extract_i32(
    s: &parquet::file::statistics::ValueStatistics<i32>,
    bound: ParquetStatBound,
) -> Option<i32> {
    match bound {
        ParquetStatBound::Min => s.min_opt().copied(),
        ParquetStatBound::Max => s.max_opt().copied(),
    }
}

fn extract_i64(
    s: &parquet::file::statistics::ValueStatistics<i64>,
    bound: ParquetStatBound,
) -> Option<i64> {
    match bound {
        ParquetStatBound::Min => s.min_opt().copied(),
        ParquetStatBound::Max => s.max_opt().copied(),
    }
}

fn extract_f32(
    s: &parquet::file::statistics::ValueStatistics<f32>,
    bound: ParquetStatBound,
) -> Option<f32> {
    match bound {
        ParquetStatBound::Min => s.min_opt().copied(),
        ParquetStatBound::Max => s.max_opt().copied(),
    }
}

fn extract_f64(
    s: &parquet::file::statistics::ValueStatistics<f64>,
    bound: ParquetStatBound,
) -> Option<f64> {
    match bound {
        ParquetStatBound::Min => s.min_opt().copied(),
        ParquetStatBound::Max => s.max_opt().copied(),
    }
}

fn extract_byte_array(
    s: &parquet::file::statistics::ValueStatistics<parquet::data_type::ByteArray>,
    bound: ParquetStatBound,
) -> Option<Vec<u8>> {
    match bound {
        ParquetStatBound::Min => s.min_opt().map(|b| b.data().to_vec()),
        ParquetStatBound::Max => s.max_opt().map(|b| b.data().to_vec()),
    }
}

pub(crate) fn min_scalar(a: StatScalar, b: StatScalar) -> StatScalar {
    if scalar_lt(&a, &b) {
        a
    } else {
        b
    }
}

pub(crate) fn max_scalar(a: StatScalar, b: StatScalar) -> StatScalar {
    if scalar_lt(&a, &b) {
        b
    } else {
        a
    }
}

/// Total ordering on [`StatScalar`] within the same type variant. Cross-
/// type comparisons return `false` (treated as equal) — those indicate
/// schema drift and the caller falls through to a single value.
fn scalar_lt(a: &StatScalar, b: &StatScalar) -> bool {
    match (a, b) {
        (StatScalar::Bool(x), StatScalar::Bool(y)) => x < y,
        (StatScalar::Int32(x), StatScalar::Int32(y)) => x < y,
        (StatScalar::Int64(x), StatScalar::Int64(y)) => x < y,
        (StatScalar::Float32(x), StatScalar::Float32(y)) => x < y,
        (StatScalar::Float64(x), StatScalar::Float64(y)) => x < y,
        (StatScalar::Utf8(x), StatScalar::Utf8(y)) => x < y,
        (StatScalar::LargeUtf8(x), StatScalar::LargeUtf8(y)) => x < y,
        (StatScalar::Binary(x), StatScalar::Binary(y)) => x < y,
        (StatScalar::Date32(x), StatScalar::Date32(y)) => x < y,
        (StatScalar::TimestampMicrosUtc(x), StatScalar::TimestampMicrosUtc(y)) => x < y,
        _ => false,
    }
}

fn hex_short(b: &[u8; 16]) -> String {
    let mut s = String::with_capacity(8);
    for byte in &b[..4] {
        use std::fmt::Write as _;
        let _ = write!(s, "{byte:02x}");
    }
    s.push('…');
    s
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::Arc;
    use std::time::Duration;

    use arrow_array::builder::{
        BooleanBuilder, FixedSizeBinaryBuilder, StringBuilder, UInt64Builder,
    };
    use arrow_array::cast::AsArray;
    use arrow_array::ArrayRef;
    use futures::stream::BoxStream;
    use object_store::memory::InMemory;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };

    use namidb_core::DataType;

    use crate::range_cache::{ImmutableRangeCache, RangeCacheConfig};

    use super::*;
    use object_store::ObjectStoreExt;

    #[derive(Debug, Default)]
    struct NodeRangeProbeState {
        heads: AtomicUsize,
        ranged_gets: AtomicUsize,
        full_gets: AtomicUsize,
        missing_generation_pin: AtomicUsize,
        active: AtomicUsize,
        max_active: AtomicUsize,
    }

    #[derive(Debug)]
    struct NodeRangeProbeStore {
        inner: Arc<InMemory>,
        state: Arc<NodeRangeProbeState>,
        delay: Duration,
    }

    impl NodeRangeProbeStore {
        fn new(delay: Duration) -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(InMemory::new()),
                state: Arc::new(NodeRangeProbeState::default()),
                delay,
            })
        }
    }

    impl fmt::Display for NodeRangeProbeStore {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("NodeRangeProbeStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for NodeRangeProbeStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: PutPayload,
            options: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, options).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            options: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, options).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if options.head {
                self.state.heads.fetch_add(1, AtomicOrdering::SeqCst);
                return self.inner.get_opts(location, options).await;
            }
            if options.range.is_none() {
                self.state.full_gets.fetch_add(1, AtomicOrdering::SeqCst);
                return self.inner.get_opts(location, options).await;
            }

            self.state.ranged_gets.fetch_add(1, AtomicOrdering::SeqCst);
            if options.version.is_none() && options.if_match.is_none() {
                self.state
                    .missing_generation_pin
                    .fetch_add(1, AtomicOrdering::SeqCst);
            }
            let active = self.state.active.fetch_add(1, AtomicOrdering::SeqCst) + 1;
            self.state
                .max_active
                .fetch_max(active, AtomicOrdering::SeqCst);
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            let result = self.inner.get_opts(location, options).await;
            self.state.active.fetch_sub(1, AtomicOrdering::SeqCst);
            result
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
            self.inner.delete_stream(locations)
        }
    }

    fn person_label() -> LabelDef {
        LabelDef {
            name: "Person".into(),
            properties: vec![
                PropertyDef::new("name", DataType::Utf8, false).unwrap(),
                PropertyDef::new("age", DataType::Int32, true).unwrap(),
            ],
        }
    }

    /// (seed_byte, tombstone, lsn, name_or_none, age_or_none, schema_version, overflow_or_none)
    type Row<'a> = (
        u8,
        bool,
        u64,
        Option<&'a str>,
        Option<i32>,
        u64,
        Option<&'a str>,
    );

    fn build_batch(rows: &[Row<'_>]) -> RecordBatch {
        let label = person_label();
        let schema = node_arrow_schema(&label);

        let mut nid = FixedSizeBinaryBuilder::with_capacity(rows.len(), 16);
        let mut tomb = BooleanBuilder::with_capacity(rows.len());
        let mut lsn = UInt64Builder::with_capacity(rows.len());
        let mut labels =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::UInt32Builder::new());
        let mut prop_name = StringBuilder::with_capacity(rows.len(), 32);
        let mut prop_age = arrow_array::builder::Int32Builder::with_capacity(rows.len());
        let mut overflow = StringBuilder::with_capacity(rows.len(), 32);
        let mut sv = UInt64Builder::with_capacity(rows.len());

        for (seed, t, l, name_opt, age_opt, schema_v, ovf) in rows {
            let mut id = [0u8; 16];
            id[15] = *seed;
            nid.append_value(id).unwrap();
            tomb.append_value(*t);
            lsn.append_value(*l);
            labels.append(true); // empty __labels list for these property tests
            match name_opt {
                Some(n) => prop_name.append_value(n),
                None => prop_name.append_null(),
            }
            match age_opt {
                Some(a) => prop_age.append_value(*a),
                None => prop_age.append_null(),
            }
            match ovf {
                Some(s) => overflow.append_value(s),
                None => overflow.append_null(),
            }
            sv.append_value(*schema_v);
        }

        let columns: Vec<ArrayRef> = vec![
            Arc::new(nid.finish()),
            Arc::new(tomb.finish()),
            Arc::new(lsn.finish()),
            Arc::new(labels.finish()),
            Arc::new(prop_name.finish()),
            Arc::new(prop_age.finish()),
            Arc::new(overflow.finish()),
            Arc::new(sv.finish()),
            Arc::new(BinaryArray::new_null(rows.len())),
        ];
        RecordBatch::try_new(schema, columns).unwrap()
    }

    #[test]
    fn round_trip_one_batch() {
        let label = person_label();
        let mut w = NodeSstWriter::new(label.clone(), NodeSstWriterOptions::default()).unwrap();
        let batch = build_batch(&[
            (1, false, 10, Some("Alice"), Some(30), 1, None),
            (
                2,
                false,
                11,
                Some("Bob"),
                None,
                1,
                Some(r#"{"city":"Quito"}"#),
            ),
            (3, true, 12, None, None, 1, None),
        ]);
        w.write_batch(&batch).unwrap();
        let finish = w.finish().unwrap();
        assert_eq!(finish.stats.row_count, 3);
        assert_eq!(finish.stats.tombstone_count, 1);
        assert_eq!(finish.stats.min_node_id[15], 1);
        assert_eq!(finish.stats.max_node_id[15], 3);
        assert_eq!(finish.stats.min_lsn, 10);
        assert_eq!(finish.stats.max_lsn, 12);
        assert_eq!(finish.stats.schema_version_min, 1);
        assert_eq!(finish.stats.schema_version_max, 1);

        let reader = NodeSstReader::open(label, finish.body).unwrap();
        let scanned = reader.scan().unwrap();
        let total_rows: usize = scanned.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 3);
    }

    #[test]
    fn spooled_writer_is_wire_identical_to_in_memory_arrow_writer() {
        let label = person_label();
        let options = NodeSstWriterOptions {
            row_group_target_rows: 2,
            ..NodeSstWriterOptions::default()
        };
        let batch = build_batch(&[
            (1, false, 10, Some("Alice"), Some(30), 1, None),
            (
                2,
                false,
                11,
                Some("Bob"),
                None,
                1,
                Some(r#"{"city":"Quito"}"#),
            ),
            (3, true, 12, None, None, 1, None),
        ]);

        // Reconstruct the former Vec-backed implementation as a wire oracle.
        // The backing sink must not affect a single Parquet byte.
        let mut in_memory = ArrowWriter::try_new(
            Vec::new(),
            node_arrow_schema(&label),
            Some(build_writer_properties(&options)),
        )
        .unwrap();
        in_memory.write(&batch).unwrap();
        in_memory.append_key_value_metadata(parquet::file::metadata::KeyValue::new(
            BINARY_PROPS_KEYS_METADATA.to_string(),
            "[]".to_string(),
        ));
        let expected = in_memory.into_inner().unwrap();

        let mut spooled = NodeSstWriter::new(label, options).unwrap();
        spooled.write_batch(&batch).unwrap();
        let actual = spooled.finish().unwrap().body;

        assert_eq!(actual.as_ref(), expected.as_slice());
    }

    #[test]
    fn rejects_out_of_order_node_ids() {
        let label = person_label();
        let mut w = NodeSstWriter::new(label, NodeSstWriterOptions::default()).unwrap();
        let batch = build_batch(&[
            (2, false, 10, Some("Bob"), None, 1, None),
            (1, false, 11, Some("Alice"), None, 1, None),
        ]);
        let err = w.write_batch(&batch).unwrap_err();
        match err {
            Error::Invariant(msg) => assert!(msg.contains("sorted")),
            other => panic!("expected Invariant, got {other:?}"),
        }
    }

    /// The legacy layout switch stays on the thread that set it (and on the
    /// closures it hands off), and goes back off even if the test panics.
    #[test]
    fn legacy_layout_switch_is_scoped_to_its_thread() {
        let carried = {
            let _layout = LegacyNodeLayout::on();
            assert!(!std::thread::spawn(legacy_node_layout).join().unwrap());
            with_legacy_node_layout(legacy_node_layout)
        };
        assert!(std::thread::spawn(carried).join().unwrap());
        assert!(!legacy_node_layout());
        let panicked = std::panic::catch_unwind(|| {
            let _layout = LegacyNodeLayout::on();
            panic!("test body failed");
        });
        assert!(panicked.is_err());
        assert!(!legacy_node_layout());
    }

    #[test]
    fn vectors_are_binary_and_other_projections_skip_them() {
        use crate::flush::{build_node_sst, NodeRow, NodeWriteRecord};
        use crate::memtable::MemOp;

        let emb = Value::List((0..1024).map(|i| Value::F64(f64::from(i) / 7.0)).collect());
        let rows: Vec<Vec<(&str, Value)>> = vec![
            vec![("name", Value::Str("a".into())), ("emb", emb.clone())],
            vec![
                ("name", Value::Str("b".into())),
                ("v", Value::Vec(vec![0.5, -1.25])),
                (
                    "q",
                    Value::VecI8 {
                        codes: vec![1, -2],
                        scale: 0.5,
                    },
                ),
                ("raw", Value::Bytes(vec![0, 1, 2])),
                ("tags", Value::List(vec![Value::Str("x".into())])),
            ],
            vec![("name", Value::Str("c".into()))],
        ];
        let expected: Vec<BTreeMap<String, Value>> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(k, v)| (k.to_string(), v.clone()))
                    .collect()
            })
            .collect();
        let node_rows: Vec<NodeRow> = expected
            .iter()
            .enumerate()
            .map(|(i, properties)| {
                let mut id = [0u8; 16];
                id[15] = i as u8 + 1;
                NodeRow {
                    id,
                    lsn: i as u64 + 1,
                    op: MemOp::Upsert(
                        NodeWriteRecord {
                            properties: properties.clone(),
                            schema_version: 1,
                            labels: vec![],
                        }
                        .encode()
                        .unwrap(),
                    ),
                }
            })
            .collect();
        // The SST must return exactly what the memtable payload holds.
        let expected: Vec<BTreeMap<String, Value>> = node_rows
            .iter()
            .map(|row| match &row.op {
                MemOp::Upsert(payload) => NodeWriteRecord::decode(payload).unwrap().properties,
                MemOp::Tombstone => unreachable!(),
            })
            .collect();
        let label = LabelDef {
            name: String::new(),
            properties: vec![],
        };
        // The footer's binary key list comes from the build, not from
        // decoding every vector the writer was just handed. The two binary
        // payloads (rows a and b) are each decoded once on the way in.
        let before = BINARY_PROPS_DECODES.with(|n| n.get());
        let body = build_node_sst(&label, &node_rows).unwrap().body;
        assert_eq!(BINARY_PROPS_DECODES.with(|n| n.get()), before + 2);
        let reader = NodeSstReader::open(label, body.clone()).unwrap();

        // The JSON keeps only what is not a numeric array or byte string.
        let batch = &reader.scan().unwrap()[0];
        let json = batch
            .column_by_name(OVERFLOW_JSON)
            .unwrap()
            .as_string::<i32>();
        assert_eq!(json.value(0), r#"{"name":"a"}"#);
        assert_eq!(json.value(1), r#"{"name":"b","tags":{"$list":["x"]}}"#);
        assert!(batch.column_by_name(BINARY_PROPS).unwrap().is_null(2));
        for (row, want) in expected.iter().enumerate() {
            assert_eq!(
                &decode_node_extra_properties(batch, row, None).unwrap(),
                want
            );
        }

        // A projection that names no binary property never reads the column,
        // and one that does reads it back exactly.
        let name = reader
            .scan_with_predicates_and_projection(&[], Some(&["name".into()]))
            .unwrap();
        assert!(name[0].column_by_name(BINARY_PROPS).is_none());
        let keep = BTreeSet::from(["emb"]);
        let embs = reader
            .scan_with_predicates_and_projection(&[], Some(&["emb".into()]))
            .unwrap();
        assert_eq!(
            decode_node_extra_properties(&embs[0], 0, Some(&keep)).unwrap(),
            BTreeMap::from([("emb".to_string(), expected[0]["emb"].clone())])
        );
        let md = parse_node_sst_metadata(&body).unwrap();
        let listed = md.file_metadata().key_value_metadata().unwrap();
        let listed = listed
            .iter()
            .find(|kv| kv.key == BINARY_PROPS_KEYS_METADATA)
            .and_then(|kv| kv.value.clone());
        assert_eq!(listed.as_deref(), Some(r#"["emb","q","raw","v"]"#));
    }

    #[test]
    fn projected_json_decode_skips_other_keys_without_parsing_them_as_values() {
        // `emb` is valid JSON but not a valid tagged value: building it would
        // fail, so the projected decode must never try.
        let json = r#"{"emb":{"$list":1,"$map":2},"name":"a"}"#;
        assert!(serde_json::from_str::<BTreeMap<String, Value>>(json).is_err());
        let keep = BTreeSet::from(["name"]);
        assert_eq!(
            decode_selected_json(json, &keep).unwrap(),
            BTreeMap::from([("name".to_string(), Value::Str("a".into()))])
        );
    }

    #[test]
    fn overflow_round_trips() {
        let label = person_label();
        let mut w = NodeSstWriter::new(label.clone(), NodeSstWriterOptions::default()).unwrap();
        let payload = r#"{"city":"Cuenca","tags":["leg","gov"]}"#;
        let batch = build_batch(&[(7, false, 99, Some("X"), Some(7), 1, Some(payload))]);
        w.write_batch(&batch).unwrap();
        let finish = w.finish().unwrap();
        let reader = NodeSstReader::open(label, finish.body).unwrap();
        let batches = reader.scan().unwrap();
        let b = &batches[0];
        let overflow_col = b.column_by_name(OVERFLOW_JSON).unwrap().as_string::<i32>();
        assert_eq!(overflow_col.value(0), payload);
    }

    #[test]
    fn schema_version_tracks_min_max() {
        let label = person_label();
        let mut w = NodeSstWriter::new(label.clone(), NodeSstWriterOptions::default()).unwrap();
        w.write_batch(&build_batch(&[
            (1, false, 1, Some("a"), Some(1), 5, None),
            (2, false, 2, Some("b"), Some(2), 7, None),
            (3, false, 3, Some("c"), Some(3), 6, None),
        ]))
        .unwrap();
        let finish = w.finish().unwrap();
        assert_eq!(finish.stats.schema_version_min, 5);
        assert_eq!(finish.stats.schema_version_max, 7);
    }

    #[test]
    fn small_sst_omits_bloom() {
        let label = person_label();
        let mut w = NodeSstWriter::new(label, NodeSstWriterOptions::default()).unwrap();
        // 1 row → body is tiny, well below the 256 KiB threshold.
        w.write_batch(&build_batch(&[(1, false, 1, Some("a"), Some(1), 0, None)]))
            .unwrap();
        let finish = w.finish().unwrap();
        assert!(finish.bloom.is_none());
        assert!(finish.body.len() < 256 * 1024);
    }

    #[test]
    fn property_stats_capture_int32_min_max_and_nulls() {
        let label = person_label();
        let mut w = NodeSstWriter::new(label, NodeSstWriterOptions::default()).unwrap();
        // ages: 30, NULL, 18, 99, NULL. min=18, max=99, null_count=2.
        w.write_batch(&build_batch(&[
            (1, false, 1, Some("a"), Some(30), 0, None),
            (2, false, 2, Some("b"), None, 0, None),
            (3, false, 3, Some("c"), Some(18), 0, None),
            (4, false, 4, Some("d"), Some(99), 0, None),
            (5, false, 5, Some("e"), None, 0, None),
        ]))
        .unwrap();
        let finish = w.finish().unwrap();
        let age = finish
            .stats
            .property_stats
            .iter()
            .find(|p| p.name == "prop_age")
            .expect("age stats present");
        assert_eq!(age.null_count, 2);
        assert_eq!(age.min, Some(StatScalar::Int32(18)));
        assert_eq!(age.max, Some(StatScalar::Int32(99)));
    }

    #[test]
    fn property_stats_capture_utf8_min_max() {
        let label = person_label();
        let mut w = NodeSstWriter::new(label, NodeSstWriterOptions::default()).unwrap();
        w.write_batch(&build_batch(&[
            (1, false, 1, Some("Charlie"), Some(1), 0, None),
            (2, false, 2, Some("Alice"), Some(2), 0, None),
            (3, false, 3, Some("Bob"), Some(3), 0, None),
            (4, false, 4, Some("Zoe"), Some(4), 0, None),
        ]))
        .unwrap();
        let finish = w.finish().unwrap();
        let name = finish
            .stats
            .property_stats
            .iter()
            .find(|p| p.name == "prop_name")
            .expect("name stats present");
        assert_eq!(name.null_count, 0);
        assert_eq!(name.min, Some(StatScalar::Utf8("Alice".into())));
        assert_eq!(name.max, Some(StatScalar::Utf8("Zoe".into())));
    }

    #[test]
    fn property_stats_full_null_column_keeps_min_max_none() {
        let label = person_label();
        let mut w = NodeSstWriter::new(label, NodeSstWriterOptions::default()).unwrap();
        // All `age` values NULL.
        w.write_batch(&build_batch(&[
            (1, false, 1, Some("a"), None, 0, None),
            (2, false, 2, Some("b"), None, 0, None),
        ]))
        .unwrap();
        let finish = w.finish().unwrap();
        let age = finish
            .stats
            .property_stats
            .iter()
            .find(|p| p.name == "prop_age")
            .expect("age stats present");
        assert_eq!(age.null_count, 2);
        assert_eq!(age.min, None);
        assert_eq!(age.max, None);
    }

    #[test]
    fn property_stats_merge_across_row_groups() {
        let label = person_label();
        // Force two row groups so stats have to be merged across them.
        let opts = NodeSstWriterOptions {
            row_group_target_rows: 2,
            ..NodeSstWriterOptions::default()
        };
        let mut w = NodeSstWriter::new(label, opts).unwrap();
        // RG1: ages 50, 60. RG2: ages 10, 90. Merged: min=10, max=90.
        w.write_batch(&build_batch(&[
            (1, false, 1, Some("a"), Some(50), 0, None),
            (2, false, 2, Some("b"), Some(60), 0, None),
            (3, false, 3, Some("c"), Some(10), 0, None),
            (4, false, 4, Some("d"), Some(90), 0, None),
        ]))
        .unwrap();
        let finish = w.finish().unwrap();
        let age = finish
            .stats
            .property_stats
            .iter()
            .find(|p| p.name == "prop_age")
            .expect("age stats present");
        assert_eq!(age.min, Some(StatScalar::Int32(10)));
        assert_eq!(age.max, Some(StatScalar::Int32(90)));
    }

    #[test]
    fn property_stats_capture_ndv_estimate() {
        // 6 unique names → HLL estimate should fall in [5, 8].
        let label = person_label();
        let mut w = NodeSstWriter::new(label, NodeSstWriterOptions::default()).unwrap();
        w.write_batch(&build_batch(&[
            (1, false, 1, Some("Alice"), Some(30), 0, None),
            (2, false, 2, Some("Bob"), Some(25), 0, None),
            (3, false, 3, Some("Carol"), Some(35), 0, None),
            (4, false, 4, Some("Dave"), Some(28), 0, None),
            (5, false, 5, Some("Eve"), Some(40), 0, None),
            (6, false, 6, Some("Frank"), Some(33), 0, None),
        ]))
        .unwrap();
        let finish = w.finish().unwrap();
        let name = finish
            .stats
            .property_stats
            .iter()
            .find(|p| p.name == "prop_name")
            .expect("name stats present");
        let sketch = name.ndv_estimate.as_ref().expect("HLL sketch attached");
        let hll = crate::sst::hll::Hll::from_bytes(sketch.as_bytes()).unwrap();
        let est = hll.estimate();
        assert!(
            (5..=8).contains(&est),
            "expected ndv ~6, got {} (sketch {} bytes)",
            est,
            sketch.as_bytes().len()
        );

        // The age column also gets a sketch — 6 distinct ints.
        let age = finish
            .stats
            .property_stats
            .iter()
            .find(|p| p.name == "prop_age")
            .expect("age stats present");
        let age_sketch = age.ndv_estimate.as_ref().expect("age sketch present");
        let age_hll = crate::sst::hll::Hll::from_bytes(age_sketch.as_bytes()).unwrap();
        let age_est = age_hll.estimate();
        assert!(
            (5..=8).contains(&age_est),
            "expected age ndv ~6, got {}",
            age_est
        );
    }

    #[test]
    fn property_stats_ndv_estimate_merges_across_row_groups() {
        // Two row groups, distinct names across both. Total 4 unique names.
        let label = person_label();
        let opts = NodeSstWriterOptions {
            row_group_target_rows: 2,
            ..NodeSstWriterOptions::default()
        };
        let mut w = NodeSstWriter::new(label, opts).unwrap();
        w.write_batch(&build_batch(&[
            (1, false, 1, Some("Alice"), Some(30), 0, None),
            (2, false, 2, Some("Bob"), Some(25), 0, None),
            (3, false, 3, Some("Carol"), Some(35), 0, None),
            (4, false, 4, Some("Dave"), Some(28), 0, None),
        ]))
        .unwrap();
        let finish = w.finish().unwrap();
        let name = finish
            .stats
            .property_stats
            .iter()
            .find(|p| p.name == "prop_name")
            .expect("name stats present");
        let hll = crate::sst::hll::Hll::from_bytes(name.ndv_estimate.as_ref().unwrap().as_bytes())
            .unwrap();
        // 4 unique names across two row groups — HLL is per-writer (not
        // per-row-group), so the merge happens during `write_batch`, not
        // post-hoc. Either way: 4 distinct → estimate close to 4.
        assert!(
            (3..=6).contains(&hll.estimate()),
            "expected ndv ~4, got {}",
            hll.estimate()
        );
    }

    #[test]
    fn property_stats_all_null_column_skips_ndv() {
        let label = person_label();
        let mut w = NodeSstWriter::new(label, NodeSstWriterOptions::default()).unwrap();
        w.write_batch(&build_batch(&[
            (1, false, 1, Some("a"), None, 0, None),
            (2, false, 2, Some("b"), None, 0, None),
        ]))
        .unwrap();
        let finish = w.finish().unwrap();
        let age = finish
            .stats
            .property_stats
            .iter()
            .find(|p| p.name == "prop_age")
            .expect("age stats present");
        // No non-null ages → HLL never touched → sketch absent.
        assert!(
            age.ndv_estimate.is_none(),
            "all-null column should not ship an HLL sketch"
        );
    }

    #[test]
    fn property_stats_empty_label_returns_empty_vec() {
        let label = LabelDef {
            name: "Empty".into(),
            properties: vec![],
        };
        let mut w = NodeSstWriter::new(label, NodeSstWriterOptions::default()).unwrap();
        // Build a batch with just engine columns — no declared props.
        let schema = node_arrow_schema(&LabelDef {
            name: "Empty".into(),
            properties: vec![],
        });
        let mut nid = FixedSizeBinaryBuilder::with_capacity(1, 16);
        nid.append_value([0u8; 16]).unwrap();
        let mut tomb = BooleanBuilder::with_capacity(1);
        tomb.append_value(false);
        let mut lsn = UInt64Builder::with_capacity(1);
        lsn.append_value(1);
        // `node_arrow_schema` now carries a `__labels` `List<UInt32>` column at
        // slot index 3 (between `lsn` and the overflow JSON); emit an empty
        // label list so the batch matches the schema's field count.
        let mut labels =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::UInt32Builder::new());
        labels.append(true);
        let mut overflow = StringBuilder::with_capacity(1, 0);
        overflow.append_null();
        let mut sv = UInt64Builder::with_capacity(1);
        sv.append_value(0);
        let columns: Vec<ArrayRef> = vec![
            Arc::new(nid.finish()),
            Arc::new(tomb.finish()),
            Arc::new(lsn.finish()),
            Arc::new(labels.finish()),
            Arc::new(overflow.finish()),
            Arc::new(sv.finish()),
            Arc::new(BinaryArray::new_null(1)),
        ];
        let batch = RecordBatch::try_new(schema, columns).unwrap();
        w.write_batch(&batch).unwrap();
        let finish = w.finish().unwrap();
        assert!(finish.stats.property_stats.is_empty());
    }

    // ─── scan_with_predicates ────────────────────────────────────

    fn build_age_split_sst(ages_per_rg: &[Vec<Option<i32>>]) -> (LabelDef, Bytes) {
        // All chunks must share a length so we can pick a single
        // `row_group_target_rows` that splits the body at chunk boundaries.
        let chunk_size = ages_per_rg[0].len();
        assert!(
            ages_per_rg.iter().all(|r| r.len() == chunk_size),
            "all row-group chunks must share length for uniform RG split",
        );
        let label = person_label();
        let opts = NodeSstWriterOptions {
            row_group_target_rows: chunk_size,
            ..NodeSstWriterOptions::default()
        };
        let mut w = NodeSstWriter::new(label.clone(), opts).unwrap();
        let mut id_seq: u8 = 1;
        let mut rows: Vec<Row<'_>> = Vec::new();
        for rg in ages_per_rg {
            for age in rg {
                rows.push((id_seq, false, id_seq as u64, Some("x"), *age, 0u64, None));
                id_seq += 1;
            }
        }
        let batch = build_batch(&rows);
        w.write_batch(&batch).unwrap();
        let finish = w.finish().unwrap();
        (label, finish.body)
    }

    #[test]
    fn scan_with_empty_predicates_returns_all_rows() {
        let (label, body) = build_age_split_sst(&[vec![Some(30), Some(40), Some(50)]]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let batches = reader.scan_with_predicates(&[]).unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 3);
    }

    #[test]
    fn scan_with_predicates_skips_row_group_above_range() {
        // RG1 ages 10,20 ; RG2 ages 80,90. WHERE age < 30 → only RG1.
        let (label, body) =
            build_age_split_sst(&[vec![Some(10), Some(20)], vec![Some(80), Some(90)]]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let predicate = ScanPredicate::Lt {
            column: "age".into(),
            value: StatScalar::Int32(30),
        };
        let batches = reader.scan_with_predicates(&[predicate]).unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        // Row-group pruning leaves 2 rows from RG1; row-level filter
        // happens upstream.
        assert_eq!(total, 2);
    }

    #[test]
    fn scan_with_predicates_skips_row_group_below_range() {
        let (label, body) =
            build_age_split_sst(&[vec![Some(10), Some(20)], vec![Some(80), Some(90)]]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let predicate = ScanPredicate::Gt {
            column: "age".into(),
            value: StatScalar::Int32(50),
        };
        let batches = reader.scan_with_predicates(&[predicate]).unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 2);
    }

    #[test]
    fn scan_with_predicates_skips_all_row_groups_when_out_of_range() {
        let (label, body) =
            build_age_split_sst(&[vec![Some(10), Some(20)], vec![Some(80), Some(90)]]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let predicate = ScanPredicate::Gt {
            column: "age".into(),
            value: StatScalar::Int32(999),
        };
        let batches = reader.scan_with_predicates(&[predicate]).unwrap();
        assert!(batches.is_empty(), "every row-group should be skipped");
    }

    #[test]
    fn scan_with_predicates_keeps_all_row_groups_in_range() {
        // RG1 ages 10..30, RG2 ages 20..40 → WHERE age > 5 keeps both.
        let (label, body) = build_age_split_sst(&[
            vec![Some(10), Some(20), Some(30)],
            vec![Some(20), Some(30), Some(40)],
        ]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let predicate = ScanPredicate::Gt {
            column: "age".into(),
            value: StatScalar::Int32(5),
        };
        let batches = reader.scan_with_predicates(&[predicate]).unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 6);
    }

    #[test]
    fn scan_with_predicates_uses_eq_pruning() {
        // RG1 ages 10..30, RG2 ages 80..100. WHERE age = 55 → both skip.
        let (label, body) = build_age_split_sst(&[
            vec![Some(10), Some(20), Some(30)],
            vec![Some(80), Some(90), Some(100)],
        ]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let predicate = ScanPredicate::Eq {
            column: "age".into(),
            value: StatScalar::Int32(55),
        };
        let batches = reader.scan_with_predicates(&[predicate]).unwrap();
        assert!(batches.is_empty());
    }

    #[test]
    fn scan_with_predicates_handles_multi_predicate_and() {
        // RG1 ages 10..30; RG2 ages 50..70. Two predicates:
        // age > 40 → RG1 absent, RG2 keep
        // age < 60 → RG1 keep, RG2 maybepresent (max=70)
        // AND of verdicts = keep iff both MaybePresent. → only RG2 survives.
        let (label, body) = build_age_split_sst(&[
            vec![Some(10), Some(20), Some(30)],
            vec![Some(50), Some(60), Some(70)],
        ]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let predicates = vec![
            ScanPredicate::Gt {
                column: "age".into(),
                value: StatScalar::Int32(40),
            },
            ScanPredicate::Lt {
                column: "age".into(),
                value: StatScalar::Int32(60),
            },
        ];
        let batches = reader.scan_with_predicates(&predicates).unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        // RG2 (3 rows) decodes; row-level filter elsewhere drops to 1.
        assert_eq!(total, 3);
    }

    #[test]
    fn scan_with_predicates_passes_through_when_column_undeclared() {
        // Predicate column not declared in label → defensive
        // MaybePresent → full scan (no pruning).
        let (label, body) = build_age_split_sst(&[vec![Some(30), Some(40)]]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let predicate = ScanPredicate::Eq {
            column: "doesnotexist".into(),
            value: StatScalar::Int32(99),
        };
        let batches = reader.scan_with_predicates(&[predicate]).unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 2);
    }

    #[test]
    fn scan_with_predicates_handles_is_null() {
        // RG1 mixes nulls; RG2 has no nulls. WHERE age IS NULL → RG1 keep,
        // RG2 absent.
        let (label, body) = build_age_split_sst(&[
            vec![Some(10), None, Some(30)],
            vec![Some(40), Some(50), Some(60)],
        ]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let predicate = ScanPredicate::IsNull {
            column: "age".into(),
        };
        let batches = reader.scan_with_predicates(&[predicate]).unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 3); // RG1 only
    }

    // ─── projection ──────────────────────────────────────────────

    #[test]
    fn scan_with_projection_some_includes_only_requested_property_columns() {
        let (label, body) = build_age_split_sst(&[vec![Some(30), Some(40)]]);
        let reader = NodeSstReader::open(label, body).unwrap();
        // Project only `age`; `name` is NOT requested.
        let proj = vec!["age".to_string()];
        let batches = reader
            .scan_with_predicates_and_projection(&[], Some(&proj))
            .unwrap();
        let batch = &batches[0];
        // Engine columns + age must be present; name must NOT be.
        assert!(batch.column_by_name(COL_NODE_ID).is_some());
        assert!(batch.column_by_name(COL_TOMBSTONE).is_some());
        assert!(batch.column_by_name(COL_LSN).is_some());
        assert!(batch.column_by_name(SCHEMA_VERSION).is_some());
        assert!(
            batch.column_by_name(OVERFLOW_JSON).is_none(),
            "a declared-only projection must not fetch the potentially wide overflow stream"
        );
        // `__labels` must survive projection: it is the id-primary source of
        // truth for a row's label set, and dropping it makes label scans return
        // nothing (its Parquet leaf is nested, so the mask matches on path root).
        assert!(
            batch.column_by_name(COL_LABELS).is_some(),
            "__labels must always be kept in a projected scan"
        );
        assert!(batch.column_by_name("prop_age").is_some());
        assert!(
            batch.column_by_name("prop_name").is_none(),
            "name should have been projected out, columns={:?}",
            batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn scan_projection_keeps_overflow_only_for_ad_hoc_properties() {
        let label = person_label();
        let mut writer =
            NodeSstWriter::new(label.clone(), NodeSstWriterOptions::default()).unwrap();
        writer
            .write_batch(&build_batch(&[(
                7,
                false,
                99,
                Some("X"),
                Some(7),
                1,
                Some(r#"{"city":"Cuenca"}"#),
            )]))
            .unwrap();
        let reader = NodeSstReader::open(label, writer.finish().unwrap().body).unwrap();
        let projection = vec!["city".to_string()];
        let batches = reader
            .scan_with_predicates_and_projection(&[], Some(&projection))
            .unwrap();
        assert!(
            batches[0].column_by_name(OVERFLOW_JSON).is_some(),
            "an ad-hoc property still requires the overflow stream"
        );
        assert!(
            batches[0].column_by_name("prop_name").is_none(),
            "unrequested declared columns must remain projected out"
        );
    }

    #[test]
    fn scan_with_projection_none_reads_every_declared_column() {
        let (label, body) = build_age_split_sst(&[vec![Some(30)]]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let batches = reader
            .scan_with_predicates_and_projection(&[], None)
            .unwrap();
        let batch = &batches[0];
        assert!(batch.column_by_name("prop_age").is_some());
        assert!(batch.column_by_name("prop_name").is_some());
    }

    #[test]
    fn scan_with_projection_empty_keeps_only_engine_columns() {
        let (label, body) = build_age_split_sst(&[vec![Some(30)]]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let proj: Vec<String> = Vec::new();
        let batches = reader
            .scan_with_predicates_and_projection(&[], Some(&proj))
            .unwrap();
        let batch = &batches[0];
        assert!(batch.column_by_name(COL_NODE_ID).is_some());
        assert!(
            batch.column_by_name(OVERFLOW_JSON).is_none(),
            "an id-only projection must not read overflow pages"
        );
        assert!(batch.column_by_name("prop_name").is_none());
        assert!(batch.column_by_name("prop_age").is_none());
    }

    #[test]
    fn scan_with_projection_unknown_property_is_silently_skipped() {
        let (label, body) = build_age_split_sst(&[vec![Some(30)]]);
        let reader = NodeSstReader::open(label, body).unwrap();
        let proj = vec!["does_not_exist".to_string(), "age".to_string()];
        let batches = reader
            .scan_with_predicates_and_projection(&[], Some(&proj))
            .unwrap();
        let batch = &batches[0];
        // Engine + age present; missing property simply not included.
        assert!(batch.column_by_name("prop_age").is_some());
    }

    /// 12 rows at 4 per row group → 3 row groups over seeds 1..=12.
    fn build_multi_row_group_sst() -> (LabelDef, Bytes) {
        let label = person_label();
        let opts = NodeSstWriterOptions {
            row_group_target_rows: 4,
            ..Default::default()
        };
        let mut w = NodeSstWriter::new(label.clone(), opts).unwrap();
        let rows: Vec<Row<'_>> = (1..=12u8)
            .map(|seed| (seed, false, 10 + seed as u64, Some("n"), Some(1), 1, None))
            .collect();
        w.write_batch(&build_batch(&rows)).unwrap();
        (label, w.finish().unwrap().body)
    }

    fn seed_key(seed: u8) -> [u8; 16] {
        let mut k = [0u8; 16];
        k[15] = seed;
        k
    }

    async fn put_node_body(
        store: &Arc<dyn ObjectStore>,
        path: &ObjectPath,
        body: Bytes,
    ) -> ObjectMeta {
        store.put(path, PutPayload::from(body)).await.unwrap();
        store.head(path).await.unwrap()
    }

    #[tokio::test]
    async fn async_node_paths_are_pinned_ranged_and_compatible() {
        let (label, body) = build_multi_row_group_sst();
        let probe = NodeRangeProbeStore::new(Duration::ZERO);
        let store: Arc<dyn ObjectStore> = probe.clone();
        let path = ObjectPath::from("nodes/all-async.parquet");
        put_node_body(&store, &path, body.clone()).await;
        // Ignore the fixture helper's explicit HEAD; each API below must add
        // exactly one pinning HEAD of its own.
        let initial_heads = probe.state.heads.load(AtomicOrdering::SeqCst);

        let metadata = load_node_sst_metadata_async(store.clone(), path.clone(), body.len() as u64)
            .await
            .unwrap();
        assert_eq!(metadata.num_row_groups(), 3);

        let (targeted, _) = targeted_scan_async(
            store.clone(),
            path.clone(),
            body.len() as u64,
            &label,
            &seed_key(6),
            Some(metadata.clone()),
        )
        .await
        .unwrap();
        assert_eq!(targeted.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);

        let selected = scan_row_groups_async(
            store.clone(),
            path.clone(),
            body.len() as u64,
            &label,
            vec![2],
            Some(metadata.clone()),
        )
        .await
        .unwrap();
        assert_eq!(selected.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);

        let keys = Arc::new(HashSet::from([seed_key(6)]));
        let filtered = scan_row_groups_for_keys_async(
            store.clone(),
            path.clone(),
            body.len() as u64,
            &label,
            vec![1],
            keys,
            Some(metadata.clone()),
        )
        .await
        .unwrap();
        assert_eq!(filtered.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);

        let ordinals = scan_rows_by_ordinals_async(
            store.clone(),
            path.clone(),
            body.len() as u64,
            &label,
            vec![0, 11],
            Some(metadata.clone()),
        )
        .await
        .unwrap();
        assert_eq!(ordinals.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);

        let (mut lazy, lazy_metadata) = scan_with_predicates_and_projection_async(
            store,
            path,
            body.len() as u64,
            &label,
            &[],
            None,
            Some(metadata),
        )
        .await
        .unwrap();
        assert_eq!(lazy_metadata.num_row_groups(), 3);
        assert!(lazy.next_row_group().await.unwrap().is_some());
        assert!(lazy.stats().bytes_read() > 0);
        assert!(lazy.stats().requests() > 0);

        assert_eq!(
            probe.state.heads.load(AtomicOrdering::SeqCst) - initial_heads,
            1,
            "the create-only object is HEADed once per process; every later \
             async API reuses that answer"
        );
        assert_eq!(
            probe.state.full_gets.load(AtomicOrdering::SeqCst),
            0,
            "node ranged APIs must never issue an unbounded full-body GET"
        );
        assert_eq!(
            probe
                .state
                .missing_generation_pin
                .load(AtomicOrdering::SeqCst),
            0,
            "every physical range must carry version or If-Match"
        );
        assert!(probe.state.ranged_gets.load(AtomicOrdering::SeqCst) > 0);
    }

    #[tokio::test]
    async fn descriptor_size_mismatch_fails_before_any_data_range() {
        let (_label, body) = build_multi_row_group_sst();
        let probe = NodeRangeProbeStore::new(Duration::ZERO);
        let store: Arc<dyn ObjectStore> = probe.clone();
        let path = ObjectPath::from("nodes/size-mismatch.parquet");
        put_node_body(&store, &path, body.clone()).await;
        let before_ranges = probe.state.ranged_gets.load(AtomicOrdering::SeqCst);

        let error = load_node_sst_metadata_async(store, path, body.len() as u64 + 1)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Corrupted { .. }));
        assert_eq!(
            probe.state.ranged_gets.load(AtomicOrdering::SeqCst),
            before_ranges,
            "descriptor mismatch must stop before Parquet range reads"
        );
    }

    #[tokio::test]
    async fn generation_change_after_pin_is_rejected() {
        let (_label, body) = build_multi_row_group_sst();
        let probe = NodeRangeProbeStore::new(Duration::ZERO);
        let store: Arc<dyn ObjectStore> = probe.clone();
        let path = ObjectPath::from("nodes/replaced.parquet");
        let meta = put_node_body(&store, &path, body.clone()).await;
        let source =
            PinnedObjectRangeSource::from_meta_with_cache(store.clone(), meta, None).unwrap();
        let mut reader = ObjectStoreRangedReader::from_source(source, None);

        let replacement = Bytes::from(vec![0x5a; body.len()]);
        store
            .put(&path, PutPayload::from(replacement))
            .await
            .unwrap();
        let error = AsyncFileReader::get_bytes(&mut reader, 0..8)
            .await
            .unwrap_err();
        assert!(matches!(error, ParquetError::External(_)));
        assert_eq!(
            probe
                .state
                .missing_generation_pin
                .load(AtomicOrdering::SeqCst),
            0
        );
    }

    #[tokio::test]
    async fn warm_node_page_cache_has_zero_remote_bytes_for_new_reader() {
        let (_label, body) = build_multi_row_group_sst();
        let probe = NodeRangeProbeStore::new(Duration::ZERO);
        let store: Arc<dyn ObjectStore> = probe.clone();
        let path = ObjectPath::from("nodes/hot-cache.parquet");
        let meta = put_node_body(&store, &path, body.clone()).await;
        let mut config = RangeCacheConfig::memory_only(1024 * 1024);
        config.max_entry_bytes = 4 * 1024;
        config.page_size_bytes = 4 * 1024;
        config.key_namespace = "node-ranged-hot-cache".into();
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        let end = (body.len() as u64).min(512);
        assert!(end > 64);

        let first_source = PinnedObjectRangeSource::from_meta_with_cache(
            store.clone(),
            meta.clone(),
            Some(cache.clone()),
        )
        .unwrap();
        let first_stats = RangedNodeScanStats::new(first_source.clone());
        let mut first = ObjectStoreRangedReader::from_source(first_source, None);
        let first_bytes = AsyncFileReader::get_bytes(&mut first, 64..end)
            .await
            .unwrap();
        assert_eq!(first_bytes, body.slice(64..end as usize));
        assert_eq!(first_stats.bytes_read(), end - 64);
        assert!(first_stats.remote_bytes_read() > 0);

        let second_source =
            PinnedObjectRangeSource::from_meta_with_cache(store, meta, Some(cache.clone()))
                .unwrap();
        let second_stats = RangedNodeScanStats::new(second_source.clone());
        let mut second = ObjectStoreRangedReader::from_source(second_source, None);
        assert_eq!(
            AsyncFileReader::get_bytes(&mut second, 64..end)
                .await
                .unwrap(),
            first_bytes
        );
        assert_eq!(second_stats.bytes_read(), end - 64);
        assert_eq!(
            second_stats.remote_bytes_read(),
            0,
            "a new reader over a hot generation/page must not hit the store"
        );
        assert!(cache.stats().memory_hits > 0);
    }

    #[tokio::test]
    async fn cached_parquet_metadata_still_short_circuits_all_ranges() {
        let (_label, body) = build_multi_row_group_sst();
        let metadata = parse_node_sst_metadata(&body).unwrap();
        let probe = NodeRangeProbeStore::new(Duration::ZERO);
        let store: Arc<dyn ObjectStore> = probe.clone();
        let path = ObjectPath::from("nodes/cached-metadata.parquet");
        let meta = put_node_body(&store, &path, body).await;
        let source = PinnedObjectRangeSource::from_meta_with_cache(store, meta, None).unwrap();
        let stats = RangedNodeScanStats::new(source.clone());
        let mut reader = ObjectStoreRangedReader::from_source(source, Some(metadata.clone()));
        let before = probe.state.ranged_gets.load(AtomicOrdering::SeqCst);

        let returned = AsyncFileReader::get_metadata(&mut reader, None)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&returned, &metadata));
        assert_eq!(stats.bytes_read(), 0);
        assert_eq!(stats.remote_bytes_read(), 0);
        assert_eq!(probe.state.ranged_gets.load(AtomicOrdering::SeqCst), before);
    }

    #[tokio::test]
    async fn parquet_batch_ranges_are_generation_pinned_and_capped_at_sixteen() {
        let (_label, body) = build_multi_row_group_sst();
        let probe = NodeRangeProbeStore::new(Duration::from_millis(2));
        let store: Arc<dyn ObjectStore> = probe.clone();
        let path = ObjectPath::from("nodes/batch-limit.parquet");
        let meta = put_node_body(&store, &path, body.clone()).await;
        let source = PinnedObjectRangeSource::from_meta_with_cache(store, meta, None).unwrap();
        let mut reader = ObjectStoreRangedReader::from_source(source, None);
        let range_count = body.len().min(32);
        let ranges: Vec<_> = (0..range_count)
            .map(|offset| offset as u64..offset as u64 + 1)
            .collect();
        let chunks = AsyncFileReader::get_byte_ranges(&mut reader, ranges)
            .await
            .unwrap();
        assert_eq!(chunks.len(), range_count);
        assert!(
            probe.state.max_active.load(AtomicOrdering::SeqCst) <= 16,
            "common source must cap physical GET concurrency at 16"
        );
        assert_eq!(
            probe
                .state
                .missing_generation_pin
                .load(AtomicOrdering::SeqCst),
            0
        );
        assert_eq!(probe.state.full_gets.load(AtomicOrdering::SeqCst), 0);
    }

    #[test]
    fn row_groups_for_keys_prunes_by_node_id_stats() {
        let (_label, body) = build_multi_row_group_sst();
        let md = parse_node_sst_metadata(&body).unwrap();
        assert_eq!(md.num_row_groups(), 3);

        // Keys in row group 0 (seeds 1..=4) and 2 (seeds 9..=12) only.
        let keys = [seed_key(2), seed_key(3), seed_key(10)];
        assert_eq!(row_groups_for_keys(&md, &keys).unwrap(), vec![0, 2]);
        // A key between row groups' rows still maps to exactly its group.
        assert_eq!(row_groups_for_keys(&md, &[seed_key(6)]).unwrap(), vec![1]);
        // Out-of-range keys prune everything.
        assert_eq!(
            row_groups_for_keys(&md, &[seed_key(0), seed_key(200)]).unwrap(),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn scan_row_groups_split_reassembles_footer_row_counts() {
        let (label, body) = build_multi_row_group_sst();
        let md = parse_node_sst_metadata(&body).unwrap();
        let reader = NodeSstReader::open(label, body).unwrap();

        let selected = vec![0usize, 2];
        let batches = reader.scan_row_groups(selected.clone()).unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 8, "two row groups of 4 rows each");

        let split = split_batches_by_row_group(&md, &selected, batches).unwrap();
        assert_eq!(split.len(), 2);
        for (rg, group) in &split {
            let rows: usize = group.iter().map(|b| b.num_rows()).sum();
            assert_eq!(rows, md.row_group(*rg).num_rows() as usize);
        }
        // Row group 2 holds seeds 9..=12; its first row must be seed 9.
        let (rg, group) = &split[1];
        assert_eq!(*rg, 2);
        let id_col = group[0]
            .column_by_name(COL_NODE_ID)
            .unwrap()
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();
        assert_eq!(id_col.value(0), seed_key(9));
    }

    #[test]
    fn split_batches_rejects_row_count_mismatch() {
        let (label, body) = build_multi_row_group_sst();
        let md = parse_node_sst_metadata(&body).unwrap();
        let reader = NodeSstReader::open(label, body).unwrap();
        let batches = reader.scan_row_groups(vec![0]).unwrap();
        // Claiming two row groups for one row group's rows must fail, so a
        // partial decode can never be cached as a complete row group.
        assert!(split_batches_by_row_group(&md, &[0, 1], batches).is_err());
    }
}
