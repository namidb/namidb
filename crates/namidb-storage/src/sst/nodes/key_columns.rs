//! Typed key columns inside node-property pages (`.npp` format 2, 3.7).
//!
//! A node-property page object stores every cell of a node SST property by
//! property, as canonical values inside zstd pages (format 1). Reading one
//! small property of many nodes (a date to filter on, an id to sort by)
//! through those pages decodes a 32-byte row record and a canonical value per
//! cell. Format 2 appends one more section to the object: for every property
//! whose non-null values in the SST are all of one small type, a typed,
//! block-compressed column addressed by the SST's physical row ordinal:
//!
//! | Kind | Value encoding (u64, little-endian) |
//! |------|-------------------------------------|
//! | `Bool` (1) | 0 or 1 |
//! | `I64` (2) | two's complement |
//! | `F64` (3) | IEEE-754 bits |
//! | `Str` (4) | UTF-8 bytes, at most [`KEY_COLUMN_MAX_STR_BYTES`] per value |
//! | `Date` (8) | days since 1970-01-01, sign-extended |
//! | `DateTime` (9) | microseconds since the epoch |
//!
//! The kind numbers are the canonical value tags of the same values, so a
//! cell's canonical bytes decide its kind without building a [`Value`].
//!
//! ## Section layout
//!
//! ```text
//! block 0 | block 1 | ... | directory
//! ```
//!
//! Each block covers one window of [`KEY_COLUMN_BLOCK_ROWS`] physical
//! ordinals (`window * BLOCK_ROWS ..`) of one column, only for windows where
//! the property has at least one cell, and is one zstd frame of:
//! `present bitmap | non-null bitmap | values`. A row is *present* when the
//! node's property map has the key (an explicit `null` included) and
//! *non-null* when its value is not `null`. Fixed-width values are one u64
//! per non-null row in ordinal order; strings are one u32 length per non-null
//! row followed by the concatenated bytes.
//!
//! The directory (magic `NPPKCD01`, column count, block rows, then one entry
//! per column followed by its block entries) records for every block its
//! window, offset, lengths, CRC32 of the compressed frame, present and
//! non-null counts and, for the numeric kinds, the minimum and maximum of its
//! non-null values. The object header records the section's offset and
//! length and the directory's length and CRC32; the header CRC is bound by
//! the footer, so the whole section is covered by checksums.
//!
//! A column is a copy of what the property pages of the same object hold: a
//! reader may use either and gets the same cell. The section is immutable
//! with its object, which is immutable with its SST: a key column can never
//! be newer or older than the rows of its SST. Rows of newer SSTs and of the
//! memtable shadow it exactly as they shadow the SST's pages.

use std::sync::Arc;

use namidb_core::Value;

use crate::error::{Error, Result};

/// Physical ordinals per key-column block.
pub const KEY_COLUMN_BLOCK_ROWS: u32 = 65_536;
/// Longest string value (bytes) a `Str` key column holds; a property with
/// any longer value gets no column.
pub const KEY_COLUMN_MAX_STR_BYTES: usize = 64;
const BITMAP_WORDS: usize = (KEY_COLUMN_BLOCK_ROWS as usize) / 64;
const BITMAP_BYTES: usize = (KEY_COLUMN_BLOCK_ROWS as usize) / 8;
pub(crate) const DIRECTORY_MAGIC: [u8; 8] = *b"NPPKCD01";
const DIRECTORY_FIXED_LEN: usize = 16;
const COLUMN_ENTRY_LEN: usize = 36;
const BLOCK_ENTRY_LEN: usize = 52;
const FLAG_MIN_MAX: u8 = 1;

/// Value kind of a key column (the canonical value tag).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum KeyColumnKind {
    Bool = 1,
    I64 = 2,
    F64 = 3,
    Str = 4,
    Date = 8,
    DateTime = 9,
}

impl KeyColumnKind {
    fn from_tag(tag: u8) -> Option<Self> {
        Some(match tag {
            1 => Self::Bool,
            2 => Self::I64,
            3 => Self::F64,
            4 => Self::Str,
            8 => Self::Date,
            9 => Self::DateTime,
            _ => return None,
        })
    }

    fn numeric(self) -> bool {
        !matches!(self, Self::Str)
    }
}

/// One cell of a key column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KeyCell<'a> {
    /// The node has no such key.
    Absent,
    /// The key is present with a `null` value.
    Null,
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(&'a str),
    Date(i32),
    DateTime(i64),
}

impl KeyCell<'_> {
    /// The cell as a property value: `None` when absent, `Some(Value::Null)`
    /// for an explicit null.
    pub fn to_value(self) -> Option<Value> {
        Some(match self {
            KeyCell::Absent => return None,
            KeyCell::Null => Value::Null,
            KeyCell::Bool(value) => Value::Bool(value),
            KeyCell::I64(value) => Value::I64(value),
            KeyCell::F64(value) => Value::F64(value),
            KeyCell::Str(value) => Value::Str(value.to_string()),
            KeyCell::Date(value) => Value::Date(value),
            KeyCell::DateTime(value) => Value::DateTime(value),
        })
    }
}

/// Parse a canonical fixed-width or short-string value into `(kind, bits,
/// string bytes)`. `None` for any other value.
fn parse_canonical(bytes: &[u8]) -> Option<(KeyColumnKind, u64, &[u8])> {
    let (&tag, rest) = bytes.split_first()?;
    let kind = KeyColumnKind::from_tag(tag)?;
    let bits = match kind {
        KeyColumnKind::Bool => match rest {
            [0] => 0,
            [1] => 1,
            _ => return None,
        },
        KeyColumnKind::I64 | KeyColumnKind::F64 | KeyColumnKind::DateTime => {
            u64::from_le_bytes(rest.try_into().ok()?)
        }
        KeyColumnKind::Date => i32::from_le_bytes(rest.try_into().ok()?) as i64 as u64,
        KeyColumnKind::Str => {
            if rest.len() < 4 {
                return None;
            }
            let len = u32::from_le_bytes(rest[..4].try_into().ok()?) as usize;
            let text = &rest[4..];
            if text.len() != len || len > KEY_COLUMN_MAX_STR_BYTES {
                return None;
            }
            std::str::from_utf8(text).ok()?;
            return Some((kind, 0, text));
        }
    };
    Some((kind, bits, &[]))
}

/// Longest canonical encoding a key-column cell can have.
pub(crate) const KEY_COLUMN_MAX_CANONICAL_BYTES: usize = 1 + 4 + KEY_COLUMN_MAX_STR_BYTES;

fn ordered(kind: KeyColumnKind, bits: u64) -> Option<f64> {
    // Numeric order of a fixed-width value, for block min/max. `f64` holds
    // every i64 the block compares only approximately, so min/max are kept
    // as raw bits and compared exactly below; this is used for NaN only.
    match kind {
        KeyColumnKind::F64 => {
            let value = f64::from_bits(bits);
            (!value.is_nan()).then_some(value)
        }
        _ => Some(0.0),
    }
}

fn less(kind: KeyColumnKind, a: u64, b: u64) -> bool {
    match kind {
        KeyColumnKind::F64 => f64::from_bits(a) < f64::from_bits(b),
        _ => (a as i64) < (b as i64),
    }
}

/// Builds the key column of one property from its cells, which arrive in
/// ascending ordinal order. Stops (and drops what it built) at the first
/// cell that does not fit one kind.
pub(crate) struct KeyColumnBuilder {
    property_id: u32,
    kind: Option<KeyColumnKind>,
    viable: bool,
    window: Option<u32>,
    /// Last ordinal pushed: values are stored in push order and addressed
    /// by rank, so ordinals must ascend strictly.
    last_ordinal: Option<u64>,
    present: Vec<u64>,
    non_null: Vec<u64>,
    fixed: Vec<u64>,
    str_lens: Vec<u32>,
    str_bytes: Vec<u8>,
    min_max: Option<(u64, u64)>,
    block_present: u32,
    block_non_null: u32,
    present_count: u64,
    non_null_count: u64,
    blocks: Vec<BlockEntry>,
    /// Compressed blocks of this column, in window order: the last ones in
    /// memory, earlier ones spilled to a scratch file past
    /// [`FRAME_SPILL_BYTES`], so building keeps a flat memory footprint.
    frames: Vec<u8>,
    spill: Option<std::fs::File>,
    spilled: u64,
}

impl KeyColumnBuilder {
    /// Bytes this builder holds in memory: its window buffers (kept at their
    /// high-water capacity), compressed frames not yet spilled and the block
    /// list.
    pub(crate) fn buffered_bytes(&self) -> usize {
        self.present.capacity() * 8
            + self.non_null.capacity() * 8
            + self.fixed.capacity() * 8
            + self.str_lens.capacity() * 4
            + self.str_bytes.capacity()
            + self.frames.capacity()
            + self.blocks.capacity() * std::mem::size_of::<BlockEntry>()
    }
}

/// Compressed bytes a column keeps in memory before spilling them.
const FRAME_SPILL_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
struct BlockEntry {
    window: u32,
    offset: u64,
    compressed_len: u32,
    decoded_len: u32,
    crc32: u32,
    present: u32,
    non_null: u32,
    min_max: Option<(u64, u64)>,
}

/// A finished column, ready to be placed in the section.
pub(crate) struct FinishedKeyColumn {
    property_id: u32,
    kind: KeyColumnKind,
    present_count: u64,
    non_null_count: u64,
    blocks: Vec<BlockEntry>,
    frames: Vec<u8>,
    spill: Option<std::fs::File>,
    spilled: u64,
}

impl KeyColumnBuilder {
    pub(crate) fn new(property_id: u32) -> Self {
        Self {
            property_id,
            kind: None,
            viable: true,
            window: None,
            last_ordinal: None,
            present: Vec::new(),
            non_null: Vec::new(),
            fixed: Vec::new(),
            str_lens: Vec::new(),
            str_bytes: Vec::new(),
            min_max: None,
            block_present: 0,
            block_non_null: 0,
            present_count: 0,
            non_null_count: 0,
            blocks: Vec::new(),
            frames: Vec::new(),
            spill: None,
            spilled: 0,
        }
    }

    pub(crate) fn viable(&self) -> bool {
        self.viable
    }

    fn abandon(&mut self) {
        self.viable = false;
        self.present = Vec::new();
        self.non_null = Vec::new();
        self.fixed = Vec::new();
        self.str_lens = Vec::new();
        self.str_bytes = Vec::new();
        self.blocks = Vec::new();
        self.frames = Vec::new();
        self.spill = None;
        self.spilled = 0;
    }

    /// One cell: `value` is the canonical encoding of a non-null value, or
    /// `None` for an explicit null. Ordinals must ascend strictly.
    pub(crate) fn push(&mut self, ordinal: u64, value: Option<&[u8]>) -> Result<()> {
        if !self.viable {
            return Ok(());
        }
        if self.last_ordinal.is_some_and(|last| ordinal <= last) {
            return Err(Error::invariant("key-column cells out of ordinal order"));
        }
        self.last_ordinal = Some(ordinal);
        let parsed = match value {
            None => None,
            Some(bytes) => match parse_canonical(bytes) {
                Some(parsed) if self.kind.is_none_or(|kind| kind == parsed.0) => Some(parsed),
                _ => {
                    self.abandon();
                    return Ok(());
                }
            },
        };
        let window = u32::try_from(ordinal / u64::from(KEY_COLUMN_BLOCK_ROWS))
            .map_err(|_| Error::invariant("key-column window exceeds u32"))?;
        if self.window != Some(window) {
            if self.window.is_some_and(|open| window < open) {
                return Err(Error::invariant("key-column cells out of ordinal order"));
            }
            self.close_block()?;
            if !self.viable {
                return Ok(());
            }
            self.window = Some(window);
            self.present = vec![0; BITMAP_WORDS];
            self.non_null = vec![0; BITMAP_WORDS];
        }
        let slot = (ordinal % u64::from(KEY_COLUMN_BLOCK_ROWS)) as usize;
        let (word, bit) = (slot / 64, 1u64 << (slot % 64));
        if self.present[word] & bit != 0 {
            return Err(Error::invariant("key-column cell repeated for one ordinal"));
        }
        self.present[word] |= bit;
        self.block_present += 1;
        self.present_count += 1;
        if let Some((kind, bits, text)) = parsed {
            self.kind = Some(kind);
            self.non_null[word] |= bit;
            self.block_non_null += 1;
            self.non_null_count += 1;
            if kind == KeyColumnKind::Str {
                self.str_lens.push(text.len() as u32);
                self.str_bytes.extend_from_slice(text);
            } else {
                self.fixed.push(bits);
                if ordered(kind, bits).is_some() {
                    self.min_max = Some(match self.min_max {
                        None => (bits, bits),
                        Some((min, max)) => (
                            if less(kind, bits, min) { bits } else { min },
                            if less(kind, max, bits) { bits } else { max },
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    fn close_block(&mut self) -> Result<()> {
        let Some(window) = self.window.take() else {
            return Ok(());
        };
        let mut raw = Vec::with_capacity(
            2 * BITMAP_BYTES
                + self.fixed.len() * 8
                + self.str_lens.len() * 4
                + self.str_bytes.len(),
        );
        for word in self.present.iter().chain(self.non_null.iter()) {
            raw.extend_from_slice(&word.to_le_bytes());
        }
        for bits in &self.fixed {
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        for len in &self.str_lens {
            raw.extend_from_slice(&len.to_le_bytes());
        }
        raw.extend_from_slice(&self.str_bytes);
        let compressed = zstd::bulk::compress(&raw, 3)
            .map_err(|error| Error::invariant(format!("key-column zstd failed: {error}")))?;
        let entry = BlockEntry {
            window,
            offset: self.spilled + self.frames.len() as u64,
            compressed_len: u32::try_from(compressed.len())
                .map_err(|_| Error::invariant("key-column block exceeds u32"))?,
            decoded_len: u32::try_from(raw.len())
                .map_err(|_| Error::invariant("key-column block exceeds u32"))?,
            crc32: crc32fast::hash(&compressed),
            present: self.block_present,
            non_null: self.block_non_null,
            min_max: self.min_max.take(),
        };
        self.frames.extend_from_slice(&compressed);
        self.blocks.push(entry);
        self.fixed.clear();
        self.str_lens.clear();
        self.str_bytes.clear();
        self.block_present = 0;
        self.block_non_null = 0;
        if self.frames.len() > FRAME_SPILL_BYTES {
            use std::io::Write;
            if self.spill.is_none() {
                self.spill = Some(crate::sst::paged_index::create_spool_file()?);
            }
            self.spill
                .as_mut()
                .expect("spill file installed")
                .write_all(&self.frames)?;
            self.spilled += self.frames.len() as u64;
            self.frames.clear();
        }
        Ok(())
    }

    /// The finished column, or `None` when the property does not fit one
    /// kind (or holds only nulls).
    pub(crate) fn finish(mut self) -> Result<Option<FinishedKeyColumn>> {
        self.close_block()?;
        let (true, Some(kind)) = (self.viable, self.kind) else {
            return Ok(None);
        };
        Ok(Some(FinishedKeyColumn {
            property_id: self.property_id,
            kind,
            present_count: self.present_count,
            non_null_count: self.non_null_count,
            blocks: self.blocks,
            frames: self.frames,
            spill: self.spill,
            spilled: self.spilled,
        }))
    }
}

/// Accumulates finished columns into the section bytes.
#[derive(Default)]
pub(crate) struct KeyColumnSectionWriter {
    columns: Vec<(FinishedKeyColumn, u64)>,
    len: u64,
}

impl KeyColumnSectionWriter {
    /// Append `column`'s frames to `out` (the section's block area) and
    /// remember where they went.
    pub(crate) fn add(
        &mut self,
        column: FinishedKeyColumn,
        out: &mut impl std::io::Write,
    ) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut column = column;
        if let Some(mut spill) = column.spill.take() {
            spill.seek(SeekFrom::Start(0))?;
            let copied = std::io::copy(&mut (&mut spill).take(column.spilled), out)?;
            if copied != column.spilled {
                return Err(Error::invariant("key-column spill shorter than written"));
            }
        }
        out.write_all(&column.frames)?;
        let base = self.len;
        self.len = self
            .len
            .checked_add(column.spilled + column.frames.len() as u64)
            .ok_or_else(|| Error::invariant("key-column section exceeds u64"))?;
        column.frames = Vec::new();
        self.columns.push((column, base));
        Ok(())
    }

    pub(crate) fn column_count(&self) -> u32 {
        self.columns.len() as u32
    }

    /// The directory bytes, written after every block.
    pub(crate) fn directory(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            DIRECTORY_FIXED_LEN
                + self
                    .columns
                    .iter()
                    .map(|(column, _)| COLUMN_ENTRY_LEN + column.blocks.len() * BLOCK_ENTRY_LEN)
                    .sum::<usize>(),
        );
        out.extend_from_slice(&DIRECTORY_MAGIC);
        out.extend_from_slice(&(self.columns.len() as u32).to_le_bytes());
        out.extend_from_slice(&KEY_COLUMN_BLOCK_ROWS.to_le_bytes());
        for (column, base) in &self.columns {
            out.extend_from_slice(&column.property_id.to_le_bytes());
            out.push(column.kind as u8);
            out.extend_from_slice(&[0; 3]);
            out.extend_from_slice(&(column.blocks.len() as u32).to_le_bytes());
            out.extend_from_slice(&column.present_count.to_le_bytes());
            out.extend_from_slice(&column.non_null_count.to_le_bytes());
            out.extend_from_slice(&[0; 8]);
            for block in &column.blocks {
                out.extend_from_slice(&block.window.to_le_bytes());
                out.extend_from_slice(&block.compressed_len.to_le_bytes());
                out.extend_from_slice(&block.decoded_len.to_le_bytes());
                out.extend_from_slice(&block.crc32.to_le_bytes());
                out.extend_from_slice(&(base + block.offset).to_le_bytes());
                out.extend_from_slice(&block.present.to_le_bytes());
                out.extend_from_slice(&block.non_null.to_le_bytes());
                out.push(if block.min_max.is_some() {
                    FLAG_MIN_MAX
                } else {
                    0
                });
                out.extend_from_slice(&[0; 3]);
                let (min, max) = block.min_max.unwrap_or((0, 0));
                out.extend_from_slice(&min.to_le_bytes());
                out.extend_from_slice(&max.to_le_bytes());
            }
        }
        out
    }

    /// Bytes of the block area written so far.
    pub(crate) fn blocks_len(&self) -> u64 {
        self.len
    }
}

/// Directory entry of one key column, as read back.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyColumnMeta {
    pub property_id: u32,
    pub kind: KeyColumnKind,
    pub present_count: u64,
    pub non_null_count: u64,
    pub blocks: Vec<KeyBlockMeta>,
}

impl KeyColumnMeta {
    /// Heap and inline bytes this directory entry holds while its reader is
    /// open (counted in the reader's resident metadata).
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            // The `Arc` counters and the reader's pointer to it.
            .saturating_add(3 * std::mem::size_of::<usize>())
            .saturating_add(
                self.blocks
                    .capacity()
                    .saturating_mul(std::mem::size_of::<KeyBlockMeta>()),
            )
    }
}

/// Directory entry of one block.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyBlockMeta {
    pub window: u32,
    pub offset: u64,
    pub compressed_len: u32,
    pub decoded_len: u32,
    pub crc32: u32,
    pub present: u32,
    pub non_null: u32,
    /// Raw-bit minimum and maximum of the block's non-null values (numeric
    /// kinds; `None` for strings, or when every value is NaN).
    pub min_max: Option<(u64, u64)>,
}

impl KeyColumnMeta {
    /// Byte span of this column's blocks inside the section's block area.
    pub fn span(&self) -> Option<std::ops::Range<u64>> {
        let first = self.blocks.first()?;
        let last = self.blocks.last()?;
        Some(first.offset..last.offset + u64::from(last.compressed_len))
    }
}

fn corrupted(detail: impl Into<String>) -> Error {
    Error::Corrupted {
        path: "<node-key-columns>".into(),
        detail: detail.into(),
    }
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// Parse and validate a directory. `blocks_len` is the length of the block
/// area before it, `node_count` the SST's rows and `property_count` the
/// object's catalog size.
pub(crate) fn decode_directory(
    bytes: &[u8],
    expected_columns: u32,
    blocks_len: u64,
    node_count: u64,
    property_count: u32,
) -> Result<Vec<KeyColumnMeta>> {
    if bytes.len() < DIRECTORY_FIXED_LEN || bytes[..8] != DIRECTORY_MAGIC {
        return Err(corrupted("key-column directory magic mismatch"));
    }
    let count = u32_at(bytes, 8);
    if count != expected_columns || u32_at(bytes, 12) != KEY_COLUMN_BLOCK_ROWS {
        return Err(corrupted("key-column directory header disagrees"));
    }
    let windows = node_count.div_ceil(u64::from(KEY_COLUMN_BLOCK_ROWS));
    let mut at = DIRECTORY_FIXED_LEN;
    let mut columns: Vec<KeyColumnMeta> = Vec::with_capacity(count as usize);
    let mut next_offset = 0u64;
    for _ in 0..count {
        if bytes.len() < at + COLUMN_ENTRY_LEN {
            return Err(corrupted("key-column directory truncated"));
        }
        let property_id = u32_at(bytes, at);
        let kind = KeyColumnKind::from_tag(bytes[at + 4])
            .ok_or_else(|| corrupted("key-column kind unknown"))?;
        if bytes[at + 5..at + 8] != [0; 3] || bytes[at + 28..at + 36] != [0; 8] {
            return Err(corrupted("key-column reserved bytes non-zero"));
        }
        let block_count = u32_at(bytes, at + 8) as usize;
        let present_count = u64_at(bytes, at + 12);
        let non_null_count = u64_at(bytes, at + 20);
        at += COLUMN_ENTRY_LEN;
        if property_id >= property_count
            || columns
                .last()
                .is_some_and(|prev| prev.property_id >= property_id)
            || block_count == 0
            || non_null_count == 0
            || non_null_count > present_count
            || present_count > node_count
            || block_count as u64 > windows
        {
            return Err(corrupted("key-column entry out of range"));
        }
        if bytes.len() < at + block_count * BLOCK_ENTRY_LEN {
            return Err(corrupted("key-column directory truncated"));
        }
        let mut blocks: Vec<KeyBlockMeta> = Vec::with_capacity(block_count);
        let (mut present_sum, mut non_null_sum) = (0u64, 0u64);
        for _ in 0..block_count {
            let flags = bytes[at + 32];
            if flags & !FLAG_MIN_MAX != 0 || bytes[at + 33..at + 36] != [0; 3] {
                return Err(corrupted("key-column block flags invalid"));
            }
            let block = KeyBlockMeta {
                window: u32_at(bytes, at),
                compressed_len: u32_at(bytes, at + 4),
                decoded_len: u32_at(bytes, at + 8),
                crc32: u32_at(bytes, at + 12),
                offset: u64_at(bytes, at + 16),
                present: u32_at(bytes, at + 24),
                non_null: u32_at(bytes, at + 28),
                min_max: (flags & FLAG_MIN_MAX != 0)
                    .then(|| (u64_at(bytes, at + 36), u64_at(bytes, at + 44))),
            };
            at += BLOCK_ENTRY_LEN;
            let fixed_min = 2 * BITMAP_BYTES as u64
                + if kind.numeric() {
                    8 * u64::from(block.non_null)
                } else {
                    4 * u64::from(block.non_null)
                };
            if u64::from(block.window) >= windows
                || blocks
                    .last()
                    .is_some_and(|prev| prev.window >= block.window)
                || block.offset != next_offset
                || block.compressed_len == 0
                || block.present == 0
                || block.present > KEY_COLUMN_BLOCK_ROWS
                || block.non_null > block.present
                || (kind.numeric() && u64::from(block.decoded_len) != fixed_min)
                || (!kind.numeric() && u64::from(block.decoded_len) < fixed_min)
                || (block.min_max.is_some() && !kind.numeric())
            {
                return Err(corrupted("key-column block entry out of range"));
            }
            next_offset = block
                .offset
                .checked_add(u64::from(block.compressed_len))
                .ok_or_else(|| corrupted("key-column block offset overflows"))?;
            present_sum += u64::from(block.present);
            non_null_sum += u64::from(block.non_null);
            blocks.push(block);
        }
        if present_sum != present_count || non_null_sum != non_null_count {
            return Err(corrupted("key-column counts disagree with blocks"));
        }
        columns.push(KeyColumnMeta {
            property_id,
            kind,
            present_count,
            non_null_count,
            blocks,
        });
    }
    if at != bytes.len() || next_offset != blocks_len {
        return Err(corrupted("key-column directory does not cover its section"));
    }
    Ok(columns)
}

#[derive(Debug)]
enum BlockValues {
    Fixed(Box<[u64]>),
    Str { ends: Box<[u32]>, bytes: Box<str> },
}

#[derive(Debug)]
struct DecodedBlock {
    present: Box<[u64]>,
    non_null: Box<[u64]>,
    /// Non-null rows before each bitmap word.
    rank: Box<[u32]>,
    values: BlockValues,
}

/// A decoded key column: every cell of one property of one SST, by
/// physical ordinal.
#[derive(Debug)]
pub struct KeyColumn {
    kind: KeyColumnKind,
    /// Block index per window (`u32::MAX` = no cell in that window).
    slots: Box<[u32]>,
    blocks: Vec<DecodedBlock>,
    meta: Arc<KeyColumnMeta>,
    bytes: usize,
}

impl KeyColumn {
    /// Decode `meta`'s blocks; `area` holds exactly the column's span.
    pub(crate) fn decode(meta: Arc<KeyColumnMeta>, area: &[u8], node_count: u64) -> Result<Self> {
        let windows = usize::try_from(node_count.div_ceil(u64::from(KEY_COLUMN_BLOCK_ROWS)))
            .map_err(|_| corrupted("key-column window count exceeds usize"))?;
        let base = meta.span().map(|span| span.start).unwrap_or(0);
        let mut slots = vec![u32::MAX; windows].into_boxed_slice();
        let mut blocks = Vec::with_capacity(meta.blocks.len());
        let mut bytes = slots.len() * 4;
        for (index, block) in meta.blocks.iter().enumerate() {
            let start = usize::try_from(block.offset - base)
                .map_err(|_| corrupted("key-column block offset exceeds usize"))?;
            let end = start + block.compressed_len as usize;
            let frame = area
                .get(start..end)
                .ok_or_else(|| corrupted("key-column block outside its span"))?;
            if crc32fast::hash(frame) != block.crc32 {
                return Err(corrupted("key-column block CRC mismatch"));
            }
            let raw = zstd::bulk::decompress(frame, block.decoded_len as usize)
                .map_err(|error| corrupted(format!("key-column block zstd: {error}")))?;
            if raw.len() != block.decoded_len as usize {
                return Err(corrupted("key-column block decoded length mismatch"));
            }
            let words = |range: std::ops::Range<usize>| -> Box<[u64]> {
                raw[range]
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| u64::from_le_bytes(*chunk))
                    .collect()
            };
            let present = words(0..BITMAP_BYTES);
            let non_null = words(BITMAP_BYTES..2 * BITMAP_BYTES);
            let mut rank = Vec::with_capacity(BITMAP_WORDS);
            let (mut present_count, mut non_null_count) = (0u32, 0u32);
            for (p, n) in present.iter().zip(non_null.iter()) {
                if n & !p != 0 {
                    return Err(corrupted("key-column non-null row is not present"));
                }
                rank.push(non_null_count);
                present_count += p.count_ones();
                non_null_count += n.count_ones();
            }
            if present_count != block.present || non_null_count != block.non_null {
                return Err(corrupted("key-column block bitmap counts disagree"));
            }
            // A window past the SST's last row cannot hold a cell.
            let window_start = u64::from(block.window) * u64::from(KEY_COLUMN_BLOCK_ROWS);
            let valid_rows = node_count - window_start;
            if valid_rows < u64::from(KEY_COLUMN_BLOCK_ROWS) {
                let (word, bit) = ((valid_rows / 64) as usize, valid_rows % 64);
                let beyond = present[word] >> bit != 0 && bit != 0
                    || (bit == 0 && present[word] != 0)
                    || present[word + 1..].iter().any(|w| *w != 0);
                if beyond {
                    return Err(corrupted("key-column cell beyond the SST's rows"));
                }
            }
            let tail = &raw[2 * BITMAP_BYTES..];
            let values = if meta.kind.numeric() {
                let fixed: Box<[u64]> = tail
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| u64::from_le_bytes(*chunk))
                    .collect();
                if let Some((min, max)) = block.min_max {
                    let mut seen: Option<(u64, u64)> = None;
                    for &bits in fixed.iter() {
                        if ordered(meta.kind, bits).is_none() {
                            continue;
                        }
                        seen = Some(match seen {
                            None => (bits, bits),
                            Some((lo, hi)) => (
                                if less(meta.kind, bits, lo) { bits } else { lo },
                                if less(meta.kind, hi, bits) { bits } else { hi },
                            ),
                        });
                    }
                    if seen != Some((min, max)) {
                        return Err(corrupted("key-column block min/max disagree"));
                    }
                }
                if meta.kind == KeyColumnKind::Bool && fixed.iter().any(|bits| *bits > 1) {
                    return Err(corrupted("key-column boolean out of range"));
                }
                if meta.kind == KeyColumnKind::Date
                    && fixed
                        .iter()
                        .any(|bits| i32::try_from(*bits as i64).is_err())
                {
                    return Err(corrupted("key-column date out of range"));
                }
                bytes += fixed.len() * 8;
                BlockValues::Fixed(fixed)
            } else {
                let lens_len = 4 * non_null_count as usize;
                let mut ends = Vec::with_capacity(non_null_count as usize);
                let mut end = 0u32;
                for chunk in tail[..lens_len].as_chunks::<4>().0 {
                    let len = u32::from_le_bytes(*chunk);
                    if len as usize > KEY_COLUMN_MAX_STR_BYTES {
                        return Err(corrupted("key-column string too long"));
                    }
                    end += len;
                    ends.push(end);
                }
                let text = &tail[lens_len..];
                if text.len() != end as usize {
                    return Err(corrupted("key-column string bytes disagree"));
                }
                let text = std::str::from_utf8(text)
                    .map_err(|_| corrupted("key-column string is not UTF-8"))?;
                let mut start = 0usize;
                for &end in &ends {
                    if !text.is_char_boundary(start) || !text.is_char_boundary(end as usize) {
                        return Err(corrupted("key-column string splits a character"));
                    }
                    start = end as usize;
                }
                bytes += ends.len() * 4 + text.len();
                BlockValues::Str {
                    ends: ends.into_boxed_slice(),
                    bytes: text.into(),
                }
            };
            bytes += 2 * BITMAP_BYTES + BITMAP_WORDS * 4 + 64;
            slots[block.window as usize] = index as u32;
            blocks.push(DecodedBlock {
                present,
                non_null,
                rank: rank.into_boxed_slice(),
                values,
            });
        }
        Ok(Self {
            kind: meta.kind,
            slots,
            blocks,
            meta,
            bytes,
        })
    }

    pub fn kind(&self) -> KeyColumnKind {
        self.kind
    }

    pub fn meta(&self) -> &KeyColumnMeta {
        &self.meta
    }

    /// Heap bytes this column holds, for cache accounting.
    pub fn estimated_bytes(&self) -> usize {
        self.bytes
    }

    /// The block window holding physical ordinal `ordinal`.
    pub fn window_of(&self, ordinal: u64) -> u64 {
        ordinal / u64::from(KEY_COLUMN_BLOCK_ROWS)
    }

    /// The validated minimum and maximum of the non-null, non-NaN values of
    /// the block holding `ordinal`, as values of the column's kind; `None`
    /// for a string column, an empty window, or a block without a range.
    pub fn block_range(&self, ordinal: u64) -> Option<(Value, Value)> {
        let slot = *self
            .slots
            .get(usize::try_from(self.window_of(ordinal)).ok()?)?;
        if slot == u32::MAX {
            return None;
        }
        let (min, max) = self.meta.blocks.get(slot as usize)?.min_max?;
        let value = |bits: u64| match self.kind {
            KeyColumnKind::Bool => Some(Value::Bool(bits == 1)),
            KeyColumnKind::I64 => Some(Value::I64(bits as i64)),
            KeyColumnKind::F64 => Some(Value::F64(f64::from_bits(bits))),
            KeyColumnKind::Date => Some(Value::Date(bits as i64 as i32)),
            KeyColumnKind::DateTime => Some(Value::DateTime(bits as i64)),
            KeyColumnKind::Str => None,
        };
        Some((value(min)?, value(max)?))
    }

    /// Whether the cell at `ordinal` is a value its block's
    /// [`Self::block_range`] covers: present, non-null, numeric and not NaN
    /// (NaN is left out of a block's range).
    pub fn in_block_range(&self, ordinal: u64) -> bool {
        match self.get(ordinal) {
            KeyCell::Bool(_) | KeyCell::I64(_) | KeyCell::Date(_) | KeyCell::DateTime(_) => true,
            KeyCell::F64(value) => !value.is_nan(),
            KeyCell::Absent | KeyCell::Null | KeyCell::Str(_) => false,
        }
    }

    /// The cell at physical ordinal `ordinal`.
    pub fn get(&self, ordinal: u64) -> KeyCell<'_> {
        let window = ordinal / u64::from(KEY_COLUMN_BLOCK_ROWS);
        let Some(&slot) = usize::try_from(window)
            .ok()
            .and_then(|window| self.slots.get(window))
        else {
            return KeyCell::Absent;
        };
        if slot == u32::MAX {
            return KeyCell::Absent;
        }
        let block = &self.blocks[slot as usize];
        let at = (ordinal % u64::from(KEY_COLUMN_BLOCK_ROWS)) as usize;
        let (word, bit) = (at / 64, 1u64 << (at % 64));
        if block.present[word] & bit == 0 {
            return KeyCell::Absent;
        }
        if block.non_null[word] & bit == 0 {
            return KeyCell::Null;
        }
        let index =
            block.rank[word] as usize + (block.non_null[word] & (bit - 1)).count_ones() as usize;
        match &block.values {
            BlockValues::Fixed(values) => {
                let bits = values[index];
                match self.kind {
                    KeyColumnKind::Bool => KeyCell::Bool(bits == 1),
                    KeyColumnKind::I64 => KeyCell::I64(bits as i64),
                    KeyColumnKind::F64 => KeyCell::F64(f64::from_bits(bits)),
                    KeyColumnKind::Date => KeyCell::Date(bits as i64 as i32),
                    KeyColumnKind::DateTime => KeyCell::DateTime(bits as i64),
                    KeyColumnKind::Str => unreachable!("string column holds fixed values"),
                }
            }
            BlockValues::Str { ends, bytes } => {
                let end = ends[index] as usize;
                let start = if index == 0 {
                    0
                } else {
                    ends[index - 1] as usize
                };
                KeyCell::Str(&bytes[start..end])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical(value: &Value) -> Vec<u8> {
        crate::sst::nodes::property_pages::encode_canonical_value(value).unwrap()
    }

    fn build(cells: &[(u64, Option<Value>)]) -> Option<FinishedKeyColumn> {
        let mut builder = KeyColumnBuilder::new(0);
        for (ordinal, value) in cells {
            let bytes = value.as_ref().map(canonical);
            builder.push(*ordinal, bytes.as_deref()).unwrap();
        }
        builder.finish().unwrap()
    }

    fn round_trip(cells: &[(u64, Option<Value>)], node_count: u64) -> KeyColumn {
        let column = build(cells).expect("column built");
        let mut writer = KeyColumnSectionWriter::default();
        let mut area = Vec::new();
        writer.add(column, &mut area).unwrap();
        let directory = writer.directory();
        let metas = decode_directory(&directory, 1, area.len() as u64, node_count, 1).unwrap();
        KeyColumn::decode(Arc::new(metas[0].clone()), &area, node_count).unwrap()
    }

    #[test]
    fn every_kind_round_trips_with_nulls_and_absences() {
        let samples: Vec<Vec<Value>> = vec![
            vec![Value::Bool(true), Value::Bool(false)],
            vec![
                Value::I64(i64::MIN),
                Value::I64(-1),
                Value::I64(0),
                Value::I64(i64::MAX),
            ],
            vec![
                Value::F64(-0.0),
                Value::F64(f64::INFINITY),
                Value::F64(1.5),
                Value::F64(f64::NAN),
            ],
            vec![
                Value::Str(String::new()),
                Value::Str("ñandú".into()),
                Value::Str("x".repeat(64)),
            ],
            vec![Value::Date(i32::MIN), Value::Date(0), Value::Date(19_000)],
            vec![Value::DateTime(-5), Value::DateTime(1_700_000_000_000_000)],
        ];
        for values in samples {
            let node_count = 200_000u64;
            let mut cells = Vec::new();
            for (i, ordinal) in (0..node_count).step_by(7).enumerate() {
                let value = if i % 5 == 0 {
                    None
                } else {
                    Some(values[i % values.len()].clone())
                };
                cells.push((ordinal, value));
            }
            let column = round_trip(&cells, node_count);
            let mut expected = std::collections::HashMap::new();
            for (ordinal, value) in &cells {
                expected.insert(*ordinal, value.clone());
            }
            for ordinal in 0..node_count {
                let got = column.get(ordinal).to_value();
                match expected.get(&ordinal) {
                    None => assert_eq!(got, None, "ordinal {ordinal}"),
                    Some(None) => assert_eq!(got, Some(Value::Null)),
                    Some(Some(Value::F64(want))) if want.is_nan() => {
                        assert!(matches!(got, Some(Value::F64(v)) if v.is_nan()))
                    }
                    Some(Some(want)) => assert_eq!(got.as_ref(), Some(want), "ordinal {ordinal}"),
                }
            }
        }
    }

    #[test]
    fn mixed_kinds_long_strings_and_all_null_build_no_column() {
        assert!(build(&[(0, Some(Value::I64(1))), (1, Some(Value::F64(1.0)))]).is_none());
        assert!(build(&[(0, Some(Value::Str("y".repeat(65))))]).is_none());
        assert!(build(&[(0, None), (1, None)]).is_none());
        assert!(build(&[(0, Some(Value::List(vec![Value::I64(1)])))]).is_none());
        // An ineligible value late in the column drops it too.
        let mut cells: Vec<_> = (0..100_000)
            .map(|i| (i, Some(Value::I64(i as i64))))
            .collect();
        cells.push((100_001, Some(Value::Str("late".into()))));
        assert!(build(&cells).is_none());
    }

    #[test]
    fn corrupt_blocks_and_directories_are_refused() {
        let cells: Vec<_> = (0..1000)
            .map(|i| (i * 3, Some(Value::I64(i as i64))))
            .collect();
        let column = build(&cells).unwrap();
        let mut writer = KeyColumnSectionWriter::default();
        let mut area = Vec::new();
        writer.add(column, &mut area).unwrap();
        let directory = writer.directory();
        let metas = decode_directory(&directory, 1, area.len() as u64, 3000, 1).unwrap();
        // Flip a byte of the frame: CRC.
        let mut bad = area.clone();
        bad[3] ^= 0x40;
        assert!(KeyColumn::decode(Arc::new(metas[0].clone()), &bad, 3000).is_err());
        // Directory disagreeing with the section length, the column count or
        // the SST row count.
        assert!(decode_directory(&directory, 1, area.len() as u64 + 1, 3000, 1).is_err());
        assert!(decode_directory(&directory, 2, area.len() as u64, 3000, 1).is_err());
        assert!(decode_directory(&directory, 1, area.len() as u64, 10, 1).is_err());
        let mut bad_dir = directory.clone();
        let last = bad_dir.len() - 1;
        bad_dir[last] ^= 1;
        assert!(decode_directory(&bad_dir, 1, area.len() as u64, 3000, 1)
            .and_then(|metas| KeyColumn::decode(Arc::new(metas[0].clone()), &area, 3000))
            .is_err());
    }
}

/// Key columns through whole node-property page objects: every property of
/// random rows, format 1 and 2 side by side.
#[cfg(test)]
mod object_tests {
    use std::collections::BTreeMap;
    use std::io::Read;
    use std::sync::Arc;

    use namidb_core::Value;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
    use uuid::Uuid;

    use super::{KeyCell, FRAME_SPILL_BYTES, KEY_COLUMN_BLOCK_ROWS};
    use crate::range_cache::PinnedObjectRangeSource;
    use crate::sst::nodes::property_pages::{
        NodePropertyPageBuilder, NodePropertyPageConfig, NodePropertyPageReader, PropertyCell,
        NODE_PROPERTY_PAGES_FORMAT_VERSION, NODE_PROPERTY_PAGES_KEY_COLUMNS_VERSION,
    };

    fn node_id(n: u64) -> [u8; 16] {
        let mut id = [0u8; 16];
        id[8..].copy_from_slice(&n.to_be_bytes());
        id
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Rows with every eligible kind, explicit nulls, absences, a mixed-kind
    /// property, a long string, a vector and a property that appears only in
    /// later windows.
    fn rows(count: u64, seed: u64) -> Vec<BTreeMap<String, Value>> {
        let mut rng = Rng(seed | 1);
        (0..count)
            .map(|row| {
                let mut map = BTreeMap::new();
                map.insert("id".to_string(), Value::I64(rng.next() as i64));
                if rng.below(3) != 0 {
                    map.insert(
                        "creationDate".to_string(),
                        Value::I64(1_262_304_000_000 + rng.below(1 << 40) as i64),
                    );
                }
                match rng.below(5) {
                    0 => {}
                    1 => {
                        map.insert("day".into(), Value::Null);
                    }
                    _ => {
                        map.insert("day".into(), Value::Date(rng.next() as i32));
                    }
                }
                if rng.below(4) == 0 {
                    map.insert("at".into(), Value::DateTime(rng.next() as i64));
                }
                if rng.below(2) == 0 {
                    let f = match rng.below(10) {
                        0 => f64::NAN,
                        1 => -0.0,
                        _ => (rng.next() as i64) as f64 / 7.0,
                    };
                    map.insert("score".into(), Value::F64(f));
                }
                if rng.below(3) == 0 {
                    map.insert("flag".into(), Value::Bool(rng.below(2) == 0));
                }
                if rng.below(2) == 0 {
                    let len = rng.below(65) as usize;
                    let text: String = (0..len)
                        .map(|i| if i % 7 == 3 { 'é' } else { 'a' })
                        .collect();
                    // 'é' is two bytes: keep within 64 bytes.
                    let text: String = text.chars().take(32).collect();
                    map.insert("name".into(), Value::Str(text));
                }
                if row == count / 2 {
                    map.insert("long".into(), Value::Str("z".repeat(65)));
                } else if rng.below(3) == 0 {
                    map.insert("long".into(), Value::Str("short".into()));
                }
                map.insert(
                    "mixed".into(),
                    if row % 1000 == 999 {
                        Value::Str("x".into())
                    } else {
                        Value::I64(row as i64)
                    },
                );
                if rng.below(50) == 0 {
                    map.insert("vec".into(), Value::Vec(vec![0.5, 1.5]));
                }
                if row > 100_000 && rng.below(2) == 0 {
                    map.insert("late".into(), Value::I64(row as i64));
                }
                map
            })
            .collect()
    }

    async fn build_and_open(
        rows: &[BTreeMap<String, Value>],
        key_columns: bool,
        corrupt: Option<usize>,
    ) -> crate::error::Result<NodePropertyPageReader> {
        let config = NodePropertyPageConfig {
            key_columns,
            ..NodePropertyPageConfig::default()
        };
        let sst = Uuid::now_v7();
        let mut builder = NodePropertyPageBuilder::new_bound(config.clone(), sst).unwrap();
        for (row, map) in rows.iter().enumerate() {
            builder
                .push_sorted(node_id(row as u64), row as u64, map)
                .unwrap();
        }
        let upload = builder.finish().unwrap();
        // One builder at a time, bounded by a window of values plus the
        // frames below the spill threshold (strings: up to 68 bytes a row).
        let peak = upload.stats().peak_key_column_memory_bytes;
        assert!(
            peak <= FRAME_SPILL_BYTES * 2 + KEY_COLUMN_BLOCK_ROWS as usize * 96,
            "key-column builder held {peak} bytes"
        );
        if !key_columns {
            assert_eq!(peak, 0);
        }
        assert_eq!(
            upload.format_version(),
            if key_columns {
                NODE_PROPERTY_PAGES_KEY_COLUMNS_VERSION
            } else {
                NODE_PROPERTY_PAGES_FORMAT_VERSION
            }
        );
        let (files, len) = upload.into_files();
        let mut body = Vec::with_capacity(len as usize);
        for mut file in files {
            file.read_to_end(&mut body).unwrap();
        }
        if let Some(at) = corrupt {
            let at = at % body.len();
            body[at] ^= 0x10;
        }
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!("kc/{}/{sst}.npp", Uuid::now_v7()));
        store.put(&path, PutPayload::from(body)).await.unwrap();
        let meta = store.head(&path).await.unwrap();
        let source = Arc::new(
            PinnedObjectRangeSource::from_create_only_meta(store, meta)
                .await
                .unwrap(),
        );
        NodePropertyPageReader::open(source, sst, config).await
    }

    fn same(cell: KeyCell<'_>, want: Option<&Value>) -> bool {
        match (cell.to_value(), want) {
            (Some(Value::F64(a)), Some(Value::F64(b))) => a.to_bits() == b.to_bits(),
            (got, want) => got.as_ref() == want,
        }
    }

    #[tokio::test]
    async fn key_columns_hold_exactly_the_cells_of_the_pages() {
        let count = 150_000u64;
        let rows = rows(count, 0x5eed);
        let v2 = build_and_open(&rows, true, None).await.unwrap();
        let v1 = build_and_open(&rows, false, None).await.unwrap();
        assert_eq!(v2.format_version(), 2);
        assert_eq!(v1.format_version(), 1);
        assert_eq!(v1.key_column_names().count(), 0);
        let mut names: Vec<&str> = v2.key_column_names().collect();
        names.sort_unstable();
        assert_eq!(
            names,
            vec![
                "at",
                "creationDate",
                "day",
                "flag",
                "id",
                "late",
                "name",
                "score"
            ]
        );
        for property in ["long", "mixed", "vec"] {
            assert!(v2.load_key_column(property).await.unwrap().is_none());
        }
        for name in names {
            let column = v2.load_key_column(name).await.unwrap().unwrap();
            for (row, map) in rows.iter().enumerate() {
                assert!(
                    same(column.get(row as u64), map.get(name)),
                    "{name} row {row}: {:?} vs {:?}",
                    column.get(row as u64),
                    map.get(name)
                );
            }
            assert_eq!(column.get(count + 5), KeyCell::Absent);
        }
        // Pages answer identically in both formats.
        let ids: Vec<[u8; 16]> = (0..count).step_by(97).map(node_id).collect();
        let props: Vec<String> = ["id", "name", "long", "mixed", "score", "late"]
            .iter()
            .map(|p| p.to_string())
            .collect();
        let (a, _) = v1.project_node_ids(&props, &ids).await.unwrap();
        let (b, _) = v2.project_node_ids(&props, &ids).await.unwrap();
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(a.node_id, b.node_id);
            assert_eq!(a.properties.len(), b.properties.len());
            for ((kx, x), (ky, y)) in a.properties.iter().zip(&b.properties) {
                assert_eq!(kx, ky);
                match (x, y) {
                    (PropertyCell::Value(Value::F64(p)), PropertyCell::Value(Value::F64(q))) => {
                        assert_eq!(p.to_bits(), q.to_bits())
                    }
                    _ => assert_eq!(x, y),
                }
            }
        }
        assert_eq!(v1.cell_count(), v2.cell_count());
    }

    /// A flipped byte anywhere in a format-2 object never yields a wrong
    /// cell: the open or the column load fails, or the column is intact.
    #[tokio::test]
    async fn corruption_fails_closed() {
        let rows = rows(5_000, 42);
        let good = build_and_open(&rows, true, None).await.unwrap();
        let mut rng = Rng(99);
        let mut refused = 0;
        for _ in 0..200 {
            let at = rng.next() as usize;
            let Ok(reader) = build_and_open(&rows, true, Some(at)).await else {
                refused += 1;
                continue;
            };
            for name in good.key_column_names() {
                match reader.load_key_column(name).await {
                    Err(_) => refused += 1,
                    Ok(None) => panic!("column {name} vanished without an error"),
                    Ok(Some(column)) => {
                        for (row, map) in rows.iter().enumerate() {
                            assert!(same(column.get(row as u64), map.get(name)));
                        }
                    }
                }
            }
        }
        assert!(refused > 0);
    }
}
