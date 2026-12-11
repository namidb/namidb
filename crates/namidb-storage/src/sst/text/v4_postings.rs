//! Decoded FT4 posting blocks in columns (3.8).
//!
//! A decoded posting block used to be a `Vec<Posting>`: 40 bytes per posting
//! (a `u64` ordinal, two `u32`s and an empty `Vec` header for positions that
//! scoring never reads). The decoded-block cache and every cursor held that
//! form, so a block of 256 postings weighed about 10 KiB and a scorer walking
//! one touched four times the bytes it read.
//!
//! [`PostingBlock`] keeps the same values as columns:
//! - document ordinals as `u32` offsets from the block's first ordinal (a
//!   `u64` column only when a block spans more than `u32::MAX` ordinals),
//! - term frequencies as `u16` (a `u32` column when a block's largest term
//!   frequency does not fit),
//! - document lengths as `u32`,
//! - positions, only when a phrase reads them, as one flat array with per
//!   posting starts.
//!
//! That is 10 bytes per posting in the common case. Scores are computed from
//! the same term frequency and document length values with the same formula,
//! so they are bit-identical to 3.7's. Nothing on disk changes.

/// One posting read from a [`PostingBlock`]: the values scoring uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PostingAt {
    pub(super) doc: u64,
    pub(super) doc_len: u32,
    pub(super) tf: u32,
}

#[derive(Debug)]
enum Docs {
    /// Ordinals as offsets from `first`.
    Offsets { first: u64, offsets: Box<[u32]> },
    /// A block spanning more than `u32::MAX` ordinals.
    Wide(Box<[u64]>),
}

#[derive(Debug)]
enum Tfs {
    Narrow(Box<[u16]>),
    Wide(Box<[u32]>),
}

#[derive(Debug)]
struct Positions {
    /// `starts[i]..starts[i + 1]` are posting `i`'s positions in `values`.
    starts: Box<[u32]>,
    values: Box<[u32]>,
}

/// A decoded, validated posting block (see the module documentation).
#[derive(Debug)]
pub(super) struct PostingBlock {
    docs: Docs,
    tfs: Tfs,
    doc_lens: Box<[u32]>,
    positions: Option<Positions>,
}

impl PostingBlock {
    /// The empty block a cursor holds between blocks.
    pub(super) fn empty() -> Self {
        Self {
            docs: Docs::Offsets {
                first: 0,
                offsets: Box::new([]),
            },
            tfs: Tfs::Narrow(Box::new([])),
            doc_lens: Box::new([]),
            positions: None,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.doc_lens.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.doc_lens.is_empty()
    }

    /// Document ordinal of posting `index` (panics past the end, like an
    /// index into a slice).
    #[inline]
    pub(super) fn doc(&self, index: usize) -> u64 {
        match &self.docs {
            Docs::Offsets { first, offsets } => first + u64::from(offsets[index]),
            Docs::Wide(docs) => docs[index],
        }
    }

    #[inline]
    pub(super) fn tf(&self, index: usize) -> u32 {
        match &self.tfs {
            Tfs::Narrow(tfs) => u32::from(tfs[index]),
            Tfs::Wide(tfs) => tfs[index],
        }
    }

    #[inline]
    pub(super) fn doc_len(&self, index: usize) -> u32 {
        self.doc_lens[index]
    }

    #[inline]
    pub(super) fn get(&self, index: usize) -> Option<PostingAt> {
        (index < self.len()).then(|| PostingAt {
            doc: self.doc(index),
            doc_len: self.doc_len(index),
            tf: self.tf(index),
        })
    }

    pub(super) fn first_doc(&self) -> Option<u64> {
        (!self.is_empty()).then(|| self.doc(0))
    }

    pub(super) fn last_doc(&self) -> Option<u64> {
        self.len().checked_sub(1).map(|last| self.doc(last))
    }

    /// Whether positions were kept (a phrase reads this term).
    pub(super) fn has_positions(&self) -> bool {
        self.positions.is_some()
    }

    /// Positions of posting `index`; empty when positions were not kept.
    pub(super) fn positions(&self, index: usize) -> &[u32] {
        match &self.positions {
            Some(positions) => {
                let start = positions.starts[index] as usize;
                let end = positions.starts[index + 1] as usize;
                &positions.values[start..end]
            }
            None => &[],
        }
    }

    /// The first index at or after `from` whose document is greater than
    /// `target` (`len()` when none is).
    pub(super) fn seek_past(&self, from: usize, target: u64) -> usize {
        let from = from.min(self.len());
        match &self.docs {
            Docs::Offsets { first, offsets } => {
                if target < *first {
                    return from;
                }
                let Ok(relative) = u32::try_from(target - first) else {
                    return self.len();
                };
                from + offsets[from..].partition_point(|offset| *offset <= relative)
            }
            Docs::Wide(docs) => from + docs[from..].partition_point(|doc| *doc <= target),
        }
    }

    /// The first index at or after `from` whose document is at least
    /// `target` (`len()` when none is).
    pub(super) fn seek(&self, from: usize, target: u64) -> usize {
        match target.checked_sub(1) {
            Some(before) => self.seek_past(from, before),
            None => from.min(self.len()),
        }
    }

    /// Heap bytes of the columns (what a cache or a workspace holds for it).
    pub(super) fn heap_bytes(&self) -> usize {
        let docs = match &self.docs {
            Docs::Offsets { offsets, .. } => offsets.len() * std::mem::size_of::<u32>(),
            Docs::Wide(docs) => docs.len() * std::mem::size_of::<u64>(),
        };
        let tfs = match &self.tfs {
            Tfs::Narrow(tfs) => tfs.len() * std::mem::size_of::<u16>(),
            Tfs::Wide(tfs) => tfs.len() * std::mem::size_of::<u32>(),
        };
        let positions = self.positions.as_ref().map_or(0, |positions| {
            (positions.starts.len() + positions.values.len()) * std::mem::size_of::<u32>()
        });
        docs + tfs + self.doc_lens.len() * std::mem::size_of::<u32>() + positions
    }
}

/// Bytes the workspace models per decoded posting without positions: the
/// widest column variant (a `u64` ordinal, a `u32` term frequency and a `u32`
/// document length). The common layout takes 10.
pub(super) const MODELED_POSTING_BYTES: usize = 16;

/// Builds a [`PostingBlock`] from postings appended in document order.
///
/// The column widths are chosen up front from the block's directory entry
/// (its first and last ordinal and its largest term frequency); a posting
/// that does not fit them cannot agree with that entry, and is refused.
pub(super) struct PostingBlockBuilder {
    docs: DocsBuilder,
    tfs: TfsBuilder,
    doc_lens: Vec<u32>,
    positions: Option<(Vec<u32>, Vec<u32>)>,
}

enum DocsBuilder {
    Offsets { first: u64, offsets: Vec<u32> },
    Wide(Vec<u64>),
}

enum TfsBuilder {
    Narrow(Vec<u16>),
    Wide(Vec<u32>),
}

/// A posting that does not fit the widths its directory entry allows.
#[derive(Debug)]
pub(super) struct DisagreesWithDirectory;

impl PostingBlockBuilder {
    /// A builder for `count` postings whose ordinals lie in
    /// `first_doc..=last_doc` and whose term frequencies are at most
    /// `max_tf`, keeping up to `position_capacity` positions when
    /// `keep_positions`.
    pub(super) fn new(
        count: usize,
        first_doc: u64,
        last_doc: u64,
        max_tf: u32,
        keep_positions: bool,
        position_capacity: usize,
    ) -> Self {
        let docs = if last_doc
            .checked_sub(first_doc)
            .is_some_and(|span| span <= u64::from(u32::MAX))
        {
            DocsBuilder::Offsets {
                first: first_doc,
                offsets: Vec::with_capacity(count),
            }
        } else {
            DocsBuilder::Wide(Vec::with_capacity(count))
        };
        let tfs = if max_tf <= u32::from(u16::MAX) {
            TfsBuilder::Narrow(Vec::with_capacity(count))
        } else {
            TfsBuilder::Wide(Vec::with_capacity(count))
        };
        let positions = keep_positions.then(|| {
            let mut starts = Vec::with_capacity(count + 1);
            starts.push(0);
            (starts, Vec::with_capacity(position_capacity))
        });
        Self {
            docs,
            tfs,
            doc_lens: Vec::with_capacity(count),
            positions,
        }
    }

    /// Whether positions are being kept.
    pub(super) fn keeps_positions(&self) -> bool {
        self.positions.is_some()
    }

    /// Keep one position of the posting being appended (call before
    /// [`Self::push`] for that posting).
    pub(super) fn push_position(&mut self, position: u32) {
        if let Some((_, values)) = self.positions.as_mut() {
            values.push(position);
        }
    }

    /// Append one posting (its positions were pushed before).
    pub(super) fn push(
        &mut self,
        doc: u64,
        doc_len: u32,
        tf: u32,
    ) -> std::result::Result<(), DisagreesWithDirectory> {
        match &mut self.docs {
            DocsBuilder::Offsets { first, offsets } => {
                let offset = doc
                    .checked_sub(*first)
                    .and_then(|offset| u32::try_from(offset).ok())
                    .ok_or(DisagreesWithDirectory)?;
                offsets.push(offset);
            }
            DocsBuilder::Wide(docs) => docs.push(doc),
        }
        match &mut self.tfs {
            TfsBuilder::Narrow(tfs) => {
                tfs.push(u16::try_from(tf).map_err(|_| DisagreesWithDirectory)?);
            }
            TfsBuilder::Wide(tfs) => tfs.push(tf),
        }
        self.doc_lens.push(doc_len);
        if let Some((starts, values)) = self.positions.as_mut() {
            starts.push(u32::try_from(values.len()).map_err(|_| DisagreesWithDirectory)?);
        }
        Ok(())
    }

    pub(super) fn finish(self) -> PostingBlock {
        PostingBlock {
            docs: match self.docs {
                DocsBuilder::Offsets { first, offsets } => Docs::Offsets {
                    first,
                    offsets: offsets.into_boxed_slice(),
                },
                DocsBuilder::Wide(docs) => Docs::Wide(docs.into_boxed_slice()),
            },
            tfs: match self.tfs {
                TfsBuilder::Narrow(tfs) => Tfs::Narrow(tfs.into_boxed_slice()),
                TfsBuilder::Wide(tfs) => Tfs::Wide(tfs.into_boxed_slice()),
            },
            doc_lens: self.doc_lens.into_boxed_slice(),
            positions: self.positions.map(|(starts, values)| Positions {
                starts: starts.into_boxed_slice(),
                values: values.into_boxed_slice(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(postings: &[(u64, u32, u32)], max_tf: u32, keep: bool) -> PostingBlock {
        let first = postings.first().map(|p| p.0).unwrap_or(0);
        let last = postings.last().map(|p| p.0).unwrap_or(0);
        let mut builder = PostingBlockBuilder::new(postings.len(), first, last, max_tf, keep, 64);
        for &(doc, doc_len, tf) in postings {
            for position in 0..tf.min(4) {
                builder.push_position(position);
            }
            builder.push(doc, doc_len, tf).expect("fits");
        }
        builder.finish()
    }

    #[test]
    fn columns_read_back_and_seek_on_every_width() {
        let narrow = [(10u64, 7u32, 1u32), (12, 9, 3), (4_000_000_000, 4, 2)];
        let wide_docs = [(5u64, 7u32, 1u32), (5 + u64::from(u32::MAX) + 1, 9, 2)];
        let wide_tfs = [(1u64, 70_000u32, 70_000u32), (2, 3, 1)];
        for (postings, max_tf) in [
            (&narrow[..], 3u32),
            (&wide_docs[..], 2),
            (&wide_tfs[..], 70_000),
        ] {
            for keep in [false, true] {
                let block = build(postings, max_tf, keep);
                assert_eq!(block.len(), postings.len());
                assert_eq!(block.has_positions(), keep);
                for (index, &(doc, doc_len, tf)) in postings.iter().enumerate() {
                    assert_eq!(block.get(index), Some(PostingAt { doc, doc_len, tf }));
                    assert_eq!(
                        block.positions(index).len(),
                        if keep { tf.min(4) as usize } else { 0 }
                    );
                    assert_eq!(block.seek(0, doc), index);
                    assert_eq!(block.seek_past(0, doc), index + 1);
                    assert_eq!(block.seek(index, doc), index);
                    assert_eq!(block.seek_past(0, doc.saturating_sub(1)), index);
                }
                assert_eq!(block.get(postings.len()), None);
                assert_eq!(block.seek_past(0, u64::MAX), postings.len());
                assert_eq!(block.seek(0, 0), 0);
                assert_eq!(block.first_doc(), Some(postings[0].0));
                assert_eq!(block.last_doc(), postings.last().map(|p| p.0));
            }
        }
        // Seeking from past the end stays at the end.
        let block = build(&narrow, 3, false);
        assert_eq!(block.seek_past(7, 0), 3);
    }

    #[test]
    fn postings_that_do_not_fit_their_directory_widths_are_refused() {
        let mut builder = PostingBlockBuilder::new(2, 100, 200, 10, false, 0);
        assert!(builder.push(99, 5, 1).is_err(), "below the first ordinal");
        let mut builder = PostingBlockBuilder::new(2, 100, 200, 10, false, 0);
        assert!(builder.push(100, 5, 70_000).is_err(), "tf past u16");
        let mut builder = PostingBlockBuilder::new(2, 0, 10, 10, false, 0);
        assert!(builder.push(u64::from(u32::MAX) + 1, 5, 1).is_err());
    }

    /// A full block of 256 postings without positions weighs at most 3.5 KB
    /// in the decoded-block cache (3.7: about 10 KiB).
    #[test]
    fn a_full_block_is_ten_bytes_per_posting() {
        let postings = (0..256u64)
            .map(|doc| (1_000 + doc * 3, 120u32, 2u32))
            .collect::<Vec<_>>();
        let block = build(&postings, 2, false);
        assert_eq!(block.heap_bytes(), 256 * 10);
        assert!(block.heap_bytes() + std::mem::size_of::<PostingBlock>() + 112 <= 3_500);
    }
}
