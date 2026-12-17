//! RaBitQ 1-bit navigation tier for `NAMIVG05` bases.
//!
//! The int8 navigation pages of a V5 base cost `dim + 4` bytes per row (plus
//! its NodeId), and a warm query wants every probed page resident. This
//! module adds an optional section with one bit per (rotated) dimension and
//! three correction factors per row, the estimator of Gao & Long, *RaBitQ:
//! Quantizing High-Dimensional Vectors with a Theoretical Error Bound for
//! Approximate Nearest Neighbor Search* (SIGMOD 2024):
//!
//! ```text
//! +-------+-----------+-------------+---------------------------+-----------+---------+--------+---------+
//! | magic | nav pages | exact pages | RaBitQ page blocks        | directory | locator | footer | trailer |
//! +-------+-----------+-------------+---------------------------+-----------+---------+--------+---------+
//!                                    per page: codes | ids | filters
//! ```
//!
//! * **Compatibility.** Every V5 reader bounds page blocks by the footer
//!   offset (`range.end <= footer_offset`), never requires the last exact page
//!   to end at it, and reads only the blocks its footer names. The section
//!   lives in that gap, so a reader that predates it serves the base through
//!   the unchanged int8 path. The trailer and footer are byte-for-byte what
//!   they were. A new reader looks for the fixed-size [`LOCATOR_LEN`] locator
//!   only when the gap is large enough to hold it, and validates magic,
//!   checksums and every offset before using the section; a base without one
//!   (or with one it cannot validate) keeps the int8 path.
//! * **Rotation.** A seeded randomized block Hadamard transform: `rounds`
//!   times, flip signs, permute, and apply a normalized Walsh-Hadamard
//!   transform to each block (the largest power of two dividing the padded
//!   dimension, so 1024 is one block and 1536 three of 512). Every step is
//!   orthogonal and the padded dimension is only rounded up to a multiple of
//!   64, so a 1536-d row costs 192 code bytes, not 256.
//! * **Center.** A row is coded relative to its leaf centroid: the footer's
//!   int8 centroid dequantized and multiplied by a per-page scalar stored in
//!   the directory (the least-squares scale of that direction for the leaf's
//!   rows; for cosine bases this turns the unit-norm direction back into the
//!   mean of the normalized rows). Builder and reader compute it with the same
//!   function from the same bytes.
//! * **Estimator.** With `r = x - c`, `o = r/|r|`, rotated sign code `ō` and
//!   `α = <ō, P o>`, `<r, y>` is estimated as `|r|/α · <ō, P y>` for
//!   `y = q - c`, and with probability about `1 - 2·exp(-c0·ε0²)` its error is
//!   below `ε0 · |r|·sqrt(1 - α²)/α · |y| / sqrt(D - 1)` (Theorem 3.2).
//!   Inner products follow from `<x, q> = <c, q> + <r, c> + <r, q - c>`, and
//!   squared distances from `|x - q|² = |r|² + |q - c|² - 2<r, q - c>`.
//! * **Candidates.** A query keeps the `k`-th largest lower bound `τ` of the
//!   rows it scanned, and re-ranks (in exact f32) every row whose upper bound
//!   reaches `τ`: a row whose upper bound stays below `τ` cannot be in the
//!   exact top `k` unless a bound failed.
//!
//! Only the code blocks (`D/8 + 12` bytes per row) are read by every probe;
//! ids are read for the pages holding re-rank candidates and filter bitmaps
//! only by filtered queries. All three go through the reader's range source,
//! so whatever stays resident is charged to the range cache's budget.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashSet};
use std::io::Write;
use std::ops::Range;
use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::{Arc, Mutex, OnceLock};

use bytes::Bytes;
use namidb_core::Value;
use serde::{Deserialize, Serialize};

use super::{
    deserialize, plan_raw_rows, prepare_groups, raw_frame_header, raw_frame_header_range,
    require_len, serialize, shared_search_workspace, BoundedExactHits, Footer, PageFilter,
    RabitqState, VectorMetric, VectorV5Reader, VectorV5SearchOptions, VectorV5SearchResult,
    MAX_EXACT_BATCH_PAGES, MAX_NAV_BATCH_PAGES, NAV_DECODE_WORKSPACE_FACTOR, RAW_NO, RAW_UNKNOWN,
    RAW_YES,
};
use crate::error::Error;

mod fastscan;
pub(crate) mod scan;
mod wide;

/// Magic of the fixed-size locator written immediately before the footer.
pub(crate) const LOCATOR_MAGIC: &[u8; 8] = b"NVRBQ1LC";
/// `magic | directory offset u64 | directory length u64 | directory crc32 |
/// crc32 of the preceding 28 bytes`.
pub(crate) const LOCATOR_LEN: usize = 32;
const SECTION_VERSION: u16 = 1;
/// Bits per rotated coordinate held in a code block.
const CODE_BITS: u8 = 1;
const ROTATION_SEED: u64 = 0x5241_4249_5451_0001;
const ROTATION_ROUNDS: u8 = 4;
const MAX_ROTATION_ROUNDS: u8 = 16;
/// The rotated (padded) dimension is a multiple of this.
const PAD_MULTIPLE: usize = 64;
/// `[a, b, e]` per row, see [`encode_row`].
const FACTORS_PER_ROW: usize = 3;
const FACTOR_BYTES: usize = FACTORS_PER_ROW * 4;
const ID_BYTES: usize = 16;
const MAX_DIRECTORY_BYTES: u64 = 512 * 1024 * 1024;
/// Confidence parameter of the error bound. Gao & Long use 1.9: the bound
/// then fails for a few percent of rows at most (fewer for the close rows a
/// top-k query cares about, whose error shrinks with `sqrt(1 - <o, q>²)`),
/// and a true neighbour is lost only when its upper bound falls below the
/// `k`-th lower bound, which needs a failure of about twice that size.
pub(crate) const EPSILON0: f32 = 1.9;

/// Benchmark-only override of [`EPSILON0`] (stored as f32 bits; 0 = unset).
static EPSILON_OVERRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Set the bound's confidence parameter for this process (benchmarks that
/// sweep it). Not a serving knob: the default is what the engine ships.
#[doc(hidden)]
pub fn override_epsilon_for_benchmarks(epsilon: f32) {
    EPSILON_OVERRIDE.store(epsilon.to_bits(), AtomicOrdering::Relaxed);
}

fn epsilon() -> f32 {
    match EPSILON_OVERRIDE.load(AtomicOrdering::Relaxed) {
        0 => EPSILON0,
        bits => f32::from_bits(bits),
    }
}
/// Re-rank candidates are bounded by `rerank_factor · k · CANDIDATE_CAP_FACTOR`
/// rows (the int8 path re-ranks `rerank_factor · k`). The bound alone selects
/// fewer on every dataset measured; the cap only bounds a pathological query.
const CANDIDATE_CAP_FACTOR: usize = 8;

/// Re-rank candidates of a member search ([`VectorV5Reader::search_members`]).
/// The bound alone selects them; this only bounds the exact reads of a
/// pathological query (64 MiB of f32 rows at 1024 dimensions, read in waves).
const MEMBER_CANDIDATE_CAP: usize = 16_384;

/// A member search widens every row's error bound by this factor before
/// selecting re-rank candidates. Its members are typically one tight cluster
/// with score gaps far below the bound, so the plain bound's small failure
/// rate shows up as swapped near-ties; doubled, a neighbour is lost only on
/// an estimate error about four times the stated bound. The extra candidates
/// are re-ranked exactly and stay under [`MEMBER_CANDIDATE_CAP`].
const MEMBER_BOUND_WIDENING: f32 = 2.0;

/// The widening that turns the statistical bound into one that cannot fail
/// (`NAMIDB_VECTOR_MEMBER_SCAN_EXACT=1`). A row's code `ō` is `α·o +
/// sqrt(1-α²)·e` for its unit rotated residual `o` and a unit `e ⊥ o`, so
/// the estimate `|r|·<ō, P y>/α` of `<r, y>` errs by `|r|·sqrt(1-α²)/α ·
/// <e, P y>`, at most the row's `e` factor times `|P y| = |q - c|`. The
/// statistical bound is that times `ε / sqrt(D - 1)`; this undoes it, with
/// a 0.1 % margin for the f32 rounding of the factors and the rotation.
pub(crate) fn exact_member_widening(padded: usize) -> f32 {
    let padded = padded as f32;
    (padded - 1.0).max(1.0).sqrt() / epsilon() * 1.001
}

#[cfg(test)]
thread_local! {
    /// Test-only: build bases as releases before the section did.
    pub(crate) static SKIP_SECTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Test-only: plan searches on this thread against this budget instead
    /// of the shared workspace's planning share.
    pub(crate) static PLANNING_BUDGET: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// The workspace one search plans its read-ahead against: its share of the
/// shared pool (`SearchWorkspacePool::planning_budget_bytes`).
pub(crate) fn search_planning_budget() -> usize {
    #[cfg(test)]
    if let Some(budget) = PLANNING_BUDGET.with(|budget| budget.get()) {
        return budget;
    }
    shared_search_workspace().planning_budget_bytes()
}

/// Whether builders write the section (always, outside tests that need a
/// base as earlier releases wrote it).
pub(crate) fn section_enabled() -> bool {
    #[cfg(test)]
    {
        !SKIP_SECTION.with(|flag| flag.get())
    }
    #[cfg(not(test))]
    {
        true
    }
}

// ---------------------------------------------------------------------------
// Rotation
// ---------------------------------------------------------------------------

/// SplitMix64: a tiny, fully specified generator, so the rotation a base was
/// coded with is reproducible from its seed on every platform and release.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        // Bounds here are < 2^32, so the modulo bias is below 2^-32.
        (self.next() % bound as u64) as usize
    }
}

#[derive(Debug, Clone)]
struct RotationRound {
    perm: Vec<u32>,
    /// `signs[perm[i]]`, and that times the previous round's normalisation
    /// (`±norm`, exact): what the gather multiplies by, read in order.
    gather_signs: Vec<f32>,
    gather_signs_scaled: Vec<f32>,
}

/// Seeded randomized block Hadamard rotation of `dim`-vectors into
/// `padded`-vectors (zero padded; norms and inner products are preserved).
#[derive(Debug, Clone)]
pub(crate) struct Rotation {
    dim: usize,
    padded: usize,
    block: usize,
    rounds: Vec<RotationRound>,
}

impl Rotation {
    pub(crate) fn new(dim: usize, seed: u64, rounds: u8) -> Result<Self, Error> {
        if dim == 0 || rounds == 0 || rounds > MAX_ROTATION_ROUNDS {
            return Err(Error::invariant("vector v5 rabitq rotation is invalid"));
        }
        let padded = dim
            .checked_next_multiple_of(PAD_MULTIPLE)
            .ok_or_else(|| Error::invariant("vector v5 rabitq dimension overflows"))?;
        let block = 1usize << padded.trailing_zeros();
        let norm = 1.0 / (block as f32).sqrt();
        let mut rng = SplitMix64(seed ^ (padded as u64).wrapping_mul(0xA24B_AED4_963E_E407));
        let rounds = (0..rounds)
            .map(|_| {
                let signs: Vec<f32> = (0..padded)
                    .map(|_| if rng.next() & 1 == 0 { 1.0 } else { -1.0 })
                    .collect();
                let mut perm: Vec<u32> = (0..padded as u32).collect();
                for i in (1..padded).rev() {
                    perm.swap(i, rng.below(i + 1));
                }
                let gather_signs: Vec<f32> = perm
                    .iter()
                    .map(|&src| signs[src as usize])
                    .collect::<Vec<f32>>();
                let gather_signs_scaled = gather_signs.iter().map(|sign| norm * sign).collect();
                RotationRound {
                    perm,
                    gather_signs,
                    gather_signs_scaled,
                }
            })
            .collect();
        Ok(Self {
            dim,
            padded,
            block,
            rounds,
        })
    }

    #[cfg(test)]
    pub(crate) fn padded_dim(&self) -> usize {
        self.padded
    }

    fn resident_bytes(&self) -> usize {
        self.rounds.len() * self.padded * (2 * size_of::<f32>() + size_of::<u32>())
    }

    /// Rotate `input` (`dim` values) into `out` (`padded` values). `scratch`
    /// must also hold `padded` values.
    ///
    /// Each round is a signed permutation, a block FWHT and a scale by
    /// `norm`. A round's scale is carried into the next round's signed
    /// gather (`(x * norm) * ±1 == x * ±norm` exactly), and the two buffers
    /// take turns as source and destination, so a round makes two passes
    /// instead of three; every value is bitwise the three-pass result.
    fn apply(&self, input: &[f32], out: &mut [f32], scratch: &mut [f32]) {
        debug_assert_eq!(input.len(), self.dim);
        out[..self.dim].copy_from_slice(input);
        out[self.dim..].fill(0.0);
        let norm = 1.0 / (self.block as f32).sqrt();
        // Whether the latest (unscaled) round result is in `out`.
        let mut in_out = true;
        for (index, round) in self.rounds.iter().enumerate() {
            let signs = if index == 0 {
                &round.gather_signs
            } else {
                &round.gather_signs_scaled
            };
            let (from, to): (&[f32], &mut [f32]) = if in_out {
                (&*out, &mut *scratch)
            } else {
                (&*scratch, &mut *out)
            };
            for ((dst, &src), &sign) in to.iter_mut().zip(&round.perm).zip(signs) {
                *dst = from[src as usize] * sign;
            }
            for block in to.chunks_exact_mut(self.block) {
                fwht(block);
            }
            in_out = !in_out;
        }
        if in_out {
            for value in out.iter_mut() {
                *value *= norm;
            }
        } else {
            for (dst, src) in out.iter_mut().zip(scratch.iter()) {
                *dst = *src * norm;
            }
        }
    }
}

/// `table[v]` = the sum of the `coords[t]` whose bit `t` is set in `v`,
/// each entry computed as `table[v & (v - 1)] + coords[trailing_zeros(v)]`
/// (bits added from the highest to the lowest). The entries are the same
/// additions of the same operands as that recurrence, so they are bitwise
/// its values; only the order they are computed in differs. Bits 3..8 are
/// built first (32 entries), then each run of 8 from its first entry with
/// bits 2, 1 and 0, which needs no data-dependent index.
#[inline]
fn fill_partial_sums(table: &mut [f32; 256], coords: &[f32; 8]) {
    let mut high = [0.0f32; 32];
    for group in 1..32usize {
        high[group] = high[group & (group - 1)] + coords[3 + group.trailing_zeros() as usize];
    }
    let [c0, c1, c2] = [coords[0], coords[1], coords[2]];
    for (run, base) in table.as_chunks_mut::<8>().0.iter_mut().zip(high) {
        let with2 = base + c2;
        let with1 = base + c1;
        let with21 = with2 + c1;
        *run = [
            base,
            base + c0,
            with1,
            with1 + c0,
            with2,
            with2 + c0,
            with21,
            with21 + c0,
        ];
    }
}

/// Unnormalized in-place fast Walsh-Hadamard transform (`len` a power of two).
fn fwht(values: &mut [f32]) {
    let len = values.len();
    // The first two stages pair neighbours inside each run of 4; written per
    // run they vectorise. Same butterflies on the same operands as the
    // general loop below, in an order that does not change any of them.
    if len >= 4 {
        for run in values.as_chunks_mut::<4>().0 {
            let [a, b, c, d] = *run;
            let (ab, a_b, cd, c_d) = (a + b, a - b, c + d, c - d);
            *run = [ab + cd, a_b + c_d, ab - cd, a_b - c_d];
        }
    }
    let mut half = if len >= 4 { 4 } else { 1 };
    while half < len {
        for start in (0..len).step_by(half * 2) {
            let (left, right) = values[start..start + half * 2].split_at_mut(half);
            for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                let (x, y) = (*a, *b);
                *a = x + y;
                *b = x - y;
            }
        }
        half *= 2;
    }
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

/// Vector a row or query is compared as: unit length for cosine (whose score
/// is the inner product of normalized vectors), itself otherwise.
fn effective_into(metric: VectorMetric, vector: &[f32], out: &mut Vec<f32>) {
    out.clear();
    if metric == VectorMetric::Cosine {
        let norm = vector
            .iter()
            .map(|v| *v as f64 * *v as f64)
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            out.extend(vector.iter().map(|v| (*v as f64 / norm) as f32));
        } else {
            out.resize(vector.len(), 0.0);
        }
    } else {
        out.extend_from_slice(vector);
    }
}

/// The center rows of a page are coded against: the footer's int8 leaf
/// centroid, dequantized, times the page's `center_scale`.
pub(crate) fn leaf_center(codes: &[i8], scale: f32, center_scale: f32, out: &mut Vec<f32>) {
    out.clear();
    out.extend(codes.iter().map(|c| (*c as f32 * scale) * center_scale));
}

/// Least-squares scale of a leaf's dequantized centroid direction for its
/// rows: `Σ <x, c> / (n |c|²)`.
#[derive(Debug, Default)]
pub(crate) struct CenterScale {
    sum_dot: f64,
    rows: u64,
    effective: Vec<f32>,
}

impl CenterScale {
    pub(crate) fn push(&mut self, metric: VectorMetric, vector: &[f32], centroid: &[f32]) {
        effective_into(metric, vector, &mut self.effective);
        self.sum_dot += self
            .effective
            .iter()
            .zip(centroid)
            .map(|(x, c)| *x as f64 * *c as f64)
            .sum::<f64>();
        self.rows += 1;
    }

    pub(crate) fn finish(&self, centroid: &[f32]) -> f32 {
        let norm_sq = centroid.iter().map(|c| *c as f64 * *c as f64).sum::<f64>();
        if self.rows == 0 || norm_sq == 0.0 {
            return 0.0;
        }
        let scale = (self.sum_dot / (self.rows as f64 * norm_sq)) as f32;
        if scale.is_finite() {
            scale
        } else {
            0.0
        }
    }
}

/// Code bytes per row for a rotation.
fn code_bytes(rotation: &Rotation) -> usize {
    rotation.padded / 8
}

/// Per-row quantities that can be recomputed from the exact row to check that
/// a range-read row is the one the code was built from.
#[derive(Debug, Clone, Copy)]
struct ResidualStats {
    /// `|r|`.
    norm: f64,
    /// `<r, c>` (inner-product metrics) or `|r|²` (Euclidean).
    additive: f64,
}

fn residual_into(
    metric: VectorMetric,
    vector: &[f32],
    center: &[f32],
    effective: &mut Vec<f32>,
    residual: &mut Vec<f32>,
) -> ResidualStats {
    effective_into(metric, vector, effective);
    residual.clear();
    residual.extend(effective.iter().zip(center).map(|(x, c)| *x - *c));
    let norm_sq = residual.iter().map(|v| *v as f64 * *v as f64).sum::<f64>();
    let additive = if metric == VectorMetric::Euclidean {
        norm_sq
    } else {
        residual
            .iter()
            .zip(center)
            .map(|(r, c)| *r as f64 * *c as f64)
            .sum::<f64>()
    };
    ResidualStats {
        norm: norm_sq.sqrt(),
        additive,
    }
}

/// Reusable buffers for coding rows.
#[derive(Debug, Clone)]
pub(crate) struct Encoder {
    metric: VectorMetric,
    rotation: Rotation,
    effective: Vec<f32>,
    residual: Vec<f32>,
    rotated: Vec<f32>,
    scratch: Vec<f32>,
}

impl Encoder {
    pub(crate) fn new(metric: VectorMetric, dim: usize) -> Result<Self, Error> {
        let rotation = Rotation::new(dim, ROTATION_SEED, ROTATION_ROUNDS)?;
        let padded = rotation.padded;
        Ok(Self {
            metric,
            rotation,
            effective: Vec::with_capacity(dim),
            residual: Vec::with_capacity(dim),
            rotated: vec![0.0; padded],
            scratch: vec![0.0; padded],
        })
    }

    pub(crate) fn code_bytes(&self) -> usize {
        code_bytes(&self.rotation)
    }

    /// Append `vector`'s sign code to `codes` and its factors
    /// `[a, b, e]` to `factors`, where `a` is `<r, c>` (`|r|²` for
    /// Euclidean), `b = |r|/α` scales `<ō, P y>` into `<r, y>`, and
    /// `e = |r|·sqrt(1-α²)/α` is the error scale of that estimate.
    fn encode_row(
        &mut self,
        vector: &[f32],
        center: &[f32],
        codes: &mut Vec<u8>,
        factors: &mut Vec<f32>,
    ) -> Result<(), Error> {
        let stats = residual_into(
            self.metric,
            vector,
            center,
            &mut self.effective,
            &mut self.residual,
        );
        let code_bytes = self.code_bytes();
        if stats.norm == 0.0 {
            codes.resize(codes.len() + code_bytes, 0);
            factors.extend_from_slice(&[stats.additive as f32, 0.0, 0.0]);
            return Ok(());
        }
        self.rotation
            .apply(&self.residual, &mut self.rotated, &mut self.scratch);
        let l1 = self.rotated.iter().map(|v| v.abs() as f64).sum::<f64>();
        let alpha = (l1 / (stats.norm * (self.rotation.padded as f64).sqrt())).min(1.0);
        // Also rejects NaN.
        if alpha.is_nan() || alpha <= 0.0 {
            return Err(Error::invariant("vector v5 rabitq code has no alignment"));
        }
        for chunk in self.rotated.as_chunks::<8>().0 {
            let mut byte = 0u8;
            for (bit, value) in chunk.iter().enumerate() {
                if *value > 0.0 {
                    byte |= 1 << bit;
                }
            }
            codes.push(byte);
        }
        let b = stats.norm / alpha;
        let e = stats.norm * (1.0 - alpha * alpha).max(0.0).sqrt() / alpha;
        let row = [stats.additive as f32, b as f32, e as f32];
        if row.iter().any(|value| !value.is_finite()) {
            return Err(Error::invariant("vector v5 rabitq factors are not finite"));
        }
        factors.extend_from_slice(&row);
        Ok(())
    }
}

/// The blocks of one page, before placement in the object.
#[derive(Debug, Default)]
pub(crate) struct PageBlocks {
    center_scale: f32,
    codes: Vec<u8>,
    factors: Vec<f32>,
    ids: Vec<u8>,
    filters: Option<Vec<u8>>,
}

impl PageBlocks {
    pub(crate) fn logical_bytes(&self) -> usize {
        self.codes
            .capacity()
            .saturating_add(self.factors.capacity().saturating_mul(4))
            .saturating_add(self.ids.capacity())
            .saturating_add(self.filters.as_ref().map_or(0, Vec::capacity))
    }
}

/// Codes one page: create with the page's center, push its rows in page
/// order, then [`finish`](Self::finish).
#[derive(Debug)]
pub(crate) struct PageEncoder {
    blocks: PageBlocks,
    center: Vec<f32>,
}

impl PageEncoder {
    /// `centroid` is the dequantized leaf centroid and `center_scale` the
    /// page's [`CenterScale`].
    pub(crate) fn new(
        encoder: &Encoder,
        centroid_codes: &[i8],
        centroid_scale: f32,
        center_scale: f32,
        rows: usize,
    ) -> Self {
        let mut center = Vec::with_capacity(centroid_codes.len());
        leaf_center(centroid_codes, centroid_scale, center_scale, &mut center);
        Self {
            blocks: PageBlocks {
                center_scale,
                codes: Vec::with_capacity(rows.saturating_mul(encoder.code_bytes())),
                factors: Vec::with_capacity(rows.saturating_mul(FACTORS_PER_ROW)),
                ids: Vec::with_capacity(rows.saturating_mul(ID_BYTES)),
                filters: None,
            },
            center,
        }
    }

    pub(crate) fn push(
        &mut self,
        encoder: &mut Encoder,
        id: &[u8; 16],
        vector: &[f32],
    ) -> Result<(), Error> {
        encoder.encode_row(
            vector,
            &self.center,
            &mut self.blocks.codes,
            &mut self.blocks.factors,
        )?;
        self.blocks.ids.extend_from_slice(id);
        Ok(())
    }

    pub(crate) fn logical_bytes(&self) -> usize {
        self.blocks
            .logical_bytes()
            .saturating_add(self.center.capacity().saturating_mul(4))
    }

    /// `filters` is the page's serialized filter bitmaps when the base
    /// advertises filter properties.
    pub(crate) fn finish(mut self, filters: Option<Vec<u8>>) -> PageBlocks {
        self.blocks.filters = filters;
        self.blocks
    }
}

/// Serialized bitmaps of one page, the same map its navigation page holds.
pub(crate) fn serialize_filters(
    filters: &BTreeMap<String, BTreeMap<String, Vec<u64>>>,
) -> Result<Vec<u8>, Error> {
    serialize(filters, "rabitq filter block")
}

// ---------------------------------------------------------------------------
// Section layout
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SectionBlock {
    offset: u64,
    len: u32,
    crc32: u32,
}

impl SectionBlock {
    fn range(&self) -> Range<u64> {
        self.offset..self.offset + self.len as u64
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PageEntry {
    center_scale: f32,
    codes: SectionBlock,
    ids: SectionBlock,
    /// Empty (`len == 0`) when the base has no filter properties.
    filters: SectionBlock,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Directory {
    version: u16,
    dim: u32,
    padded_dim: u32,
    bits: u8,
    rotation_seed: u64,
    rotation_rounds: u8,
    metric: String,
    pages: Vec<PageEntry>,
}

/// Places page blocks contiguously (offsets relative to the section start)
/// and writes the directory and locator after them.
#[derive(Debug, Default)]
pub(crate) struct SectionBuilder {
    pages: Vec<PageEntry>,
    written: u64,
}

impl SectionBuilder {
    pub(crate) fn push_page<W: Write>(
        &mut self,
        out: &mut W,
        blocks: &PageBlocks,
    ) -> Result<(), Error> {
        let mut code_block =
            Vec::with_capacity(blocks.codes.len() + blocks.factors.len() * size_of::<f32>());
        code_block.extend_from_slice(&blocks.codes);
        for factor in &blocks.factors {
            code_block.extend_from_slice(&factor.to_le_bytes());
        }
        let codes = self.append(out, &code_block)?;
        let ids = self.append(out, &blocks.ids)?;
        let filters = match &blocks.filters {
            Some(bytes) => self.append(out, bytes)?,
            None => SectionBlock {
                offset: self.written,
                len: 0,
                crc32: 0,
            },
        };
        self.pages.push(PageEntry {
            center_scale: blocks.center_scale,
            codes,
            ids,
            filters,
        });
        Ok(())
    }

    fn append<W: Write>(&mut self, out: &mut W, bytes: &[u8]) -> Result<SectionBlock, Error> {
        let len = u32::try_from(bytes.len())
            .map_err(|_| Error::invariant("vector v5 rabitq block exceeds u32"))?;
        out.write_all(bytes)?;
        let block = SectionBlock {
            offset: self.written,
            len,
            crc32: crc32fast::hash(bytes),
        };
        self.written = self
            .written
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| Error::invariant("vector v5 rabitq section overflows u64"))?;
        Ok(block)
    }

    /// 3.8 W5: append the pages of `other`, whose blocks the caller has
    /// just copied to `out` right after this builder's blocks, as if they
    /// had been pushed here (offsets move by this builder's length).
    pub(crate) fn append_section(&mut self, other: SectionBuilder) -> Result<(), Error> {
        let base = self.written;
        self.pages.reserve(other.pages.len());
        for mut page in other.pages {
            for block in [&mut page.codes, &mut page.ids, &mut page.filters] {
                block.offset = block
                    .offset
                    .checked_add(base)
                    .ok_or_else(|| Error::invariant("vector v5 rabitq offset overflows"))?;
            }
            self.pages.push(page);
        }
        self.written = base
            .checked_add(other.written)
            .ok_or_else(|| Error::invariant("vector v5 rabitq section overflows u64"))?;
        Ok(())
    }

    /// Bytes of page blocks pushed so far.
    pub(crate) fn blocks_len(&self) -> u64 {
        self.written
    }

    /// Resident size of the directory being accumulated.
    pub(crate) fn metadata_bytes(&self) -> usize {
        self.pages.capacity() * size_of::<PageEntry>()
    }

    /// Write the directory and locator. The page blocks were written at
    /// `section_offset` of the object, which `out` continues right after
    /// them. Returns the bytes written by this call.
    pub(crate) fn finish<W: Write>(
        mut self,
        out: &mut W,
        section_offset: u64,
        encoder: &Encoder,
        metric_name: &str,
    ) -> Result<u64, Error> {
        for page in &mut self.pages {
            for block in [&mut page.codes, &mut page.ids, &mut page.filters] {
                block.offset = block
                    .offset
                    .checked_add(section_offset)
                    .ok_or_else(|| Error::invariant("vector v5 rabitq offset overflows"))?;
            }
        }
        let directory_offset = section_offset
            .checked_add(self.written)
            .ok_or_else(|| Error::invariant("vector v5 rabitq offset overflows"))?;
        let directory = Directory {
            version: SECTION_VERSION,
            dim: u32::try_from(encoder.rotation.dim)
                .map_err(|_| Error::invariant("vector v5 rabitq dimension exceeds u32"))?,
            padded_dim: u32::try_from(encoder.rotation.padded)
                .map_err(|_| Error::invariant("vector v5 rabitq dimension exceeds u32"))?,
            bits: CODE_BITS,
            rotation_seed: ROTATION_SEED,
            rotation_rounds: ROTATION_ROUNDS,
            metric: metric_name.to_string(),
            pages: self.pages,
        };
        let bytes = serialize(&directory, "rabitq directory")?;
        if bytes.len() as u64 > MAX_DIRECTORY_BYTES {
            return Err(Error::invariant("vector v5 rabitq directory is too large"));
        }
        out.write_all(&bytes)?;
        out.write_all(&locator(
            directory_offset,
            bytes.len() as u64,
            crc32fast::hash(&bytes),
        ))?;
        Ok(bytes.len() as u64 + LOCATOR_LEN as u64)
    }
}

fn locator(directory_offset: u64, directory_len: u64, directory_crc: u32) -> [u8; LOCATOR_LEN] {
    let mut out = [0u8; LOCATOR_LEN];
    out[..8].copy_from_slice(LOCATOR_MAGIC);
    out[8..16].copy_from_slice(&directory_offset.to_le_bytes());
    out[16..24].copy_from_slice(&directory_len.to_le_bytes());
    out[24..28].copy_from_slice(&directory_crc.to_le_bytes());
    let crc = crc32fast::hash(&out[..28]);
    out[28..32].copy_from_slice(&crc.to_le_bytes());
    out
}

/// `(directory offset, length, crc32)` of a well-formed locator.
pub(crate) fn parse_locator(bytes: &[u8]) -> Option<(u64, u64, u32)> {
    if bytes.len() != LOCATOR_LEN || &bytes[..8] != LOCATOR_MAGIC {
        return None;
    }
    let crc = u32::from_le_bytes(bytes[28..32].try_into().ok()?);
    if crc32fast::hash(&bytes[..28]) != crc {
        return None;
    }
    Some((
        u64::from_le_bytes(bytes[8..16].try_into().ok()?),
        u64::from_le_bytes(bytes[16..24].try_into().ok()?),
        u32::from_le_bytes(bytes[24..28].try_into().ok()?),
    ))
}

/// Where a reader looks for the section: the locator range just below the
/// footer, if the gap after the last page block can hold one.
pub(crate) fn locator_range(footer: &Footer, footer_offset: u64) -> Option<Range<u64>> {
    let data_end = page_data_end(footer);
    let start = footer_offset.checked_sub(LOCATOR_LEN as u64)?;
    (start >= data_end).then_some(start..footer_offset)
}

/// End of the last navigation/exact block the footer names.
fn page_data_end(footer: &Footer) -> u64 {
    footer
        .pages
        .iter()
        .flat_map(|page| [&page.nav, &page.exact])
        .map(|block| block.offset.saturating_add(block.len as u64))
        .max()
        .unwrap_or(super::MAGIC_V5.len() as u64)
}

/// Directory range named by a locator, if it lies between the page data and
/// the locator itself.
pub(crate) fn directory_range(
    footer: &Footer,
    footer_offset: u64,
    directory_offset: u64,
    directory_len: u64,
) -> Option<Range<u64>> {
    let locator_start = footer_offset.checked_sub(LOCATOR_LEN as u64)?;
    let end = directory_offset.checked_add(directory_len)?;
    (directory_len > 0
        && directory_len <= MAX_DIRECTORY_BYTES
        && directory_offset >= page_data_end(footer)
        && end == locator_start)
        .then_some(directory_offset..end)
}

/// A validated section, retained by the reader.
#[derive(Debug)]
pub(crate) struct RabitqIndex {
    directory: Directory,
    rotation: Rotation,
    /// Footer node of each page's leaf.
    page_leaf: Vec<u32>,
    code_bytes: usize,
    /// Decoded pages kept for scanning (3.8, [`scan`]).
    scan: scan::ScanPages,
}

impl RabitqIndex {
    /// Decode and validate a directory against its footer. Any inconsistency
    /// is an error the caller turns into "no section" (the int8 path).
    pub(crate) fn open(
        footer: &Footer,
        metric: VectorMetric,
        directory_bytes: &[u8],
        directory_offset: u64,
    ) -> Result<Self, Error> {
        let directory: Directory = deserialize(
            directory_bytes,
            directory_bytes.len() as u64,
            "rabitq directory",
        )?;
        if directory.version != SECTION_VERSION || directory.bits != CODE_BITS {
            return Err(Error::invariant(
                "vector v5 rabitq section version unsupported",
            ));
        }
        if directory.dim != footer.dim || directory.metric != super::metric_name(metric) {
            return Err(Error::invariant(
                "vector v5 rabitq section disagrees with footer",
            ));
        }
        let rotation = Rotation::new(
            directory.dim as usize,
            directory.rotation_seed,
            directory.rotation_rounds,
        )?;
        if rotation.padded != directory.padded_dim as usize
            || directory.pages.len() != footer.pages.len()
        {
            return Err(Error::invariant("vector v5 rabitq section shape mismatch"));
        }
        let code_bytes = code_bytes(&rotation);
        let filtered = !footer.filter_properties.is_empty();
        let mut previous_end = page_data_end(footer);
        for (entry, page) in directory.pages.iter().zip(&footer.pages) {
            let rows = page.row_count as u64;
            let expected_codes = rows * (code_bytes + FACTOR_BYTES) as u64;
            if entry.codes.len as u64 != expected_codes
                || entry.ids.len as u64 != rows * ID_BYTES as u64
                || (entry.filters.len == 0) == filtered
                || !entry.center_scale.is_finite()
            {
                return Err(Error::invariant("vector v5 rabitq page entry is invalid"));
            }
            for block in [&entry.codes, &entry.ids, &entry.filters] {
                let range = block.range();
                if range.start < previous_end || range.end > directory_offset {
                    return Err(Error::invariant(
                        "vector v5 rabitq blocks overlap or leave the section",
                    ));
                }
                previous_end = range.end;
            }
        }
        let mut page_leaf = vec![u32::MAX; footer.pages.len()];
        for (index, node) in footer.nodes.iter().enumerate() {
            if let Some(page) = node.page {
                page_leaf[page as usize] = index as u32;
            }
        }
        if page_leaf.contains(&u32::MAX) {
            return Err(Error::invariant("vector v5 rabitq page has no leaf"));
        }
        let scan = scan::ScanPages::new(directory.pages.len());
        Ok(Self {
            directory,
            rotation,
            page_leaf,
            code_bytes,
            scan,
        })
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.directory.pages.capacity() * size_of::<PageEntry>()
            + self.page_leaf.capacity() * size_of::<u32>()
            + self.rotation.resident_bytes()
            + self.scan.slot_bytes()
            + size_of::<Self>()
    }

    pub(crate) fn padded_dim(&self) -> usize {
        self.rotation.padded
    }

    pub(crate) fn code_block_bytes(&self) -> u64 {
        self.directory
            .pages
            .iter()
            .map(|page| page.codes.len as u64)
            .sum()
    }

    pub(crate) fn section_bytes(&self, footer_offset: u64) -> u64 {
        let start = self
            .directory
            .pages
            .first()
            .map_or(footer_offset, |page| page.codes.offset);
        footer_offset.saturating_sub(start)
    }

    /// Decode a page's checksummed code block for scanning
    /// ([`scan::ScanPage`]): its CRC is verified here, once per page kept
    /// resident instead of once per query.
    fn decode_scan_page(
        &self,
        footer: &Footer,
        page: usize,
        wire: &Bytes,
        center: &mut Vec<f32>,
        scratch: &mut [f32],
    ) -> Result<scan::ScanPage, Error> {
        let entry = &self.directory.pages[page];
        let rows = footer.pages[page].row_count as usize;
        let block = {
            namidb_core::profile_scope!("v5.rabitq.verify");
            verify_block(wire, &entry.codes, "code block")?
        };
        namidb_core::profile_scope!("v5.rabitq.decode");
        let factor_base = rows * self.code_bytes;
        let mut codes = Vec::new();
        fastscan::transpose_codes(&block[..factor_base], rows, self.code_bytes, &mut codes);
        let padded_rows = rows.div_ceil(fastscan::BLOCK_ROWS) * fastscan::BLOCK_ROWS;
        let (mut additive, mut b, mut e) = (
            vec![0.0f32; padded_rows],
            vec![0.0f32; padded_rows],
            vec![0.0f32; padded_rows],
        );
        for row in 0..rows {
            let [a_row, b_row, e_row] = read_factors(block, factor_base + row * FACTOR_BYTES);
            if !(a_row.is_finite() && b_row.is_finite() && e_row.is_finite()) {
                return Err(Error::invariant("vector v5 rabitq factors are not finite"));
            }
            additive[row] = a_row;
            b[row] = b_row;
            e[row] = e_row;
        }
        self.center(footer, page, center);
        let mut rotated_center = vec![0.0f32; self.rotation.padded];
        self.rotation.apply(center, &mut rotated_center, scratch);
        Ok(scan::ScanPage {
            rows,
            codes,
            additive,
            b,
            e,
            rotated_center,
        })
    }

    fn center(&self, footer: &Footer, page: usize, out: &mut Vec<f32>) {
        let node = &footer.nodes[self.page_leaf[page] as usize];
        leaf_center(
            &node.codes,
            node.scale,
            self.directory.pages[page].center_scale,
            out,
        );
    }
}

// ---------------------------------------------------------------------------
// Backfill registry
// ---------------------------------------------------------------------------

/// Bounded set of base objects this process opened without a RaBitQ
/// section, keyed by object file name (it embeds the SST id, so it is
/// unique and never reused, and every read path knows it: the Search-LSM
/// path from the descriptor, the reader cache from its key). The compaction
/// planner treats such a base as due for its (memory-gated, one-at-a-time)
/// rebuild, which writes the section; the old base serves through the int8
/// path until the new one installs.
const MAX_TRACKED_BASES: usize = 65_536;

fn bases_without_section() -> &'static Mutex<HashSet<String>> {
    static SET: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    SET.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Last path segment of an object path or cache key.
fn object_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Record that the base at `path` (an object path or a cache key ending in
/// it) has no section.
pub(crate) fn note_base_without_section(path: &str) {
    let name = object_name(path);
    let mut set = bases_without_section()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if set.contains(name) {
        return;
    }
    if set.len() >= MAX_TRACKED_BASES {
        set.clear();
    }
    set.insert(name.to_owned());
    tracing::info!(
        object = name,
        "vector base has no RaBitQ section; scheduling its rebuild (int8 navigation serves until then)"
    );
}

pub(crate) fn base_lacks_section(path: &str) -> bool {
    bases_without_section()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .contains(object_name(path))
}

// ---------------------------------------------------------------------------
// Query
// ---------------------------------------------------------------------------

/// Per-query state: the effective query and the lookup table of the page
/// being scanned.
struct QueryScorer {
    metric: VectorMetric,
    query: Vec<f32>,
    residual: Vec<f32>,
    rotated: Vec<f32>,
    scratch: Vec<f32>,
    /// `code_bytes · 256` partial sums: entry `j·256 + v` is the sum of the
    /// rotated query coordinates `8j + t` whose bit `t` is set in `v`.
    lut: Vec<f32>,
    /// Per page: `<c, q>` (inner products) or `|q - c|²` (Euclidean).
    base: f32,
    sum_rotated: f32,
    inv_sqrt_d: f32,
    /// `ε0 · |q - c| / sqrt(D - 1)`, doubled for squared distances.
    bound_scale: f32,
    /// FastScan path (3.8): the rotated query `Pq`, computed once per search,
    /// and the current page's tables of `P(q - c) = Pq - Pc`.
    rotated_query: Vec<f32>,
    table: fastscan::PageTable,
    /// Per page: bound on the error of a quantized `code_dot`, per unit of a
    /// row's `|b|` (see [`Self::block_upper_bounds`]).
    dot_error: f32,
}

impl QueryScorer {
    fn new(metric: VectorMetric, query: &[f32], padded: usize) -> Self {
        let mut effective = Vec::with_capacity(query.len());
        effective_into(metric, query, &mut effective);
        Self {
            metric,
            query: effective,
            residual: Vec::with_capacity(query.len()),
            rotated: vec![0.0; padded],
            scratch: vec![0.0; padded],
            lut: vec![0.0; padded / 8 * 256],
            base: 0.0,
            sum_rotated: 0.0,
            inv_sqrt_d: 1.0 / (padded as f32).sqrt(),
            bound_scale: 0.0,
            rotated_query: Vec::new(),
            table: fastscan::PageTable::default(),
            dot_error: 0.0,
        }
    }

    fn workspace_bytes(dim: usize, padded: usize) -> usize {
        (dim * 2 + padded * 3 + padded / 8 * 256) * size_of::<f32>()
            + fastscan::PageTable::workspace_bytes(padded)
    }

    /// Rotate the query once for [`Self::prepare_scan_page`].
    fn rotate_query(&mut self, rotation: &Rotation) {
        self.rotated_query.resize(rotation.padded, 0.0);
        rotation.apply(&self.query, &mut self.rotated_query, &mut self.scratch);
        self.table = fastscan::PageTable::new(rotation.padded);
    }

    /// [`Self::prepare_page`] for a decoded page: `P(q - c)` is `Pq - Pc`
    /// (the rotation is linear), so the page costs one pass over the padded
    /// dimension and its 4-bit tables instead of a rotation and a byte
    /// table.
    fn prepare_scan_page(&mut self, page: &scan::ScanPage) {
        debug_assert_eq!(page.rotated_center.len(), self.rotated_query.len());
        self.rotated.clear();
        self.rotated.resize(self.rotated_query.len(), 0.0);
        // `x = Pq - Pc` with `Σ x²`, `<Pc, Pq>`, `Σ x` (four f64 lanes) and
        // `Σ |x|` in one pass.
        let (squares, cross, sum, magnitude) =
            residual_sums(&self.rotated_query, &page.rotated_center, &mut self.rotated);
        let lanes = |v: [f64; 4]| (v[0] + v[1]) + (v[2] + v[3]);
        let residual_sq = lanes(squares);
        self.base = if self.metric == VectorMetric::Euclidean {
            residual_sq as f32
        } else {
            lanes(cross) as f32
        };
        let padded = self.rotated.len() as f32;
        let mut scale = epsilon() * residual_sq.sqrt() as f32 / (padded - 1.0).max(1.0).sqrt();
        if self.metric == VectorMetric::Euclidean {
            scale *= 2.0;
        }
        self.bound_scale = scale;
        self.sum_rotated = lanes(sum) as f32;
        let magnitude = (magnitude[0] + magnitude[1]) + (magnitude[2] + magnitude[3]);
        self.table.build(&self.rotated, magnitude);
        self.dot_error = 2.0 * self.table.scale().2 * self.inv_sqrt_d;
    }

    /// Upper bounds, from the quantized sums of one block, that the exact
    /// estimate plus `bound` cannot exceed: `upper[r] = estimate_q + bound +
    /// slack`, where the slack covers the quantization error (`|b|` times
    /// the page's `code_dot` error, doubled for squared distances) and the
    /// f32 rounding of both estimates; `bound[r]` is the row's bound, as
    /// the selector is offered it.
    #[inline]
    fn block_upper_bounds(
        &self,
        sums: &[u32; fastscan::BLOCK_ROWS],
        factors: &scan::BlockFactors<'_>,
        widening: f32,
        bound: &mut [f32; fastscan::BLOCK_ROWS],
        upper: &mut [f32; fastscan::BLOCK_ROWS],
    ) {
        let (delta, offset, _) = self.table.scale();
        let (base, sum_rotated, inv) = (self.base, self.sum_rotated, self.inv_sqrt_d);
        let (bound_scale, dot_error) = (self.bound_scale, self.dot_error);
        let euclidean = self.metric == VectorMetric::Euclidean;
        let metric_factor = if euclidean { 2.0 } else { 1.0 };
        for lane in 0..fastscan::BLOCK_ROWS {
            let additive = factors.additive[lane];
            let b = factors.b[lane];
            let total = delta * sums[lane] as f32 + offset;
            let inner = b * ((2.0 * total - sum_rotated) * inv);
            let estimate = if euclidean {
                -(additive + base - 2.0 * inner)
            } else {
                base + additive + inner
            };
            let row_bound = factors.e[lane] * bound_scale * widening;
            let slack = metric_factor * b.abs() * dot_error
                + 1e-5 * (base.abs() + additive.abs() + estimate.abs() + row_bound.abs())
                + f32::MIN_POSITIVE;
            bound[lane] = row_bound;
            upper[lane] = estimate + row_bound + slack;
        }
    }

    /// The estimate of a row from the sum of the rotated residual
    /// coordinates its code selects (exact or quantized).
    #[inline]
    fn estimate_from_sum(&self, total: f32, factors: [f32; 3]) -> f32 {
        let [additive, b, _] = factors;
        let inner = b * ((2.0 * total - self.sum_rotated) * self.inv_sqrt_d);
        if self.metric == VectorMetric::Euclidean {
            -(additive + self.base - 2.0 * inner)
        } else {
            self.base + additive + inner
        }
    }

    fn prepare_page(&mut self, rotation: &Rotation, center: &[f32]) {
        self.residual.clear();
        self.residual
            .extend(self.query.iter().zip(center).map(|(q, c)| *q - *c));
        let residual_sq = self
            .residual
            .iter()
            .map(|v| *v as f64 * *v as f64)
            .sum::<f64>();
        self.base = if self.metric == VectorMetric::Euclidean {
            residual_sq as f32
        } else {
            center
                .iter()
                .zip(&self.query)
                .map(|(c, q)| *c as f64 * *q as f64)
                .sum::<f64>() as f32
        };
        let padded = rotation.padded as f32;
        let mut scale = epsilon() * residual_sq.sqrt() as f32 / (padded - 1.0).max(1.0).sqrt();
        if self.metric == VectorMetric::Euclidean {
            scale *= 2.0;
        }
        self.bound_scale = scale;
        rotation.apply(&self.residual, &mut self.rotated, &mut self.scratch);
        self.sum_rotated = self.rotated.iter().sum();
        for (table, coords) in self
            .lut
            .as_chunks_mut::<256>()
            .0
            .iter_mut()
            .zip(self.rotated.as_chunks::<8>().0)
        {
            fill_partial_sums(table, coords);
        }
    }

    /// `<ō, P(q - c)>` of one code.
    #[inline]
    fn code_dot(&self, code: &[u8]) -> f32 {
        let mut sums = [0.0f32; 4];
        let (chunks, tail) = code.as_chunks::<4>();
        let mut base = 0usize;
        for chunk in chunks {
            for lane in 0..4 {
                sums[lane] += self.lut[(base + lane) * 256 + chunk[lane] as usize];
            }
            base += 4;
        }
        let mut total = sums[0] + sums[1] + sums[2] + sums[3];
        for (offset, byte) in tail.iter().enumerate() {
            total += self.lut[(base + offset) * 256 + *byte as usize];
        }
        (2.0 * total - self.sum_rotated) * self.inv_sqrt_d
    }

    /// `(estimate, bound)` of the row's quality (higher is better: inner
    /// product, or the negated squared distance).
    #[inline]
    fn estimate(&self, code: &[u8], factors: [f32; 3]) -> (f32, f32) {
        let [additive, b, e] = factors;
        let inner = b * self.code_dot(code);
        let estimate = if self.metric == VectorMetric::Euclidean {
            -(additive + self.base - 2.0 * inner)
        } else {
            self.base + additive + inner
        };
        (estimate, e * self.bound_scale)
    }
}

/// Little-endian `f32` row bytes into `out` (reused across rows).
fn f32_row_into(bytes: &[u8], out: &mut Vec<f32>) {
    out.clear();
    out.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| f32::from_le_bytes(*value)),
    );
}

/// [`wide::residual_sums_portable`], with SIMD where the CPU has it.
fn residual_sums(query: &[f32], center: &[f32], out: &mut [f32]) -> wide::ResidualSums {
    #[cfg(target_arch = "x86_64")]
    if fastscan::wide_x86() {
        // SAFETY: the CPU has AVX2 (checked above).
        return unsafe { wide::residual_sums_avx2(query, center, out) };
    }
    #[cfg(target_arch = "aarch64")]
    return wide::residual_sums_neon(query, center, out);
    #[allow(unreachable_code)]
    wide::residual_sums_portable(query, center, out)
}

/// `Σ v²` in four `f64` lanes ([`wide::sum_squares_portable`], with SIMD
/// where the CPU has it).
fn sum_squares_f64(values: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if fastscan::wide_x86() {
        // SAFETY: the CPU has AVX2 (checked above).
        return unsafe { wide::sum_squares_avx2(values) };
    }
    #[cfg(target_arch = "aarch64")]
    return wide::sum_squares_neon(values);
    #[allow(unreachable_code)]
    wide::sum_squares_portable(values)
}

/// [`wide::row_sums_portable`], with SIMD where the CPU has it.
fn row_sums(row: &[f32], center: &[f32], scale: Option<f64>) -> (f64, f64) {
    #[cfg(target_arch = "x86_64")]
    if fastscan::wide_x86() {
        // SAFETY: the CPU has AVX2 (checked above).
        return unsafe { wide::row_sums_avx2(row, center, scale) };
    }
    #[cfg(target_arch = "aarch64")]
    return wide::row_sums_neon(row, center, scale);
    #[allow(unreachable_code)]
    wide::row_sums_portable(row, center, scale)
}

fn read_factors(block: &[u8], offset: usize) -> [f32; 3] {
    let value = |index: usize| {
        let start = offset + index * 4;
        f32::from_le_bytes([
            block[start],
            block[start + 1],
            block[start + 2],
            block[start + 3],
        ])
    };
    [value(0), value(1), value(2)]
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    page: u32,
    row: u32,
    estimate: f32,
    upper: f32,
    /// The row's code factors, to check the exact row read for it.
    factors: [f32; 3],
}

/// `f32` ordered by `total_cmp`, smallest at the heap root.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MinF32(f32);

impl Eq for MinF32 {}

impl PartialOrd for MinF32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinF32 {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0)
    }
}

/// What [`Selector::offer`] did with a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Offered {
    /// Its upper bound is below the `k`-th lower bound: it cannot place.
    Rejected,
    /// It may place: its upper bound reaches the `k`-th lower bound.
    Candidate,
    /// A candidate whose lower bound beat the `k`-th lower bound of a full
    /// set: certainly better than a row the set held, whatever the code
    /// errors.
    Improved,
}

/// Bound-driven candidate set: rows whose upper bound reaches the `k`-th
/// largest lower bound seen, at most `cap` of them (highest estimates).
struct Selector {
    k: usize,
    cap: usize,
    /// Whether `cap` limits the candidates by count (an exact member scan
    /// keeps every candidate its bound admits; `cap` then only paces the
    /// pruning by threshold).
    capped: bool,
    /// Candidates held when the next prune runs.
    prune_at: usize,
    lower: BinaryHeap<MinF32>,
    threshold: f32,
    candidates: Vec<Candidate>,
}

impl Selector {
    fn new(k: usize, cap: usize) -> Self {
        Self {
            k,
            cap,
            capped: true,
            prune_at: cap.saturating_mul(4).max(64),
            lower: BinaryHeap::with_capacity(k + 1),
            threshold: f32::NEG_INFINITY,
            candidates: Vec::with_capacity(cap.min(4096)),
        }
    }

    /// Keep every candidate whose upper bound reaches the threshold, however
    /// many (the exact member scan: a count cap would drop rows its bound
    /// cannot rule out). The workspace plan still charges only
    /// [`Selector::workspace_bytes`] (`4 * cap` candidates), so a larger set
    /// is held outside the plan.
    fn uncapped(mut self) -> Self {
        self.capped = false;
        self
    }

    fn workspace_bytes(k: usize, cap: usize) -> usize {
        (k + 1) * size_of::<MinF32>() + cap.saturating_mul(4) * size_of::<Candidate>()
    }

    /// The `k`-th largest lower bound seen (`-∞` until `k` rows were
    /// offered): a row whose upper bound is below it is rejected.
    #[inline]
    fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Offer one row and say what it did to the candidate set.
    #[inline]
    fn offer(
        &mut self,
        page: u32,
        row: u32,
        estimate: f32,
        bound: f32,
        factors: [f32; 3],
    ) -> Offered {
        let lower = estimate - bound;
        let upper = estimate + bound;
        let mut improved = false;
        if self.lower.len() < self.k {
            self.lower.push(MinF32(lower));
            if self.lower.len() == self.k {
                self.threshold = self.lower.peek().map_or(f32::NEG_INFINITY, |v| v.0);
            }
        } else if lower > self.threshold {
            self.lower.pop();
            self.lower.push(MinF32(lower));
            self.threshold = self.lower.peek().map_or(f32::NEG_INFINITY, |v| v.0);
            improved = true;
        }
        if upper < self.threshold {
            return Offered::Rejected;
        }
        self.candidates.push(Candidate {
            page,
            row,
            estimate,
            upper,
            factors,
        });
        if self.candidates.len() >= self.prune_at {
            self.prune(self.cap.saturating_mul(2));
            if !self.capped {
                // Pruned by threshold only: wait until the set doubles
                // again, so a large exact set is not re-filtered per row.
                self.prune_at = self
                    .candidates
                    .len()
                    .saturating_mul(2)
                    .max(self.cap.saturating_mul(4))
                    .max(64);
            }
        }
        if improved {
            Offered::Improved
        } else {
            Offered::Candidate
        }
    }

    fn prune(&mut self, keep: usize) {
        let threshold = self.threshold;
        self.candidates
            .retain(|candidate| candidate.upper >= threshold);
        if self.capped && self.candidates.len() > keep {
            self.candidates
                .select_nth_unstable_by(keep, |a, b| b.estimate.total_cmp(&a.estimate));
            self.candidates.truncate(keep);
        }
    }

    /// Final candidates, ordered by `(page, row)`.
    fn finish(mut self) -> Vec<Candidate> {
        let cap = self.cap;
        self.prune(cap);
        self.candidates
            .sort_unstable_by(|a, b| a.page.cmp(&b.page).then(a.row.cmp(&b.row)));
        self.candidates
    }
}

/// The `k`-th best exact quality seen by a re-rank, in the estimator's
/// units (see [`estimated_quality`]).
#[derive(Debug)]
struct KthQuality {
    k: usize,
    best: BinaryHeap<MinF32>,
}

impl KthQuality {
    fn new(k: usize) -> Self {
        Self {
            k,
            best: BinaryHeap::with_capacity(k + 1),
        }
    }

    fn offer(&mut self, quality: f32) {
        if self.k == 0 || !quality.is_finite() {
            return;
        }
        if self.best.len() < self.k {
            self.best.push(MinF32(quality));
        } else if self.best.peek().is_some_and(|worst| quality > worst.0) {
            self.best.pop();
            self.best.push(MinF32(quality));
        }
    }

    /// `None` until `k` rows were scored.
    fn value(&self) -> Option<f32> {
        (self.best.len() == self.k)
            .then(|| self.best.peek().map(|worst| worst.0))
            .flatten()
    }
}

/// The query side of [`exact_scores`]: `Σ q²` in the order
/// `metric_score` sums it.
fn query_square_sum(query: &[f32]) -> f64 {
    let mut sum = -0.0f64;
    for value in query {
        sum += *value as f64 * *value as f64;
    }
    sum
}

/// `(metric_score(row, query) as f32, estimated_quality(row, query))` in
/// one pass (3.8): the same sums in the same order as those two functions
/// (so the same bits; a test checks it), computed once instead of twice and
/// interleaved, where they were up to six dependent passes. `query_squares`
/// is [`query_square_sum`] of `query`.
fn exact_scores(
    metric: VectorMetric,
    row: &[f32],
    query: &[f32],
    query_squares: f64,
) -> (f32, f32) {
    match metric {
        VectorMetric::Cosine => {
            let (mut dot, mut rows) = (-0.0f64, -0.0f64);
            for (x, q) in row.iter().zip(query) {
                let (x, q) = (*x as f64, *q as f64);
                dot += x * q;
                rows += x * x;
            }
            let (row_norm, query_norm) = (rows.sqrt(), query_squares.sqrt());
            let score = if row_norm == 0.0 || query_norm == 0.0 {
                0.0
            } else {
                (dot / (row_norm * query_norm)) as f32
            };
            (score, score)
        }
        VectorMetric::Euclidean => {
            let mut sum = -0.0f64;
            for (x, q) in row.iter().zip(query) {
                let d = *x as f64 - *q as f64;
                sum += d * d;
            }
            (sum.sqrt() as f32, -(sum as f32))
        }
        _ => {
            let mut dot = -0.0f64;
            for (x, q) in row.iter().zip(query) {
                dot += *x as f64 * *q as f64;
            }
            (dot as f32, dot as f32)
        }
    }
}

/// [`exact_row_matches_code`] without the per-element divisions and with
/// its sums in four lanes (3.8): the check compares within `1e-4`, so the
/// summation order does not matter to it.
fn exact_row_matches_code_fast(
    metric: VectorMetric,
    row: &[f32],
    center: &[f32],
    factors: [f32; 3],
) -> bool {
    let squares = sum_squares_f64(row);
    if !squares.is_finite() {
        return false;
    }
    // `effective_into`: cosine rows are compared normalized (a zero row
    // stays zero).
    let scale = if metric == VectorMetric::Cosine {
        if squares > 0.0 {
            Some(1.0 / squares.sqrt())
        } else {
            Some(0.0)
        }
    } else {
        None
    };
    let (norm_sq, inner) = row_sums(row, center, scale);
    let norm = norm_sq.sqrt();
    let stats_additive = if metric == VectorMetric::Euclidean {
        norm_sq
    } else {
        inner
    };
    let [additive, b, e] = factors.map(|v| v as f64);
    let stored_norm = (b * b - e * e).max(0.0).sqrt();
    let close = |a: f64, b: f64, scale: f64| (a - b).abs() <= 1e-4 * scale.max(1e-6) + 1e-6;
    close(stats_additive, additive, stats_additive.abs().max(norm))
        && close(norm, stored_norm, norm)
}

/// The exact value [`QueryScorer::estimate`] estimates for a row: the inner
/// product of the effective (for cosine, normalized) row and query, or the
/// negated squared distance. Served by [`exact_scores`]; kept as its
/// reference.
#[cfg(test)]
fn estimated_quality(metric: VectorMetric, row: &[f32], query: &[f32]) -> f32 {
    match metric {
        VectorMetric::Euclidean => {
            -(row
                .iter()
                .zip(query)
                .map(|(x, q)| {
                    let d = *x as f64 - *q as f64;
                    d * d
                })
                .sum::<f64>() as f32)
        }
        VectorMetric::Cosine => {
            let (mut dot, mut xx, mut qq) = (0.0f64, 0.0f64, 0.0f64);
            for (x, q) in row.iter().zip(query) {
                let (x, q) = (*x as f64, *q as f64);
                dot += x * q;
                xx += x * x;
                qq += q * q;
            }
            if xx > 0.0 && qq > 0.0 {
                (dot / (xx.sqrt() * qq.sqrt())) as f32
            } else {
                0.0
            }
        }
        _ => row
            .iter()
            .zip(query)
            .map(|(x, q)| *x as f64 * *q as f64)
            .sum::<f64>() as f32,
    }
}

/// Most candidate pages one re-rank wave reads concurrently. Row reads of
/// raw-block pages are small; the range source bounds in-flight requests.
const MAX_RERANK_WAVE_PAGES: usize = 256;

/// Largest `k` whose first re-rank wave is still `k * rerank_factor`.
const RERANK_SMALL_K: usize = 128;
/// First exact re-rank wave of a search with `k <= 128` (3.7: `rerank_k`,
/// the best `8k` estimates), to which [`super::RerankFirstWave::Half`] and
/// [`super::RerankFirstWave::Bound`] add every candidate whose upper bound
/// reaches the `k`-th best estimate.
///
/// Later waves read only rows whose upper bound still reaches the `k`-th
/// exact score, so a smaller first wave changes no answer the bound covers;
/// it lets the `k`-th exact score prune the rest before they are read. The
/// code bound is probabilistic, though (`epsilon` 1.9: a few rows in a
/// hundred fall outside it), and the rows of the first wave are read whether
/// or not their bound holds, which is what 3.7's `8k` buys. Measured (3.8
/// S1): `2k` lost 0.1-0.5% recall@k on test corpora and 768-d sets, and at
/// `k = 10` every first wave below `8k` lost some; `4k` for `k >= 32` lost
/// less but not nothing. Both are opt-in.
fn small_k_first_wave(mode: super::RerankFirstWave, k: usize, rerank_k: usize) -> usize {
    match mode {
        super::RerankFirstWave::Legacy => rerank_k,
        super::RerankFirstWave::Half if k < RERANK_HALF_FIRST_WAVE_MIN_K => rerank_k,
        super::RerankFirstWave::Half => (rerank_k / 2).max(k.saturating_add(16)),
        super::RerankFirstWave::Bound => k.saturating_mul(2).max(k.saturating_add(16)),
    }
    .min(rerank_k)
}

/// Smallest `k` whose [`super::RerankFirstWave::Half`] first wave is half of
/// `rerank_k`.
const RERANK_HALF_FIRST_WAVE_MIN_K: usize = 32;

/// Smallest later re-rank wave (and the margin of a large `k`'s first).
const RERANK_WAVE_STEP_MIN: usize = 1024;
/// Exact rows one search may re-rank beyond `k`, unless `4k` is more.
const RERANK_BUDGET_EXTRA: usize = 16_384;

#[cfg(test)]
thread_local! {
    /// Test-only: cap the exact rows of one re-rank on this thread.
    static RERANK_BUDGET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Bytes a range read of `span` moves through fine (16 KiB) cache pages:
/// the span rounded out to whole pages.
fn fine_page_bytes(span: &Range<u64>) -> u64 {
    let page = crate::range_cache::FINE_RANGE_PAGE_BYTES;
    if span.is_empty() {
        return 0;
    }
    (span.end.div_ceil(page) - span.start / page) * page
}

/// How one candidate page's exact rows are read.
enum PageRead {
    /// The whole exact page (a page not stored as raw-block frames).
    Whole,
    /// The candidate rows only, from the page's raw-block frames: `spans`
    /// (local to the page; the frame header first when `header` is set)
    /// and each candidate row's pieces in them.
    Rows {
        header: Option<usize>,
        speculative: bool,
        spans: Vec<Range<u64>>,
        rows: Vec<Vec<(usize, usize, usize)>>,
    },
}

/// One candidate page of a re-rank: candidates `start..end`, how they are
/// read, and the bytes that read is planned to hold.
struct RerankPage {
    page: u32,
    start: usize,
    end: usize,
    read: PageRead,
    cost: usize,
}

/// The reads of one I/O wave of a re-rank.
struct WavePlan<'a> {
    pages: &'a [RerankPage],
    id_ranges: Vec<Range<u64>>,
    /// Every row-read page's spans, concatenated in page order.
    spans: Vec<Range<u64>>,
    /// Where each page's spans start in `spans`.
    span_base: Vec<usize>,
    whole_slots: Vec<usize>,
    whole_ranges: Vec<Range<u64>>,
}

impl<'a> WavePlan<'a> {
    fn new(
        reader: &VectorV5Reader,
        index: &RabitqIndex,
        pages: &'a [RerankPage],
    ) -> Result<Self, Error> {
        let mut plan = WavePlan {
            pages,
            id_ranges: Vec::with_capacity(pages.len()),
            spans: Vec::new(),
            span_base: Vec::with_capacity(pages.len()),
            whole_slots: Vec::new(),
            whole_ranges: Vec::new(),
        };
        for (slot, page) in pages.iter().enumerate() {
            plan.id_ranges
                .push(index.directory.pages[page.page as usize].ids.range());
            plan.span_base.push(plan.spans.len());
            match &page.read {
                PageRead::Whole => {
                    plan.whole_slots.push(slot);
                    plan.whole_ranges
                        .push(reader.footer.pages[page.page as usize].exact.range()?);
                }
                PageRead::Rows { spans, .. } => plan.spans.extend(spans.iter().cloned()),
            }
        }
        Ok(plan)
    }
}

/// What [`WavePlan`]'s reads returned.
struct RerankWaveData {
    id_wires: Vec<Bytes>,
    parts: Vec<Bytes>,
    whole_wires: Vec<Bytes>,
}

/// Per-search buffers of the exact re-rank.
struct RerankScratch {
    row_bytes: usize,
    /// The row being scored, decoded.
    vector: Vec<f32>,
    center: Vec<f32>,
    row: Vec<u8>,
}

impl RerankScratch {
    fn new(dim: usize, row_bytes: usize) -> Self {
        Self {
            row_bytes,
            vector: Vec::with_capacity(dim),
            center: Vec::with_capacity(dim),
            row: Vec::with_capacity(row_bytes),
        }
    }
}

/// Batch sizes for one RaBitQ query and the workspace they reserve.
struct RabitqPlan {
    code_batch_pages: usize,
    exact_batch_pages: usize,
    required_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn rabitq_plan(
    footer: &Footer,
    index: &RabitqIndex,
    final_k: usize,
    cap: usize,
    groups: &[(String, Vec<Value>)],
    filtered: bool,
    with_ids: bool,
    budget: usize,
) -> RabitqPlan {
    let dim = footer.dim as usize;
    let group_bytes = groups
        .iter()
        .map(|(property, values)| property.len() + values.len() * 64 + 64)
        .sum::<usize>();
    let base = QueryScorer::workspace_bytes(dim, index.rotation.padded)
        + Selector::workspace_bytes(final_k, cap)
        + final_k * 32
        + footer.pages.len() * (size_of::<(u32, f64)>() + size_of::<u32>())
        + group_bytes
        + dim * size_of::<f32>() * 4;
    let page_read = |page: &PageEntry| {
        let mut bytes = page.codes.len as usize;
        if filtered {
            bytes += page.filters.len as usize * (1 + NAV_DECODE_WORKSPACE_FACTOR);
        }
        if with_ids {
            bytes += page.ids.len as usize;
        }
        bytes
    };
    let mut reads: Vec<usize> = index.directory.pages.iter().map(page_read).collect();
    reads.sort_unstable_by(|a, b| b.cmp(a));
    let exact_page_peak = footer
        .pages
        .iter()
        .zip(&index.directory.pages)
        .map(|(page, entry)| {
            (page.exact.len as usize)
                .saturating_add(page.exact.raw_len as usize)
                .saturating_add(entry.ids.len as usize)
                .saturating_add(dim * size_of::<f32>())
        })
        .max()
        .unwrap_or(0);
    // Batches beyond one page are read-ahead: they are sized against
    // `budget`, this search's share of the workspace, not the whole pool.
    let mut code_batch_pages = 1;
    let mut code_peak = reads.first().copied().unwrap_or(0);
    let mut sum = 0usize;
    for (count, bytes) in reads.iter().take(MAX_NAV_BATCH_PAGES).enumerate() {
        sum = sum.saturating_add(*bytes);
        if base.saturating_add(sum.max(exact_page_peak)) <= budget {
            code_batch_pages = count + 1;
            code_peak = sum;
        } else {
            break;
        }
    }
    let mut exact_batch_pages = 1;
    for wave in (2..=MAX_EXACT_BATCH_PAGES).rev() {
        if base.saturating_add(code_peak.max(exact_page_peak.saturating_mul(wave))) <= budget {
            exact_batch_pages = wave;
            break;
        }
    }
    RabitqPlan {
        code_batch_pages,
        exact_batch_pages,
        required_bytes: base
            .saturating_add(code_peak.max(exact_page_peak.saturating_mul(exact_batch_pages))),
    }
}

fn verify_block<'a>(wire: &'a Bytes, block: &SectionBlock, label: &str) -> Result<&'a [u8], Error> {
    require_len(wire, block.len as usize, label)?;
    if crc32fast::hash(wire) != block.crc32 {
        return Err(Error::invariant(format!(
            "vector v5 rabitq {label} checksum mismatch"
        )));
    }
    Ok(wire.as_ref())
}

fn decode_filters(
    wire: &Bytes,
    block: &SectionBlock,
    rows: usize,
) -> Result<BTreeMap<String, BTreeMap<String, Vec<u64>>>, Error> {
    let bytes = verify_block(wire, block, "filter block")?;
    let filters: BTreeMap<String, BTreeMap<String, Vec<u64>>> =
        deserialize(bytes, bytes.len() as u64, "rabitq filter block")?;
    let words = rows.div_ceil(64);
    for values in filters.values() {
        for bitmap in values.values() {
            if bitmap.len() != words
                || (!rows.is_multiple_of(64)
                    && bitmap
                        .last()
                        .is_some_and(|word| word & !((1u64 << (rows % 64)) - 1) != 0))
            {
                return Err(Error::invariant(
                    "vector v5 rabitq filter bitmap is malformed",
                ));
            }
        }
    }
    Ok(filters)
}

/// Whether an exact row read by range is the row a code was built from: the
/// residual statistics recomputed from it must equal the checksummed
/// factors (they are computed by the same code from the same bytes, so only
/// a row from the wrong place or damaged bytes differ). Served by
/// [`exact_row_matches_code_fast`]; kept as its reference.
#[cfg(test)]
fn exact_row_matches_code(
    metric: VectorMetric,
    row: &[f32],
    center: &[f32],
    factors: [f32; 3],
    effective: &mut Vec<f32>,
    residual: &mut Vec<f32>,
) -> bool {
    if row.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let stats = residual_into(metric, row, center, effective, residual);
    let [additive, b, e] = factors.map(|v| v as f64);
    let stored_norm = (b * b - e * e).max(0.0).sqrt();
    let close = |a: f64, b: f64, scale: f64| (a - b).abs() <= 1e-4 * scale.max(1e-6) + 1e-6;
    close(
        stats.additive,
        additive,
        stats.additive.abs().max(stats.norm),
    ) && close(stats.norm, stored_norm, stats.norm)
}

impl VectorV5Reader {
    /// RaBitQ-navigated search. Same probe policy, widening, filters and
    /// exact final scores as the int8 path; only the candidate selection
    /// differs.
    pub(super) async fn search_rabitq(
        &self,
        index: &RabitqIndex,
        query: &[f32],
        k: usize,
        options: VectorV5SearchOptions,
        groups: &[(String, Vec<Value>)],
    ) -> Result<VectorV5SearchResult, Error> {
        self.search_rabitq_where(index, query, k, options, groups, None, true)
            .await
    }

    /// [`Self::search_rabitq`], optionally restricted to the rows whose
    /// NodeId `members` admits; a restricted search reads each probed page's
    /// id block too and offers only admitted rows.
    ///
    /// With `exhaustive` it reads every page, so its result is the exact
    /// top-`k` of the admitted rows, re-ranked like any other (the member
    /// scan). Without it, it probes like an unfiltered search (the leaves
    /// nearest the query first, `options.nprobe` of them) and keeps widening
    /// (doubling the pages, up to all of them) while it has seen fewer than
    /// `k * rerank_factor` admitted rows (the candidate pool an unfiltered
    /// search re-ranks) or the far half of its pages still improved the
    /// candidates. `probed_pages` tells the caller whether it ended
    /// exhaustive. `exhaustive` means nothing without `members`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn search_rabitq_where(
        &self,
        index: &RabitqIndex,
        query: &[f32],
        k: usize,
        options: VectorV5SearchOptions,
        groups: &[(String, Vec<Value>)],
        members: Option<&super::VectorMemberFilter<'_>>,
        exhaustive: bool,
    ) -> Result<VectorV5SearchResult, Error> {
        let pages = self.footer.pages.len();
        let member_scan = members.is_some() && exhaustive;
        let member_probe = members.is_some() && !exhaustive;
        // A dense member probe (the default) keeps the member scan's
        // candidate cap and widens until it has seen as many members as an
        // unfiltered probe sees rows, so its member set is searched as
        // densely as an unfiltered corpus would be; ending on every page it
        // is the member scan.
        let dense_member_probe = member_probe && super::member_probe_dense_enabled();
        let (initial_nprobe, max_nprobe) = if member_scan {
            (pages, pages)
        } else if member_probe {
            (options.nprobe.max(1).min(pages), pages)
        } else {
            let initial = options.nprobe.max(1).min(pages);
            (initial, options.max_nprobe.max(initial).min(pages))
        };
        let point_count = usize::try_from(self.footer.point_count)
            .map_err(|_| Error::invariant("vector v5 point count does not fit usize"))?;
        let final_k = k.min(point_count);
        let rerank_k = k
            .saturating_mul(options.rerank_factor.max(1))
            .max(k)
            .min(point_count);
        // A member search answers for a filter that ANN probing could not:
        // members are often one tight cluster, where estimate errors exceed
        // the score gaps, so it re-ranks every candidate whose bound still
        // reaches the k-th best rather than a multiple of `k` of them.
        // A dense member probe keeps that cap too, so ending on every page
        // it is the member scan. The rc1 partial probe
        // (`NAMIDB_VECTOR_MEMBER_PROBE_DENSE=0`) keeps the unfiltered cap: it
        // widens to every page only while it has seen fewer admitted rows
        // than `rerank_k`, so when it ends exhaustive every admitted row fits
        // the cap anyway.
        let cap = if member_scan || dense_member_probe {
            MEMBER_CANDIDATE_CAP
        } else {
            rerank_k.saturating_mul(CANDIDATE_CAP_FACTOR)
        }
        .max(final_k)
        .min(point_count);
        let supported_groups = prepare_groups(&self.footer.filter_properties, groups);
        let applied_filter_groups = supported_groups.len();
        let filtered = applied_filter_groups > 0;
        let plan_with = |budget: usize| {
            rabitq_plan(
                &self.footer,
                index,
                final_k,
                cap,
                groups,
                filtered,
                members.is_some(),
                budget,
            )
        };
        // 3.8: one page of each kind is reserved fairly; batches beyond it
        // (read-ahead) only from workspace that is free now, never waited
        // for. Batch sizes change I/O only, never which pages are scored.
        let plan = plan_with(search_planning_budget());
        let smallest = plan_with(0).required_bytes.min(plan.required_bytes);
        let (_workspace, held_bytes) = shared_search_workspace()
            .reserve_with_readahead("vector v5 rabitq search", smallest, plan.required_bytes)
            .await?;
        let plan = if held_bytes >= plan.required_bytes {
            plan
        } else {
            plan_with(held_bytes)
        };
        let leaf_order = {
            namidb_core::profile_scope!("v5.rank_leaves");
            self.rank_leaf_pages(query)?
        };
        let (initial_nprobe, max_nprobe) = if member_scan {
            (initial_nprobe, max_nprobe)
        } else {
            let initial = super::capped_initial_extent(
                self.probe_extent(&leaf_order, initial_nprobe, options.min_probe_rows),
                initial_nprobe,
                options.max_initial_nprobe,
            );
            let widest = self.probe_extent(&leaf_order, 0, options.max_probe_rows);
            (initial, max_nprobe.max(initial).max(widest))
        };
        // Members a dense member probe must see: the rows its unfiltered
        // first probe covers.
        let members_wanted = if dense_member_probe {
            self.probed_rows(&leaf_order, initial_nprobe)
        } else {
            0
        };

        let mut scorer = QueryScorer::new(self.metric, query, index.rotation.padded);
        let fast = scan::fastscan_enabled();
        if fast {
            scorer.rotate_query(&index.rotation);
        }
        let mut rotate_scratch = vec![0.0f32; index.rotation.padded];
        let (mut scan_hits, mut scan_misses) = (0u64, 0u64);
        // The member scan widens every row's bound (see
        // [`MEMBER_BOUND_WIDENING`]); `NAMIDB_VECTOR_MEMBER_SCAN_EXACT=1`
        // widens it to the bound that cannot fail and keeps every candidate
        // that bound admits.
        let exact_members = member_scan && super::member_scan_exact_enabled();
        let widening = if exact_members {
            exact_member_widening(index.rotation.padded)
        } else if members.is_some() {
            MEMBER_BOUND_WIDENING
        } else {
            1.0
        };
        let mut selector = Selector::new(final_k, cap);
        if exact_members {
            selector = selector.uncapped();
        }
        let mut center = Vec::with_capacity(self.footer.dim as usize);
        let code_bytes = index.code_bytes;
        let mut eligible_rows_seen = 0usize;
        let mut fetched = 0usize;
        let mut target = initial_nprobe;
        let mut yield_at = super::YIELD_EVERY_PAGES;
        let mut scored_pages = 0usize;
        // Adaptive termination (V9): an unfiltered probe past its minimum
        // rows continues in steps of `step_rows` rows (a fixed page sequence,
        // so results never depend on the I/O batch size) while the last
        // `step_rows` rows admitted enough candidates.
        let unfiltered = applied_filter_groups == 0 && members.is_none();
        let adaptive = unfiltered && options.step_rows > 0;
        let mut page_admits: Vec<(u32, u32)> = Vec::new();
        let mut extended = false;
        let mut step_started = std::time::Instant::now();
        // Per probed page, in probe order: rows that proved better than a
        // row the candidate set held (a member probe widens until the far
        // half of what it probed improves the set too little to matter).
        let mut page_improved: Vec<u32> = Vec::new();
        loop {
            // 3.6 c-v2: a member search reads the code and id blocks of every
            // page it probes; a wide round fetches them with a few span reads
            // into the range cache first (cache hits cost nothing), so the
            // batches below find them resident.
            if members.is_some() {
                self.prime_member_round(index, &leaf_order[fetched..target], filtered)
                    .await?;
            }
            for batch in leaf_order[fetched..target].chunks(plan.code_batch_pages.max(1)) {
                // One probe per batch: a query past its deadline (or
                // cancelled) stops before its next read, not after the
                // whole probe.
                crate::cancel::check()?;
                if scored_pages >= yield_at {
                    // An exhaustive 1-bit pass is tens of milliseconds of
                    // CPU; let the worker run other queries' tasks.
                    yield_at = scored_pages + super::YIELD_EVERY_PAGES;
                    tokio::task::consume_budget().await;
                }
                scored_pages += batch.len();
                // 3.8 FastScan: pages decoded by an earlier search are
                // scanned from the resident tier, without reading their
                // code block again.
                let resident: Vec<Option<Arc<scan::ScanPage>>> = batch
                    .iter()
                    .map(|&page| {
                        if fast {
                            index.scan.get(page as usize)
                        } else {
                            None
                        }
                    })
                    .collect();
                let mut ranges = Vec::with_capacity(batch.len() * 2);
                for (&page, resident) in batch.iter().zip(&resident) {
                    let entry = &index.directory.pages[page as usize];
                    if resident.is_none() {
                        ranges.push(entry.codes.range());
                    }
                    if filtered {
                        ranges.push(entry.filters.range());
                    }
                    if members.is_some() {
                        ranges.push(entry.ids.range());
                    }
                }
                let blocks = if ranges.is_empty() {
                    Vec::new()
                } else {
                    namidb_core::profile_scope!("v5.rabitq.read");
                    self.source.read_blocks(&ranges).await?
                };
                if blocks.len() != ranges.len() {
                    return Err(Error::invariant(
                        "vector v5 range source returned wrong rabitq block count",
                    ));
                }
                namidb_core::profile_scope!("v5.rabitq.score");
                let mut wires = blocks.iter();
                let mut next_wire = || {
                    wires.next().ok_or_else(|| {
                        Error::invariant("vector v5 range source returned too few rabitq blocks")
                    })
                };
                for (&page, resident) in batch.iter().zip(resident) {
                    let entry = &index.directory.pages[page as usize];
                    let rows = self.footer.pages[page as usize].row_count as usize;
                    let code_wire = match resident {
                        Some(_) => None,
                        None => Some(next_wire()?),
                    };
                    let filters = if filtered {
                        Some(decode_filters(next_wire()?, &entry.filters, rows)?)
                    } else {
                        None
                    };
                    let ids = match members {
                        Some(_) => Some(verify_block(next_wire()?, &entry.ids, "id block")?),
                        None => None,
                    };
                    let page_filter = filters
                        .as_ref()
                        .map(|filters| PageFilter::new(rows, filters, &supported_groups));
                    // Whether a row is eligible: the native filter admits it
                    // and (a member search) its NodeId is a member.
                    let eligible = |row: usize| -> Result<bool, Error> {
                        if let Some(page_filter) = &page_filter {
                            if !page_filter.admits(row) {
                                return Ok(false);
                            }
                        }
                        if let (Some(members), Some(ids)) = (members, ids) {
                            let id: &[u8; ID_BYTES] = ids
                                .get(row * ID_BYTES..(row + 1) * ID_BYTES)
                                .and_then(|bytes| bytes.try_into().ok())
                                .ok_or_else(|| {
                                    Error::invariant("vector v5 rabitq id out of range")
                                })?;
                            if !members(id) {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    };
                    let mut admitted = 0u32;
                    let mut improved = 0u32;
                    let mut offer = |selector: &mut Selector,
                                     row: usize,
                                     estimate: f32,
                                     bound: f32,
                                     factors: [f32; 3]|
                     -> Result<(), Error> {
                        if !estimate.is_finite() || !bound.is_finite() {
                            return Err(Error::invariant(
                                "vector v5 rabitq estimate is not finite",
                            ));
                        }
                        match selector.offer(page, row as u32, estimate, bound, factors) {
                            Offered::Rejected => {}
                            Offered::Candidate => admitted += 1,
                            Offered::Improved => {
                                admitted += 1;
                                improved += 1;
                            }
                        }
                        Ok(())
                    };
                    // A page not resident is decoded and kept when the scan
                    // tier can hold it; otherwise it is scanned the 3.7 way
                    // (no decode to throw away).
                    let scan_page = match resident {
                        Some(scan_page) => {
                            scan_hits += 1;
                            Some(scan_page)
                        }
                        None if fast => {
                            scan_misses += 1;
                            let bytes =
                                scan::ScanPage::bytes_for(rows, code_bytes, index.rotation.padded);
                            if index.scan.reserve(bytes) {
                                let wire = code_wire.ok_or_else(|| {
                                    Error::invariant("vector v5 rabitq code block missing")
                                })?;
                                match index.decode_scan_page(
                                    &self.footer,
                                    page as usize,
                                    wire,
                                    &mut center,
                                    &mut rotate_scratch,
                                ) {
                                    Ok(decoded) => {
                                        let decoded = Arc::new(decoded);
                                        index.scan.install(page as usize, &decoded, bytes);
                                        Some(decoded)
                                    }
                                    Err(error) => {
                                        index.scan.release(bytes);
                                        return Err(error);
                                    }
                                }
                            } else {
                                None
                            }
                        }
                        None => None,
                    };
                    if let Some(scan_page) = scan_page {
                        if scan_page.rows != rows {
                            return Err(Error::invariant(
                                "vector v5 rabitq scan page disagrees with its directory",
                            ));
                        }
                        {
                            namidb_core::profile_scope!("v5.rabitq.prepare");
                            scorer.prepare_scan_page(&scan_page);
                        }
                        let every_row = page_filter.is_none() && members.is_none();
                        let block_bytes = fastscan::BLOCK_ROWS * code_bytes;
                        let mut sums = [0u32; fastscan::BLOCK_ROWS];
                        let mut bounds = [0.0f32; fastscan::BLOCK_ROWS];
                        let mut upper = [0.0f32; fastscan::BLOCK_ROWS];
                        for (number, block) in scan_page.codes.chunks_exact(block_bytes).enumerate()
                        {
                            let first = number * fastscan::BLOCK_ROWS;
                            let lanes = (rows - first).min(fastscan::BLOCK_ROWS);
                            sums.fill(0);
                            scorer.table.block_sums(block, &mut sums);
                            let factors = scan_page.block_factors(number);
                            scorer.block_upper_bounds(
                                &sums,
                                &factors,
                                widening,
                                &mut bounds,
                                &mut upper,
                            );
                            if every_row {
                                eligible_rows_seen += lanes;
                            }
                            for lane in 0..lanes {
                                let row = first + lane;
                                if !every_row {
                                    if !eligible(row)? {
                                        continue;
                                    }
                                    eligible_rows_seen += 1;
                                }
                                // A row whose quantized upper bound (the
                                // quantization error included) is below the
                                // threshold is one the exact estimate
                                // rejects too, without changing the
                                // candidate set.
                                if upper[lane] < selector.threshold() {
                                    continue;
                                }
                                let row_factors =
                                    [factors.additive[lane], factors.b[lane], factors.e[lane]];
                                let estimate = scorer.estimate_from_sum(
                                    scorer.table.exact_sum(block, lane),
                                    row_factors,
                                );
                                offer(&mut selector, row, estimate, bounds[lane], row_factors)?;
                            }
                        }
                    } else {
                        let wire = code_wire.ok_or_else(|| {
                            Error::invariant("vector v5 rabitq code block missing")
                        })?;
                        let block = {
                            namidb_core::profile_scope!("v5.rabitq.verify");
                            verify_block(wire, &entry.codes, "code block")?
                        };
                        {
                            namidb_core::profile_scope!("v5.rabitq.prepare");
                            index.center(&self.footer, page as usize, &mut center);
                            scorer.prepare_page(&index.rotation, &center);
                        }
                        let factor_base = rows * code_bytes;
                        for row in 0..rows {
                            if !eligible(row)? {
                                continue;
                            }
                            eligible_rows_seen += 1;
                            let code = &block[row * code_bytes..(row + 1) * code_bytes];
                            let factors = read_factors(block, factor_base + row * FACTOR_BYTES);
                            let (estimate, bound) = scorer.estimate(code, factors);
                            offer(&mut selector, row, estimate, bound * widening, factors)?;
                        }
                    }
                    if member_probe {
                        page_improved.push(improved);
                    }
                    if adaptive {
                        page_admits.push((rows as u32, admitted));
                    }
                }
            }
            fetched = target;
            if adaptive && fetched < max_nprobe {
                // Candidates the last `step_rows` probed rows admitted.
                let (mut rows, mut admitted) = (0usize, 0usize);
                for (page_rows, page_admitted) in page_admits.iter().rev() {
                    if rows >= options.step_rows {
                        break;
                    }
                    rows += *page_rows as usize;
                    admitted += *page_admitted as usize;
                }
                let now = std::time::Instant::now();
                let deadline_near = crate::cancel::current_deadline()
                    .is_some_and(|deadline| now + (now - step_started) >= deadline);
                if admitted >= super::adaptive_step_need(final_k) && !deadline_near {
                    let covered = self.probed_rows(&leaf_order, fetched);
                    target = self
                        .probe_extent(
                            &leaf_order,
                            fetched + 1,
                            covered.saturating_add(options.step_rows),
                        )
                        .min(max_nprobe);
                    extended = true;
                    step_started = now;
                    continue;
                }
                break;
            }
            // Widen a native filter until it has `k` eligible rows, a
            // partial member probe until it has a full re-rank pool.
            let enough = if member_probe {
                // A full re-rank pool of members, and a last step that no
                // longer improved the candidates: members are often one
                // remote cluster spread over several leaves, and the first
                // of them to fill the pool need not hold the best ones.
                // "Improved" means a row's lower bound beat the k-th lower
                // bound held: rows that merely might place (upper bound
                // within reach) do not keep a far step going, so a spread
                // member set stops near the unfiltered width instead of
                // doubling to every page.
                // The far half of the pages probed so far is the last
                // doubling step (or the far half of the first probe).
                let far_improved: usize = page_improved[fetched / 2..]
                    .iter()
                    .map(|count| *count as usize)
                    .sum();
                eligible_rows_seen >= rerank_k.max(members_wanted)
                    && far_improved < super::adaptive_step_need(final_k)
            } else {
                eligible_rows_seen >= k
            };
            if unfiltered || enough || fetched >= max_nprobe {
                break;
            }
            target = fetched.saturating_mul(2).max(fetched + 1).min(max_nprobe);
        }
        crate::vector_telemetry::record_probe(self.probed_rows(&leaf_order, fetched), extended);
        if fast {
            index.scan.cache().record(scan_hits, scan_misses);
        }

        let _rerank_profile = if namidb_core::profile::enabled() {
            Some(namidb_core::profile::ProfileGuard::new("v5.rabitq.rerank"))
        } else {
            None
        };
        let candidates = selector.finish();
        let mut exact_hits = BoundedExactHits::new(final_k);
        let mut kth = KthQuality::new(final_k);
        let reranked_rows = if super::rerank_waves_enabled() {
            self.rerank_in_waves(
                index,
                query,
                final_k,
                rerank_k,
                plan.exact_batch_pages,
                candidates,
                &mut exact_hits,
                &mut kth,
                // The dense member probe keeps the member scan's cap, so it
                // is never cut either (its budget already covers the cap).
                member_scan || dense_member_probe,
            )
            .await?
        } else {
            self.rerank_two_waves(
                index,
                query,
                rerank_k,
                plan.exact_batch_pages,
                candidates,
                &mut exact_hits,
                &mut kth,
            )
            .await?
        };
        let hits = exact_hits.into_sorted_hits(self.metric);
        Ok(VectorV5SearchResult {
            hits,
            applied_filter_groups,
            probed_pages: fetched,
            eligible_rows_seen,
            reranked_rows,
        })
    }

    /// Re-rank the candidates exactly in bound-pruned waves of the best
    /// remaining estimates, and return how many rows were re-ranked.
    ///
    /// The first wave is `rerank_k` rows for `k <= 128` (as 3.5.4; smaller
    /// with `NAMIDB_VECTOR_RERANK_FIRST`, see [`small_k_first_wave`]) and
    /// `k + max(k / 2, 1024)` (at most `rerank_k`) above: a multiple of a
    /// large `k` re-ranked
    /// tens of thousands of rows to settle a few thousand. Every wave's
    /// exact scores raise the `k`-th best quality, and a candidate is read
    /// only while its upper bound still reaches it, so the rows re-ranked
    /// are those a single exhaustive pass would need, in a few waves of
    /// `max(k / 2, 1024)`. At most `max(4k, k + 16384)` rows are read in
    /// total; what that budget leaves are near-ties of the `k`-th score
    /// within the code bound, counted as a budget cut. Correct whenever the
    /// bound holds: a true top-`k` row has an upper bound at least its exact
    /// score, at least every `k`-th quality seen, and is never pruned.
    ///
    /// `uncut` (the member scan, whose result is the exact top-`k` of its
    /// members) never cuts: it re-ranks every candidate whose bound still
    /// reaches the `k`-th score, as 3.5.4 did. By default its candidates are
    /// already capped at [`MEMBER_CANDIDATE_CAP`], so this bounds nothing
    /// new. With `NAMIDB_VECTOR_MEMBER_SCAN_EXACT=1` the candidate list has
    /// no count cap ([`Selector::uncapped`]): every row the exact bound
    /// admits is re-ranked, and the list (one [`Candidate`] per admitted
    /// row, up to the member count) is not charged to the search workspace
    /// beyond the `4 * MEMBER_CANDIDATE_CAP` rows [`rabitq_plan`] reserves.
    #[allow(clippy::too_many_arguments)]
    async fn rerank_in_waves(
        &self,
        index: &RabitqIndex,
        query: &[f32],
        k: usize,
        rerank_k: usize,
        exact_batch_pages: usize,
        mut candidates: Vec<Candidate>,
        exact_hits: &mut BoundedExactHits,
        kth: &mut KthQuality,
        uncut: bool,
    ) -> Result<usize, Error> {
        let step = (k / 2).max(RERANK_WAVE_STEP_MIN);
        let split = k.saturating_add(step).min(rerank_k);
        // 3.6 c-v2: a split that would leave less than one step for the
        // next wave saves fewer rows than a wave reads, and costs a
        // dependent read round almost always (the rows it defers are the
        // next-best estimates): take the whole pool at once.
        let unsplit = k > RERANK_SMALL_K
            && split < rerank_k
            && rerank_k - split < step
            && crate::search_tiers::rerank_unsplit_enabled();
        if unsplit {
            crate::search_tiers::record_rerank_unsplit();
        }
        let first_wave = super::rerank_first_wave();
        let small_first = small_k_first_wave(first_wave, k, rerank_k);
        let mut wave = if k <= RERANK_SMALL_K {
            small_first
        } else if unsplit {
            rerank_k
        } else {
            split
        }
        .max(k);
        let budget = k
            .saturating_mul(4)
            .max(k.saturating_add(RERANK_BUDGET_EXTRA))
            .max(wave);
        #[cfg(test)]
        let budget_forced = RERANK_BUDGET.with(|cell| cell.get().is_some());
        #[cfg(not(test))]
        let budget_forced = false;
        #[cfg(test)]
        let budget = RERANK_BUDGET.with(|cell| cell.get()).unwrap_or(budget);
        // 3.6 gatefix2 (ab2-02): the row budget is opt-in. Its cut left
        // near-ties of the `k`-th estimate unread, which lowered recall below
        // 3.5.5's on large-`k` and diluted filtered searches (k=1000 with a
        // boolean filter 0.904 -> 0.869, k=10000 0.937 -> 0.874). Uncut, the
        // waves still prune by the bound, so they read the rows the 3.5.4
        // two-wave pass reads, in waves.
        let uncut = uncut || !(budget_forced || super::rerank_budget_enabled());
        let budget = if uncut {
            candidates.len().max(budget)
        } else {
            budget
        };
        // Best estimates last, so each wave pops them off the end.
        candidates.sort_unstable_by(|a, b| a.estimate.total_cmp(&b.estimate));
        if k <= RERANK_SMALL_K
            && first_wave != super::RerankFirstWave::Legacy
            && wave < rerank_k
            && candidates.len() > wave
        {
            // The first wave also takes every candidate whose upper bound
            // reaches the `k`-th best estimate: the `k`-th exact score lands
            // near it, so those are the rows a second wave would most likely
            // still have to read.
            let kth_estimate = candidates[candidates.len() - k.min(candidates.len())].estimate;
            let head_len = candidates.len() - wave;
            let head = &mut candidates[..head_len];
            let mut reach = 0usize;
            for index in (0..head.len()).rev() {
                if head[index].upper >= kth_estimate {
                    reach += 1;
                    head.swap(index, head.len() - reach);
                }
            }
            // Keep the estimate order of the rest for later waves.
            let rest = candidates.len() - wave - reach;
            candidates[..rest].sort_unstable_by(|a, b| a.estimate.total_cmp(&b.estimate));
            wave += reach;
        }
        let mut taken = 0usize;
        let mut waves = 0usize;
        let mut io_waves = 0usize;
        while !candidates.is_empty() && taken < budget {
            let count = wave.min(budget - taken).min(candidates.len());
            let mut batch = candidates.split_off(candidates.len() - count);
            batch.sort_unstable_by(|a, b| a.page.cmp(&b.page).then(a.row.cmp(&b.row)));
            io_waves += self
                .rerank_rabitq(
                    index,
                    query,
                    exact_batch_pages,
                    &batch,
                    exact_hits,
                    kth,
                    false,
                )
                .await?;
            taken += batch.len();
            waves += 1;
            if let Some(threshold) = kth.value() {
                candidates.retain(|candidate| candidate.upper >= threshold);
            }
            wave = step;
        }
        let cut = !candidates.is_empty();
        if cut {
            tracing::debug!(
                remaining = candidates.len(),
                reranked = taken,
                k,
                "vector v5 re-rank budget reached; the rest are near-ties within the code bound"
            );
        }
        tracing::trace!(waves, io_waves, reranked = taken, k, "vector v5 re-rank");
        crate::vector_telemetry::record_rerank(io_waves, taken, cut);
        Ok(taken)
    }

    /// 3.5.4's re-rank (`NAMIDB_VECTOR_RERANK_WAVES=0`): the best `rerank_k`
    /// estimates, then every remaining candidate whose bound reaches the
    /// `k`-th exact quality, in one more pass.
    #[allow(clippy::too_many_arguments)]
    async fn rerank_two_waves(
        &self,
        index: &RabitqIndex,
        query: &[f32],
        rerank_k: usize,
        exact_batch_pages: usize,
        mut candidates: Vec<Candidate>,
        exact_hits: &mut BoundedExactHits,
        kth: &mut KthQuality,
    ) -> Result<usize, Error> {
        let mut rest = Vec::new();
        if candidates.len() > rerank_k {
            candidates.sort_unstable_by(|a, b| b.estimate.total_cmp(&a.estimate));
            rest = candidates.split_off(rerank_k);
            candidates.sort_unstable_by(|a, b| a.page.cmp(&b.page).then(a.row.cmp(&b.row)));
        }
        let mut reranked_rows = candidates.len();
        let mut io_waves = self
            .rerank_rabitq(
                index,
                query,
                exact_batch_pages,
                &candidates,
                exact_hits,
                kth,
                true,
            )
            .await?;
        if let Some(threshold) = kth.value() {
            rest.retain(|candidate| candidate.upper >= threshold);
        }
        if !rest.is_empty() {
            rest.sort_unstable_by(|a, b| a.page.cmp(&b.page).then(a.row.cmp(&b.row)));
            reranked_rows += rest.len();
            io_waves += self
                .rerank_rabitq(
                    index,
                    query,
                    exact_batch_pages,
                    &rest,
                    exact_hits,
                    kth,
                    true,
                )
                .await?;
        }
        crate::vector_telemetry::record_rerank(io_waves, reranked_rows, false);
        Ok(reranked_rows)
    }

    /// Exact f32 scores of `candidates` (sorted by page and row): rows are
    /// range read from raw-block exact pages (whole pages otherwise), NodeIds
    /// from the pages' checksummed id blocks. Pages are packed into I/O
    /// waves by the bytes they will read (their candidate rows' spans rounded
    /// out to fine pages, or the whole page), and the next wave's reads are
    /// in flight while the current one is scored, so two waves share the
    /// planned allowance. `legacy` packs and runs the waves as 3.5.4 did.
    /// Returns the I/O waves it ran.
    #[allow(clippy::too_many_arguments)]
    async fn rerank_rabitq(
        &self,
        index: &RabitqIndex,
        query: &[f32],
        exact_batch_pages: usize,
        candidates: &[Candidate],
        exact_hits: &mut BoundedExactHits,
        kth: &mut KthQuality,
        legacy: bool,
    ) -> Result<usize, Error> {
        let mut groups = Vec::new();
        let mut start = 0usize;
        while start < candidates.len() {
            let page = candidates[start].page;
            let mut end = start + 1;
            while end < candidates.len() && candidates[end].page == page {
                end += 1;
            }
            groups.push((page, start, end));
            start = end;
        }
        let dim = self.footer.dim as usize;
        let row_bytes = dim * size_of::<f32>();
        // A page that must be read whole costs the page. One whole page
        // more stays reserved for a page whose rows do not check out.
        let page_peak = self
            .footer
            .pages
            .iter()
            .map(|page| page.exact.len as usize + page.exact.raw_len as usize)
            .max()
            .unwrap_or(0);
        let allowance = page_peak
            .saturating_mul(exact_batch_pages.max(1))
            .saturating_sub(page_peak);
        let mut pages = Vec::with_capacity(groups.len());
        for &(page, start, end) in &groups {
            let exact = &self.footer.pages[page as usize].exact;
            let state = self.raw_pages[page as usize].load(AtomicOrdering::Relaxed);
            let whole = exact.len as usize + exact.raw_len as usize;
            let ids = index.directory.pages[page as usize].ids.len as usize;
            if state == RAW_NO {
                pages.push(RerankPage {
                    page,
                    start,
                    end,
                    read: PageRead::Whole,
                    cost: whole + ids,
                });
                continue;
            }
            // A page stored at exactly the raw-block frame length of its
            // rows is read as raw without first reading its frame header:
            // every row is checked against its code below, and a page whose
            // rows do not check out is re-read whole.
            let speculative = state == RAW_UNKNOWN
                && exact.len as u64 == super::raw_frame_len(exact.raw_len as u64);
            let mut spans = Vec::new();
            let header = (state == RAW_UNKNOWN && !speculative).then(|| {
                spans.push(raw_frame_header_range(exact));
                0
            });
            let rows = plan_raw_rows(
                exact,
                candidates[start..end].iter().map(|c| c.row),
                row_bytes as u64,
                &mut spans,
            );
            let cost = if legacy {
                ((end - start) * (row_bytes + super::RAW_ROW_COALESCE_GAP as usize)).min(whole)
            } else {
                spans
                    .iter()
                    .map(|span| fine_page_bytes(span) as usize)
                    .sum::<usize>()
                    .min(whole)
            } + ids;
            pages.push(RerankPage {
                page,
                start,
                end,
                read: PageRead::Rows {
                    header,
                    speculative,
                    spans,
                    rows,
                },
                cost,
            });
        }
        // Pipelined, the wave being read and the wave being scored are
        // resident together. 3.6 c-v2: when every page fits the allowance
        // at once there is nothing to overlap, and one wave (one read
        // round) holds no more than two pipelined half-waves would.
        let total_cost = pages.iter().map(|page| page.cost).sum::<usize>();
        let single = !legacy
            && pages.len() <= MAX_RERANK_WAVE_PAGES
            && total_cost > allowance / 2
            && total_cost <= allowance
            && crate::search_tiers::rerank_coalesce_enabled();
        if single {
            crate::search_tiers::record_rerank_single_wave();
        }
        let budget = if legacy || single {
            allowance
        } else {
            allowance / 2
        };
        let mut waves: Vec<Range<usize>> = Vec::new();
        let mut wave_start = 0usize;
        let mut wave_cost = 0usize;
        for (position, page) in pages.iter().enumerate() {
            let count = position - wave_start;
            if count > 0 && (count >= MAX_RERANK_WAVE_PAGES || wave_cost + page.cost > budget) {
                waves.push(wave_start..position);
                wave_start = position;
                wave_cost = 0;
            }
            wave_cost += page.cost;
        }
        if wave_start < pages.len() {
            waves.push(wave_start..pages.len());
        }
        let wave_count = waves.len();
        let mut scratch = RerankScratch::new(dim, row_bytes);
        if legacy {
            for range in waves {
                crate::cancel::check()?;
                let wave = WavePlan::new(self, index, &pages[range])?;
                let data = self.read_rerank_wave(&wave).await?;
                self.score_rerank_wave(
                    index,
                    query,
                    candidates,
                    &wave,
                    data,
                    &mut scratch,
                    exact_hits,
                    kth,
                )
                .await?;
            }
            return Ok(wave_count);
        }
        let mut plans = waves
            .into_iter()
            .map(|range| WavePlan::new(self, index, &pages[range]))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter();
        let Some(first) = plans.next() else {
            return Ok(0);
        };
        crate::cancel::check()?;
        let mut current = (self.read_rerank_wave(&first).await?, first);
        loop {
            crate::cancel::check()?;
            let next = plans.next();
            let (data, wave) = current;
            // Poll the next wave's reads first, so they are on the wire
            // while this wave is scored.
            let (next_data, ()) = futures::try_join!(
                async {
                    match &next {
                        Some(next) => self.read_rerank_wave(next).await.map(Some),
                        None => Ok(None),
                    }
                },
                self.score_rerank_wave(
                    index,
                    query,
                    candidates,
                    &wave,
                    data,
                    &mut scratch,
                    exact_hits,
                    kth,
                ),
            )?;
            match (next_data, next) {
                (Some(data), Some(next)) => current = (data, next),
                _ => break,
            }
        }
        Ok(wave_count)
    }

    async fn read_rerank_wave(&self, wave: &WavePlan<'_>) -> Result<RerankWaveData, Error> {
        let (id_wires, parts, whole_wires) = {
            namidb_core::profile_scope!("v5.rabitq.rerank.read");
            futures::try_join!(
                self.source.read_blocks(&wave.id_ranges),
                async {
                    if wave.spans.is_empty() {
                        Ok(Vec::new())
                    } else {
                        self.source.read_small(&wave.spans).await
                    }
                },
                async {
                    if wave.whole_ranges.is_empty() {
                        Ok(Vec::new())
                    } else {
                        self.source.read_ranges(&wave.whole_ranges).await
                    }
                },
            )?
        };
        if id_wires.len() != wave.id_ranges.len()
            || parts.len() != wave.spans.len()
            || whole_wires.len() != wave.whole_ranges.len()
        {
            return Err(Error::invariant(
                "vector v5 range source returned wrong rabitq rerank count",
            ));
        }
        Ok(RerankWaveData {
            id_wires,
            parts,
            whole_wires,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn score_rerank_wave(
        &self,
        index: &RabitqIndex,
        query: &[f32],
        candidates: &[Candidate],
        wave: &WavePlan<'_>,
        data: RerankWaveData,
        scratch: &mut RerankScratch,
        exact_hits: &mut BoundedExactHits,
        kth: &mut KthQuality,
    ) -> Result<(), Error> {
        let row_bytes = scratch.row_bytes;
        let query_squares = query_square_sum(query);
        let RerankWaveData {
            id_wires,
            parts,
            whole_wires,
        } = data;
        let mut ids = Vec::with_capacity(wave.pages.len());
        for (page, wire) in wave.pages.iter().zip(&id_wires) {
            ids.push(verify_block(
                wire,
                &index.directory.pages[page.page as usize].ids,
                "id block",
            )?);
        }
        let id_of = |slot: usize, row: u32| -> Result<[u8; 16], Error> {
            let start = row as usize * ID_BYTES;
            ids[slot]
                .get(start..start + ID_BYTES)
                .and_then(|bytes| bytes.try_into().ok())
                .ok_or_else(|| Error::invariant("vector v5 rabitq id out of range"))
        };
        let spans = &wave.spans;
        // Pages whose rows did not check out are re-read whole.
        let mut retry = Vec::new();
        {
            namidb_core::profile_scope!("v5.rabitq.rerank.score");
            for (slot, page) in wave.pages.iter().enumerate() {
                let PageRead::Rows {
                    header,
                    speculative,
                    rows,
                    ..
                } = &page.read
                else {
                    continue;
                };
                let base = wave.span_base[slot];
                let exact = &self.footer.pages[page.page as usize].exact;
                if let Some(header) = header {
                    let raw = parts[base + header].as_ref() == raw_frame_header(exact.raw_len);
                    self.raw_pages[page.page as usize]
                        .store(if raw { RAW_YES } else { RAW_NO }, AtomicOrdering::Relaxed);
                    if !raw {
                        retry.push(slot);
                        continue;
                    }
                }
                index.center(&self.footer, page.page as usize, &mut scratch.center);
                let mut scored = Vec::with_capacity(page.end - page.start);
                let mut consistent = true;
                for (candidate, pieces) in candidates[page.start..page.end].iter().zip(rows) {
                    scratch.row.clear();
                    for &(span, offset, len) in pieces {
                        let span = base + span;
                        match parts.get(span).and_then(|part| {
                            (part.len() as u64 == spans[span].end - spans[span].start)
                                .then(|| part.get(offset..offset + len))
                                .flatten()
                        }) {
                            Some(bytes) => scratch.row.extend_from_slice(bytes),
                            None => consistent = false,
                        }
                    }
                    if !consistent || scratch.row.len() != row_bytes {
                        consistent = false;
                        break;
                    }
                    f32_row_into(&scratch.row, &mut scratch.vector);
                    if !exact_row_matches_code_fast(
                        self.metric,
                        &scratch.vector,
                        &scratch.center,
                        candidate.factors,
                    ) {
                        consistent = false;
                        break;
                    }
                    let (score, exact_quality) =
                        exact_scores(self.metric, &scratch.vector, query, query_squares);
                    scored.push((id_of(slot, candidate.row)?, score, exact_quality));
                }
                if consistent {
                    if *speculative {
                        self.raw_pages[page.page as usize].store(RAW_YES, AtomicOrdering::Relaxed);
                    }
                    for (id, score, exact_quality) in scored {
                        exact_hits.insert(self.metric, id, score);
                        kth.offer(exact_quality);
                    }
                } else {
                    retry.push(slot);
                }
            }
        }
        let mut whole_pages: Vec<(usize, Bytes)> =
            wave.whole_slots.iter().copied().zip(whole_wires).collect();
        if !retry.is_empty() {
            let ranges = retry
                .iter()
                .map(|slot| {
                    self.footer.pages[wave.pages[*slot].page as usize]
                        .exact
                        .range()
                })
                .collect::<Result<Vec<_>, _>>()?;
            let wires = self.source.read_ranges(&ranges).await?;
            if wires.len() != ranges.len() {
                return Err(Error::invariant(
                    "vector v5 range source returned wrong exact block count",
                ));
            }
            whole_pages.extend(retry.into_iter().zip(wires));
        }
        for (slot, wire) in whole_pages {
            let page = &wave.pages[slot];
            let page_ref = &self.footer.pages[page.page as usize];
            let raw = super::decode_block(&wire, &page_ref.exact, "exact page")?;
            if raw.len() != page_ref.row_count as usize * row_bytes {
                return Err(Error::invariant(
                    "vector v5 exact page length disagrees with its directory",
                ));
            }
            for candidate in &candidates[page.start..page.end] {
                let offset = candidate.row as usize * row_bytes;
                let bytes = raw
                    .get(offset..offset + row_bytes)
                    .ok_or_else(|| Error::invariant("vector v5 exact row out of range"))?;
                f32_row_into(bytes, &mut scratch.vector);
                let (score, exact_quality) =
                    exact_scores(self.metric, &scratch.vector, query, query_squares);
                exact_hits.insert(self.metric, id_of(slot, candidate.row)?, score);
                kth.offer(exact_quality);
            }
        }
        Ok(())
    }
}

/// Blocks per `prime_blocks` call while prefetching the resident tier: one
/// call covers a few 8 MiB spans, which bounds the bytes held at once.
const PREFETCH_BLOCKS_PER_CALL: usize = 2048;

/// Priming calls running at once, process-wide (3.6 c-v2): a round that
/// finds none free reads its blocks the ordinary way, so priming never
/// waits and never holds more than a few spans per call.
static MEMBER_PRIME_PERMITS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);

impl VectorV5Reader {
    /// Prime the code, id (and filter) blocks of `pages`, the pages one
    /// round of a member search is about to score, into the source's range
    /// cache with a few large span reads (3.6 c-v2, member-scan code tier
    /// warming). Blocks already cached cost no request. Nothing is read when
    /// the round is short, when the source does not cache, when the blocks
    /// exceed the share of the cache the source allows
    /// ([`VectorV5RangeSource::prime_budget_bytes`], half the RAM budget as
    /// for the open-time warm-up), or when two other rounds are priming:
    /// the round then reads its blocks per batch as before. Results never
    /// depend on it: the batches read the same blocks either way.
    async fn prime_member_round(
        &self,
        index: &RabitqIndex,
        pages: &[u32],
        filtered: bool,
    ) -> Result<(), Error> {
        if pages.len() < crate::search_tiers::MEMBER_PRIME_MIN_PAGES
            || !crate::search_tiers::member_prime_enabled()
        {
            return Ok(());
        }
        let budget = self.source.prime_budget_bytes();
        if budget == 0 {
            return Ok(());
        }
        let mut blocks: Vec<Range<u64>> = Vec::with_capacity(pages.len() * 3);
        for &page in pages {
            let Some(entry) = index.directory.pages.get(page as usize) else {
                return Err(Error::invariant("vector v5 rabitq page out of range"));
            };
            // 3.8: a page the scan tier holds is scanned without its code
            // block.
            if !(scan::fastscan_enabled() && index.scan.contains(page as usize)) {
                blocks.push(entry.codes.range());
            }
            blocks.push(entry.ids.range());
            if filtered && entry.filters.len > 0 {
                blocks.push(entry.filters.range());
            }
        }
        let total: u64 = blocks.iter().map(|block| block.end - block.start).sum();
        if total > budget {
            crate::search_tiers::record_member_prime_over_budget();
            return Ok(());
        }
        let Ok(_permit) = MEMBER_PRIME_PERMITS.try_acquire() else {
            return Ok(());
        };
        blocks.sort_by_key(|block| block.start);
        blocks.dedup();
        let mut start = 0usize;
        while start < blocks.len() {
            crate::cancel::check()?;
            let mut end = start;
            let mut bytes = 0u64;
            while end < blocks.len()
                && (end == start
                    || bytes + (blocks[end].end - blocks[end].start)
                        <= crate::search_tiers::MEMBER_PRIME_CALL_BYTES)
            {
                bytes += blocks[end].end - blocks[end].start;
                end += 1;
            }
            let primed = self.source.prime_blocks(&blocks[start..end]).await?;
            if primed.len() != end - start {
                return Err(Error::invariant(
                    "vector v5 range source returned wrong primed block count",
                ));
            }
            drop(primed);
            start = end;
        }
        crate::search_tiers::record_member_prime(total);
        Ok(())
    }
}

/// Outcome of [`VectorV5Reader::prefetch_resident_codes`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VectorV5CodePrefetch {
    /// The base carries a valid RaBitQ section (otherwise nothing is read).
    pub section_present: bool,
    /// Bytes of all code blocks (1-bit codes plus per-row factors).
    pub code_bytes: u64,
    /// Bytes the warm-up reads and compares with its budget: the code
    /// blocks plus the id blocks (and filter blocks, when present).
    pub block_bytes: u64,
    /// Bytes read through the source by this call.
    pub loaded_bytes: u64,
    /// `block_bytes` exceeded `max_bytes`, so nothing was read.
    pub skipped: bool,
}

impl VectorV5Reader {
    /// Warm the resident tier: every page's code block (1-bit codes and
    /// factors) and id block (the NodeIds a re-rank reports), plus its filter
    /// block when the base has filter properties. They are read through
    /// [`VectorV5RangeSource::prime_blocks`]: the section stores them
    /// contiguously, so a caching source fetches them with a few large
    /// requests and admits each as the exact entry a search later reads.
    ///
    /// `max_bytes` is the caller's share of the cache for this base (for
    /// example half the RAM page cache). When the blocks are larger than
    /// that, nothing is read and `skipped` is set: a partial warm-up would
    /// only displace other entries. Blocks are CRC-checked. Bases without the
    /// section return immediately.
    pub async fn prefetch_resident_codes(
        &self,
        max_bytes: u64,
    ) -> Result<VectorV5CodePrefetch, Error> {
        let RabitqState::Present(index) = &self.rabitq else {
            return Ok(VectorV5CodePrefetch::default());
        };
        let mut report = VectorV5CodePrefetch {
            section_present: true,
            code_bytes: index.code_block_bytes(),
            ..VectorV5CodePrefetch::default()
        };
        let mut blocks: Vec<(&SectionBlock, &'static str)> =
            Vec::with_capacity(index.directory.pages.len() * 3);
        for entry in &index.directory.pages {
            blocks.push((&entry.codes, "code block"));
            blocks.push((&entry.ids, "id block"));
            if entry.filters.len > 0 {
                blocks.push((&entry.filters, "filter block"));
            }
        }
        report.block_bytes = blocks
            .iter()
            .map(|(block, _)| block.len as u64)
            .sum::<u64>();
        if report.block_bytes > max_bytes {
            report.skipped = true;
            return Ok(report);
        }
        blocks.sort_by_key(|(block, _)| block.offset);
        for chunk in blocks.chunks(PREFETCH_BLOCKS_PER_CALL) {
            let ranges: Vec<Range<u64>> = chunk.iter().map(|(block, _)| block.range()).collect();
            let wires = self.source.prime_blocks(&ranges).await?;
            if wires.len() != ranges.len() {
                return Err(Error::invariant(
                    "vector v5 range source returned wrong rabitq block count",
                ));
            }
            for ((block, label), wire) in chunk.iter().zip(&wires) {
                verify_block(wire, block, label)?;
                report.loaded_bytes = report.loaded_bytes.saturating_add(wire.len() as u64);
            }
        }
        Ok(report)
    }
}

#[cfg(test)]
impl VectorV5Reader {
    /// Absolute range of page `page`'s code block, when the section loaded.
    pub(crate) fn rabitq_code_block_range(&self, page: usize) -> Option<Range<u64>> {
        match &self.rabitq {
            RabitqState::Present(index) => index.directory.pages.get(page).map(|p| p.codes.range()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod kernel_tests;

#[cfg(test)]
mod tests {
    use super::super::metric_score;
    use std::collections::HashSet;
    use std::sync::Arc;

    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use uuid::Uuid;

    use super::super::{build_body_v5, build_body_v5_with_filter_postings, VectorV5BuildOptions};
    use super::*;
    use crate::manifest::{VectorIndexDescriptor, VectorQuantization};
    use crate::sst::vector::v5::VectorV5RangeSource;
    use crate::sst::vector::{VectorFilterPosting, VectorFilterPostings};

    #[derive(Debug)]
    struct MemorySource(Bytes);

    #[async_trait::async_trait]
    impl VectorV5RangeSource for MemorySource {
        async fn read_range(&self, range: Range<u64>) -> Result<Bytes, Error> {
            if range.start > range.end || range.end > self.0.len() as u64 {
                return Err(Error::invariant("test range out of bounds"));
            }
            Ok(self.0.slice(range.start as usize..range.end as usize))
        }
    }

    fn descriptor(metric: VectorMetric, dim: u32) -> VectorIndexDescriptor {
        VectorIndexDescriptor {
            name: format!("rabitq-{metric:?}"),
            label: "Doc".to_string(),
            property: "embedding".to_string(),
            dim,
            metric,
            r: 32,
            l_build: 64,
            alpha: 1.2,
            quantization: VectorQuantization::None,
        }
    }

    fn id(value: u32) -> [u8; 16] {
        let mut id = [0u8; 16];
        id[12..].copy_from_slice(&value.to_be_bytes());
        id
    }

    fn gaussian(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f32> {
        (0..dim)
            .map(|_| {
                // Box-Muller.
                let u: f64 = rng.gen_range(1e-12..1.0);
                let v: f64 = rng.gen_range(0.0..1.0);
                ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
            })
            .collect()
    }

    fn normalized(mut vector: Vec<f32>) -> Vec<f32> {
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            vector.iter_mut().for_each(|v| *v /= norm);
        }
        vector
    }

    /// Clustered unit vectors with anisotropic noise and near-duplicates.
    fn clustered(count: u32, dim: usize, clusters: usize, seed: u64) -> Vec<([u8; 16], Vec<f32>)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let centers: Vec<Vec<f32>> = (0..clusters)
            .map(|_| normalized(gaussian(&mut rng, dim)))
            .collect();
        (0..count)
            .map(|ordinal| {
                let center = &centers[rng.gen_range(0..clusters)];
                let noise = gaussian(&mut rng, dim);
                let spread = rng.gen_range(0.2..1.2f32);
                let vector: Vec<f32> = center
                    .iter()
                    .zip(noise)
                    .enumerate()
                    .map(|(axis, (c, n))| {
                        c + n * spread * (1.0 + axis as f32 / dim as f32) / (dim as f32).sqrt()
                    })
                    .collect();
                (id(ordinal), normalized(vector))
            })
            .collect()
    }

    fn dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
    }

    #[test]
    fn rotation_is_orthogonal_deterministic_and_pads_to_64() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        for dim in [1usize, 7, 100, 384, 1024, 1536] {
            let rotation = Rotation::new(dim, ROTATION_SEED, ROTATION_ROUNDS).unwrap();
            assert_eq!(rotation.padded_dim(), dim.next_multiple_of(64));
            assert_eq!(rotation.padded_dim() % rotation.block, 0);
            assert!(rotation.block.is_power_of_two() && rotation.block >= 64);
            let again = Rotation::new(dim, ROTATION_SEED, ROTATION_ROUNDS).unwrap();
            let a = gaussian(&mut rng, dim);
            let b = gaussian(&mut rng, dim);
            let padded = rotation.padded_dim();
            let (mut ra, mut rb, mut rc, mut scratch) = (
                vec![0.0; padded],
                vec![0.0; padded],
                vec![0.0; padded],
                vec![0.0; padded],
            );
            rotation.apply(&a, &mut ra, &mut scratch);
            rotation.apply(&b, &mut rb, &mut scratch);
            again.apply(&a, &mut rc, &mut scratch);
            assert_eq!(ra, rc, "same seed, same rotation");
            let (na, nra) = (dot(&a, &a), dot(&ra, &ra));
            assert!((na - nra).abs() <= 1e-4 * na, "norm preserved at {dim}");
            let (ab, rab) = (dot(&a, &b), dot(&ra, &rb));
            assert!((ab - rab).abs() <= 1e-4 * na.sqrt() * dot(&b, &b).sqrt());
            let other = Rotation::new(dim, ROTATION_SEED + 1, ROTATION_ROUNDS).unwrap();
            other.apply(&a, &mut rc, &mut scratch);
            assert_ne!(ra, rc, "another seed rotates differently");
        }
    }

    /// One coded row against one query: `(estimate - exact, bound at ε0)`.
    fn errors(metric: VectorMetric, dim: usize, pairs: usize, seed: u64) -> Vec<(f64, f64)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut encoder = Encoder::new(metric, dim).unwrap();
        let padded = encoder.rotation.padded_dim();
        let mut scorer_center = Vec::new();
        let mut out = Vec::with_capacity(pairs);
        for _ in 0..pairs {
            let center: Vec<f32> = gaussian(&mut rng, dim).iter().map(|v| v * 0.3).collect();
            let x: Vec<f32> = center
                .iter()
                .zip(gaussian(&mut rng, dim))
                .map(|(c, n)| c + n * 0.2)
                .collect();
            let q: Vec<f32> = center
                .iter()
                .zip(gaussian(&mut rng, dim))
                .map(|(c, n)| c + n * 0.25)
                .collect();
            // The cosine path codes the normalized row, so its center lives
            // in the normalized space too (a leaf centroid of unit rows,
            // scaled by its CenterScale).
            let center = if metric == VectorMetric::Cosine {
                let norm = dot(&center, &center).sqrt() as f32;
                center.iter().map(|v| v / norm * 0.85).collect()
            } else {
                center
            };
            let (mut codes, mut factors) = (Vec::new(), Vec::new());
            encoder
                .encode_row(&x, &center, &mut codes, &mut factors)
                .unwrap();
            let mut scorer = QueryScorer::new(metric, &q, padded);
            scorer_center.clear();
            scorer_center.extend_from_slice(&center);
            scorer.prepare_page(&encoder.rotation, &scorer_center);
            let (estimate, bound) = scorer.estimate(&codes, [factors[0], factors[1], factors[2]]);
            let exact = match metric {
                VectorMetric::Dot => dot(&x, &q),
                VectorMetric::Cosine => dot(&x, &q) / (dot(&x, &x) * dot(&q, &q)).sqrt(),
                VectorMetric::Euclidean => -x
                    .iter()
                    .zip(&q)
                    .map(|(a, b)| ((a - b) as f64).powi(2))
                    .sum::<f64>(),
            };
            out.push((estimate as f64 - exact, bound as f64));
        }
        out
    }

    #[test]
    fn estimator_is_unbiased_and_its_bound_holds_at_the_stated_rate() {
        for metric in [
            VectorMetric::Dot,
            VectorMetric::Cosine,
            VectorMetric::Euclidean,
        ] {
            for (dim, seed) in [(128usize, 11u64), (1024, 12), (1536, 13)] {
                let samples = errors(metric, dim, 2_000, seed);
                let n = samples.len() as f64;
                // Unbiased: the mean error is within 4 standard errors of 0.
                let mean = samples.iter().map(|(e, _)| e).sum::<f64>() / n;
                let var = samples.iter().map(|(e, _)| (e - mean).powi(2)).sum::<f64>() / (n - 1.0);
                assert!(
                    mean.abs() <= 4.0 * (var / n).sqrt() + 1e-6,
                    "{metric:?}/{dim}: mean error {mean} (sd {})",
                    var.sqrt()
                );
                // The normalized error is asymptotically standard normal
                // (Gao & Long, §3.2), so the bound at ε0 fails with
                // probability about P(|Z| > ε0) (5.7% at 1.9, 0.27% at 3)
                // or less. Allow three standard errors of sampling noise
                // and one point for the finite dimension.
                let violations = |epsilon: f64| {
                    samples
                        .iter()
                        .filter(|(e, bound)| e.abs() > bound * epsilon / EPSILON0 as f64)
                        .count() as f64
                        / n
                };
                let at_default = violations(EPSILON0 as f64);
                let at_three = violations(3.0);
                let allowed = |p: f64| p + 3.0 * (p * (1.0 - p) / n).sqrt() + 0.01;
                eprintln!(
                    "{metric:?}/{dim}: bias {mean:+.2e} (sd {:.2e}), bound failures {:.2}% at ε0=1.9, {:.2}% at 3",
                    var.sqrt(),
                    at_default * 100.0,
                    at_three * 100.0
                );
                assert!(
                    at_default <= allowed(0.0574),
                    "{metric:?}/{dim}: ε0 bound failed {at_default}"
                );
                assert!(
                    at_three <= allowed(0.0027),
                    "{metric:?}/{dim}: 3σ bound failed {at_three}"
                );
                // The bound is not vacuous: errors use a good share of it.
                assert!(
                    violations(EPSILON0 as f64 / 4.0) > 0.2,
                    "{metric:?}/{dim}: bound too loose"
                );
            }
        }
    }

    #[test]
    fn the_rerank_threshold_uses_the_estimators_units() {
        // A second-wave candidate is dropped when its upper bound is below
        // the k-th exact quality, so the exact quality must be the value the
        // estimate approximates, for every metric and unnormalized inputs.
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        for metric in [
            VectorMetric::Dot,
            VectorMetric::Cosine,
            VectorMetric::Euclidean,
        ] {
            let dim = 256;
            let mut encoder = Encoder::new(metric, dim).unwrap();
            let padded = encoder.rotation.padded_dim();
            let mut within = 0usize;
            let trials = 400;
            for _ in 0..trials {
                let x: Vec<f32> = gaussian(&mut rng, dim).iter().map(|v| v * 3.0).collect();
                let q: Vec<f32> = x
                    .iter()
                    .zip(gaussian(&mut rng, dim))
                    .map(|(x, n)| (x + n) * 0.5)
                    .collect();
                let mut center = Vec::new();
                effective_into(metric, &x, &mut center);
                for value in &mut center {
                    *value *= 0.8;
                }
                let (mut codes, mut factors) = (Vec::new(), Vec::new());
                encoder
                    .encode_row(&x, &center, &mut codes, &mut factors)
                    .unwrap();
                let mut scorer = QueryScorer::new(metric, &q, padded);
                scorer.prepare_page(&encoder.rotation, &center);
                let (estimate, bound) =
                    scorer.estimate(&codes, [factors[0], factors[1], factors[2]]);
                let exact = estimated_quality(metric, &x, &q);
                if (estimate - exact).abs() <= bound * 1.5 {
                    within += 1;
                }
            }
            assert!(
                within as f64 >= 0.9 * trials as f64,
                "{metric:?}: only {within}/{trials} exact qualities within the bound"
            );
        }
        let mut kth = KthQuality::new(3);
        for value in [0.1, 0.9, 0.5] {
            assert_eq!(kth.value(), None);
            kth.offer(value);
        }
        assert_eq!(kth.value(), Some(0.1));
        kth.offer(0.7);
        kth.offer(f32::NAN);
        assert_eq!(kth.value(), Some(0.5));
    }

    #[test]
    fn codes_and_factors_round_trip_the_residual() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        for metric in [
            VectorMetric::Dot,
            VectorMetric::Cosine,
            VectorMetric::Euclidean,
        ] {
            let dim = 100;
            let mut encoder = Encoder::new(metric, dim).unwrap();
            let center: Vec<f32> = gaussian(&mut rng, dim).iter().map(|v| v * 0.1).collect();
            let x = gaussian(&mut rng, dim);
            let (mut codes, mut factors) = (Vec::new(), Vec::new());
            encoder
                .encode_row(&x, &center, &mut codes, &mut factors)
                .unwrap();
            assert_eq!(codes.len(), encoder.code_bytes());
            assert_eq!(codes.len(), 128 / 8);
            // Bits are the signs of the rotated residual.
            let (mut effective, mut residual) = (Vec::new(), Vec::new());
            let stats = residual_into(metric, &x, &center, &mut effective, &mut residual);
            let padded = encoder.rotation.padded_dim();
            let (mut rotated, mut scratch) = (vec![0.0; padded], vec![0.0; padded]);
            encoder
                .rotation
                .apply(&residual, &mut rotated, &mut scratch);
            for (index, value) in rotated.iter().enumerate() {
                let bit = codes[index / 8] >> (index % 8) & 1;
                assert_eq!(bit == 1, *value > 0.0);
            }
            let factors = [factors[0], factors[1], factors[2]];
            assert!(exact_row_matches_code(
                metric,
                &x,
                &center,
                factors,
                &mut effective,
                &mut residual
            ));
            let [a, b, e] = factors.map(|v| v as f64);
            assert!(((b * b - e * e).sqrt() - stats.norm).abs() < 1e-4 * stats.norm);
            assert!((a - stats.additive).abs() < 1e-4 * stats.additive.abs().max(1e-3));
            // Another row does not pass for this one.
            let y = gaussian(&mut rng, dim);
            assert!(!exact_row_matches_code(
                metric,
                &y,
                &center,
                factors,
                &mut effective,
                &mut residual
            ));
            // A row equal to its center codes exactly.
            let (mut codes, mut factors) = (Vec::new(), Vec::new());
            let centered = if metric == VectorMetric::Cosine {
                normalized(center.clone())
            } else {
                center.clone()
            };
            encoder
                .encode_row(&centered, &centered, &mut codes, &mut factors)
                .unwrap();
            if metric == VectorMetric::Cosine {
                // Renormalizing a unit row moves it by rounding only.
                assert!(factors[1] < 1e-5 && factors[2] < 1e-5);
            } else {
                assert!(codes.iter().all(|b| *b == 0));
                assert_eq!(&factors[1..], &[0.0, 0.0]);
            }
        }
    }

    #[test]
    fn the_fused_rerank_scores_are_the_bits_of_the_separate_ones() {
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        for metric in [
            VectorMetric::Dot,
            VectorMetric::Cosine,
            VectorMetric::Euclidean,
        ] {
            for dim in [1usize, 7, 100, 768] {
                let query = gaussian(&mut rng, dim);
                let squares = query_square_sum(&query);
                let mut rows = vec![vec![0.0f32; dim], vec![-0.0f32; dim], query.clone()];
                rows.extend((0..50).map(|_| gaussian(&mut rng, dim)));
                for row in &rows {
                    let (score, quality) = exact_scores(metric, row, &query, squares);
                    let expected = metric_score(metric, row, &query).0 as f32;
                    assert_eq!(score.to_bits(), expected.to_bits(), "{metric:?} {dim}");
                    let expected = estimated_quality(metric, row, &query);
                    assert_eq!(quality.to_bits(), expected.to_bits(), "{metric:?} {dim}");
                }
                let zero = vec![0.0f32; dim];
                let (score, _) = exact_scores(metric, &query, &zero, query_square_sum(&zero));
                let expected = metric_score(metric, &query, &zero).0 as f32;
                assert_eq!(score.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn the_fast_row_check_agrees_with_the_exact_one() {
        let mut rng = ChaCha8Rng::seed_from_u64(23);
        for metric in [
            VectorMetric::Dot,
            VectorMetric::Cosine,
            VectorMetric::Euclidean,
        ] {
            for dim in [3usize, 100, 768] {
                let mut encoder = Encoder::new(metric, dim).unwrap();
                let center: Vec<f32> = gaussian(&mut rng, dim).iter().map(|v| v * 0.1).collect();
                let (mut effective, mut residual) = (Vec::new(), Vec::new());
                for _ in 0..20 {
                    let x = gaussian(&mut rng, dim);
                    let (mut codes, mut factors) = (Vec::new(), Vec::new());
                    encoder
                        .encode_row(&x, &center, &mut codes, &mut factors)
                        .unwrap();
                    let factors = [factors[0], factors[1], factors[2]];
                    assert!(exact_row_matches_code_fast(metric, &x, &center, factors));
                    let y = gaussian(&mut rng, dim);
                    assert_eq!(
                        exact_row_matches_code_fast(metric, &y, &center, factors),
                        exact_row_matches_code(
                            metric,
                            &y,
                            &center,
                            factors,
                            &mut effective,
                            &mut residual
                        )
                    );
                    let mut bad = x.clone();
                    bad[dim / 2] = f32::NAN;
                    assert!(!exact_row_matches_code_fast(metric, &bad, &center, factors));
                    bad[dim / 2] = f32::INFINITY;
                    assert!(!exact_row_matches_code_fast(metric, &bad, &center, factors));
                    let mut moved = x.clone();
                    moved[0] += 4.0;
                    assert_eq!(
                        exact_row_matches_code_fast(metric, &moved, &center, factors),
                        exact_row_matches_code(
                            metric,
                            &moved,
                            &center,
                            factors,
                            &mut effective,
                            &mut residual
                        )
                    );
                }
            }
        }
    }

    #[test]
    fn locator_round_trips_and_rejects_damage() {
        let bytes = locator(123_456, 789, 0xDEAD_BEEF);
        assert_eq!(parse_locator(&bytes), Some((123_456, 789, 0xDEAD_BEEF)));
        for position in 0..LOCATOR_LEN {
            let mut damaged = bytes;
            damaged[position] ^= 0x10;
            assert_eq!(parse_locator(&damaged), None, "byte {position}");
        }
        assert_eq!(parse_locator(&bytes[1..]), None);
        assert_eq!(parse_locator(&[0u8; LOCATOR_LEN]), None);
    }

    fn build(
        metric: VectorMetric,
        members: &[([u8; 16], Vec<f32>)],
        with_section: bool,
        filters: VectorFilterPostings,
    ) -> Bytes {
        SKIP_SECTION.with(|flag| flag.set(!with_section));
        let built = build_body_v5_with_filter_postings(
            &descriptor(metric, members[0].1.len() as u32),
            members.to_vec(),
            filters,
            VectorV5BuildOptions {
                target_rows_per_page: 64,
                branch_factor: 4,
                compression_level: 1,
            },
        );
        SKIP_SECTION.with(|flag| flag.set(false));
        built.unwrap().unwrap().0
    }

    async fn open(bytes: &Bytes) -> VectorV5Reader {
        VectorV5Reader::open(Arc::new(MemorySource(bytes.clone())), bytes.len() as u64)
            .await
            .unwrap()
    }

    /// Footer offset and footer bytes of a body.
    fn footer_of(bytes: &[u8]) -> (usize, Vec<u8>) {
        let trailer = &bytes[bytes.len() - 20..];
        let len = u64::from_le_bytes(trailer[8..16].try_into().unwrap()) as usize;
        let start = bytes.len() - 20 - len;
        (start, bytes[start..bytes.len() - 20].to_vec())
    }

    #[tokio::test]
    async fn section_leaves_every_byte_an_older_reader_reads_unchanged() {
        let members = clustered(1_000, 48, 6, 7);
        for metric in [
            VectorMetric::Dot,
            VectorMetric::Cosine,
            VectorMetric::Euclidean,
        ] {
            let old = build(metric, &members, false, VectorFilterPostings::new());
            let new = build(metric, &members, true, VectorFilterPostings::new());
            let (old_footer_at, old_footer) = footer_of(&old);
            let (new_footer_at, new_footer) = footer_of(&new);
            // Footer, trailer and every page block are byte-identical; the
            // section only occupies the gap older readers never read.
            assert_eq!(old_footer, new_footer);
            assert_eq!(old[..old_footer_at], new[..old_footer_at]);
            assert_eq!(old[old_footer_at..], new[new_footer_at..]);
            assert!(new_footer_at > old_footer_at);

            let old_reader = open(&old).await;
            let new_reader = open(&new).await;
            assert!(!old_reader.has_rabitq() && old_reader.rabitq_absent());
            assert!(new_reader.has_rabitq() && !new_reader.rabitq_absent());
            let stats = new_reader.rabitq_stats().unwrap();
            assert_eq!(stats.padded_dim, 64);
            assert_eq!(stats.code_block_bytes, 1_000 * (8 + 12));
            // The int8 path (all an older reader has) gives identical results
            // on both bodies, and the RaBitQ path agrees with exact search.
            let options = VectorV5SearchOptions {
                nprobe: 4,
                max_nprobe: 64,
                rerank_factor: 8,
                ..VectorV5SearchOptions::default()
            };
            for (index, (_, query)) in members.iter().enumerate().step_by(97) {
                let a = old_reader
                    .search_filter_groups(query, 10, options, &[])
                    .await
                    .unwrap();
                let b = new_reader
                    .search_filter_groups_int8(query, 10, options, &[])
                    .await
                    .unwrap();
                assert_eq!(a, b, "{metric:?} query {index}");
            }
        }
    }

    async fn overlap(
        reader: &VectorV5Reader,
        members: &[([u8; 16], Vec<f32>)],
        metric: VectorMetric,
    ) -> (f64, f64, f64) {
        let pages = reader.page_count();
        let options = VectorV5SearchOptions {
            nprobe: pages,
            max_nprobe: pages,
            rerank_factor: 8,
            ..VectorV5SearchOptions::default()
        };
        let (mut rabitq, mut int8, mut reranked) = (0usize, 0usize, 0usize);
        let mut queries = 0usize;
        for (_, query) in members.iter().step_by(37) {
            let exact = reader
                .search_exact_filter_groups(query, 10, &[])
                .await
                .unwrap();
            let truth: HashSet<[u8; 16]> = exact.hits.iter().map(|(id, _)| *id).collect();
            let fast = reader
                .search_filter_groups(query, 10, options, &[])
                .await
                .unwrap();
            let slow = reader
                .search_filter_groups_int8(query, 10, options, &[])
                .await
                .unwrap();
            rabitq += fast
                .hits
                .iter()
                .filter(|(id, _)| truth.contains(id))
                .count();
            int8 += slow
                .hits
                .iter()
                .filter(|(id, _)| truth.contains(id))
                .count();
            reranked += fast.reranked_rows;
            queries += 1;
            // Exact scores: a hit's score equals the exact search's score.
            for (id, score) in &fast.hits {
                if let Some((_, expected)) = exact.hits.iter().find(|(other, _)| other == id) {
                    assert!((score - expected).abs() < 1e-5, "{metric:?}");
                }
            }
        }
        let denominator = (queries * 10) as f64;
        (
            rabitq as f64 / denominator,
            int8 as f64 / denominator,
            reranked as f64 / queries as f64,
        )
    }

    #[tokio::test]
    async fn rabitq_search_matches_exact_with_every_page_probed() {
        let members = clustered(3_000, 96, 12, 21);
        for metric in [
            VectorMetric::Dot,
            VectorMetric::Cosine,
            VectorMetric::Euclidean,
        ] {
            let body = build(metric, &members, true, VectorFilterPostings::new());
            let reader = open(&body).await;
            assert!(reader.has_rabitq());
            let (rabitq, int8, reranked) = overlap(&reader, &members, metric).await;
            assert!(
                rabitq >= 0.99,
                "{metric:?}: rabitq overlap {rabitq} (int8 {int8})"
            );
            assert!(reranked <= 8.0 * 10.0 * CANDIDATE_CAP_FACTOR as f64);
        }
    }

    /// Search with FastScan on or off (the 3.7 per-page rotation and byte
    /// table), on this thread.
    async fn search_with_fastscan(
        fast: bool,
        reader: &VectorV5Reader,
        query: &[f32],
        k: usize,
        options: VectorV5SearchOptions,
    ) -> VectorV5SearchResult {
        scan::FASTSCAN_FOR_TESTS.with(|flag| flag.set(Some(fast)));
        let result = reader.search_filter_groups(query, k, options, &[]).await;
        scan::FASTSCAN_FOR_TESTS.with(|flag| flag.set(None));
        result.unwrap()
    }

    #[tokio::test]
    async fn fastscan_selects_the_rows_the_byte_table_path_selects() {
        for (count, dim, seed) in [(3_000u32, 96usize, 31u64), (1_500, 200, 37)] {
            let members = clustered(count, dim, 12, seed);
            for metric in [
                VectorMetric::Dot,
                VectorMetric::Cosine,
                VectorMetric::Euclidean,
            ] {
                let body = build(metric, &members, true, VectorFilterPostings::new());
                let reader = open(&body).await;
                assert!(reader.has_rabitq());
                let pages = reader.page_count();
                let (mut same, mut total, mut rerank_fast, mut rerank_table) = (0, 0, 0, 0);
                for nprobe in [2usize, pages / 3, pages] {
                    let options = VectorV5SearchOptions {
                        nprobe,
                        max_nprobe: nprobe,
                        rerank_factor: 8,
                        ..VectorV5SearchOptions::default()
                    };
                    for (_, query) in members.iter().step_by(53) {
                        for k in [1usize, 10, 40] {
                            let fast = search_with_fastscan(true, &reader, query, k, options).await;
                            let table =
                                search_with_fastscan(false, &reader, query, k, options).await;
                            assert_eq!(fast.eligible_rows_seen, table.eligible_rows_seen);
                            assert_eq!(fast.probed_pages, table.probed_pages);
                            assert_eq!(fast.hits.len(), table.hits.len());
                            let ids: HashSet<[u8; 16]> =
                                table.hits.iter().map(|(id, _)| *id).collect();
                            same += fast.hits.iter().filter(|(id, _)| ids.contains(id)).count();
                            total += table.hits.len();
                            rerank_fast += fast.reranked_rows;
                            rerank_table += table.reranked_rows;
                            // Both return exact scores.
                            for (id, score) in &fast.hits {
                                if let Some((_, other)) =
                                    table.hits.iter().find(|(other, _)| other == id)
                                {
                                    assert_eq!(score.to_bits(), other.to_bits());
                                }
                            }
                        }
                    }
                }
                let agreement = same as f64 / total as f64;
                assert!(
                    agreement >= 0.995,
                    "{metric:?} {dim}: {agreement} of the hits agree"
                );
                // The exact table selects the same candidates up to rounding:
                // the re-rank does as much work.
                let ratio = rerank_fast as f64 / rerank_table.max(1) as f64;
                assert!(
                    (0.97..=1.03).contains(&ratio),
                    "{metric:?} {dim}: re-ranked {rerank_fast} against {rerank_table}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_resident_scan_page_is_scanned_without_its_code_block() {
        if scan::shared().budget() == 0 {
            // NAMIDB_CACHE_MAX_BYTES=0 (or a zero scan budget) keeps none.
            return;
        }
        let members = clustered(3_000, 96, 12, 41);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let source = Arc::new(CountingSource(
            body.clone(),
            std::sync::atomic::AtomicU64::new(0),
        ));
        let reader = VectorV5Reader::open(source.clone(), body.len() as u64)
            .await
            .unwrap();
        let RabitqState::Present(index) = &reader.rabitq else {
            panic!("no section");
        };
        let pages = reader.page_count();
        let options = VectorV5SearchOptions {
            nprobe: pages / 2,
            max_nprobe: pages / 2,
            rerank_factor: 8,
            ..VectorV5SearchOptions::default()
        };
        let query = &members[123].1;
        let opened = source.reads();
        let first = search_with_fastscan(true, &reader, query, 10, options).await;
        let first_reads = source.reads() - opened;
        assert!(index.scan.resident() > 0);
        let before = source.reads();
        let second = search_with_fastscan(true, &reader, query, 10, options).await;
        let second_reads = source.reads() - before;
        assert_eq!(first.hits, second.hits);
        // Every probed page's code block was read once, by the first search.
        assert!(
            second_reads + first.probed_pages as u64 <= first_reads,
            "first {first_reads} second {second_reads} pages {}",
            first.probed_pages
        );
        // The table path reads them all again and answers the same.
        let before = source.reads();
        let table = search_with_fastscan(false, &reader, query, 10, options).await;
        assert!(source.reads() - before >= second_reads + first.probed_pages as u64);
        assert_eq!(
            table.hits.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            first.hits.iter().map(|(id, _)| *id).collect::<Vec<_>>()
        );
        // The memory guard's reclamation empties the tier.
        index.scan.cache().clear();
        assert_eq!(index.scan.resident(), 0);
    }

    #[tokio::test]
    async fn a_member_search_is_the_exact_top_k_of_its_members() {
        let rows = clustered(3_000, 96, 12, 29);
        let member = |id: &[u8; 16]| u32::from_be_bytes(id[12..].try_into().unwrap()) % 13 == 0;
        let member_count = rows.iter().filter(|(id, _)| member(id)).count();
        for metric in [
            VectorMetric::Dot,
            VectorMetric::Cosine,
            VectorMetric::Euclidean,
        ] {
            let body = build(metric, &rows, true, VectorFilterPostings::new());
            let reader = open(&body).await;
            assert!(reader.has_rabitq());
            let (mut found, mut wanted) = (0usize, 0usize);
            // Queries from rows outside the member set: the members are
            // rarely among the query's own neighbours.
            for (_, query) in rows.iter().filter(|(id, _)| !member(id)).step_by(53) {
                let all = reader
                    .search_exact_filter_groups(query, rows.len(), &[])
                    .await
                    .unwrap();
                let truth: Vec<([u8; 16], f32)> = all
                    .hits
                    .iter()
                    .filter(|(id, _)| member(id))
                    .take(10)
                    .copied()
                    .collect();
                let result = reader
                    .search_members(query, 10, 8, &member)
                    .await
                    .unwrap()
                    .expect("a base with codes answers");
                assert_eq!(result.probed_pages, reader.page_count());
                assert_eq!(result.eligible_rows_seen, member_count);
                assert_eq!(result.hits.len(), 10);
                for (id, score) in &result.hits {
                    assert!(member(id), "{metric:?}: a non-member was returned");
                    let (_, expected) = all.hits.iter().find(|(other, _)| other == id).unwrap();
                    assert!((score - expected).abs() < 1e-5, "{metric:?}: exact score");
                }
                let truth_ids: HashSet<[u8; 16]> = truth.iter().map(|(id, _)| *id).collect();
                found += result
                    .hits
                    .iter()
                    .filter(|(id, _)| truth_ids.contains(id))
                    .count();
                wanted += truth.len();
            }
            let recall = found as f64 / wanted as f64;
            assert!(recall >= 0.99, "{metric:?}: member recall {recall}");
        }

        // No members: an empty page. More wanted than there are: all of them.
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let none = reader
            .search_members(&rows[1].1, 10, 8, &|_: &[u8; 16]| false)
            .await
            .unwrap()
            .unwrap();
        assert!(none.hits.is_empty() && none.eligible_rows_seen == 0);
        let few = |id: &[u8; 16]| u32::from_be_bytes(id[12..].try_into().unwrap()) < 7;
        let all_few = reader
            .search_members(&rows[1].1, 10, 8, &few)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(all_few.hits.len(), 7);
        // A zero cosine query, and a base without codes, decline.
        assert!(reader
            .search_members(&vec![0.0; 96], 10, 8, &member)
            .await
            .unwrap()
            .is_none());
        let old = build(
            VectorMetric::Cosine,
            &rows,
            false,
            VectorFilterPostings::new(),
        );
        assert!(open(&old)
            .await
            .search_members(&rows[1].1, 10, 8, &member)
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn filters_apply_before_k_on_the_rabitq_path() {
        let members = clustered(1_200, 32, 4, 3);
        let (rare, common): (Vec<u32>, Vec<u32>) =
            (0..members.len() as u32).partition(|o| o % 7 == 0);
        let mut postings = VectorFilterPostings::new();
        postings.insert(
            "tag".to_string(),
            BTreeMap::from([
                ("s:rare".to_string(), VectorFilterPosting::Sparse(rare)),
                ("s:common".to_string(), VectorFilterPosting::Sparse(common)),
            ]),
        );
        let body = build(VectorMetric::Cosine, &members, true, postings);
        let reader = open(&body).await;
        assert!(reader.has_rabitq());
        let groups = vec![("tag".to_string(), vec![Value::Str("rare".to_string())])];
        let options = VectorV5SearchOptions {
            nprobe: 2,
            max_nprobe: reader.page_count(),
            rerank_factor: 8,
            ..VectorV5SearchOptions::default()
        };
        for (ordinal, (_, query)) in members.iter().enumerate().step_by(101) {
            let fast = reader
                .search_filter_groups(query, 10, options, &groups)
                .await
                .unwrap();
            let slow = reader
                .search_filter_groups_int8(query, 10, options, &groups)
                .await
                .unwrap();
            assert_eq!(fast.applied_filter_groups, 1);
            assert_eq!(fast.hits.len(), 10, "query {ordinal}");
            for (id, _) in &fast.hits {
                let row = u32::from_be_bytes(id[12..].try_into().unwrap()) as usize;
                assert_eq!(row % 7, 0, "only rare rows qualify");
            }
            assert_eq!(fast.eligible_rows_seen, slow.eligible_rows_seen);
            assert_eq!(fast.probed_pages, slow.probed_pages);
        }
    }

    #[tokio::test]
    async fn a_damaged_section_falls_back_to_int8_navigation() {
        let members = clustered(800, 32, 4, 9);
        let body = build(
            VectorMetric::Euclidean,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let (footer_at, _) = footer_of(&body);
        let options = VectorV5SearchOptions::default();
        let query = &members[17].1;
        let expected = open(&body)
            .await
            .search_filter_groups_int8(query, 5, options, &[])
            .await
            .unwrap();
        // Damage the directory (just below the locator): the locator still
        // parses, the directory checksum does not.
        let mut damaged = body.to_vec();
        damaged[footer_at - LOCATOR_LEN - 3] ^= 0xFF;
        let reader = open(&Bytes::from(damaged)).await;
        assert!(!reader.has_rabitq());
        assert!(
            !reader.rabitq_absent(),
            "invalid, not absent: no rebuild loop"
        );
        let got = reader
            .search_filter_groups(query, 5, options, &[])
            .await
            .unwrap();
        assert_eq!(got, expected);
        // Damage a code block: queries fail loudly instead of trusting it.
        let reader = open(&body).await;
        let RabitqState::Present(index) = &reader.rabitq else {
            panic!("section expected");
        };
        let at = index.directory.pages[0].codes.offset as usize;
        let mut damaged = body.to_vec();
        damaged[at] ^= 0x01;
        let reader = open(&Bytes::from(damaged)).await;
        assert!(reader.has_rabitq());
        let pages = reader.page_count();
        let all = VectorV5SearchOptions {
            nprobe: pages,
            max_nprobe: pages,
            rerank_factor: 8,
            ..VectorV5SearchOptions::default()
        };
        assert!(reader
            .search_filter_groups(query, 5, all, &[])
            .await
            .is_err());
    }

    #[tokio::test]
    async fn bases_without_a_section_are_served_by_int8_and_reported_absent() {
        let members = clustered(500, 16, 3, 2);
        let body = build(
            VectorMetric::Dot,
            &members,
            false,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        assert!(reader.rabitq_absent() && reader.rabitq_stats().is_none());
        let options = VectorV5SearchOptions::default();
        let a = reader
            .search_filter_groups(&members[3].1, 7, options, &[])
            .await
            .unwrap();
        let b = reader
            .search_filter_groups_int8(&members[3].1, 7, options, &[])
            .await
            .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.reranked_rows, b.reranked_rows);
        let name = format!("{}-vector-graph-doc.vg", Uuid::new_v4().simple());
        assert!(!base_lacks_section(&format!("sst/level1/{name}")));
        // A cache key (namespace prefix + path) marks the same object.
        note_base_without_section(&format!("ns/sst/level1/{name}"));
        assert!(base_lacks_section(&format!("sst/level1/{name}")));
        // The in-memory builder still writes a section by default.
        let body = build_body_v5(
            &descriptor(VectorMetric::Dot, 16),
            members,
            VectorV5BuildOptions::default(),
        )
        .unwrap()
        .unwrap()
        .0;
        assert!(open(&body).await.has_rabitq());
    }

    #[tokio::test]
    async fn prefetch_reads_every_code_and_id_block_once_within_its_budget() {
        #[derive(Debug)]
        struct Counting(Bytes, std::sync::atomic::AtomicU64);
        #[async_trait::async_trait]
        impl VectorV5RangeSource for Counting {
            async fn read_range(&self, range: Range<u64>) -> Result<Bytes, Error> {
                self.1.fetch_add(
                    range.end - range.start,
                    std::sync::atomic::Ordering::Relaxed,
                );
                Ok(self.0.slice(range.start as usize..range.end as usize))
            }
        }
        let members = clustered(900, 32, 4, 9);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let source = Arc::new(Counting(body.clone(), Default::default()));
        let reader = VectorV5Reader::open(source.clone(), body.len() as u64)
            .await
            .unwrap();
        let stats = reader.rabitq_stats().unwrap();
        let before = source.1.load(std::sync::atomic::Ordering::Relaxed);
        // Too small a share: nothing is read.
        let skipped = reader.prefetch_resident_codes(0).await.unwrap();
        assert!(skipped.section_present && skipped.skipped && skipped.loaded_bytes == 0);
        // Codes and ids (this base has no filter properties).
        let ids = members.len() as u64 * ID_BYTES as u64;
        assert_eq!(skipped.block_bytes, stats.code_block_bytes + ids);
        let skipped = reader
            .prefetch_resident_codes(skipped.block_bytes - 1)
            .await
            .unwrap();
        assert!(skipped.skipped && skipped.loaded_bytes == 0);
        assert_eq!(source.1.load(std::sync::atomic::Ordering::Relaxed), before);
        let done = reader
            .prefetch_resident_codes(skipped.block_bytes)
            .await
            .unwrap();
        assert!(!done.skipped);
        assert_eq!(done.code_bytes, stats.code_block_bytes);
        assert_eq!(done.loaded_bytes, done.block_bytes);
        assert_eq!(
            source.1.load(std::sync::atomic::Ordering::Relaxed) - before,
            done.block_bytes
        );
        // A base without the section reads nothing.
        let body = build(
            VectorMetric::Cosine,
            &members,
            false,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        assert_eq!(
            reader.prefetch_resident_codes(u64::MAX).await.unwrap(),
            VectorV5CodePrefetch::default()
        );
    }

    /// A source that counts every range it is asked for.
    #[derive(Debug)]
    struct CountingSource(Bytes, std::sync::atomic::AtomicU64);

    #[async_trait::async_trait]
    impl VectorV5RangeSource for CountingSource {
        async fn read_range(&self, range: Range<u64>) -> Result<Bytes, Error> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(self.0.slice(range.start as usize..range.end as usize))
        }
    }

    impl CountingSource {
        fn reads(&self) -> u64 {
            self.1.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    /// A search whose query is already past its deadline, or cancelled,
    /// returns the interrupt before reading anything: on the RaBitQ path,
    /// the int8 path, the member scan and the exact base scan.
    #[tokio::test]
    async fn an_expired_or_cancelled_search_reads_nothing() {
        let members = clustered(2_000, 64, 8, 31);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let source = Arc::new(CountingSource(body.clone(), Default::default()));
        let reader = VectorV5Reader::open(source.clone(), body.len() as u64)
            .await
            .unwrap();
        assert!(reader.has_rabitq());
        let options = VectorV5SearchOptions {
            nprobe: 4,
            max_nprobe: 32,
            rerank_factor: 8,
            ..VectorV5SearchOptions::default()
        };
        let query = members[5].1.clone();
        let every = |_: &[u8; 16]| true;
        let opened = source.reads();
        async fn guarded(
            interrupt: &str,
            future: impl std::future::Future<Output = Result<(), Error>>,
        ) -> Result<(), Error> {
            match interrupt {
                "deadline" => {
                    crate::cancel::with_deadline(Some(std::time::Instant::now()), future).await
                }
                _ => {
                    let flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
                    crate::cancel::with_cancel_flag(flag, future).await
                }
            }
        }
        for interrupt in ["deadline", "cancel"] {
            let expected = |result: &Result<(), Error>| match interrupt {
                "deadline" => matches!(result, Err(Error::Timeout)),
                _ => matches!(result, Err(Error::Cancelled)),
            };
            let rabitq = guarded(
                interrupt,
                Box::pin(async {
                    reader
                        .search_filter_groups(&query, 10, options, &[])
                        .await
                        .map(|_| ())
                }),
            )
            .await;
            assert!(expected(&rabitq), "{interrupt}: {rabitq:?}");
            let int8 = guarded(
                interrupt,
                Box::pin(async {
                    reader
                        .search_filter_groups_int8(&query, 10, options, &[])
                        .await
                        .map(|_| ())
                }),
            )
            .await;
            assert!(expected(&int8), "{interrupt}: {int8:?}");
            let members_scan = guarded(
                interrupt,
                Box::pin(async {
                    reader
                        .search_members(&query, 10, 8, &every)
                        .await
                        .map(|_| ())
                }),
            )
            .await;
            assert!(expected(&members_scan), "{interrupt}: {members_scan:?}");
            let exact = guarded(
                interrupt,
                Box::pin(async {
                    reader
                        .search_exact_filter_groups(&query, 10, &[])
                        .await
                        .map(|_| ())
                }),
            )
            .await;
            assert!(expected(&exact), "{interrupt}: {exact:?}");
        }
        assert_eq!(source.reads(), opened, "no range was read");
        // Unguarded the same searches read and answer.
        let hits = reader
            .search_filter_groups(&query, 10, options, &[])
            .await
            .unwrap()
            .hits;
        assert_eq!(hits.len(), 10);
        assert!(source.reads() > opened);
    }

    /// A deadline that passes while a search is running stops it at its
    /// next batch or re-rank wave, not after the whole probe.
    #[tokio::test]
    async fn a_deadline_that_passes_mid_search_stops_it() {
        #[derive(Debug)]
        struct SlowSource(Bytes);
        #[async_trait::async_trait]
        impl VectorV5RangeSource for SlowSource {
            async fn read_range(&self, range: Range<u64>) -> Result<Bytes, Error> {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                Ok(self.0.slice(range.start as usize..range.end as usize))
            }
        }
        let members = clustered(3_000, 64, 12, 37);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let reader = VectorV5Reader::open(Arc::new(SlowSource(body.clone())), body.len() as u64)
            .await
            .unwrap();
        let pages = reader.page_count();
        let options = VectorV5SearchOptions {
            nprobe: pages,
            max_nprobe: pages,
            rerank_factor: 8,
            ..VectorV5SearchOptions::default()
        };
        // One page per batch and per wave: every page read is its own step.
        PLANNING_BUDGET.with(|cell| cell.set(Some(0)));
        let unguarded = std::time::Instant::now();
        reader
            .search_filter_groups(&members[1].1, 200, options, &[])
            .await
            .unwrap();
        let full = unguarded.elapsed();
        // A fresh reader: the first one keeps its decoded scan pages (3.8),
        // and a search that reads nothing has no read to stop at.
        let reader = VectorV5Reader::open(Arc::new(SlowSource(body.clone())), body.len() as u64)
            .await
            .unwrap();
        let started = std::time::Instant::now();
        let deadline = started + full / 4;
        let result = crate::cancel::with_deadline(
            Some(deadline),
            reader.search_filter_groups(&members[1].1, 200, options, &[]),
        )
        .await;
        PLANNING_BUDGET.with(|cell| cell.set(None));
        assert!(matches!(result, Err(Error::Timeout)), "{result:?}");
        assert!(
            started.elapsed() < full / 2,
            "stopped after {:?} of a {full:?} search",
            started.elapsed()
        );
    }

    fn row_of(id: &[u8; 16]) -> u32 {
        u32::from_be_bytes(id[12..].try_into().unwrap())
    }

    /// Exact top-`k` (ids and scores, best first) of the admitted rows.
    async fn exact_top(
        reader: &VectorV5Reader,
        query: &[f32],
        k: usize,
        admit: impl Fn(&[u8; 16]) -> bool,
    ) -> Vec<([u8; 16], f32)> {
        let all = reader
            .search_exact_filter_groups(query, reader.point_count() as usize, &[])
            .await
            .unwrap()
            .hits;
        all.into_iter()
            .filter(|(id, _)| admit(id))
            .take(k)
            .collect()
    }

    fn all_pages(reader: &VectorV5Reader, rerank_factor: usize) -> VectorV5SearchOptions {
        VectorV5SearchOptions {
            nprobe: reader.page_count(),
            max_nprobe: reader.page_count(),
            rerank_factor,
            ..VectorV5SearchOptions::default()
        }
    }

    /// Iterative bound-pruned waves find what 3.5.4's two waves found, at
    /// every `k` (small `k` keeps its first wave; a large one re-ranks a
    /// small multiple of `k`, not `8k`). Identical for `k <= 128`; above,
    /// a later wave prunes with a tighter `k`-th score, so a row whose code
    /// bound failed (the bound holds with high probability, not always) can
    /// be pruned where the two-wave pass happened to read it: measured
    /// against the exact top-`k`, recall stays within half a percent of the
    /// two-wave pass and at least 0.99, for far fewer rows.
    #[tokio::test]
    async fn rerank_waves_match_the_two_wave_rerank_at_every_k() {
        let members = clustered(12_000, 32, 24, 41);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let options = all_pages(&reader, 8);
        for k in [1usize, 10, 129, 1000, 5000] {
            for (_, query) in members.iter().step_by(2_999).take(3) {
                let run = |waves: bool| {
                    let reader = &reader;
                    async move {
                        super::super::RERANK_WAVES_OVERRIDE.with(|cell| cell.set(Some(waves)));
                        // 3.7's first wave: the waves against the two-wave
                        // pass (3.8's bound-sized first wave is checked in
                        // its own test).
                        super::super::RERANK_FIRST_OVERRIDE
                            .with(|cell| cell.set(Some(super::super::RerankFirstWave::Legacy)));
                        let result = reader
                            .search_filter_groups(query, k, options, &[])
                            .await
                            .unwrap();
                        super::super::RERANK_FIRST_OVERRIDE.with(|cell| cell.set(None));
                        super::super::RERANK_WAVES_OVERRIDE.with(|cell| cell.set(None));
                        result
                    }
                };
                let old = run(false).await;
                let new = run(true).await;
                assert_eq!(new.hits.len(), k.min(members.len()), "k={k}");
                assert!(new.hits.windows(2).all(|pair| pair[0].1 >= pair[1].1));
                if k <= RERANK_SMALL_K {
                    assert_eq!(new.hits, old.hits, "k={k}");
                    continue;
                }
                assert!(
                    new.reranked_rows <= old.reranked_rows,
                    "k={k}: waves re-ranked {} rows, two waves {}",
                    new.reranked_rows,
                    old.reranked_rows
                );
                let truth: HashSet<[u8; 16]> = exact_top(&reader, query, k, |_| true)
                    .await
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect();
                let recall = |hits: &[([u8; 16], f32)]| {
                    hits.iter().filter(|(id, _)| truth.contains(id)).count() as f64 / k as f64
                };
                let (old_recall, new_recall) = (recall(&old.hits), recall(&new.hits));
                assert!(
                    new_recall >= 0.99 && new_recall + 0.005 >= old_recall,
                    "k={k}: recall {new_recall} with waves, {old_recall} with two waves \
                     ({} vs {} rows)",
                    new.reranked_rows,
                    old.reranked_rows
                );
                // Every hit carries its exact score.
                let scores: std::collections::HashMap<[u8; 16], f32> =
                    exact_top(&reader, query, members.len(), |_| true)
                        .await
                        .into_iter()
                        .collect();
                for (id, score) in &new.hits {
                    assert!((scores[id] - score).abs() < 1e-5);
                }
            }
        }
    }

    /// A budget too small for the bound set still returns `k` hits, sorted,
    /// each with its exact score, and re-ranks no more rows than allowed.
    #[tokio::test]
    async fn a_cut_rerank_still_returns_k_sorted_exact_hits() {
        let members = clustered(6_000, 32, 12, 43);
        let body = build(
            VectorMetric::Dot,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let options = all_pages(&reader, 8);
        let k = 200;
        let query = &members[17].1;
        RERANK_BUDGET.with(|cell| cell.set(Some(k + 10)));
        let result = reader
            .search_filter_groups(query, k, options, &[])
            .await
            .unwrap();
        RERANK_BUDGET.with(|cell| cell.set(None));
        assert_eq!(result.hits.len(), k);
        assert!(result.reranked_rows <= k + 10, "{}", result.reranked_rows);
        assert!(result.hits.windows(2).all(|pair| pair[0].1 >= pair[1].1));
        let truth = exact_top(&reader, query, members.len(), |_| true).await;
        for (id, score) in &result.hits {
            let (_, exact) = truth.iter().find(|(other, _)| other == id).unwrap();
            assert!((score - exact).abs() < 1e-5);
        }
    }

    /// Unit vectors at `dim` dimensions around `+3` (non-members) or `-3`
    /// (members, every 12th row) on the first axis, uniform noise of width
    /// one on every axis, in a seeded order: the members are one tight
    /// cluster far from queries taken near the other one, so their score
    /// gaps are far below the code bound.
    fn far_member_rows(count: u32, dim: usize, seed: u64) -> Vec<([u8; 16], Vec<f32>)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut rows: Vec<([u8; 16], Vec<f32>)> = (0..count)
            .map(|ordinal| {
                let far = ordinal.is_multiple_of(12);
                (id(ordinal), far_member_vector(&mut rng, dim, far))
            })
            .collect();
        for index in (1..rows.len()).rev() {
            rows.swap(index, rng.gen_range(0..=index));
        }
        rows
    }

    fn far_member_vector(rng: &mut ChaCha8Rng, dim: usize, far: bool) -> Vec<f32> {
        (0..dim)
            .map(|axis| {
                let center = match (axis, far) {
                    (0, true) => -3.0,
                    (0, false) => 3.0,
                    _ => 0.0,
                };
                center + rng.gen_range(-0.5..0.5f32)
            })
            .collect()
    }

    /// A base of `rows` [`far_member_rows`] at `dim` dimensions, built with
    /// the engine's page size and branching.
    async fn far_member_index(rows: u32, dim: usize, seed: u64) -> VectorV5Reader {
        let body = build_body_v5_with_filter_postings(
            &descriptor(VectorMetric::Cosine, dim as u32),
            far_member_rows(rows, dim, seed),
            VectorFilterPostings::new(),
            VectorV5BuildOptions::default(),
        )
        .unwrap()
        .unwrap()
        .0;
        open(&body).await
    }

    /// `(searches whose scores differ from the exact top-k, searches)` of
    /// member scans at each of `ks` for `queries` queries near the
    /// non-members.
    async fn member_scan_misses(
        reader: &VectorV5Reader,
        dim: usize,
        queries: usize,
        ks: &[usize],
        seed: u64,
    ) -> (usize, usize) {
        let member = |id: &[u8; 16]| row_of(id).is_multiple_of(12);
        let members = (0..reader.point_count() as u32)
            .filter(|ordinal| ordinal.is_multiple_of(12))
            .count();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let (mut misses, mut searches) = (0, 0);
        for _ in 0..queries {
            let query = far_member_vector(&mut rng, dim, false);
            let deepest = ks.iter().copied().max().unwrap_or(0);
            let truth = exact_top(reader, &query, deepest, member).await;
            for &k in ks {
                let result = reader
                    .search_members(&query, k, 8, &member)
                    .await
                    .unwrap()
                    .expect("a base with codes answers");
                assert_eq!(result.eligible_rows_seen, members);
                searches += 1;
                let want = &truth[..k.min(truth.len())];
                let differs = result.hits.len() != want.len()
                    || result.hits.iter().zip(want).any(|((_, got), (_, want))| {
                        (got - want).abs() > 1e-5 * want.abs().max(1.0)
                    });
                if differs {
                    misses += 1;
                }
            }
        }
        (misses, searches)
    }

    /// [`member_scan_misses`] with `NAMIDB_VECTOR_MEMBER_SCAN_EXACT` on.
    async fn exact_member_scan_misses(
        reader: &VectorV5Reader,
        dim: usize,
        queries: usize,
        ks: &[usize],
        seed: u64,
    ) -> (usize, usize) {
        super::super::MEMBER_SCAN_EXACT_OVERRIDE.with(|cell| cell.set(Some(true)));
        let counts = member_scan_misses(reader, dim, queries, ks, seed).await;
        super::super::MEMBER_SCAN_EXACT_OVERRIDE.with(|cell| cell.set(None));
        counts
    }

    /// The member scan's default bound (twice the codes' statistical error
    /// bound, as in 3.7.0) now and then drops a true top-`k` member: a row
    /// whose code errs past it in the queries' common direction is ranked
    /// below rows it beats. 54,000 rows at 16 dimensions, one in twelve a
    /// member in a tight cluster far from the queries: over 400 seeded
    /// indexes, 4 had a search that missed (5 of 6,400 searches). This is
    /// one of them; the bound that cannot fail
    /// (`NAMIDB_VECTOR_MEMBER_SCAN_EXACT=1`) answers every search exactly.
    #[tokio::test]
    async fn the_exact_member_scan_bound_never_misses_a_member() {
        const DIM: usize = 16;
        const SEED: u64 = 316;
        let ks = [10, 50];
        let reader = far_member_index(54_000, DIM, SEED).await;
        let (misses, searches) = member_scan_misses(&reader, DIM, 8, &ks, SEED + 1_000).await;
        assert_eq!(searches, 16);
        assert!(
            misses > 0,
            "the default bound answered all {searches} searches exactly"
        );
        let (exact_misses, _) = exact_member_scan_misses(&reader, DIM, 8, &ks, SEED + 1_000).await;
        assert_eq!(exact_misses, 0, "the exact bound missed a member");
    }

    #[test]
    fn the_exact_member_scan_setting_is_off_unless_switched_on() {
        for on in ["1", "true", "on", " ON ", "True"] {
            assert!(super::super::parse_member_scan_exact(on), "{on:?}");
        }
        for off in ["", "0", "false", "off", "yes", "2", "exact"] {
            assert!(!super::super::parse_member_scan_exact(off), "{off:?}");
        }
    }

    #[tokio::test]
    #[ignore = "census of member-scan misses over seeded indexes; set MEMBER_SCAN_CENSUS_SEEDS=from..to"]
    async fn member_scan_miss_census() {
        let var =
            |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
        let seeds = var("MEMBER_SCAN_CENSUS_SEEDS", "0..4");
        let (from, to) = seeds.split_once("..").unwrap();
        let (from, to): (u64, u64) = (from.parse().unwrap(), to.parse().unwrap());
        let rows: u32 = var("MEMBER_SCAN_CENSUS_ROWS", "54000").parse().unwrap();
        let queries: usize = var("MEMBER_SCAN_CENSUS_QUERIES", "8").parse().unwrap();
        let dim: usize = var("MEMBER_SCAN_CENSUS_DIM", "16").parse().unwrap();
        let ks: Vec<usize> = var("MEMBER_SCAN_CENSUS_KS", "10,50")
            .split(',')
            .map(|k| k.trim().parse().unwrap())
            .collect();
        let (mut default_total, mut exact_total, mut searches_total) = (0, 0, 0);
        for seed in from..to {
            let reader = far_member_index(rows, dim, seed).await;
            let (misses, searches) =
                member_scan_misses(&reader, dim, queries, &ks, seed + 1_000).await;
            let (exact_misses, _) =
                exact_member_scan_misses(&reader, dim, queries, &ks, seed + 1_000).await;
            eprintln!(
                "CENSUS seed {seed}: default {misses}/{searches} exact {exact_misses}/{searches}"
            );
            default_total += misses;
            exact_total += exact_misses;
            searches_total += searches;
        }
        eprintln!("CENSUS total default {default_total} exact {exact_total} of {searches_total}");
    }

    /// The member scan is the exact top-`k` of its members even when its
    /// bound set exceeds the wave budget: members that are near-duplicates
    /// of one point (estimate errors far above their score gaps) are all
    /// re-ranked, as the two-wave pass re-ranks them, never cut.
    #[tokio::test]
    async fn a_member_scan_is_never_cut_by_the_wave_budget() {
        let mut rng = ChaCha8Rng::seed_from_u64(59);
        let dim = 32;
        let centre = normalized(gaussian(&mut rng, dim));
        let rows: Vec<([u8; 16], Vec<f32>)> = (0..3_000u32)
            .map(|ordinal| {
                let noise = gaussian(&mut rng, dim);
                let vector = centre
                    .iter()
                    .zip(noise)
                    .map(|(c, n)| c + n * 0.05)
                    .collect();
                (id(ordinal), normalized(vector))
            })
            .collect();
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let member = |id: &[u8; 16]| row_of(id).is_multiple_of(2);
        let k = 10;
        for (_, query) in rows.iter().step_by(701) {
            let truth = exact_top(&reader, query, k, member).await;
            let run = |waves: bool| {
                let reader = &reader;
                async move {
                    super::super::RERANK_WAVES_OVERRIDE.with(|cell| cell.set(Some(waves)));
                    RERANK_BUDGET.with(|cell| cell.set(Some(k + 4)));
                    let result = reader
                        .search_members(query, k, 8, &member)
                        .await
                        .unwrap()
                        .unwrap();
                    RERANK_BUDGET.with(|cell| cell.set(None));
                    super::super::RERANK_WAVES_OVERRIDE.with(|cell| cell.set(None));
                    result
                }
            };
            let waves = run(true).await;
            let two_waves = run(false).await;
            assert!(
                waves.reranked_rows > k + 4,
                "the bound set is wider than the budget: {}",
                waves.reranked_rows
            );
            let ids = |hits: &[([u8; 16], f32)]| hits.iter().map(|(id, _)| *id).collect::<Vec<_>>();
            assert_eq!(ids(&waves.hits), ids(&two_waves.hits));
            assert_eq!(waves.hits.len(), truth.len());
            for ((_, got), (_, want)) in waves.hits.iter().zip(&truth) {
                assert!((got - want).abs() < 1e-6, "{got} vs exact {want}");
            }
        }
    }

    /// The int8 path's exact pool is `k * rerank_factor` for small `k` and a
    /// bounded margin for a large one; disabled it is 3.5.4's.
    #[test]
    fn the_int8_rerank_pool_is_sized_by_k() {
        use super::super::int8_rerank_pool;
        assert_eq!(int8_rerank_pool(10, 8, true), 80);
        assert_eq!(int8_rerank_pool(64, 8, true), 512);
        assert_eq!(int8_rerank_pool(100, 8, true), 548);
        assert_eq!(int8_rerank_pool(1000, 8, true), 2000);
        assert_eq!(int8_rerank_pool(5000, 8, true), 10_000);
        assert_eq!(int8_rerank_pool(5000, 8, false), 40_000);
        assert_eq!(int8_rerank_pool(7, 1, true), 7);
    }

    /// A member probe told to read every page is the exact top-`k` of the
    /// members, at any member density.
    #[tokio::test]
    async fn member_probe_matches_exact_when_exhaustive() {
        let rows = clustered(4_000, 48, 16, 47);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        for permille in [1u32, 10, 80, 500] {
            let member =
                move |id: &[u8; 16]| (row_of(id).wrapping_mul(2_654_435_761) % 1000) < permille;
            for (_, query) in rows.iter().step_by(797) {
                let truth = exact_top(&reader, query, 10, member).await;
                let probed = reader
                    .search_members_probed(query, 10, all_pages(&reader, 8), &[], &member)
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(probed.probed_pages, reader.page_count());
                let ids: Vec<_> = probed.hits.iter().map(|(id, _)| *id).collect();
                let want: Vec<_> = truth.iter().map(|(id, _)| *id).collect();
                assert_eq!(ids, want, "{permille} permille");
                for ((_, a), (_, b)) in probed.hits.iter().zip(&truth) {
                    assert!((a - b).abs() < 1e-5);
                }
            }
        }
    }

    /// A partial member probe widens past its first pages until it holds a
    /// full re-rank pool of members, so members far from the query (one
    /// remote cluster, the anti-correlated case) are still found, and
    /// members spread like the corpus are found from the nearest pages.
    /// It claims completeness only when it ended on every page.
    #[tokio::test]
    async fn member_probe_partial_recall_correlated_and_anticorrelated() {
        let dim = 48;
        let clusters = 16;
        let rows = clustered(8_000, dim, clusters, 53);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let pages = reader.page_count();
        let options = VectorV5SearchOptions {
            nprobe: (pages / 16).max(1),
            max_nprobe: pages,
            rerank_factor: 8,
            ..VectorV5SearchOptions::default()
        };
        // Spread: one row in eight. Remote: the rows nearest one far query.
        let spread = |id: &[u8; 16]| row_of(id) % 8 == 3;
        let far = rows[4_001].1.clone();
        let remote_truth = exact_top(&reader, &far, 400, |_| true).await;
        let remote: HashSet<[u8; 16]> = remote_truth.iter().map(|(id, _)| *id).collect();
        let in_remote = |id: &[u8; 16]| remote.contains(id);
        let mut found = [0usize; 2];
        let mut wanted = [0usize; 2];
        let mut widened = false;
        for (_, query) in rows.iter().step_by(613) {
            for (set, (name, admit)) in [
                (
                    "spread",
                    &spread as &(dyn Fn(&[u8; 16]) -> bool + Send + Sync),
                ),
                ("remote", &in_remote),
            ]
            .into_iter()
            .enumerate()
            {
                let truth = exact_top(&reader, query, 10, admit).await;
                let result = reader
                    .search_members_probed(query, 10, options, &[], admit)
                    .await
                    .unwrap()
                    .unwrap();
                assert!(result.hits.iter().all(|(id, _)| admit(id)), "{name}");
                assert!(result.probed_pages >= options.nprobe);
                widened |= result.probed_pages > options.nprobe;
                if result.probed_pages < pages {
                    assert!(
                        result.eligible_rows_seen >= 80,
                        "{name}: widened too little"
                    );
                }
                let ids: HashSet<[u8; 16]> = truth.iter().map(|(id, _)| *id).collect();
                found[set] += result
                    .hits
                    .iter()
                    .filter(|(id, _)| ids.contains(id))
                    .count();
                wanted[set] += truth.len();
            }
        }
        assert!(widened, "a sparse member set widens the probe");
        for (set, name) in ["spread", "remote"].into_iter().enumerate() {
            let recall = found[set] as f64 / wanted[set] as f64;
            assert!(recall >= 0.98, "{name} member probe recall {recall}");
        }
    }

    /// A dense member probe (the default) searches a selective member set
    /// as densely as an unfiltered probe searches the corpus: it sees at
    /// least as many members as the unfiltered first probe covers rows (or
    /// ends on every page), and finds at least what the rc1 stop rule found.
    #[tokio::test]
    async fn dense_member_probe_sees_an_unfiltered_width_of_members() {
        let rows = clustered(8_000, 48, 16, 61);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let pages = reader.page_count();
        let options = VectorV5SearchOptions {
            nprobe: (pages / 16).max(1),
            max_nprobe: pages,
            rerank_factor: 8,
            ..VectorV5SearchOptions::default()
        };
        // One row in twenty: a selective, spread filter.
        let member = |id: &[u8; 16]| row_of(id) % 20 == 7;
        let (mut dense_found, mut rc1_found, mut wanted) = (0usize, 0usize, 0usize);
        for (_, query) in rows.iter().step_by(397) {
            let truth: HashSet<[u8; 16]> = exact_top(&reader, query, 10, member)
                .await
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let run = |dense: bool| {
                let reader = &reader;
                async move {
                    super::super::MEMBER_PROBE_DENSE_OVERRIDE.with(|cell| cell.set(Some(dense)));
                    let result = reader
                        .search_members_probed(query, 10, options, &[], &member)
                        .await
                        .unwrap()
                        .unwrap();
                    super::super::MEMBER_PROBE_DENSE_OVERRIDE.with(|cell| cell.set(None));
                    result
                }
            };
            let dense = run(true).await;
            let rc1 = run(false).await;
            let first_rows = reader.probed_rows(
                &reader.rank_leaf_pages(query).unwrap(),
                reader.probe_extent(&reader.rank_leaf_pages(query).unwrap(), options.nprobe, 0),
            );
            assert!(
                dense.probed_pages == pages || dense.eligible_rows_seen >= first_rows,
                "{} members seen, {first_rows} wanted",
                dense.eligible_rows_seen
            );
            assert!(dense.eligible_rows_seen >= rc1.eligible_rows_seen);
            let count =
                |hits: &[([u8; 16], f32)]| hits.iter().filter(|(id, _)| truth.contains(id)).count();
            dense_found += count(&dense.hits);
            rc1_found += count(&rc1.hits);
            wanted += truth.len();
        }
        assert!(dense_found >= rc1_found, "{dense_found} vs {rc1_found}");
        assert_eq!(dense_found, wanted, "dense member probe recall");
    }

    /// Native groups and a member predicate apply together: the result is
    /// the exact top-`k` of their intersection.
    #[tokio::test]
    async fn member_probe_with_native_groups_and_members() {
        let rows = clustered(3_000, 32, 8, 59);
        let (odd, even): (Vec<u32>, Vec<u32>) = (0..rows.len() as u32).partition(|o| o % 2 == 1);
        let mut postings = VectorFilterPostings::new();
        postings.insert(
            "flag".to_string(),
            BTreeMap::from([
                ("b:1".to_string(), VectorFilterPosting::Sparse(odd)),
                ("b:0".to_string(), VectorFilterPosting::Sparse(even)),
            ]),
        );
        let body = build(VectorMetric::Cosine, &rows, true, postings);
        let reader = open(&body).await;
        let groups = vec![("flag".to_string(), vec![Value::Bool(true)])];
        assert!(reader.supports_filter_groups(&groups));
        assert!(!reader.supports_filter_groups(&[("other".to_string(), vec![Value::Bool(true)])]));
        assert!(!reader.supports_filter_groups(&[("flag".to_string(), vec![Value::I64(1)])]));
        let member = |id: &[u8; 16]| row_of(id).is_multiple_of(3);
        for (_, query) in rows.iter().step_by(541) {
            // Odd rows of the flag; ordinals equal row numbers here.
            let truth = exact_top(&reader, query, 10, |id| member(id) && row_of(id) % 2 == 1).await;
            for result in [
                reader
                    .search_members_probed(query, 10, all_pages(&reader, 8), &groups, &member)
                    .await
                    .unwrap()
                    .unwrap(),
                reader
                    .search_members_grouped(query, 10, 8, &groups, &member)
                    .await
                    .unwrap()
                    .unwrap(),
            ] {
                assert_eq!(result.applied_filter_groups, 1);
                let ids: Vec<_> = result.hits.iter().map(|(id, _)| *id).collect();
                let want: Vec<_> = truth.iter().map(|(id, _)| *id).collect();
                assert_eq!(ids, want);
            }
        }
    }

    /// The probe covers at least `min_probe_rows` rows however small the
    /// leaves are, and covers more rows as that grows; filtered widening
    /// may reach `max_probe_rows`.
    #[tokio::test]
    async fn probe_rows_are_monotone_and_cover_small_leaves() {
        let rows = clustered(6_000, 16, 12, 61);
        let small_leaves = build_body_v5_with_filter_postings(
            &descriptor(VectorMetric::Cosine, 16),
            rows.clone(),
            VectorFilterPostings::new(),
            VectorV5BuildOptions {
                target_rows_per_page: 8,
                branch_factor: 4,
                compression_level: 1,
            },
        )
        .unwrap()
        .unwrap()
        .0;
        let reader = open(&small_leaves).await;
        assert!(reader.page_count() >= 600);
        let query = &rows[11].1;
        let mut last = 0usize;
        for min_rows in [0usize, 64, 512, 2_048, 4_096, 6_000] {
            let options = VectorV5SearchOptions {
                nprobe: 4,
                max_nprobe: 4,
                rerank_factor: 8,
                min_probe_rows: min_rows,
                max_probe_rows: min_rows,
                step_rows: 0,
                max_initial_nprobe: 0,
            };
            let result = reader
                .search_filter_groups(query, 10, options, &[])
                .await
                .unwrap();
            assert!(result.eligible_rows_seen >= min_rows.min(rows.len()));
            assert!(result.eligible_rows_seen >= last, "probed rows only grow");
            last = result.eligible_rows_seen;
            let int8 = reader
                .search_filter_groups_int8(query, 10, options, &[])
                .await
                .unwrap();
            assert_eq!(int8.eligible_rows_seen, result.eligible_rows_seen);
        }
        // The row budget finds what a page budget of tiny leaves misses.
        let page_only = VectorV5SearchOptions {
            nprobe: 8,
            max_nprobe: 8,
            rerank_factor: 8,
            ..VectorV5SearchOptions::default()
        };
        let by_rows = VectorV5SearchOptions {
            min_probe_rows: 2_048,
            max_probe_rows: 2_048,
            ..page_only
        };
        let (mut pages_found, mut rows_found, mut wanted) = (0usize, 0usize, 0usize);
        for (_, query) in rows.iter().step_by(397) {
            let truth: HashSet<[u8; 16]> = exact_top(&reader, query, 10, |_| true)
                .await
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let count = |hits: Vec<([u8; 16], f32)>| {
                hits.iter().filter(|(id, _)| truth.contains(id)).count()
            };
            pages_found += count(
                reader
                    .search_filter_groups(query, 10, page_only, &[])
                    .await
                    .unwrap()
                    .hits,
            );
            rows_found += count(
                reader
                    .search_filter_groups(query, 10, by_rows, &[])
                    .await
                    .unwrap()
                    .hits,
            );
            wanted += 10;
        }
        assert!(
            rows_found >= pages_found,
            "rows {rows_found} vs pages {pages_found}"
        );
        assert!(rows_found as f64 / wanted as f64 >= 0.9);
    }

    /// The engine policy widens the row budget with `ef` over its whole
    /// range (3.5.4's page budget sat on its floor up to `ef = 512`).
    #[tokio::test]
    async fn the_engine_ef_dial_widens_the_probe() {
        let rows = clustered(40_000, 8, 32, 67);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        // Off by default: the page budget alone (3.5.5), here against 3.7's
        // page floor (the opt-in row floor has its own test).
        super::super::PROBE_FLOOR_OVERRIDE
            .with(|cell| cell.set(Some(super::super::ProbeFloor::Pages)));
        assert_eq!(
            VectorV5SearchOptions::engine(&reader, 400).min_probe_rows,
            0
        );
        super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(None));
        super::super::PROBE_ROWS_OVERRIDE.with(|cell| cell.set(Some(true)));
        let at = |ef| VectorV5SearchOptions::engine(&reader, ef);
        assert_eq!(at(64).nprobe, at(400).nprobe.min(at(64).nprobe));
        assert!(at(400).min_probe_rows > at(64).min_probe_rows);
        let mut last = 0;
        for ef in [16usize, 64, 65, 128, 400, 512, 2_000] {
            let options = at(ef);
            assert!(options.min_probe_rows >= last);
            assert!(options.max_probe_rows >= options.min_probe_rows);
            assert!(options.min_probe_rows <= rows.len());
            last = options.min_probe_rows;
        }
        let narrow = reader
            .search_filter_groups(&rows[3].1, 10, at(64), &[])
            .await
            .unwrap();
        let wide = reader
            .search_filter_groups(&rows[3].1, 10, at(400), &[])
            .await
            .unwrap();
        assert!(wide.eligible_rows_seen > narrow.eligible_rows_seen);
        super::super::PROBE_ROWS_OVERRIDE.with(|cell| cell.set(None));
    }

    /// `NAMIDB_VECTOR_MIN_NPROBE` replaces the page floor: below it `ef`
    /// sets the width (fewer rows probed), unset it is the 128-page floor.
    #[tokio::test]
    async fn the_page_floor_setting_lets_ef_narrow_the_probe() {
        let rows = clustered(40_000, 8, 32, 71);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let pages = reader.page_count();
        assert!(pages > 16, "{pages} pages");
        // Against 3.7's page floor (the opt-in row floor yields to
        // `NAMIDB_VECTOR_MIN_NPROBE` too, checked below).
        super::super::PROBE_FLOOR_OVERRIDE
            .with(|cell| cell.set(Some(super::super::ProbeFloor::Pages)));
        let default = VectorV5SearchOptions::engine(&reader, 64);
        assert_eq!(default.nprobe, 128.min(pages));
        super::super::MIN_NPROBE_OVERRIDE.with(|cell| cell.set(Some(1)));
        let narrow = VectorV5SearchOptions::engine(&reader, 64);
        assert_eq!(narrow.nprobe, 16);
        assert!(narrow.nprobe < default.nprobe);
        assert_eq!(VectorV5SearchOptions::engine(&reader, 8).nprobe, 2);
        assert_eq!(
            VectorV5SearchOptions::engine(&reader, 4_000).nprobe,
            1_000.min(pages)
        );
        let wide = reader
            .search_filter_groups(&rows[3].1, 10, default, &[])
            .await
            .unwrap();
        let few = reader
            .search_filter_groups(&rows[3].1, 10, narrow, &[])
            .await
            .unwrap();
        assert!(few.eligible_rows_seen < wide.eligible_rows_seen);
        assert_eq!(few.hits.len(), 10);
        super::super::MIN_NPROBE_OVERRIDE.with(|cell| cell.set(None));
        assert_eq!(
            VectorV5SearchOptions::engine(&reader, 64).nprobe,
            128.min(pages)
        );
        super::super::PROBE_FLOOR_OVERRIDE
            .with(|cell| cell.set(Some(super::super::ProbeFloor::Fast)));
        super::super::MIN_NPROBE_OVERRIDE.with(|cell| cell.set(Some(1)));
        let min_nprobe = VectorV5SearchOptions::engine(&reader, 64);
        assert_eq!((min_nprobe.nprobe, min_nprobe.min_probe_rows), (16, 0));
        super::super::MIN_NPROBE_OVERRIDE.with(|cell| cell.set(None));
        super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(None));
    }

    /// Adaptive termination: off (`step_rows = 0`) it is the fixed probe;
    /// on, it never probes less, never past `max_probe_rows`, keeps the
    /// results independent of the I/O batch size, and helps a query whose
    /// neighbours are spread over many leaves (the corpus mean direction).
    #[tokio::test]
    async fn adaptive_probe_extends_only_while_leaves_contribute() {
        let rows = clustered(20_000, 32, 40, 71);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let fixed = VectorV5SearchOptions {
            nprobe: 4,
            max_nprobe: 4,
            rerank_factor: 8,
            min_probe_rows: 1_024,
            max_probe_rows: 12_000,
            step_rows: 0,
            max_initial_nprobe: 0,
        };
        let adaptive = VectorV5SearchOptions {
            step_rows: 1_024,
            ..fixed
        };
        // The mean direction: an out-of-distribution query for clusters.
        let mut mean = vec![0f32; 32];
        for (_, row) in &rows {
            for (sum, value) in mean.iter_mut().zip(row) {
                *sum += value;
            }
        }
        let mut queries = vec![mean];
        queries.extend(rows.iter().step_by(4_999).map(|(_, row)| row.clone()));
        let (mut fixed_found, mut adaptive_found, mut wanted) = (0usize, 0usize, 0usize);
        for query in &queries {
            let truth: HashSet<[u8; 16]> = exact_top(&reader, query, 20, |_| true)
                .await
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let a = reader
                .search_filter_groups(query, 20, fixed, &[])
                .await
                .unwrap();
            let b = reader
                .search_filter_groups(query, 20, adaptive, &[])
                .await
                .unwrap();
            assert!(b.eligible_rows_seen >= a.eligible_rows_seen);
            let widest = reader.probe_extent(
                &reader.rank_leaf_pages(query).unwrap(),
                0,
                adaptive.max_probe_rows,
            );
            assert!(b.probed_pages <= widest.max(a.probed_pages));
            for share in [Some(0), None] {
                PLANNING_BUDGET.with(|cell| cell.set(share));
                let again = reader
                    .search_filter_groups(query, 20, adaptive, &[])
                    .await
                    .unwrap();
                PLANNING_BUDGET.with(|cell| cell.set(None));
                assert_eq!(again.hits, b.hits);
                assert_eq!(again.probed_pages, b.probed_pages);
            }
            let count =
                |hits: &[([u8; 16], f32)]| hits.iter().filter(|(id, _)| truth.contains(id)).count();
            fixed_found += count(&a.hits);
            adaptive_found += count(&b.hits);
            wanted += truth.len();
        }
        assert!(
            adaptive_found >= fixed_found,
            "{adaptive_found} < {fixed_found}"
        );
        assert!(adaptive_found as f64 / wanted as f64 >= 0.95);
        assert_eq!(super::super::adaptive_step_need(10), 1);
        assert_eq!(super::super::adaptive_step_need(5_000), 50);
    }

    /// 3.8: the smaller first waves (`half`: `4k` for `k >= 32`, 3.7's `8k`
    /// below; `bound`: `max(2k, k + 16)`, both plus every candidate whose
    /// upper bound reaches the `k`-th best estimate) re-rank no more rows
    /// than 3.7's first wave, return exact scores, and keep recall against
    /// the exact top-`k` within what the probabilistic code bound gives up.
    /// Both are opt-in: `legacy` (3.7's first wave) is the default (3.8 fix
    /// round f6: `half`, the S10 default, missed neighbours 3.7.0 returns).
    #[tokio::test]
    async fn smaller_first_waves_rerank_fewer_rows_and_legacy_is_the_default() {
        use super::super::RerankFirstWave;
        assert_eq!(super::super::rerank_first_wave(), RerankFirstWave::Legacy);
        let members = clustered(12_000, 32, 24, 41);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let options = all_pages(&reader, 8);
        for k in [1usize, 10, 50, 100] {
            let (mut wanted, mut found_old, mut rows_old) = (0usize, 0usize, 0usize);
            let (mut found, mut rows) = ([0usize; 2], [0usize; 2]);
            for (_, query) in members.iter().step_by(1_499) {
                let run = |mode: RerankFirstWave| {
                    let reader = &reader;
                    async move {
                        super::super::RERANK_FIRST_OVERRIDE.with(|cell| cell.set(Some(mode)));
                        let result = reader
                            .search_filter_groups(query, k, options, &[])
                            .await
                            .unwrap();
                        super::super::RERANK_FIRST_OVERRIDE.with(|cell| cell.set(None));
                        result
                    }
                };
                let truth: HashSet<[u8; 16]> = exact_top(&reader, query, k, |_| true)
                    .await
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect();
                let scores: std::collections::HashMap<[u8; 16], f32> =
                    exact_top(&reader, query, members.len(), |_| true)
                        .await
                        .into_iter()
                        .collect();
                let count = |hits: &[([u8; 16], f32)]| {
                    hits.iter().filter(|(id, _)| truth.contains(id)).count()
                };
                let old = run(RerankFirstWave::Legacy).await;
                found_old += count(&old.hits);
                rows_old += old.reranked_rows;
                wanted += k;
                for (slot, mode) in [RerankFirstWave::Half, RerankFirstWave::Bound]
                    .into_iter()
                    .enumerate()
                {
                    let new = run(mode).await;
                    assert_eq!(new.hits.len(), k, "k={k} {mode:?}");
                    assert!(new.hits.windows(2).all(|pair| pair[0].1 >= pair[1].1));
                    for (id, score) in &new.hits {
                        assert!((scores[id] - score).abs() < 1e-5);
                    }
                    if mode == RerankFirstWave::Half && k < RERANK_HALF_FIRST_WAVE_MIN_K {
                        assert_eq!(new.hits, old.hits, "k={k}: 3.7's first wave");
                        assert_eq!(new.reranked_rows, old.reranked_rows, "k={k}");
                    }
                    found[slot] += count(&new.hits);
                    rows[slot] += new.reranked_rows;
                }
            }
            let recall_old = found_old as f64 / wanted as f64;
            for (slot, mode) in ["half", "bound"].into_iter().enumerate() {
                let recall = found[slot] as f64 / wanted as f64;
                assert!(
                    recall + 0.01 >= recall_old && recall >= 0.98,
                    "k={k} {mode}: recall {recall} (3.7 first wave {recall_old})"
                );
                assert!(
                    rows[slot] <= rows_old,
                    "k={k} {mode}: re-ranked {} rows, 3.7 first wave {rows_old}",
                    rows[slot]
                );
            }
            if k >= RERANK_HALF_FIRST_WAVE_MIN_K {
                assert!(
                    rows[0] < rows_old && rows[1] < rows[0],
                    "k={k}: {rows:?} vs {rows_old}"
                );
            }
        }
    }

    /// By default every `ef` below 64 probes 3.7's floor (what `ef = 64`
    /// probes); with the opt-in `NAMIDB_VECTOR_EF_NARROWS_PROBE=1` an `ef`
    /// below 64 narrows the probe floor in proportion; at 64 and above the width is 3.7's (the floor up to
    /// `ef = 512`, `ef / 4` pages beyond), so a large `k` never probes wider
    /// than it did. A row floor replaces the page floor when set.
    #[tokio::test]
    async fn the_ef_dial_narrows_below_64_and_keeps_the_3_7_width_above() {
        let rows = clustered(40_000, 8, 32, 73);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let pages = reader.page_count();
        assert!(pages > 300, "{pages} pages");
        // 3.7's page floor (`NAMIDB_VECTOR_PROBE_FLOOR_ROWS=pages`, the
        // default); the opt-in row floor has its own test.
        super::super::PROBE_FLOOR_OVERRIDE
            .with(|cell| cell.set(Some(super::super::ProbeFloor::Pages)));
        let at = |ef| VectorV5SearchOptions::engine(&reader, ef);
        // 3.7's width at ef >= 64: max(ef / 4, 128) pages.
        for ef in [64usize, 100, 400, 512, 513, 1_000, 4_000] {
            assert_eq!(at(ef).nprobe, ef.div_ceil(4).max(128).min(pages), "ef={ef}");
            assert_eq!(at(ef).min_probe_rows, 0, "ef={ef}");
        }
        // By default an ef below 64 probes what ef 64 probes (3.7's floor),
        // for every k.
        for k in [1usize, 10, 31, 50, 100] {
            for ef in [1usize, 8, 16, 32, 63] {
                let at_k = |ef| VectorV5SearchOptions::engine_for_k(&reader, k, ef);
                assert_eq!(at_k(ef), at_k(64), "default k={k} ef={ef}");
            }
        }
        // Opt-in (`NAMIDB_VECTOR_EF_NARROWS_PROBE=1`): below 64 the floor
        // scales with ef.
        super::super::EF_NARROWS_OVERRIDE.with(|cell| cell.set(Some(true)));
        assert_eq!(at(32).nprobe, 64);
        assert_eq!(at(16).nprobe, 32);
        assert_eq!(at(8).nprobe, 16);
        assert_eq!(at(1).nprobe, 2);
        let mut last = usize::MAX;
        let query = &rows[5].1;
        for ef in [64usize, 32, 16, 8] {
            let result = reader
                .search_filter_groups(query, 8.min(ef), at(ef), &[])
                .await
                .unwrap();
            assert_eq!(result.hits.len(), 8.min(ef));
            assert!(
                result.eligible_rows_seen < last,
                "ef={ef} probes fewer rows"
            );
            last = result.eligible_rows_seen;
        }
        // A row floor: ef / 4 pages and at least that many rows.
        super::super::PROBE_FLOOR_OVERRIDE
            .with(|cell| cell.set(Some(super::super::ProbeFloor::Rows(4_096))));
        let options = at(64);
        assert_eq!(options.nprobe, 16);
        assert_eq!(options.min_probe_rows, 4_096);
        assert_eq!(options.max_probe_rows, 4_096 * 8);
        assert_eq!(at(16).min_probe_rows, 1_024);
        assert_eq!(at(2_000).nprobe, 500);
        let floored = reader
            .search_filter_groups(query, 10, options, &[])
            .await
            .unwrap();
        assert!(floored.eligible_rows_seen >= 4_096);
        assert_eq!(floored.hits.len(), 10);
        super::super::PROBE_FLOOR_OVERRIDE
            .with(|cell| cell.set(Some(super::super::ProbeFloor::Pages)));
        assert_eq!(at(64).nprobe, 128);
        super::super::EF_NARROWS_OVERRIDE.with(|cell| cell.set(Some(false)));
        assert_eq!(at(16), at(64), "narrowing only with the opt-in");
        super::super::EF_NARROWS_OVERRIDE.with(|cell| cell.set(None));
        super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(None));
    }

    /// 3.8 S10: the leaf ranking from the precomputed leaf table returns
    /// exactly 3.7's order for every metric, with and without the RaBitQ
    /// section, for zero and mismatched-length queries too.
    #[tokio::test]
    async fn leaf_ranking_from_the_leaf_table_matches_the_3_7_ranking() {
        let rows = clustered(6_000, 24, 20, 83);
        for metric in [
            VectorMetric::Cosine,
            VectorMetric::Dot,
            VectorMetric::Euclidean,
        ] {
            for with_section in [true, false] {
                let body = build(metric, &rows, with_section, VectorFilterPostings::new());
                let reader = open(&body).await;
                let mut queries: Vec<Vec<f32>> = rows
                    .iter()
                    .step_by(397)
                    .map(|(_, row)| row.clone())
                    .collect();
                queries.push(vec![0.0; 24]);
                queries.push(rows[5].1[..16].to_vec());
                let mut longer = rows[9].1.clone();
                longer.extend([0.5, -0.25]);
                queries.push(longer);
                for query in &queries {
                    assert_eq!(
                        reader.rank_leaf_pages(query).unwrap(),
                        reader.rank_leaf_pages_reference(query).unwrap(),
                        "{metric:?} section={with_section} len={}",
                        query.len()
                    );
                }
            }
        }
    }

    /// Review rS10-2: from `k = 32` the opt-in row floor (`fast`) keeps
    /// 3.7's page width (the S10 row floor cut recall@k under 0.955 at
    /// 32 <= k < 92 on the Cohere set); below it the row floor applies, as
    /// `engine` gives.
    #[tokio::test]
    async fn a_search_for_32_or_more_neighbours_keeps_the_3_7_width() {
        use super::super::ProbeFloor;
        let rows = clustered(60_000, 8, 32, 83);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let pages = reader.page_count();
        assert!(pages > 300, "{pages} pages");
        let for_k = |k: usize, ef: usize| VectorV5SearchOptions::engine_for_k(&reader, k, ef);
        super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(Some(ProbeFloor::Pages)));
        let pages_at = |ef: usize| VectorV5SearchOptions::engine(&reader, ef);
        let (p64, p100, p400) = (pages_at(64), pages_at(100), pages_at(400));
        super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(Some(ProbeFloor::Fast)));
        for (k, ef) in [(1usize, 64usize), (10, 64), (31, 64), (20, 100)] {
            let options = for_k(k, ef);
            assert_eq!(options, VectorV5SearchOptions::engine(&reader, ef), "k={k}");
            assert!(options.min_probe_rows > 0, "k={k}: row floor");
        }
        for (k, ef, pages_option) in [
            (32usize, 64usize, p64),
            (50, 64, p64),
            (64, 64, p64),
            (100, 100, p100),
            (400, 400, p400),
        ] {
            let options = for_k(k, ef);
            assert_eq!(options, pages_option, "k={k} ef={ef}: 3.7's page width");
            assert_eq!(options.min_probe_rows, 0, "k={k}");
            assert_eq!(options.nprobe, ef.div_ceil(4).max(128).min(pages), "k={k}");
        }
        // The answers at k = 50 are those of the page floor.
        let query = &rows[23].1;
        let new = reader
            .search_filter_groups(query, 50, for_k(50, 64), &[])
            .await
            .unwrap();
        let old = reader
            .search_filter_groups(query, 50, p64, &[])
            .await
            .unwrap();
        assert_eq!(new.hits, old.hits);
        assert_eq!(new.probed_pages, old.probed_pages);
        super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(None));
    }

    /// 3.8 fix round f6: by default every `k` probes 3.7's page width and
    /// re-ranks 3.7's first wave (the S10 row floor and the `half` wave
    /// answered less accurately than 3.7.0 and are opt-in), so a default
    /// search answers exactly what the 3.7 settings answer.
    #[tokio::test]
    async fn the_default_probe_and_first_wave_are_3_7s_at_every_k() {
        use super::super::{ProbeFloor, RerankFirstWave};
        assert_eq!(super::super::probe_floor_setting(), ProbeFloor::Pages);
        assert_eq!(super::super::rerank_first_wave(), RerankFirstWave::Legacy);
        let rows = clustered(60_000, 8, 32, 89);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let pages = reader.page_count();
        assert!(pages > 300, "{pages} pages");
        let query = &rows[31].1;
        for k in [1usize, 5, 10, 20, 31, 32, 50, 100] {
            for ef in [64usize, 100] {
                let options = VectorV5SearchOptions::engine_for_k(&reader, k, ef);
                assert_eq!(options.nprobe, ef.div_ceil(4).max(128).min(pages), "k={k}");
                assert_eq!(
                    (options.min_probe_rows, options.max_initial_nprobe),
                    (0, 0),
                    "k={k} ef={ef}: no row floor"
                );
            }
            let default = reader
                .search_filter_groups(
                    query,
                    k,
                    VectorV5SearchOptions::engine_for_k(&reader, k, 64),
                    &[],
                )
                .await
                .unwrap();
            super::super::RERANK_FIRST_OVERRIDE
                .with(|cell| cell.set(Some(RerankFirstWave::Legacy)));
            super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(Some(ProbeFloor::Pages)));
            let pinned = reader
                .search_filter_groups(
                    query,
                    k,
                    VectorV5SearchOptions::engine_for_k(&reader, k, 64),
                    &[],
                )
                .await
                .unwrap();
            super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(None));
            super::super::RERANK_FIRST_OVERRIDE.with(|cell| cell.set(None));
            assert_eq!(default.hits, pinned.hits, "k={k}");
            assert_eq!(default.reranked_rows, pinned.reranked_rows, "k={k}");
            assert_eq!(default.probed_pages, pinned.probed_pages, "k={k}");
        }
    }

    /// 3.8 S10, opt-in since the f6 fix round (`fast`): a row floor of 28k
    /// rows at `ef = 64`, scaled with `ef`, capped at 3.7's page width, with
    /// 3.7's filtered widening budget. It never probes wider than 3.7 and
    /// covers at least the floor (or the cap) rows.
    #[tokio::test]
    async fn the_fast_row_floor_scales_with_ef_and_never_passes_the_3_7_width() {
        use super::super::ProbeFloor;
        super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(Some(ProbeFloor::Fast)));
        let rows = clustered(60_000, 8, 32, 79);
        let body = build(
            VectorMetric::Cosine,
            &rows,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let pages = reader.page_count();
        assert!(pages > 300, "{pages} pages");
        let at = |ef| VectorV5SearchOptions::engine(&reader, ef);
        let o = at(64);
        assert_eq!(o.nprobe, 16);
        assert_eq!(o.min_probe_rows, 28_000);
        assert_eq!(o.max_initial_nprobe, 128.min(pages));
        assert_eq!(o.max_nprobe, (128 * 8).min(pages));
        assert_eq!(o.max_probe_rows, 0);
        assert_eq!(at(16).min_probe_rows, 7_000);
        // The page cap of an `ef` below 64 is 3.7's width by default and
        // narrows with `ef` only under `NAMIDB_VECTOR_EF_NARROWS_PROBE`.
        super::super::EF_NARROWS_OVERRIDE.with(|cell| cell.set(Some(false)));
        assert_eq!(at(16).max_initial_nprobe, 128.min(pages));
        assert_eq!(at(16).min_probe_rows, 7_000);
        super::super::EF_NARROWS_OVERRIDE.with(|cell| cell.set(Some(true)));
        assert_eq!(at(16).max_initial_nprobe, 32);
        assert_eq!(at(16).min_probe_rows, 7_000);
        super::super::EF_NARROWS_OVERRIDE.with(|cell| cell.set(None));
        assert_eq!(at(100).min_probe_rows, 43_750);
        assert_eq!(at(100).max_initial_nprobe, 128.min(pages));
        assert_eq!(at(4_000).nprobe, 1_000.min(pages));
        assert_eq!(at(4_000).min_probe_rows, 60_000);
        let query = &rows[17].1;
        for ef in [16usize, 64, 100, 400] {
            let k = 10.min(ef);
            let new = reader
                .search_filter_groups(query, k, at(ef), &[])
                .await
                .unwrap();
            super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(Some(ProbeFloor::Pages)));
            let old = reader
                .search_filter_groups(query, k, at(ef), &[])
                .await
                .unwrap();
            super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(Some(ProbeFloor::Fast)));
            assert_eq!(new.hits.len(), k, "ef={ef}");
            assert!(new.probed_pages <= old.probed_pages, "ef={ef}");
            assert!(new.eligible_rows_seen <= old.eligible_rows_seen, "ef={ef}");
            assert!(
                new.eligible_rows_seen >= at(ef).min_probe_rows.min(old.eligible_rows_seen),
                "ef={ef}: {} rows seen",
                new.eligible_rows_seen
            );
        }
        // The int8-only base keeps the page floor.
        let plain = build(
            VectorMetric::Cosine,
            &rows[..20_000],
            false,
            VectorFilterPostings::new(),
        );
        let plain = open(&plain).await;
        assert!(!plain.has_rabitq());
        assert_eq!(VectorV5SearchOptions::engine(&plain, 64).min_probe_rows, 0);
        assert_eq!(
            VectorV5SearchOptions::engine(&plain, 64).max_initial_nprobe,
            0
        );
        super::super::PROBE_FLOOR_OVERRIDE.with(|cell| cell.set(None));
        // The setting parses `pages`, `fast`, `0` and numbers; unset is
        // `pages`.
        assert_eq!(super::super::parse_probe_floor(None), ProbeFloor::Pages);
        assert_eq!(super::super::parse_probe_floor(Some("")), ProbeFloor::Pages);
        assert_eq!(
            super::super::parse_probe_floor(Some(" Fast ")),
            ProbeFloor::Fast
        );
        assert_eq!(
            super::super::parse_probe_floor(Some("pages")),
            ProbeFloor::Pages
        );
        assert_eq!(
            super::super::parse_probe_floor(Some("0")),
            ProbeFloor::Pages
        );
        assert_eq!(
            super::super::parse_probe_floor(Some(" 9000 ")),
            ProbeFloor::Rows(9_000)
        );
        assert_eq!(
            super::super::parse_probe_floor(Some("wide")),
            ProbeFloor::Pages
        );
    }

    #[test]
    fn rerank_first_setting_parses_without_case_or_padding() {
        use super::super::{parse_rerank_first, RerankFirstWave};
        assert_eq!(parse_rerank_first(None), RerankFirstWave::Legacy);
        assert_eq!(parse_rerank_first(Some("")), RerankFirstWave::Legacy);
        assert_eq!(parse_rerank_first(Some("  ")), RerankFirstWave::Legacy);
        for legacy in ["legacy", "Legacy", " LEGACY\n", "3.7", "OFF"] {
            assert_eq!(
                parse_rerank_first(Some(legacy)),
                RerankFirstWave::Legacy,
                "{legacy:?}"
            );
        }
        assert_eq!(parse_rerank_first(Some("Bound")), RerankFirstWave::Bound);
        assert_eq!(parse_rerank_first(Some("half")), RerankFirstWave::Half);
        assert_eq!(parse_rerank_first(Some(" HALF ")), RerankFirstWave::Half);
        // Anything else warns and keeps the default.
        assert_eq!(parse_rerank_first(Some("bogus")), RerankFirstWave::Legacy);
    }

    #[tokio::test]
    async fn zero_cosine_query_and_single_row_bases_work() {
        let members = vec![(id(1), vec![0.5f32, -0.25, 1.0])];
        for metric in [
            VectorMetric::Dot,
            VectorMetric::Cosine,
            VectorMetric::Euclidean,
        ] {
            let body = build(metric, &members, true, VectorFilterPostings::new());
            let reader = open(&body).await;
            assert!(reader.has_rabitq());
            let hits = reader
                .search_filter_groups(&[0.0, 0.0, 0.0], 3, VectorV5SearchOptions::default(), &[])
                .await
                .unwrap()
                .hits;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].0, id(1));
        }
    }

    /// A search plans its read-ahead (code batches and rerank waves beyond
    /// one page) against the budget it is given, its share of the shared
    /// workspace, and still gets the one-page plan when the share is
    /// smaller than that. Planned against the whole pool, one search's plan
    /// was many times the one-page plan and filled the pool by itself.
    #[tokio::test]
    async fn plans_fit_the_share_they_are_given() {
        let members = clustered(3_000, 96, 12, 21);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let RabitqState::Present(index) = &reader.rabitq else {
            panic!("the base carries a RaBitQ section");
        };
        let plan =
            |budget: usize| rabitq_plan(&reader.footer, index, 10, 400, &[], false, false, budget);

        let minimal = plan(0);
        assert_eq!(
            (minimal.code_batch_pages, minimal.exact_batch_pages),
            (1, 1)
        );
        let whole_pool = plan(usize::MAX);
        assert!(whole_pool.required_bytes > 3 * minimal.required_bytes);

        let share = 3 * minimal.required_bytes;
        let shared = plan(share);
        assert!(shared.required_bytes <= share);
        assert!(shared.exact_batch_pages > 1 && shared.code_batch_pages > 1);
        // Batches only grow with the share.
        assert!(shared.required_bytes >= minimal.required_bytes);
        assert!(shared.required_bytes <= whole_pool.required_bytes);
    }

    /// 3.8 S5: a search granted any amount of read-ahead between the
    /// minimal plan and its full plan re-plans within what it holds, and
    /// its batches never shrink below one page.
    #[tokio::test]
    async fn a_trimmed_grant_replans_within_it() {
        let members = clustered(3_000, 96, 12, 21);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        let RabitqState::Present(index) = &reader.rabitq else {
            panic!("the base carries a RaBitQ section");
        };
        let plan =
            |budget: usize| rabitq_plan(&reader.footer, index, 10, 400, &[], false, false, budget);
        let minimal = plan(0).required_bytes;
        let full = plan(usize::MAX).required_bytes;
        let mut previous = (0, 0);
        for step in 0..=64 {
            let granted = minimal + (full - minimal) * step / 64;
            let replanned = plan(granted);
            assert!(replanned.required_bytes <= granted, "step {step}");
            assert!(replanned.code_batch_pages >= 1 && replanned.exact_batch_pages >= 1);
            let batches = (replanned.code_batch_pages, replanned.exact_batch_pages);
            assert!(
                batches.0 >= previous.0 && batches.1 >= previous.1,
                "monotone"
            );
            previous = batches;
        }
        assert_eq!(plan(full).required_bytes, full);
    }

    /// The planning share changes how many pages a search reads per round
    /// trip, never what it finds: the hits, their order and their exact
    /// scores are the same whether batches are sized for the whole pool, a
    /// share of it, or one page at a time, on both navigation paths.
    #[tokio::test]
    async fn the_planning_share_changes_waves_never_results() {
        let members = clustered(3_000, 96, 12, 21);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let reader = open(&body).await;
        assert!(reader.has_rabitq());
        let RabitqState::Present(index) = &reader.rabitq else {
            panic!("the base carries a RaBitQ section");
        };
        let one_page =
            rabitq_plan(&reader.footer, index, 10, 400, &[], false, false, 0).required_bytes;
        let budgets = [usize::MAX, 3 * one_page, 0];
        // The fixture is large enough for the budgets to split the waves.
        let waves: Vec<usize> = budgets
            .iter()
            .map(|budget| {
                rabitq_plan(&reader.footer, index, 10, 400, &[], false, false, *budget)
                    .exact_batch_pages
            })
            .collect();
        assert!(waves[0] > waves[1] && waves[1] > waves[2], "{waves:?}");

        let pages = reader.page_count();
        let options = VectorV5SearchOptions {
            nprobe: (pages / 3).max(1),
            max_nprobe: pages,
            rerank_factor: 4,
            ..VectorV5SearchOptions::default()
        };
        for (_, query) in members.iter().step_by(97) {
            let mut seen = Vec::new();
            for budget in budgets {
                PLANNING_BUDGET.with(|cell| cell.set(Some(budget)));
                let rabitq = reader
                    .search_filter_groups(query, 10, options, &[])
                    .await
                    .unwrap();
                let int8 = reader
                    .search_filter_groups_int8(query, 10, options, &[])
                    .await
                    .unwrap();
                PLANNING_BUDGET.with(|cell| cell.set(None));
                seen.push((rabitq.hits, int8.hits));
            }
            assert_eq!(seen[0], seen[1]);
            assert_eq!(seen[0], seen[2]);
            assert_eq!(seen[0].0.len(), 10);
        }
    }

    /// A source with a block cache (3.6 c-v2 tests): `prime_blocks` is one
    /// request per call and keeps every block; `read_blocks` serves cached
    /// blocks free and counts one request per missing block; `read_small`
    /// and `read_ranges` (the re-rank's row and page reads) count one read
    /// round per call.
    #[derive(Debug)]
    struct BlockCacheSource {
        body: Bytes,
        budget: u64,
        cache: std::sync::Mutex<std::collections::HashMap<(u64, u64), Bytes>>,
        block_requests: std::sync::atomic::AtomicU64,
        prime_requests: std::sync::atomic::AtomicU64,
        small_rounds: std::sync::atomic::AtomicU64,
    }

    impl BlockCacheSource {
        fn new(body: Bytes, budget: u64) -> Self {
            Self {
                body,
                budget,
                cache: Default::default(),
                block_requests: Default::default(),
                prime_requests: Default::default(),
                small_rounds: Default::default(),
            }
        }

        fn slice(&self, range: &Range<u64>) -> Bytes {
            self.body.slice(range.start as usize..range.end as usize)
        }

        fn clear(&self) {
            self.cache.lock().unwrap().clear();
            for counter in [
                &self.block_requests,
                &self.prime_requests,
                &self.small_rounds,
            ] {
                counter.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }

        fn counts(&self) -> (u64, u64, u64) {
            use std::sync::atomic::Ordering::Relaxed;
            (
                self.block_requests.load(Relaxed),
                self.prime_requests.load(Relaxed),
                self.small_rounds.load(Relaxed),
            )
        }
    }

    #[async_trait::async_trait]
    impl VectorV5RangeSource for BlockCacheSource {
        async fn read_range(&self, range: Range<u64>) -> Result<Bytes, Error> {
            Ok(self.slice(&range))
        }

        async fn read_blocks(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>, Error> {
            let cache = self.cache.lock().unwrap();
            Ok(ranges
                .iter()
                .map(|range| match cache.get(&(range.start, range.end)) {
                    Some(block) => block.clone(),
                    None => {
                        self.block_requests
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.slice(range)
                    }
                })
                .collect())
        }

        async fn read_small(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>, Error> {
            self.small_rounds
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(ranges.iter().map(|range| self.slice(range)).collect())
        }

        async fn read_ranges(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>, Error> {
            self.small_rounds
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(ranges.iter().map(|range| self.slice(range)).collect())
        }

        async fn prime_blocks(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>, Error> {
            self.prime_requests
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut cache = self.cache.lock().unwrap();
            Ok(ranges
                .iter()
                .map(|range| {
                    let block = self.slice(range);
                    cache.insert((range.start, range.end), block.clone());
                    block
                })
                .collect())
        }

        fn prime_budget_bytes(&self) -> u64 {
            self.budget
        }
    }

    /// 3.6 c-v2 (G): a member scan over a caching source primes each wide
    /// round's code and id blocks with span reads instead of one request
    /// per block, with the same hits; with the switch off, a source that
    /// does not cache, or blocks over the budget, it reads as before.
    #[tokio::test]
    async fn member_scan_priming_saves_block_requests_with_identical_hits() {
        let members = clustered(12_000, 32, 24, 47);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let source = Arc::new(BlockCacheSource::new(body.clone(), u64::MAX));
        let reader = VectorV5Reader::open(source.clone(), body.len() as u64)
            .await
            .unwrap();
        assert!(reader.has_rabitq());
        assert!(reader.page_count() >= 2 * crate::search_tiers::MEMBER_PRIME_MIN_PAGES);
        // Every fourth row is a member: every page holds some.
        let admitted: HashSet<[u8; 16]> = members.iter().step_by(4).map(|(id, _)| *id).collect();
        let admit = |id: &[u8; 16]| admitted.contains(id);
        for (_, query) in members.iter().step_by(3_001).take(3) {
            for k in [1usize, 10, 100] {
                let run = |prime: bool| {
                    let (reader, source) = (&reader, &source);
                    async move {
                        source.clear();
                        crate::search_tiers::set_member_prime_for_tests(Some(prime));
                        let before = crate::search_tiers::thread_counts().0;
                        let result = reader
                            .search_members(query, k, 8, &admit)
                            .await
                            .unwrap()
                            .expect("rabitq section");
                        let rounds = crate::search_tiers::thread_counts().0 - before;
                        crate::search_tiers::set_member_prime_for_tests(None);
                        (result, source.counts(), rounds)
                    }
                };
                let (plain, (plain_blocks, plain_primes, _), plain_rounds) = run(false).await;
                let (primed, (primed_blocks, primed_primes, _), rounds) = run(true).await;
                assert_eq!(primed.hits, plain.hits, "k={k}");
                assert_eq!(primed.reranked_rows, plain.reranked_rows, "k={k}");
                assert_eq!(primed.probed_pages, plain.probed_pages, "k={k}");
                assert_eq!((plain_primes, plain_rounds), (0, 0));
                assert!(rounds >= 1, "k={k}: a full member scan is one wide round");
                assert_eq!(primed_blocks, 0, "k={k}: every block was primed");
                assert!(
                    primed_primes * 16 <= plain_blocks,
                    "k={k}: {primed_primes} priming requests vs {plain_blocks} block requests"
                );
                let truth = exact_top(&reader, query, k, admit).await;
                assert_eq!(
                    primed.hits.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                    truth.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                    "k={k}: the member scan stays exact"
                );
            }
        }

        // A budget below the round's blocks: no priming, counted.
        let tight = Arc::new(BlockCacheSource::new(body.clone(), 1024));
        let reader = VectorV5Reader::open(tight.clone(), body.len() as u64)
            .await
            .unwrap();
        let over_before = crate::search_tiers::counters().member_prime_over_budget;
        let query = &members[11].1;
        // Priming is off by default since 3.6 gatefix2: switch it on.
        crate::search_tiers::set_member_prime_for_tests(Some(true));
        let result = reader
            .search_members(query, 10, 8, &admit)
            .await
            .unwrap()
            .unwrap();
        crate::search_tiers::set_member_prime_for_tests(None);
        let (blocks, primes, _) = tight.counts();
        assert_eq!(primes, 0);
        assert!(blocks > 0);
        assert!(crate::search_tiers::counters().member_prime_over_budget > over_before);
        assert_eq!(
            result.hits.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            exact_top(&reader, query, 10, admit)
                .await
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>()
        );
    }

    /// 3.6 c-v2 (ab-08/ab-09), counted again in c-int2. Two halves:
    ///
    /// * single wave: a re-rank whose pages fit the allowance (but not half
    ///   of it) is read in one wave instead of two pipelined dependent
    ///   ones. Swept over planning budgets (which size the allowance): the
    ///   hits are identical, never more read rounds, and at least one
    ///   re-rank saves a round. On by default.
    /// * unsplit: at a mid `k` the first pool is taken whole instead of
    ///   splitting off less than one step. The hits are identical in no
    ///   more read rounds, but counted on this fixture it saves none (and
    ///   can re-rank more rows), so it is off by default
    ///   (`NAMIDB_VECTOR_RERANK_UNSPLIT=1`).
    #[tokio::test]
    async fn mid_k_rerank_coalesces_its_waves_with_identical_hits() {
        let members = clustered(12_000, 32, 24, 53);
        let body = build(
            VectorMetric::Cosine,
            &members,
            true,
            VectorFilterPostings::new(),
        );
        let source = Arc::new(BlockCacheSource::new(body.clone(), 0));
        let reader = VectorV5Reader::open(source.clone(), body.len() as u64)
            .await
            .unwrap();
        let options = all_pages(&reader, 8);
        let RabitqState::Present(index) = &reader.rabitq else {
            panic!("the base carries a RaBitQ section");
        };
        let one_page =
            rabitq_plan(&reader.footer, index, 10, 400, &[], false, false, 0).required_bytes;
        assert!(
            !crate::search_tiers::rerank_unsplit_enabled(),
            "unsplit is off by default"
        );
        let run = |coalesce: bool, unsplit: bool, budget: Option<usize>, k: usize, query| {
            let (reader, source) = (&reader, &source);
            async move {
                source.clear();
                crate::search_tiers::set_rerank_coalesce_for_tests(Some(coalesce));
                crate::search_tiers::set_rerank_unsplit_for_tests(Some(unsplit));
                PLANNING_BUDGET.with(|cell| cell.set(budget));
                let single_before = crate::search_tiers::counters().rerank_single_wave;
                let result = reader
                    .search_filter_groups(query, k, options, &[])
                    .await
                    .unwrap();
                let single = crate::search_tiers::counters().rerank_single_wave > single_before;
                PLANNING_BUDGET.with(|cell| cell.set(None));
                crate::search_tiers::set_rerank_unsplit_for_tests(None);
                crate::search_tiers::set_rerank_coalesce_for_tests(None);
                (result, source.counts().2, single)
            }
        };

        // Single wave, over allowances from one page to the whole pool.
        let mut single_saved = 0usize;
        let mut seen = Vec::new();
        for budget in [2usize, 3, 4, 6, 8, 12]
            .iter()
            .map(|m| Some(one_page * m))
            .chain([None])
        {
            for k in [10usize, 20, 40] {
                for (_, query) in members.iter().step_by(2_003).take(4) {
                    let (split, split_rounds, _) = run(false, false, budget, k, query).await;
                    let (whole, whole_rounds, single) = run(true, false, budget, k, query).await;
                    assert_eq!(
                        whole.hits, split.hits,
                        "single wave k={k} budget={budget:?}"
                    );
                    assert_eq!(whole.reranked_rows, split.reranked_rows, "k={k}");
                    assert!(
                        whole_rounds <= split_rounds,
                        "k={k} budget={budget:?}: {whole_rounds} rounds vs {split_rounds}"
                    );
                    if whole_rounds < split_rounds {
                        single_saved += 1;
                    }
                    if single {
                        seen.push((k, budget, split_rounds, whole_rounds));
                    }
                }
            }
        }
        eprintln!("single wave (k, budget, split rounds, whole rounds): {seen:?}");
        assert!(
            single_saved > 0,
            "a single-wave re-rank must save a read round: {seen:?}"
        );

        // Unsplit (default off): identical hits, never more rounds.
        let mut unsplit_seen = Vec::new();
        for k in [20usize, 129, 160, 200] {
            for (_, query) in members.iter().step_by(2_003).take(4) {
                let (split, split_rounds, _) = run(true, false, None, k, query).await;
                let (whole, whole_rounds, _) = run(true, true, None, k, query).await;
                assert_eq!(whole.hits, split.hits, "unsplit k={k}");
                assert!(
                    whole_rounds <= split_rounds,
                    "unsplit k={k}: {whole_rounds} rounds vs {split_rounds}"
                );
                if k <= RERANK_SMALL_K {
                    assert_eq!(whole.reranked_rows, split.reranked_rows, "k={k}");
                }
                unsplit_seen.push((
                    k,
                    split_rounds,
                    whole_rounds,
                    split.reranked_rows,
                    whole.reranked_rows,
                ));
            }
        }
        eprintln!("unsplit (k, split, whole, split rows, whole rows): {unsplit_seen:?}");
    }
}
