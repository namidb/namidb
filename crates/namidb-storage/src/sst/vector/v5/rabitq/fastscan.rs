//! FastScan kernel for 1-bit RaBitQ codes (3.8).
//!
//! A row's code is `padded / 8` bytes; bit `t` of byte `j` is the sign of
//! rotated coordinate `8j + t`. Split into 4-bit groups (the low nibble of
//! byte `j` is group `2j`, coordinates `8j..8j+4`; the high nibble is group
//! `2j + 1`, coordinates `8j+4..8j+8`), the sum of the query coordinates
//! whose bit is set is the sum, over groups, of one 16-entry table entry per
//! group. [`PageTable`] holds those tables for one page twice: exactly
//! (`f32`) and quantized to one byte per entry, so that 32 rows' sums are a
//! few byte shuffles per code byte ([`block_sums`]: `tbl` on aarch64,
//! `vpshufb` on x86-64 with AVX2 detected at run time, a portable loop
//! otherwise; all three return the same integers).
//!
//! The quantized sum is within the table's `max_error` of the exact one, so
//! a row whose quantized estimate cannot reach the selection threshold even
//! with that error added is one the exact estimate rejects too; the caller
//! scores every other row with [`PageTable::exact_sum`], so the rows it
//! offers and their estimates are those of the exact table.
//!
//! Codes are stored transposed in blocks of [`BLOCK_ROWS`] rows
//! ([`transpose_codes`]): byte `j` of the block's rows `0..32` is
//! contiguous, which is what one shuffle consumes.

mod kernels;

#[cfg(target_arch = "x86_64")]
use kernels::block_sums_avx2;
#[cfg(target_arch = "aarch64")]
use kernels::block_sums_neon;
use kernels::block_sums_portable;
pub(crate) use kernels::BLOCK_ROWS;

/// Transposed size of `rows` codes of `code_bytes` bytes.
pub(crate) fn transposed_len(rows: usize, code_bytes: usize) -> usize {
    rows.div_ceil(BLOCK_ROWS) * BLOCK_ROWS * code_bytes
}

/// Write `rows` row-major codes (`code_bytes` each) as blocks of
/// [`BLOCK_ROWS`] rows: block `b`, byte `j`, lane `r` is byte `j` of row
/// `32b + r` (zero past the last row).
pub(crate) fn transpose_codes(codes: &[u8], rows: usize, code_bytes: usize, out: &mut Vec<u8>) {
    debug_assert!(codes.len() >= rows * code_bytes);
    out.clear();
    out.resize(transposed_len(rows, code_bytes), 0);
    let block_bytes = BLOCK_ROWS * code_bytes;
    for (row, code) in codes[..rows * code_bytes]
        .chunks_exact(code_bytes)
        .enumerate()
    {
        let block = &mut out[(row / BLOCK_ROWS) * block_bytes..][..block_bytes];
        let lane = row % BLOCK_ROWS;
        for (byte, value) in code.iter().enumerate() {
            block[byte * BLOCK_ROWS + lane] = *value;
        }
    }
}

/// Byte `j` of lane `lane` of a transposed block.
#[inline]
pub(crate) fn code_byte(block: &[u8], j: usize, lane: usize) -> u8 {
    block[j * BLOCK_ROWS + lane]
}

/// One page's lookup tables for the rotated query residual `x`.
#[derive(Debug, Default)]
pub(crate) struct PageTable {
    /// Per code byte `j`: the 16 exact entries of group `2j` (low nibble),
    /// then the 16 of group `2j + 1` (high nibble).
    exact: Vec<f32>,
    /// The same layout, quantized: `exact ≈ quantized · delta + group min`.
    quantized: Vec<u8>,
    delta: f32,
    /// Sum of the group minima: what a quantized sum of zero stands for.
    offset: f32,
    /// Bound on `|delta · S + offset − exact sum|` for every code, with the
    /// rounding of both evaluations included.
    max_error: f32,
    /// Per group: its smallest entry (the sum of its negative coordinates).
    minima: Vec<f32>,
}

/// `NIBBLE_BITS[t][v]`: bit `t` of `v`, as the factor of coordinate `t` in
/// entry `v`.
const NIBBLE_BITS: [[f32; 16]; 4] = {
    let mut bits = [[0.0f32; 16]; 4];
    let mut t = 0;
    while t < 4 {
        let mut v = 0;
        while v < 16 {
            if v >> t & 1 == 1 {
                bits[t][v] = 1.0;
            }
            v += 1;
        }
        t += 1;
    }
    bits
};

impl PageTable {
    pub(crate) fn new(padded: usize) -> Self {
        Self {
            exact: vec![0.0; padded / 8 * 32],
            quantized: vec![0; padded / 8 * 32],
            delta: 0.0,
            offset: 0.0,
            max_error: 0.0,
            minima: Vec::with_capacity(padded / 4),
        }
    }

    pub(crate) fn workspace_bytes(padded: usize) -> usize {
        padded / 8 * 32 * (size_of::<f32>() + 1) + padded / 4 * size_of::<f32>()
    }

    /// `delta`, `offset` and `max_error`: an approximate sum is
    /// `delta · S + offset`, within `max_error` of the exact one.
    #[inline]
    pub(crate) fn scale(&self) -> (f32, f32, f32) {
        (self.delta, self.offset, self.max_error)
    }

    /// Fill the tables for `x` (`padded` rotated coordinates); `magnitude`
    /// is `Σ |x|` (it scales the rounding allowance).
    pub(crate) fn build(&mut self, x: &[f32], magnitude: f32) {
        debug_assert_eq!(x.len() / 8 * 32, self.exact.len());
        let groups = x.len() / 4;
        self.minima.resize(groups, 0.0);
        let mut widest = 0.0f32;
        let mut offset = 0.0f64;
        for ((entries, group), minimum) in self
            .exact
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(x.as_chunks::<4>().0)
            .zip(self.minima.iter_mut())
        {
            let [a, b, c, d] = *group;
            // Entry `v` sums the coordinates whose bit is set in `v`, in
            // the order a, b, c, d (a masked-out coordinate adds an exact
            // zero), so the entry of the negative coordinates is exactly
            // the minimum below.
            for (v, entry) in entries.iter_mut().enumerate() {
                *entry = a * NIBBLE_BITS[0][v]
                    + b * NIBBLE_BITS[1][v]
                    + c * NIBBLE_BITS[2][v]
                    + d * NIBBLE_BITS[3][v];
            }
            let lo = a.min(0.0) + b.min(0.0) + c.min(0.0) + d.min(0.0);
            let hi = a.max(0.0) + b.max(0.0) + c.max(0.0) + d.max(0.0);
            *minimum = lo;
            widest = widest.max(hi - lo);
            offset += lo as f64;
        }
        // Scale so the widest group spans 0..=255.
        let delta = if widest > 0.0 && widest.is_finite() {
            widest / 255.0
        } else {
            0.0
        };
        let inverse = if delta > 0.0 { 1.0 / delta } else { 0.0 };
        for ((exact, quantized), lo) in self
            .exact
            .as_chunks::<16>()
            .0
            .iter()
            .zip(self.quantized.as_chunks_mut::<16>().0)
            .zip(&self.minima)
        {
            for (entry, out) in exact.iter().zip(quantized.iter_mut()) {
                // Round half up without `f32::round` (a libm call on
                // baseline x86-64): the value is not below about zero, and
                // `as u8` truncates and saturates (a rounding-negative value
                // becomes 0).
                *out = ((entry - lo) * inverse + 0.5).min(255.0) as u8;
            }
        }
        self.delta = delta;
        self.offset = offset as f32;
        // Each group's level is within half a step of its exact entry (plus
        // the f32 rounding of the level, far below 0.0005 steps). On top of
        // that, the rounding of the three evaluations: the entries and
        // minima (three adds each), the exact sum (`groups / 4 + 2`
        // dependent adds over terms of at most `magnitude` in total) and
        // `delta · S + offset`; doubled for safety.
        let groups = groups as f64;
        let quantization = groups * delta as f64 * 0.5005;
        let rounding = 2.0
            * f32::EPSILON as f64
            * ((groups / 4.0 + 8.0) * magnitude as f64
                + 3.0 * (255.0 * groups * delta as f64 + offset.abs()));
        self.max_error = (quantization + rounding) as f32;
    }

    /// The quantized estimate of a row's exact sum from its [`block_sums`]
    /// value.
    #[cfg(test)]
    pub(crate) fn approximate_sum(&self, sum: u32) -> f32 {
        self.delta * sum as f32 + self.offset
    }

    /// Bound on `|approximate_sum − exact_sum|`.
    #[cfg(test)]
    pub(crate) fn max_error(&self) -> f32 {
        self.max_error
    }

    /// Exact sum of the coordinates whose bit is set in lane `lane` of a
    /// transposed block.
    #[inline]
    pub(crate) fn exact_sum(&self, block: &[u8], lane: usize) -> f32 {
        let mut sums = [0.0f32; 4];
        let tables = self.exact.as_chunks::<32>().0;
        let (pairs, remainder) = tables.as_chunks::<2>();
        let mut j = 0usize;
        for pair in pairs {
            let a = code_byte(block, j, lane);
            let b = code_byte(block, j + 1, lane);
            sums[0] += pair[0][(a & 15) as usize];
            sums[1] += pair[0][16 + (a >> 4) as usize];
            sums[2] += pair[1][(b & 15) as usize];
            sums[3] += pair[1][16 + (b >> 4) as usize];
            j += 2;
        }
        for table in remainder {
            let a = code_byte(block, j, lane);
            sums[0] += table[(a & 15) as usize];
            sums[1] += table[16 + (a >> 4) as usize];
            j += 1;
        }
        (sums[0] + sums[1]) + (sums[2] + sums[3])
    }

    /// Quantized sums of the 32 rows of one transposed block.
    #[inline]
    pub(crate) fn block_sums(&self, block: &[u8], out: &mut [u32; BLOCK_ROWS]) {
        block_sums(block, &self.quantized, out);
    }
}

/// Which [`block_sums`] implementation this process uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kernel {
    Portable,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Kernel {
    #[cfg(test)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kernel::Portable => "portable",
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => "neon",
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => "avx2",
        }
    }
}

/// The fastest kernel this CPU runs.
pub(crate) fn detected_kernel() -> Kernel {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Kernel::Neon;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return Kernel::Avx2;
        }
    }
    Kernel::Portable
}

/// Whether the x86-64 CPU has AVX2, for the `f32`/`f64` loops of the probe
/// and the re-rank check (see `wide`; they return the portable bits).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn wide_x86() -> bool {
    use std::sync::OnceLock;
    static WIDE: OnceLock<bool> = OnceLock::new();
    *WIDE.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

fn kernel() -> Kernel {
    use std::sync::OnceLock;
    static KERNEL: OnceLock<Kernel> = OnceLock::new();
    *KERNEL.get_or_init(detected_kernel)
}

/// Add each lane's sum of `table` entries to `out`: per code byte `j`, the
/// entry of its low nibble from `table[32j..32j+16]` and of its high nibble
/// from `table[32j+16..32j+32]`. `block` is `code_bytes · 32` bytes.
#[inline]
pub(crate) fn block_sums(block: &[u8], table: &[u8], out: &mut [u32; BLOCK_ROWS]) {
    block_sums_with(kernel(), block, table, out);
}

#[inline]
pub(crate) fn block_sums_with(
    kernel: Kernel,
    block: &[u8],
    table: &[u8],
    out: &mut [u32; BLOCK_ROWS],
) {
    assert_eq!(block.len(), table.len());
    assert!(block.len().is_multiple_of(BLOCK_ROWS));
    match kernel {
        Kernel::Portable => block_sums_portable(block, table, out),
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `Neon` is only chosen when the CPU has NEON, and the
        // lengths were checked above.
        Kernel::Neon => unsafe { block_sums_neon(block, table, out) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `Avx2` is only chosen when the CPU has AVX2, and the
        // lengths were checked above.
        Kernel::Avx2 => unsafe { block_sums_avx2(block, table, out) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    fn kernels() -> Vec<Kernel> {
        let mut kernels = vec![Kernel::Portable];
        if detected_kernel() != Kernel::Portable {
            kernels.push(detected_kernel());
        }
        kernels
    }

    #[test]
    fn every_kernel_returns_the_portable_sums() {
        let mut rng = Rng(7);
        // 96 bytes is 768-d; 192 and 384 cross the 16-bit run boundary.
        for code_bytes in [8usize, 96, 128, 129, 192, 384] {
            for _ in 0..20 {
                let block: Vec<u8> = (0..code_bytes * BLOCK_ROWS)
                    .map(|_| rng.next() as u8)
                    .collect();
                // Extremes too: every entry 255 must not overflow.
                let table: Vec<u8> = (0..code_bytes * 32)
                    .map(|i| if i % 7 == 0 { 255 } else { rng.next() as u8 })
                    .collect();
                let mut expected = [0u32; BLOCK_ROWS];
                block_sums_with(Kernel::Portable, &block, &table, &mut expected);
                for (lane, sum) in expected.iter().enumerate() {
                    let direct: u32 = (0..code_bytes)
                        .map(|j| {
                            let byte = block[j * BLOCK_ROWS + lane];
                            table[j * 32 + (byte & 15) as usize] as u32
                                + table[j * 32 + 16 + (byte >> 4) as usize] as u32
                        })
                        .sum();
                    assert_eq!(*sum, direct);
                }
                for kernel in kernels() {
                    let mut got = [0u32; BLOCK_ROWS];
                    block_sums_with(kernel, &block, &table, &mut got);
                    assert_eq!(got, expected, "{} at {code_bytes} bytes", kernel.name());
                }
            }
            let saturated = vec![0xffu8; code_bytes * BLOCK_ROWS];
            let table = vec![255u8; code_bytes * 32];
            for kernel in kernels() {
                let mut got = [0u32; BLOCK_ROWS];
                block_sums_with(kernel, &saturated, &table, &mut got);
                assert_eq!(got, [code_bytes as u32 * 510; BLOCK_ROWS]);
            }
        }
    }

    #[test]
    fn transposed_codes_keep_every_byte_and_pad_with_zero() {
        let mut rng = Rng(3);
        for rows in [1usize, 31, 32, 33, 316] {
            let code_bytes = 12;
            let codes: Vec<u8> = (0..rows * code_bytes).map(|_| rng.next() as u8).collect();
            let mut out = Vec::new();
            transpose_codes(&codes, rows, code_bytes, &mut out);
            assert_eq!(out.len(), transposed_len(rows, code_bytes));
            let block_bytes = BLOCK_ROWS * code_bytes;
            for row in 0..rows.div_ceil(BLOCK_ROWS) * BLOCK_ROWS {
                let block = &out[(row / BLOCK_ROWS) * block_bytes..][..block_bytes];
                for j in 0..code_bytes {
                    let expected = if row < rows {
                        codes[row * code_bytes + j]
                    } else {
                        0
                    };
                    assert_eq!(code_byte(block, j, row % BLOCK_ROWS), expected);
                }
            }
        }
    }

    #[test]
    fn quantized_sums_stay_within_the_stated_error_of_the_exact_sums() {
        let mut rng = Rng(11);
        for padded in [64usize, 768, 1536] {
            for scale in [1e-3f32, 1.0, 40.0] {
                let x: Vec<f32> = (0..padded).map(|_| rng.unit() * scale).collect();
                let mut table = PageTable::new(padded);
                table.build(&x, x.iter().map(|v| v.abs()).sum());
                let code_bytes = padded / 8;
                let block: Vec<u8> = (0..code_bytes * BLOCK_ROWS)
                    .map(|_| rng.next() as u8)
                    .collect();
                let mut sums = [0u32; BLOCK_ROWS];
                table.block_sums(&block, &mut sums);
                let mut worst = 0.0f64;
                for (lane, sum) in sums.iter().enumerate() {
                    // The sum of the coordinates whose bit is set, in f64.
                    let truth: f64 = (0..padded)
                        .filter(|&i| code_byte(&block, i / 8, lane) >> (i % 8) & 1 == 1)
                        .map(|i| x[i] as f64)
                        .sum();
                    let exact = table.exact_sum(&block, lane) as f64;
                    let approximate = table.approximate_sum(*sum) as f64;
                    let magnitude: f64 = x.iter().map(|v| v.abs() as f64).sum();
                    assert!(
                        (exact - truth).abs() <= 1e-5 * magnitude,
                        "exact {exact} truth {truth}"
                    );
                    let error = (approximate - exact).abs();
                    assert!(
                        error <= table.max_error() as f64,
                        "padded {padded} scale {scale}: error {error} > {}",
                        table.max_error()
                    );
                    worst = worst.max(error);
                }
                // The bound is the rounding bound (half a step per group),
                // not a vacuous one.
                let groups = (padded / 4) as f64;
                assert!(worst <= table.max_error() as f64);
                assert!(
                    (table.max_error() as f64) <= groups * table.delta as f64 * 0.51 + 1e-4,
                    "bound {} delta {}",
                    table.max_error(),
                    table.delta
                );
            }
        }
    }

    #[test]
    fn a_zero_residual_has_zero_tables() {
        let mut table = PageTable::new(64);
        table.build(&[0.0; 64], 0.0);
        let block = vec![0xa5u8; 8 * BLOCK_ROWS];
        let mut sums = [0u32; BLOCK_ROWS];
        table.block_sums(&block, &mut sums);
        assert_eq!(sums, [0; BLOCK_ROWS]);
        assert_eq!(table.approximate_sum(0), 0.0);
        assert_eq!(table.exact_sum(&block, 3), 0.0);
        assert!(table.max_error() < 1e-30);
    }
}
