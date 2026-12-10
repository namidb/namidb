//! The [`super`] kernels, in `core` only so that a freestanding x86-64
//! binary can include this file to check the AVX2 kernel under emulation on
//! a machine without it. Every kernel adds, per lane `r` of a transposed
//! block, `table[32j + (code & 15)] + table[32j + 16 + (code >> 4)]` over the
//! block's code bytes `j` to `out[r]`; the caller checks that `block` and
//! `table` have the same length, a multiple of [`BLOCK_ROWS`].

/// Rows per transposed block.
pub(crate) const BLOCK_ROWS: usize = 32;

/// Code bytes summed in 16-bit lanes before they are added to the 32-bit
/// totals: 128 bytes are 256 groups of at most 255, which fits `u16`.
const BYTES_PER_U16_RUN: usize = 128;

pub(crate) fn block_sums_portable(block: &[u8], table: &[u8], out: &mut [u32; BLOCK_ROWS]) {
    for (codes, entries) in block
        .as_chunks::<BLOCK_ROWS>()
        .0
        .iter()
        .zip(table.as_chunks::<32>().0)
    {
        let (low, high) = entries.split_at(16);
        for (sum, code) in out.iter_mut().zip(codes) {
            *sum += low[(code & 15) as usize] as u32 + high[(code >> 4) as usize] as u32;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn block_sums_neon(block: &[u8], table: &[u8], out: &mut [u32; BLOCK_ROWS]) {
    use core::arch::aarch64::*;
    let bytes = block.len() / BLOCK_ROWS;
    let mask = vdupq_n_u8(0x0f);
    let mut start = 0usize;
    while start < bytes {
        let end = (start + BYTES_PER_U16_RUN).min(bytes);
        let mut acc = [vdupq_n_u16(0); 4];
        for j in start..end {
            // SAFETY: `j < bytes`, so both 32-byte rows are inside the
            // slices (checked by the caller).
            let (v0, v1, low, high) = unsafe {
                let codes = block.as_ptr().add(j * 32);
                let entries = table.as_ptr().add(j * 32);
                (
                    vld1q_u8(codes),
                    vld1q_u8(codes.add(16)),
                    vld1q_u8(entries),
                    vld1q_u8(entries.add(16)),
                )
            };
            let l0 = vqtbl1q_u8(low, vandq_u8(v0, mask));
            let h0 = vqtbl1q_u8(high, vshrq_n_u8::<4>(v0));
            let l1 = vqtbl1q_u8(low, vandq_u8(v1, mask));
            let h1 = vqtbl1q_u8(high, vshrq_n_u8::<4>(v1));
            acc[0] = vaddq_u16(acc[0], vaddl_u8(vget_low_u8(l0), vget_low_u8(h0)));
            acc[1] = vaddq_u16(acc[1], vaddl_high_u8(l0, h0));
            acc[2] = vaddq_u16(acc[2], vaddl_u8(vget_low_u8(l1), vget_low_u8(h1)));
            acc[3] = vaddq_u16(acc[3], vaddl_high_u8(l1, h1));
        }
        for (part, lanes) in acc.iter().zip(out.as_chunks_mut::<8>().0) {
            let mut sums = [0u16; 8];
            // SAFETY: `sums` holds 8 lanes.
            unsafe { vst1q_u16(sums.as_mut_ptr(), *part) };
            for (lane, sum) in lanes.iter_mut().zip(sums) {
                *lane += sum as u32;
            }
        }
        start = end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn block_sums_avx2(block: &[u8], table: &[u8], out: &mut [u32; BLOCK_ROWS]) {
    use core::arch::x86_64::*;
    let bytes = block.len() / BLOCK_ROWS;
    let mask = _mm256_set1_epi8(0x0f);
    let mut start = 0usize;
    while start < bytes {
        let end = (start + BYTES_PER_U16_RUN).min(bytes);
        // 16-bit lane `i` holds rows `2i` (low byte) and `2i + 1` (high
        // byte): `all` sums both as `even + 256 · odd`, `odd` sums the high
        // bytes alone, and `all − 256 · odd` is the even sum (exact: every
        // sum fits 16 bits, so the wrap-around cancels).
        let mut all = _mm256_setzero_si256();
        let mut odd = _mm256_setzero_si256();
        for j in start..end {
            // SAFETY: `j < bytes`, so both 32-byte rows are inside the
            // slices (checked by the caller).
            let (codes, entries) = unsafe {
                (
                    _mm256_loadu_si256(block.as_ptr().add(j * 32).cast()),
                    _mm256_loadu_si256(table.as_ptr().add(j * 32).cast()),
                )
            };
            let low = _mm256_permute2x128_si256::<0x00>(entries, entries);
            let high = _mm256_permute2x128_si256::<0x11>(entries, entries);
            let l = _mm256_shuffle_epi8(low, _mm256_and_si256(codes, mask));
            let h =
                _mm256_shuffle_epi8(high, _mm256_and_si256(_mm256_srli_epi16::<4>(codes), mask));
            all = _mm256_add_epi16(all, _mm256_add_epi16(l, h));
            odd = _mm256_add_epi16(
                odd,
                _mm256_add_epi16(_mm256_srli_epi16::<8>(l), _mm256_srli_epi16::<8>(h)),
            );
        }
        let even = _mm256_sub_epi16(all, _mm256_slli_epi16::<8>(odd));
        let (mut even_sums, mut odd_sums) = ([0u16; 16], [0u16; 16]);
        // SAFETY: each array holds 32 bytes.
        unsafe {
            _mm256_storeu_si256(even_sums.as_mut_ptr().cast(), even);
            _mm256_storeu_si256(odd_sums.as_mut_ptr().cast(), odd);
        }
        for (pair, (e, o)) in out
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(even_sums.into_iter().zip(odd_sums))
        {
            pair[0] += e as u32;
            pair[1] += o as u32;
        }
        start = end;
    }
}
