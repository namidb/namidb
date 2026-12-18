//! The `f32`/`f64` loops of the FastScan probe and the re-rank check (3.8):
//! a portable version, and SIMD versions the caller picks at run time
//! (x86-64 with AVX2: four `f64` lanes per register; aarch64: NEON, two
//! registers of two). Every version does the same operations on the same
//! lanes in the same order (lane `i` sums elements `4k + i`, the lanes are
//! added as `(l0 + l1) + (l2 + l3)`, the tail last) and fuses no multiply
//! with an add, so all of them return the same bits; a test and the x86-64
//! check compare them. This file uses `core` alone so that the x86-64 check
//! can build it without `std`.

/// `(Σ x², Σ c·q, Σ x, Σ |x|)` of `x = q - c`, in four lanes.
pub(crate) type ResidualSums = ([f64; 4], [f64; 4], [f64; 4], [f32; 4]);

/// Write `x = q - c` to `out` and return its [`ResidualSums`] (whole chunks
/// of four; the padded dimension has no tail).
#[inline(always)]
pub(crate) fn residual_sums_portable(
    query: &[f32],
    center: &[f32],
    out: &mut [f32],
) -> ResidualSums {
    let (mut squares, mut cross, mut sum) = ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
    let mut magnitude = [0.0f32; 4];
    for ((out, q), c) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(query.as_chunks::<4>().0)
        .zip(center.as_chunks::<4>().0)
    {
        for lane in 0..4 {
            let x = q[lane] - c[lane];
            out[lane] = x;
            squares[lane] += x as f64 * x as f64;
            cross[lane] += c[lane] as f64 * q[lane] as f64;
            sum[lane] += x as f64;
            magnitude[lane] += x.abs();
        }
    }
    (squares, cross, sum, magnitude)
}

/// `Σ v²` in four `f64` lanes (the order is fixed).
#[inline(always)]
pub(crate) fn sum_squares_portable(values: &[f32]) -> f64 {
    let mut lanes = [0.0f64; 4];
    let (chunks, tail) = values.as_chunks::<4>();
    for chunk in chunks {
        for lane in 0..4 {
            lanes[lane] += chunk[lane] as f64 * chunk[lane] as f64;
        }
    }
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for value in tail {
        sum += *value as f64 * *value as f64;
    }
    sum
}

/// `(Σ r², Σ r·c)` of `r = effective(x) - c`, where `effective` scales a
/// row by `scale` (a cosine row normalized) or leaves it, in four lanes.
#[inline(always)]
pub(crate) fn row_sums_portable(row: &[f32], center: &[f32], scale: Option<f64>) -> (f64, f64) {
    let mut norm_sq = [0.0f64; 4];
    let mut inner = [0.0f64; 4];
    let len = row.len().min(center.len());
    let (rows, row_tail) = row[..len].as_chunks::<4>();
    let (centers, center_tail) = center[..len].as_chunks::<4>();
    let effective = |x: f32| match scale {
        Some(scale) => (x as f64 * scale) as f32,
        None => x,
    };
    for (x, c) in rows.iter().zip(centers) {
        for lane in 0..4 {
            let r = effective(x[lane]) - c[lane];
            norm_sq[lane] += r as f64 * r as f64;
            inner[lane] += r as f64 * c[lane] as f64;
        }
    }
    let mut norm_sq = (norm_sq[0] + norm_sq[1]) + (norm_sq[2] + norm_sq[3]);
    let mut inner = (inner[0] + inner[1]) + (inner[2] + inner[3]);
    for (x, c) in row_tail.iter().zip(center_tail) {
        let r = effective(*x) - *c;
        norm_sq += r as f64 * r as f64;
        inner += r as f64 * *c as f64;
    }
    (norm_sq, inner)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::ResidualSums;
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn store(v: __m256d) -> [f64; 4] {
        let mut out = [0.0f64; 4];
        unsafe { _mm256_storeu_pd(out.as_mut_ptr(), v) };
        out
    }

    /// [`super::residual_sums_portable`] with AVX2.
    ///
    /// # Safety
    /// The CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn residual_sums(
        query: &[f32],
        center: &[f32],
        out: &mut [f32],
    ) -> ResidualSums {
        let n = out.len().min(query.len()).min(center.len()) / 4;
        let (mut squares, mut cross, mut sum) = (
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
            _mm256_setzero_pd(),
        );
        let mut magnitude = _mm_setzero_ps();
        let sign = _mm_set1_ps(-0.0);
        for k in 0..n {
            // SAFETY: `4k + 4 <= len` of all three slices.
            unsafe {
                let q = _mm_loadu_ps(query.as_ptr().add(4 * k));
                let c = _mm_loadu_ps(center.as_ptr().add(4 * k));
                let x = _mm_sub_ps(q, c);
                _mm_storeu_ps(out.as_mut_ptr().add(4 * k), x);
                let xd = _mm256_cvtps_pd(x);
                squares = _mm256_add_pd(squares, _mm256_mul_pd(xd, xd));
                cross = _mm256_add_pd(cross, _mm256_mul_pd(_mm256_cvtps_pd(c), _mm256_cvtps_pd(q)));
                sum = _mm256_add_pd(sum, xd);
                magnitude = _mm_add_ps(magnitude, _mm_andnot_ps(sign, x));
            }
        }
        let mut mag = [0.0f32; 4];
        // SAFETY: `mag` holds four lanes.
        unsafe { _mm_storeu_ps(mag.as_mut_ptr(), magnitude) };
        // SAFETY: AVX is enabled.
        unsafe { (store(squares), store(cross), store(sum), mag) }
    }

    /// [`super::sum_squares_portable`] with AVX2.
    ///
    /// # Safety
    /// The CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn sum_squares(values: &[f32]) -> f64 {
        let n = values.len() / 4;
        let mut lanes = _mm256_setzero_pd();
        for k in 0..n {
            // SAFETY: `4k + 4 <= len`.
            let v = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(values.as_ptr().add(4 * k)) });
            lanes = _mm256_add_pd(lanes, _mm256_mul_pd(v, v));
        }
        // SAFETY: AVX is enabled.
        let lanes = unsafe { store(lanes) };
        let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        for value in &values[4 * n..] {
            sum += *value as f64 * *value as f64;
        }
        sum
    }

    /// [`super::row_sums_portable`] with AVX2.
    ///
    /// # Safety
    /// The CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn row_sums(row: &[f32], center: &[f32], scale: Option<f64>) -> (f64, f64) {
        let len = row.len().min(center.len());
        let n = len / 4;
        let (mut norm_sq, mut inner) = (_mm256_setzero_pd(), _mm256_setzero_pd());
        let factor = _mm256_set1_pd(scale.unwrap_or(1.0));
        for k in 0..n {
            // SAFETY: `4k + 4 <= len` of both slices.
            let (x, c) = unsafe {
                (
                    _mm_loadu_ps(row.as_ptr().add(4 * k)),
                    _mm_loadu_ps(center.as_ptr().add(4 * k)),
                )
            };
            // `(x as f64 * scale) as f32`: round to nearest, as `as` does.
            let effective = match scale {
                Some(_) => _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(x), factor)),
                None => x,
            };
            let r = _mm256_cvtps_pd(_mm_sub_ps(effective, c));
            norm_sq = _mm256_add_pd(norm_sq, _mm256_mul_pd(r, r));
            inner = _mm256_add_pd(inner, _mm256_mul_pd(r, _mm256_cvtps_pd(c)));
        }
        // SAFETY: AVX is enabled.
        let (norm_lanes, inner_lanes) = unsafe { (store(norm_sq), store(inner)) };
        let mut norm_sq = (norm_lanes[0] + norm_lanes[1]) + (norm_lanes[2] + norm_lanes[3]);
        let mut inner = (inner_lanes[0] + inner_lanes[1]) + (inner_lanes[2] + inner_lanes[3]);
        for (x, c) in row[4 * n..len].iter().zip(&center[4 * n..len]) {
            let x = match scale {
                Some(scale) => (*x as f64 * scale) as f32,
                None => *x,
            };
            let r = x - *c;
            norm_sq += r as f64 * r as f64;
            inner += r as f64 * *c as f64;
        }
        (norm_sq, inner)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use x86::{
    residual_sums as residual_sums_avx2, row_sums as row_sums_avx2, sum_squares as sum_squares_avx2,
};

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::ResidualSums;
    use core::arch::aarch64::*;

    /// Lanes `(0, 1)` and `(2, 3)` of four `f32` as `f64`.
    #[inline(always)]
    fn widen(v: float32x4_t) -> (float64x2_t, float64x2_t) {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { (vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v)) }
    }

    #[inline(always)]
    fn lanes(low: float64x2_t, high: float64x2_t) -> [f64; 4] {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe {
            [
                vgetq_lane_f64::<0>(low),
                vgetq_lane_f64::<1>(low),
                vgetq_lane_f64::<0>(high),
                vgetq_lane_f64::<1>(high),
            ]
        }
    }

    /// [`super::residual_sums_portable`] with NEON.
    #[inline]
    pub(crate) fn residual_sums(query: &[f32], center: &[f32], out: &mut [f32]) -> ResidualSums {
        let n = out.len().min(query.len()).min(center.len()) / 4;
        // SAFETY: NEON is part of the aarch64 baseline; every load and
        // store is of `4k..4k + 4` with `4k + 4 <= len`.
        unsafe {
            let zero = vdupq_n_f64(0.0);
            let (mut sq_lo, mut sq_hi, mut cr_lo, mut cr_hi, mut su_lo, mut su_hi) =
                (zero, zero, zero, zero, zero, zero);
            let mut magnitude = vdupq_n_f32(0.0);
            for k in 0..n {
                let q = vld1q_f32(query.as_ptr().add(4 * k));
                let c = vld1q_f32(center.as_ptr().add(4 * k));
                let x = vsubq_f32(q, c);
                vst1q_f32(out.as_mut_ptr().add(4 * k), x);
                let (x_lo, x_hi) = widen(x);
                let (c_lo, c_hi) = widen(c);
                let (q_lo, q_hi) = widen(q);
                sq_lo = vaddq_f64(sq_lo, vmulq_f64(x_lo, x_lo));
                sq_hi = vaddq_f64(sq_hi, vmulq_f64(x_hi, x_hi));
                cr_lo = vaddq_f64(cr_lo, vmulq_f64(c_lo, q_lo));
                cr_hi = vaddq_f64(cr_hi, vmulq_f64(c_hi, q_hi));
                su_lo = vaddq_f64(su_lo, x_lo);
                su_hi = vaddq_f64(su_hi, x_hi);
                magnitude = vaddq_f32(magnitude, vabsq_f32(x));
            }
            let mut mag = [0.0f32; 4];
            vst1q_f32(mag.as_mut_ptr(), magnitude);
            (
                lanes(sq_lo, sq_hi),
                lanes(cr_lo, cr_hi),
                lanes(su_lo, su_hi),
                mag,
            )
        }
    }

    /// [`super::sum_squares_portable`] with NEON.
    #[inline]
    pub(crate) fn sum_squares(values: &[f32]) -> f64 {
        let n = values.len() / 4;
        // SAFETY: NEON is part of the aarch64 baseline; loads are in bounds.
        let lanes = unsafe {
            let (mut lo, mut hi) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
            for k in 0..n {
                let (v_lo, v_hi) = widen(vld1q_f32(values.as_ptr().add(4 * k)));
                lo = vaddq_f64(lo, vmulq_f64(v_lo, v_lo));
                hi = vaddq_f64(hi, vmulq_f64(v_hi, v_hi));
            }
            lanes(lo, hi)
        };
        let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        for value in &values[4 * n..] {
            sum += *value as f64 * *value as f64;
        }
        sum
    }

    /// [`super::row_sums_portable`] with NEON.
    #[inline]
    pub(crate) fn row_sums(row: &[f32], center: &[f32], scale: Option<f64>) -> (f64, f64) {
        let len = row.len().min(center.len());
        let n = len / 4;
        // SAFETY: NEON is part of the aarch64 baseline; loads are in bounds.
        let (norm_lanes, inner_lanes) = unsafe {
            let zero = vdupq_n_f64(0.0);
            let (mut n_lo, mut n_hi, mut i_lo, mut i_hi) = (zero, zero, zero, zero);
            let factor = vdupq_n_f64(scale.unwrap_or(1.0));
            for k in 0..n {
                let x = vld1q_f32(row.as_ptr().add(4 * k));
                let c = vld1q_f32(center.as_ptr().add(4 * k));
                // `(x as f64 * scale) as f32`: round to nearest, as `as`
                // does.
                let effective = match scale {
                    Some(_) => {
                        let (x_lo, x_hi) = widen(x);
                        vcvt_high_f32_f64(
                            vcvt_f32_f64(vmulq_f64(x_lo, factor)),
                            vmulq_f64(x_hi, factor),
                        )
                    }
                    None => x,
                };
                let (r_lo, r_hi) = widen(vsubq_f32(effective, c));
                let (c_lo, c_hi) = widen(c);
                n_lo = vaddq_f64(n_lo, vmulq_f64(r_lo, r_lo));
                n_hi = vaddq_f64(n_hi, vmulq_f64(r_hi, r_hi));
                i_lo = vaddq_f64(i_lo, vmulq_f64(r_lo, c_lo));
                i_hi = vaddq_f64(i_hi, vmulq_f64(r_hi, c_hi));
            }
            (lanes(n_lo, n_hi), lanes(i_lo, i_hi))
        };
        let mut norm_sq = (norm_lanes[0] + norm_lanes[1]) + (norm_lanes[2] + norm_lanes[3]);
        let mut inner = (inner_lanes[0] + inner_lanes[1]) + (inner_lanes[2] + inner_lanes[3]);
        for (x, c) in row[4 * n..len].iter().zip(&center[4 * n..len]) {
            let x = match scale {
                Some(scale) => (*x as f64 * scale) as f32,
                None => *x,
            };
            let r = x - *c;
            norm_sq += r as f64 * r as f64;
            inner += r as f64 * *c as f64;
        }
        (norm_sq, inner)
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::{
    residual_sums as residual_sums_neon, row_sums as row_sums_neon, sum_squares as sum_squares_neon,
};

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % 2_000_001) as f32 / 1.0e6 - 1.0
        }
    }

    /// One SIMD version's answers: the residual sums and `x`, `Σ v²`, the
    /// row sums.
    type Answers = (ResidualSums, Vec<f32>, f64, (f64, f64));

    fn same(a: &[f64], b: &[f64]) -> bool {
        a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// Every SIMD version this CPU runs returns the portable version's bits.
    #[test]
    fn simd_versions_return_the_portable_bits() {
        let mut rng = Rng(38);
        for dim in [4usize, 5, 64, 384, 767, 768, 1024, 1536] {
            for trial in 0..50 {
                let scale = if trial % 3 == 0 { 1.0e3 } else { 1.0 };
                let q: Vec<f32> = (0..dim).map(|_| rng.next() * scale).collect();
                let c: Vec<f32> = (0..dim).map(|_| rng.next() * scale).collect();
                let row_scale = if trial % 2 == 0 { Some(0.37) } else { None };
                let mut expected_out = vec![0.0f32; dim];
                let expected = residual_sums_portable(&q, &c, &mut expected_out);
                let expected_squares = sum_squares_portable(&q);
                let expected_rows = row_sums_portable(&q, &c, row_scale);
                #[allow(unused_mut)]
                let mut versions: Vec<Answers> = Vec::new();
                #[cfg(target_arch = "aarch64")]
                {
                    let mut out = vec![0.0f32; dim];
                    let sums = residual_sums_neon(&q, &c, &mut out);
                    versions.push((
                        sums,
                        out,
                        sum_squares_neon(&q),
                        row_sums_neon(&q, &c, row_scale),
                    ));
                }
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut out = vec![0.0f32; dim];
                    // SAFETY: AVX2 detected.
                    let sums = unsafe { residual_sums_avx2(&q, &c, &mut out) };
                    let squares = unsafe { sum_squares_avx2(&q) };
                    let rows = unsafe { row_sums_avx2(&q, &c, row_scale) };
                    versions.push((sums, out, squares, rows));
                }
                for (sums, out, squares, rows) in versions {
                    // The residual sums cover whole chunks of four only.
                    let whole = dim / 4 * 4;
                    assert!(same(&sums.0, &expected.0) && same(&sums.1, &expected.1));
                    assert!(same(&sums.2, &expected.2));
                    assert!(sums
                        .3
                        .iter()
                        .zip(&expected.3)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    assert!(out[..whole]
                        .iter()
                        .zip(&expected_out[..whole])
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    assert_eq!(squares.to_bits(), expected_squares.to_bits(), "dim {dim}");
                    assert_eq!(rows.0.to_bits(), expected_rows.0.to_bits(), "dim {dim}");
                    assert_eq!(rows.1.to_bits(), expected_rows.1.to_bits(), "dim {dim}");
                }
            }
        }
    }
}
