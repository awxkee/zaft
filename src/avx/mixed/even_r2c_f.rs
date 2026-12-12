/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use super::{AvxMixedRadix4f, AvxMixedRadix8f};
use crate::avx::mixed::AvxStoreF;
use crate::avx::transpose::transpose_4x4;
use crate::r2c::{FusedEvenR2cPlan, zero_copy_is_safe};
use crate::{FftExecutor, ZaftError};
use num_complex::Complex;
use num_traits::MulAdd;

macro_rules! impl_fused_even_r2c {
    ($plan: ident, $radix: expr) => {
        impl FusedEvenR2cPlan<f32> for $plan {
            fn execute_even_r2c(
                &self,
                output: &mut [Complex<f32>],
                scratch: &mut [Complex<f32>],
                twiddles: &[Complex<f32>],
            ) -> Result<(), ZaftError> {
                // SAFETY: The factory constructs this plan only with AVX2 and FMA.
                unsafe { self.execute_even_r2c_avx(None, output, scratch, twiddles) }
            }

            fn execute_even_r2c_real(
                &self,
                input: &[f32],
                output: &mut [Complex<f32>],
                scratch: &mut [Complex<f32>],
                twiddles: &[Complex<f32>],
            ) -> Result<(), ZaftError> {
                // SAFETY: The factory constructs this plan only with AVX2 and FMA.
                unsafe { self.execute_even_r2c_avx(Some(input), output, scratch, twiddles) }
            }
        }

        impl $plan {
            #[target_feature(enable = "avx2,fma")]
            fn execute_even_r2c_avx(
                &self,
                input: Option<&[f32]>,
                output: &mut [Complex<f32>],
                scratch: &mut [Complex<f32>],
                twiddles: &[Complex<f32>],
            ) -> Result<(), ZaftError> {
                let m = self.length();
                let packed = &mut output[..m];
                let (rows, width_scratch) = scratch.split_at_mut(m);
                match input {
                    Some(input) if zero_copy_is_safe(input, packed) => {
                        assert_eq!(input.len(), 2 * m);
                        // SAFETY: Complex<f32> is repr(C) with two adjacent f32 fields
                        // and the same alignment, so real pairs are read as complex.
                        let pairs: &[Complex<f32>] =
                            unsafe { std::slice::from_raw_parts(input.as_ptr().cast(), m) };
                        self.process_columns_oof(pairs, packed);
                    }
                    Some(input) => {
                        for (dst, &[re, im]) in packed.iter_mut().zip(input.as_chunks::<2>().0) {
                            *dst = Complex::new(re, im);
                        }
                        self.process_columns_in_place(packed);
                    }
                    None => self.process_columns_in_place(packed),
                }
                self.width_executor.execute_destructive_with_scratch(
                    packed,
                    rows,
                    width_scratch,
                )?;
                finish_spectrum::<$radix>(rows, output, twiddles, self.width);
                Ok(())
            }
        }
    };
}

impl_fused_even_r2c!(AvxMixedRadix8f, 8);
impl_fused_even_r2c!(AvxMixedRadix4f, 4);

#[inline]
#[target_feature(enable = "avx2,fma")]
fn bin_group(
    left: AvxStoreF,
    right: AvxStoreF,
    twiddle: AvxStoreF,
    conj: AvxStoreF,
    half: AvxStoreF,
) -> (AvxStoreF, AvxStoreF) {
    let sum = left + right;
    let diff = left - right;
    let even = sum.blend_real_img(diff);
    let odd = diff.blend_real_img(sum);
    let [real, imaginary] = twiddle.dup_even_odds();
    let rotated = odd.reverse_complex_elements() * real.xor(conj);
    let correction = odd.mul_add(imaginary, rotated);
    (
        even.mul_add(half, correction),
        even.mul_add(half, -correction).xor(conj),
    )
}

/// Position of natural-order bin `k` in the row-major stage output.
#[inline(always)]
fn bin_index<const RADIX: usize>(k: usize, width: usize) -> usize {
    (k % RADIX) * width + k / RADIX
}

/// Position of bin `len - k` for `k` in `1..len / 2`.
#[inline(always)]
fn mirror_index<const RADIX: usize>(k: usize, width: usize) -> usize {
    let (row, column) = (k % RADIX, k / RADIX);
    if row == 0 {
        width - column
    } else {
        (RADIX - row) * width + width - 1 - column
    }
}

/// Transposes `RADIX` rows of `width` and applies the even R2C reconstruction
/// in the same pass, writing bins `0..=len` of the real spectrum.
#[target_feature(enable = "avx2,fma")]
fn finish_spectrum<const RADIX: usize>(
    rows: &[Complex<f32>],
    output: &mut [Complex<f32>],
    twiddles: &[Complex<f32>],
    width: usize,
) {
    let m = rows.len();
    let mid = m / 2;
    assert!(RADIX.is_multiple_of(4) && width >= 2 && width.is_multiple_of(2));
    assert_eq!(m, width * RADIX);
    let output = &mut output[..m + 1];
    let twiddles = &twiddles[..mid - 1];

    let dc = rows[0];
    output[0] = Complex::new(dc.re + dc.im, 0.0);
    output[m] = Complex::new(dc.re - dc.im, 0.0);
    output[mid] = rows[width / 2].conj();

    let conj = AvxStoreF::conj_flag();
    let half = AvxStoreF::dup(0.5);

    // Tiles of four columns: contiguous loads from every row, transposed in
    // registers so each column yields RADIX / 4 groups of four adjacent bins.
    // Column tile zero holds the DC bin and is left to the single-bin path.
    let half_width = width / 2;
    if width < 16 {
        for bin in 1..mid {
            finish_single::<RADIX>(rows, output, twiddles, width, bin, conj, half);
        }
        return;
    }
    let tiles_end = half_width / 4 * 4;
    for bin in 1..4 * RADIX {
        finish_single::<RADIX>(rows, output, twiddles, width, bin, conj, half);
    }
    let mut column = 4;
    while column + 4 <= tiles_end {
        for group in (0..RADIX).step_by(4) {
            // SAFETY: columns column..column + 4 are in 4..width / 2, so the
            // row loads, mirrored loads at width - 4 - column (row zero one
            // further), twiddles and both output ranges are all in bounds and
            // none of the bins is the DC or midpoint bin.
            unsafe {
                let left = transpose_4x4([
                    AvxStoreF::from_complex_ref(rows.get_unchecked(group * width + column..)),
                    AvxStoreF::from_complex_ref(rows.get_unchecked((group + 1) * width + column..)),
                    AvxStoreF::from_complex_ref(rows.get_unchecked((group + 2) * width + column..)),
                    AvxStoreF::from_complex_ref(rows.get_unchecked((group + 3) * width + column..)),
                ]);
                let mirrored = width - 4 - column;
                let first = if group == 0 {
                    mirrored + 1
                } else {
                    (RADIX - group) * width + mirrored
                };
                let right = transpose_4x4([
                    AvxStoreF::from_complex_ref(rows.get_unchecked(first..)),
                    AvxStoreF::from_complex_ref(
                        rows.get_unchecked((RADIX - group - 1) * width + mirrored..),
                    ),
                    AvxStoreF::from_complex_ref(
                        rows.get_unchecked((RADIX - group - 2) * width + mirrored..),
                    ),
                    AvxStoreF::from_complex_ref(
                        rows.get_unchecked((RADIX - group - 3) * width + mirrored..),
                    ),
                ]);
                for j in 0..4 {
                    let bin = (column + j) * RADIX + group;
                    let twiddle = AvxStoreF::from_complex_ref(twiddles.get_unchecked(bin - 1..));
                    let (lo, hi) = bin_group(left[j], right[3 - j], twiddle, conj, half);
                    lo.write(output.get_unchecked_mut(bin..));
                    hi.reverse_complex()
                        .write(output.get_unchecked_mut(m - bin - 3..));
                }
            }
        }
        column += 4;
    }
    for bin in column * RADIX..mid {
        finish_single::<RADIX>(rows, output, twiddles, width, bin, conj, half);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn finish_single<const RADIX: usize>(
    rows: &[Complex<f32>],
    output: &mut [Complex<f32>],
    twiddles: &[Complex<f32>],
    width: usize,
    bin: usize,
    conj: AvxStoreF,
    half: AvxStoreF,
) {
    let m = rows.len();
    let left = AvxStoreF::set_complex(rows[bin_index::<RADIX>(bin, width)]);
    let right = AvxStoreF::set_complex(rows[mirror_index::<RADIX>(bin, width)]);
    let twiddle = AvxStoreF::set_complex(twiddles[bin - 1]);
    let (lo, hi) = bin_group(left, right, twiddle, conj, half);
    lo.write_single(&mut output[bin]);
    hi.write_single(&mut output[m - bin]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FftDirection;
    use crate::avx::R2CAvxTwiddles;
    use crate::r2c::R2CTwiddlesHandler;
    use crate::util::{compute_twiddle, has_valid_avx};

    fn check<const RADIX: usize>() {
        let values = [0.0, -0.0, f32::from_bits(1), -0.25, 0.5, 0.75, -2.7];
        let guard = Complex::new(53.25, -3.0);
        for width in [2, 4, 6, 10, 16, 24, 32, 40, 256] {
            let len = width * RADIX;
            let rows: Vec<_> = (0..len)
                .map(|i| Complex::new(values[i % 7], values[(i / 3 + i) % 7]))
                .collect();
            let twiddles: Vec<_> = (1..len / 2)
                .map(|k| compute_twiddle(k, 2 * len, FftDirection::Forward) * 0.5)
                .collect();
            let mut expected = vec![guard; len + 1];
            for column in 0..width {
                for row in 0..RADIX {
                    expected[column * RADIX + row] = rows[row * width + column];
                }
            }
            let first = expected[0];
            expected[0] = Complex::new(first.re + first.im, 0.0);
            expected[len] = Complex::new(first.re - first.im, 0.0);
            let (left, right) = expected.split_at_mut(len / 2);
            R2CAvxTwiddles {}.handle(&twiddles, &mut left[1..], &mut right[1..len / 2]);
            right[0].im = -right[0].im;

            let mut actual = vec![guard; len + 3];
            unsafe { finish_spectrum::<RADIX>(&rows, &mut actual[1..len + 2], &twiddles, width) };
            for (k, (actual, expected)) in actual[1..len + 2].iter().zip(expected).enumerate() {
                // The staged tail mixes fused and separate multiply-add, so
                // allow a rounding difference instead of comparing bits.
                let close = |a: f32, b: f32| a == b || (a - b).abs() <= 4.0 * f32::EPSILON;
                assert!(
                    close(actual.re, expected.re) && close(actual.im, expected.im),
                    "radix={RADIX} width={width} k={k} {actual} {expected}"
                );
            }
            assert_eq!((actual[0], actual[len + 2]), (guard, guard));
        }
    }

    #[test]
    fn fused_finish_matches_transpose_and_reconstruction() {
        if !has_valid_avx() {
            return;
        }
        check::<8>();
        check::<4>();
    }
}
