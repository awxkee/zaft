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
use super::{NeonMixedRadix4f, NeonMixedRadix8f, NeonStoreF};
use crate::ZaftError;
use crate::r2c::{FusedEvenR2cPlan, zero_copy_is_safe};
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
                let len = self.execution_length;
                let (rows, width_scratch) = scratch.split_at_mut(len);
                let packed = &mut output[..len];
                // This plan is installed only on the NEON backend.
                unsafe { self.process_columns_in_place(packed) };
                self.width_executor.execute_destructive_with_scratch(
                    packed,
                    rows,
                    width_scratch,
                )?;
                unsafe { finish_spectrum::<$radix>(rows, output, twiddles, self.width) };
                Ok(())
            }

            fn execute_even_r2c_real(
                &self,
                input: &[f32],
                output: &mut [Complex<f32>],
                scratch: &mut [Complex<f32>],
                twiddles: &[Complex<f32>],
            ) -> Result<(), ZaftError> {
                let len = self.execution_length;
                assert_eq!(input.len(), 2 * len);
                let (rows, width_scratch) = scratch.split_at_mut(len);
                let packed = &mut output[..len];
                if len <= ZERO_COPY_MAX_PACKED && zero_copy_is_safe(input, packed) {
                    // SAFETY: Complex<f32> is repr(C) with two adjacent f32 fields and
                    // the same alignment, so the real pairs are read as complex values.
                    let pairs: &[Complex<f32>] =
                        unsafe { std::slice::from_raw_parts(input.as_ptr().cast(), len) };
                    // This plan is installed only on the NEON backend.
                    unsafe { self.process_oof_columns(pairs, packed) };
                } else {
                    for (dst, &[re, im]) in packed.iter_mut().zip(input.as_chunks::<2>().0) {
                        *dst = Complex::new(re, im);
                    }
                    unsafe { self.process_columns_in_place(packed) };
                }
                self.width_executor.execute_destructive_with_scratch(
                    packed,
                    rows,
                    width_scratch,
                )?;
                unsafe { finish_spectrum::<$radix>(rows, output, twiddles, self.width) };
                Ok(())
            }
        }
    };
}

// Reading the real pairs directly skips the packing copy. Larger power-of-two
// row strides make the out-of-place column pass slower than copy + in-place.
const ZERO_COPY_MAX_PACKED: usize = 16_384;

impl_fused_even_r2c!(NeonMixedRadix8f, 8);
impl_fused_even_r2c!(NeonMixedRadix4f, 4);

/// Two neighboring bins `k`, `k + 1` and their mirrors `len - k`, `len - k - 1`.
/// The mirrored pair is returned in bin order of `a`, so it is stored reversed.
#[inline(always)]
fn bin_pair(
    a: NeonStoreF,
    b: NeonStoreF,
    twiddle: NeonStoreF,
    conj: NeonStoreF,
    blend_mask: NeonStoreF,
    half: NeonStoreF,
) -> (NeonStoreF, NeonStoreF) {
    let sum = a + b;
    let diff = a - b;
    let selected_sum = sum.select(diff, blend_mask);
    let selected_diff = diff.select(sum, blend_mask);
    let [re, im] = twiddle.dup_even_odds();
    let rotated = selected_diff.reverse_complex_elements() * re.xor(conj);
    let correction = selected_diff.mul_add(im, rotated);
    (
        selected_sum.mul_add(half, correction),
        selected_sum.mul_add(half, -correction).xor(conj),
    )
}

/// Transposes `RADIX` rows of `width` and applies the even R2C reconstruction
/// in the same pass, writing bins `0..=len` of the real spectrum.
#[target_feature(enable = "neon")]
fn finish_spectrum<const RADIX: usize>(
    rows: &[Complex<f32>],
    output: &mut [Complex<f32>],
    twiddles: &[Complex<f32>],
    width: usize,
) {
    let len = rows.len();
    assert!(RADIX.is_multiple_of(2) && width.is_multiple_of(2) && width >= 2);
    assert_eq!(len, width * RADIX);
    let output = &mut output[..=len];
    let twiddles = &twiddles[..len / 2 - 1];

    let first = rows[0];
    output[0] = Complex::new(first.re + first.im, 0.0);
    output[len] = Complex::new(first.re - first.im, 0.0);
    output[len / 2] = rows[width / 2].conj();

    let conj = NeonStoreF::conj_flag();
    let blend_mask = NeonStoreF::from_complex2(
        Complex::new(f32::from_bits(u32::MAX), 0.0),
        Complex::new(f32::from_bits(u32::MAX), 0.0),
    );
    let half = NeonStoreF::dup(0.5);
    // SAFETY: Bin k = column * RADIX + row lives at rows[row * width + column]
    // and its mirror len - k at rows[(RADIX - row) * width + width - 1 - column]
    // for row >= 1, or at rows[width - column] for row 0. Bins are taken in
    // pairs (k, k + 1) with odd k in 1..len/2, so both the bins, their mirrors
    // and twiddles[k - 1..=k] stay in bounds; the final odd bin is done alone.
    unsafe {
        for column in 0..width / 2 {
            let base = column * RADIX;
            let mirror = width - 1 - column;
            for row in (1..RADIX - 1).step_by(2) {
                let k = base + row;
                let a = NeonStoreF::from_complex2(
                    *rows.get_unchecked(row * width + column),
                    *rows.get_unchecked((row + 1) * width + column),
                );
                let b = NeonStoreF::from_complex2(
                    *rows.get_unchecked((RADIX - row) * width + mirror),
                    *rows.get_unchecked((RADIX - row - 1) * width + mirror),
                );
                let twiddle = NeonStoreF::from_complex_ref(twiddles.get_unchecked(k - 1..));
                let (lo, hi) = bin_pair(a, b, twiddle, conj, blend_mask, half);
                lo.write(output.get_unchecked_mut(k..));
                hi.reverse_complex()
                    .write(output.get_unchecked_mut(len - k - 1..));
            }
            // The last row pairs with row zero of the next column.
            let k = base + RADIX - 1;
            let a0 = *rows.get_unchecked((RADIX - 1) * width + column);
            let b0 = *rows.get_unchecked(width + mirror);
            if column + 1 != width / 2 {
                let a = NeonStoreF::from_complex2(a0, *rows.get_unchecked(column + 1));
                let b = NeonStoreF::from_complex2(b0, *rows.get_unchecked(mirror));
                let twiddle = NeonStoreF::from_complex_ref(twiddles.get_unchecked(k - 1..));
                let (lo, hi) = bin_pair(a, b, twiddle, conj, blend_mask, half);
                lo.write(output.get_unchecked_mut(k..));
                hi.reverse_complex()
                    .write(output.get_unchecked_mut(len - k - 1..));
            } else {
                let twiddle = *twiddles.get_unchecked(k - 1);
                let (lo, hi) = bin_pair(
                    NeonStoreF::from_complex2(a0, a0),
                    NeonStoreF::from_complex2(b0, b0),
                    NeonStoreF::from_complex2(twiddle, twiddle),
                    conj,
                    blend_mask,
                    half,
                );
                lo.write_lo(output.get_unchecked_mut(k..));
                hi.write_lo(output.get_unchecked_mut(len - k..));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FftDirection;
    use crate::neon::R2CNeonTwiddles;
    use crate::r2c::R2CTwiddlesHandler;
    use crate::util::compute_twiddle;

    fn check<const RADIX: usize>() {
        let values = [0.0, -0.0, f32::from_bits(1), -0.25, 0.5, 0.75, -2.7];
        let guard = Complex::new(53.25, -3.0);
        for width in [2, 4, 6, 10, 16, 32, 256] {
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
            R2CNeonTwiddles {}.handle(&twiddles, &mut left[1..], &mut right[1..len / 2]);
            right[0].im = -right[0].im;

            let mut actual = vec![guard; len + 3];
            unsafe { finish_spectrum::<RADIX>(&rows, &mut actual[1..len + 2], &twiddles, width) };
            for (k, (actual, expected)) in actual[1..len + 2].iter().zip(expected).enumerate() {
                assert_eq!(
                    (actual.re.to_bits(), actual.im.to_bits()),
                    (expected.re.to_bits(), expected.im.to_bits()),
                    "radix={RADIX} width={width} k={k}"
                );
            }
            assert_eq!((actual[0], actual[len + 2]), (guard, guard));
        }
    }

    #[test]
    fn fused_finish_matches_transpose_and_reconstruction() {
        check::<8>();
        check::<4>();
    }
}
