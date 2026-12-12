/*
 * // Copyright (c) Radzivon Bartoshyk 10/2025. All rights reserved.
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
use super::real_to_complex::{even_r2c_twiddles, pack_real_input};
use crate::err::try_vec;
use crate::util::validate_scratch;
use crate::{FftExecutor, FftSample, R2CFftExecutor, ZaftError};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};

pub(crate) trait FusedEvenR2cPlan<T>: FftExecutor<T> + Send + Sync {
    /// Transform a single packed block in `output[..self.length()]`.
    /// The extra output slot holds Nyquist, and scratch has `scratch_length()` slots.
    fn execute_even_r2c(
        &self,
        output: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
        twiddles: &[Complex<T>],
    ) -> Result<(), ZaftError>;

    /// Transform a single real block of `2 * self.length()` samples.
    /// Plans may override this to read the real pairs without packing them.
    fn execute_even_r2c_real(
        &self,
        input: &[T],
        output: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
        twiddles: &[Complex<T>],
    ) -> Result<(), ZaftError>
    where
        T: Copy,
    {
        pack_real_input(input, &mut output[..self.length()]);
        self.execute_even_r2c(output, scratch, twiddles)
    }
}

/// Whether the first column pass may read the real input in place of a packed
/// copy. The out-of-place pass stores to `output` while loading `input`; when
/// the two sit at nearly the same offset within a 4 KiB page the loads wait on
/// unrelated stores, which measured up to twice slower on AVX2 and NEON.
/// Buffers from large allocations usually do share a page offset. Walking the
/// columns in reverse was tried and does not help when the offsets coincide.
#[inline]
pub(crate) fn zero_copy_is_safe<T>(input: &[T], output: &[Complex<T>]) -> bool {
    let distance = (output.as_ptr() as usize).wrapping_sub(input.as_ptr() as usize) % 4096;
    (768..=3328).contains(&distance)
}

pub(super) struct FusedEvenR2c<T, P> {
    child: P,
    length: usize,
    twiddles: Vec<Complex<T>>,
}

impl<T: FftSample, P: FusedEvenR2cPlan<T>> FusedEvenR2c<T, P>
where
    f64: AsPrimitive<T>,
{
    pub(super) fn new(child: P) -> Result<Self, ZaftError> {
        let length = child.length().checked_mul(2).ok_or(ZaftError::Overflow)?;
        Ok(Self {
            child,
            length,
            twiddles: even_r2c_twiddles(length)?,
        })
    }
}

impl<T: FftSample, P: FusedEvenR2cPlan<T>> R2CFftExecutor<T> for FusedEvenR2c<T, P>
where
    f64: AsPrimitive<T>,
{
    fn execute(&self, input: &[T], output: &mut [Complex<T>]) -> Result<(), ZaftError> {
        crate::util::validate_oof_block_sizes(
            input.len(),
            self.real_length(),
            output.len(),
            self.complex_length(),
        )?;
        let mut scratch = try_vec![Complex::zero(); self.complex_scratch_length()];
        self.execute_with_scratch(input, output, &mut scratch)
    }

    fn execute_with_scratch(
        &self,
        input: &[T],
        output: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
    ) -> Result<(), ZaftError> {
        crate::util::validate_oof_block_sizes(
            input.len(),
            self.real_length(),
            output.len(),
            self.complex_length(),
        )?;
        let scratch = validate_scratch!(scratch, self.complex_scratch_length());
        for (input, output) in input
            .chunks_exact(self.real_length())
            .zip(output.chunks_exact_mut(self.complex_length()))
        {
            self.child
                .execute_even_r2c_real(input, output, scratch, &self.twiddles)?;
        }
        Ok(())
    }

    fn real_length(&self) -> usize {
        self.length
    }

    fn complex_length(&self) -> usize {
        self.length / 2 + 1
    }

    fn complex_scratch_length(&self) -> usize {
        self.child.scratch_length()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Zaft;
    use crate::r2c::R2CFftEvenInterceptor;
    use crate::r2c::r2c_factory_d::can_fuse_even_r2c_f64;

    #[test]
    fn fused_even_r2c_matches_staged_batch() {
        let length = 32_768;
        if !can_fuse_even_r2c_f64(length) {
            return;
        }
        let baseline = R2CFftEvenInterceptor::<f64>::plan(length).unwrap();
        let fused = Zaft::make_r2c_fft_f64(length).unwrap();
        let required = fused.complex_scratch_length();
        assert_eq!(required, baseline.complex_scratch_length());

        let samples: Vec<_> = (0..2 * length + 2)
            .map(|i| match i % 19 {
                0 => -0.0,
                1 => f64::from_bits(1),
                _ => (i % 97) as f64 / 97.0 - 0.5,
            })
            .collect();
        let input = &samples[1..=2 * length];
        let output_len = 2 * fused.complex_length();
        let guard = Complex::new(1234.0, -789.0);
        let mut expected = vec![guard; output_len + 2];
        let mut actual = expected.clone();
        let mut scratch = vec![guard; required + 2];

        baseline
            .execute_with_scratch(
                input,
                &mut expected[1..=output_len],
                &mut scratch[1..=required],
            )
            .unwrap();
        fused
            .execute_with_scratch(
                input,
                &mut actual[1..=output_len],
                &mut scratch[1..=required],
            )
            .unwrap();
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits())
            );
        }
        assert_eq!((scratch[0], scratch[required + 1]), (guard, guard));
        assert!(
            fused
                .execute_with_scratch(
                    input,
                    &mut actual[1..=output_len],
                    &mut scratch[..required - 1]
                )
                .is_err()
        );
    }

    #[cfg(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    ))]
    #[test]
    fn fused_even_r2c_f32_matches_staged_batch() {
        use crate::r2c::r2c_factory_f::fused_even_r2c_radix_f32;
        for length in [8192, 16_384, 32_768, 65_536] {
            if fused_even_r2c_radix_f32(length).is_none() {
                continue;
            }
            let baseline = R2CFftEvenInterceptor::<f32>::plan(length).unwrap();
            let fused = Zaft::make_r2c_fft_f32(length).unwrap();
            let required = fused.complex_scratch_length();
            assert_eq!(required, baseline.complex_scratch_length());

            let samples: Vec<_> = (0..2 * length + 2)
                .map(|i| match i % 19 {
                    0 => -0.0,
                    1 => f32::from_bits(1),
                    _ => (i % 97) as f32 / 97.0 - 0.5,
                })
                .collect();
            let input = &samples[1..=2 * length];
            let output_len = 2 * fused.complex_length();
            let guard = Complex::new(1234.0, -789.0);
            let mut expected = vec![guard; output_len + 2];
            let mut actual = expected.clone();
            let mut scratch = vec![guard; required + 2];

            baseline
                .execute_with_scratch(
                    input,
                    &mut expected[1..=output_len],
                    &mut scratch[1..=required],
                )
                .unwrap();
            fused
                .execute_with_scratch(
                    input,
                    &mut actual[1..=output_len],
                    &mut scratch[1..=required],
                )
                .unwrap();
            for (k, (a, b)) in actual.iter().zip(&expected).enumerate() {
                // NEON is bit-identical. The staged AVX tail mixes fused and
                // separate multiply-add, so allow a rounding difference there.
                let scale = if cfg!(target_arch = "aarch64") {
                    0.0
                } else {
                    1e-5
                };
                let close = |a: f32, b: f32| a == b || (a - b).abs() <= scale * b.abs().max(1.0);
                assert!(
                    close(a.re, b.re) && close(a.im, b.im),
                    "length={length} k={k} {a} {b}"
                );
            }
            assert_eq!((scratch[0], scratch[required + 1]), (guard, guard));
            assert!(
                fused
                    .execute_with_scratch(
                        input,
                        &mut actual[1..=output_len],
                        &mut scratch[..required - 1]
                    )
                    .is_err()
            );
        }
    }
}
