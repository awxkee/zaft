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
//! Prime-length real inverse through one real convolution.
use crate::err::try_vec;
use crate::fast_divider::DividerU64;
use crate::prime_factors::{PrimeFactors, primitive_root};
use crate::util::{compute_twiddle, validate_oof_block_sizes, validate_scratch};
use crate::{C2RFftExecutor, FftDirection, FftSample, R2CFftExecutor, ZaftError};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};
use std::sync::Arc;

/// Rader's algorithm for a prime-length complex-to-real FFT, the counterpart
/// of `RadersRfft`.
///
/// For prime `N` with primitive root `g`, `x[g^-p] - X[0]` is a cyclic
/// convolution of length `M = N - 1` between `a[q] = X[g^q]` and
/// `b[q] = w^(g^-q)`.
///
/// Let `H = M / 2`. Because `g^H = -1`, both sequences satisfy
/// `a[q + H] = conj(a[q])`: their real parts are H-periodic and their
/// imaginary parts H-antiperiodic. A periodic and an antiperiodic sequence
/// convolve to zero, so the real sequences `Re(a) + Im(a)` and
/// `Re(b) - Im(b)` already convolve to the output:
///
/// ```text
/// x[g^-p] = X[0] + c2r_M(r2c_M(Re(a) + Im(a)) * r2c_M(Re(b) - Im(b)) / M)[p]
/// ```
///
/// The indices used below are shifted by one: position p holds `g^(p + 1)` of
/// the input and `g^-(p + 1)` of the output.
pub(crate) struct RadersC2r<T> {
    convolve_r2c: Arc<dyn R2CFftExecutor<T> + Send + Sync>,
    convolve_c2r: Arc<dyn C2RFftExecutor<T> + Send + Sync>,
    /// Spectrum of the real kernel, scaled by 1/M; H + 1 entries.
    kernel: Vec<Complex<T>>,
    /// Stored bin for convolution positions 0..H, and +1 or -1 when the
    /// position needs that bin or its conjugate.
    input: Vec<(u32, T)>,
    /// Output sample `j + 1` is at convolution position `output_indices[j]`.
    output_indices: Vec<u32>,
    execution_length: usize,
    scratch_length: usize,
}

impl<T: FftSample> RadersC2r<T>
where
    f64: AsPrimitive<T>,
{
    /// Both convolution transforms must have real length N - 1.
    pub(crate) fn new(
        size: usize,
        convolve_r2c: Arc<dyn R2CFftExecutor<T> + Send + Sync>,
        convolve_c2r: Arc<dyn C2RFftExecutor<T> + Send + Sync>,
    ) -> Result<Self, ZaftError> {
        assert!(
            size >= 3 && PrimeFactors::from_number(size as u64).is_prime(),
            "Rader's C2R requires an odd prime"
        );
        assert!(size <= u32::MAX as usize, "Rader's C2R uses 32-bit indices");
        let m = size - 1;
        let h = m / 2;
        assert_eq!(convolve_r2c.real_length(), m);
        assert_eq!(convolve_c2r.real_length(), m);

        let divider = DividerU64::new(size as u64);
        let root =
            primitive_root(size as u64).ok_or(ZaftError::CantFindPrimitiveRootFor(size as u64))?;

        let one: T = 1f64.as_();
        let scale: T = (1f64 / m as f64).as_();
        let mut input = try_vec![(0u32, one); h];
        let mut output_indices = try_vec![0u32; m];
        // Re(b) and Im(b), with the powers of g^-1 read backwards from those of g.
        let mut b_re = try_vec![T::zero(); m];
        let mut b_im = try_vec![T::zero(); m];
        let mut power = 1u64;
        for q in 0..m {
            power = (power * root) % divider;
            // power = g^(q + 1) = g^-(m - 1 - q)
            let position = m - 1 - q;
            let w = compute_twiddle::<T>(power as usize, size, FftDirection::Inverse) * scale;
            b_re[position] = w.re;
            b_im[position] = -w.im;
            // and it is the output of position p with p + 1 = m - 1 - q (mod m).
            output_indices[power as usize - 1] = ((position + m - 1) % m) as u32;
            if let Some(entry) = input.get_mut(q) {
                *entry = if power as usize <= h {
                    (power as u32, one)
                } else {
                    ((size - power as usize) as u32, -one)
                };
            }
        }

        // Re(b) only has even bins and Im(b) only odd ones. Transformed apart,
        // the bins known to be zero do not pick up rounding noise.
        let mut kernel = try_vec![Complex::<T>::zero(); h + 1];
        let mut odd = try_vec![Complex::<T>::zero(); h + 1];
        convolve_r2c.execute(&b_re, &mut kernel)?;
        convolve_r2c.execute(&b_im, &mut odd)?;
        for (dst, &src) in kernel.iter_mut().zip(&odd).skip(1).step_by(2) {
            *dst = src;
        }

        let scratch_length = convolve_r2c
            .complex_scratch_length()
            .max(convolve_c2r.complex_scratch_length())
            .checked_add(size)
            .ok_or(ZaftError::Overflow)?;
        Ok(Self {
            convolve_r2c,
            convolve_c2r,
            kernel,
            input,
            output_indices,
            execution_length: size,
            scratch_length,
        })
    }
}

impl<T: FftSample> C2RFftExecutor<T> for RadersC2r<T>
where
    f64: AsPrimitive<T>,
{
    fn execute(&self, input: &[Complex<T>], output: &mut [T]) -> Result<(), ZaftError> {
        validate_oof_block_sizes(
            input.len(),
            self.complex_length(),
            output.len(),
            self.real_length(),
        )?;
        let mut scratch = try_vec![Complex::zero(); self.scratch_length];
        self.execute_with_scratch(input, output, &mut scratch)
    }

    fn execute_with_scratch(
        &self,
        input: &[Complex<T>],
        output: &mut [T],
        scratch: &mut [Complex<T>],
    ) -> Result<(), ZaftError> {
        validate_oof_block_sizes(
            input.len(),
            self.complex_length(),
            output.len(),
            self.real_length(),
        )?;
        let scratch = validate_scratch!(scratch, self.scratch_length);
        let h = self.execution_length / 2;
        let (spectrum, rem) = scratch.split_at_mut(h + 1);
        // M reals take the room of H complex values.
        let (samples, convolve_scratch) = rem.split_at_mut(h);
        // SAFETY: Complex<T> is repr(C) with two adjacent T fields.
        let samples: &mut [T] =
            unsafe { std::slice::from_raw_parts_mut(samples.as_mut_ptr().cast(), 2 * h) };

        for (src, dst) in input
            .chunks_exact(self.complex_length())
            .zip(output.chunks_exact_mut(self.execution_length))
        {
            // The imaginary part of DC is ignored.
            let dc = src[0].re;
            let (lo, hi) = samples.split_at_mut(h);
            for ((lo, hi), &(bin, sign)) in lo.iter_mut().zip(hi).zip(&self.input) {
                // SAFETY: the constructor stores bins in 1..=H and src has H + 1.
                let value = unsafe { *src.get_unchecked(bin as usize) };
                let im = value.im * sign;
                *lo = value.re + im;
                *hi = value.re - im;
            }
            self.convolve_r2c
                .execute_with_scratch(samples, spectrum, convolve_scratch)?;
            let sum = spectrum[0].re;
            for (value, &k) in spectrum.iter_mut().zip(&self.kernel) {
                *value = *value * k;
            }
            // A constant added to every output sample.
            spectrum[0].re = spectrum[0].re + dc;
            self.convolve_c2r
                .execute_with_scratch(spectrum, samples, convolve_scratch)?;

            let (first, rest) = dst.split_first_mut().unwrap();
            *first = dc + sum;
            for (dst, &position) in rest.iter_mut().zip(&self.output_indices) {
                // SAFETY: positions are in 0..M, the length of samples.
                *dst = unsafe { *samples.get_unchecked(position as usize) };
            }
        }
        Ok(())
    }

    #[inline]
    fn real_length(&self) -> usize {
        self.execution_length
    }

    #[inline]
    fn complex_length(&self) -> usize {
        self.execution_length / 2 + 1
    }

    #[inline]
    fn complex_scratch_length(&self) -> usize {
        self.scratch_length
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dft::Dft;
    use crate::{FftExecutor, Zaft};

    /// Hermitian half spectra for an impulse, DC, single tones and noise, as a
    /// batch, with NaN where DC's imaginary part must be ignored, and the
    /// inverse DFT of each.
    fn cases(n: usize) -> (Vec<Complex<f64>>, Vec<f64>) {
        let bins = n / 2 + 1;
        let mut spectra = vec![Complex::new(0.0, 0.0); bins * 6];
        spectra[0].re = 1.0;
        spectra[bins + 1] = Complex::new(0.0, 1.0);
        spectra[3 * bins - 1] = Complex::new(0.5, -1.0);
        spectra[3 * bins..4 * bins].fill(Complex::new(1.0, 0.0));
        for (i, value) in spectra[4 * bins..].iter_mut().enumerate() {
            *value = Complex::new(
                ((i * 7919 + 13) % 1009) as f64 / 504.5 - 1.0,
                ((i * 6101 + 5) % 997) as f64 / 498.5 - 1.0,
            );
        }
        let mut expected = Vec::new();
        for spectrum in spectra.chunks_exact_mut(bins) {
            let mut full = vec![Complex::new(spectrum[0].re, 0.0); n];
            for k in 1..bins {
                full[k] = spectrum[k];
                full[n - k] = spectrum[k].conj();
            }
            Dft::new(n, FftDirection::Inverse)
                .unwrap()
                .execute(&mut full)
                .unwrap();
            expected.extend(full.iter().map(|v| v.re));
            spectrum[0].im = f64::NAN;
        }
        (spectra, expected)
    }

    macro_rules! check {
        ($t: ty, $n: expr, $plan: expr, $tolerance: expr) => {{
            let (n, plan) = ($n, $plan);
            assert_eq!(plan.real_length(), n);
            let (spectra, expected) = cases(n);
            let input = spectra
                .iter()
                .map(|v| Complex::new(v.re as $t, v.im as $t))
                .collect::<Vec<_>>();
            let mut output = vec![<$t>::NAN; expected.len()];
            let poison = Complex::new(<$t>::NAN, <$t>::NAN);
            let mut scratch = vec![poison; plan.complex_scratch_length()];
            plan.execute_with_scratch(&input, &mut output, &mut scratch)
                .unwrap();
            for (i, (&a, &b)) in output.iter().zip(&expected).enumerate() {
                assert!(
                    (a as f64 - b).abs() < $tolerance * n as f64,
                    "{} n {n} block {} sample {}: {a} != {b}",
                    stringify!($t),
                    i / n,
                    i % n
                );
            }
            let mut allocated = vec![<$t>::NAN; expected.len()];
            plan.execute(&input, &mut allocated).unwrap();
            assert_eq!(output, allocated);
            assert!(matches!(
                plan.execute_with_scratch(&input, &mut output, &mut scratch[1..]),
                Err(ZaftError::ScratchBufferIsTooSmall(_, _))
            ));
            assert!(plan.execute(&input[1..], &mut output).is_err());
        }};
    }

    #[test]
    fn test_raders_c2r() {
        // Both parities of (N - 1) / 2.
        for n in [3usize, 5, 7, 11, 13, 17, 19, 43, 59, 101, 103, 257, 1009] {
            let plan = RadersC2r::new(
                n,
                Zaft::make_r2c_fft_f64(n - 1).unwrap(),
                Zaft::make_c2r_fft_f64(n - 1).unwrap(),
            );
            check!(f64, n, plan.unwrap(), 1e-13);
            let plan = RadersC2r::new(
                n,
                Zaft::make_r2c_fft_f32(n - 1).unwrap(),
                Zaft::make_c2r_fft_f32(n - 1).unwrap(),
            );
            check!(f32, n, plan.unwrap(), 2e-6);
        }
    }
}
