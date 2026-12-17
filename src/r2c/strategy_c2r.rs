/*
 * // Copyright (c) Radzivon Bartoshyk 3/2026. All rights reserved.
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
use crate::prime_factors::PrimeFactors;
use crate::r2c::c2r_bluestein::BluesteinC2r;
use crate::r2c::c2r_twiddles::C2RTwiddlesFactory;
use crate::r2c::{C2RFftEvenInterceptor, C2RFftOddInterceptor, OneSizedRealFft};
#[cfg(not(target_arch = "wasm32"))]
use crate::r2c::{c2r_raders::RadersC2r, strategy_r2c};
use crate::{C2RFftExecutor, FftDirection, FftExecutor, FftSample, Zaft, ZaftError};
use num_traits::AsPrimitive;
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
const LARGEST_PRIME_CODELET: usize = 41;

fn is_apple_f32<T: FftSample>() -> bool {
    cfg!(all(target_arch = "aarch64", target_vendor = "apple"))
        && std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>()
}

/// Radix of the rows-first stage for an odd length, or `None` where another
/// plan is faster or the radix has no stage.
///
/// The order was fitted to every odd composite below 700 and some 70 longer
/// ones on Apple M3 (with and without FCMA), Neoverse with FCMA and AMD EPYC
/// with AVX2. It stays within about 4% of the best radix on average.
fn rows_first_radix<T: FftSample>(len: usize) -> Option<usize> {
    // Large primes first: they would leave a costly prime to the rows.
    const ORDER: [usize; 11] = [31, 29, 23, 19, 17, 13, 11, 9, 7, 5, 3];

    let apple_f32 = is_apple_f32::<T>();
    let avx_f32 = cfg!(target_arch = "x86_64")
        && std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>();
    // Single-precision lengths whose codelet measured faster.
    if len == 9
        || (apple_f32 && (len < 33 || matches!(len, 35 | 49)))
        || (avx_f32 && matches!(len, 27 | 35 | 49))
    {
        return None;
    }
    let mut smallest = None;
    for radix in ORDER {
        if !len.is_multiple_of(radix) || len == radix {
            continue;
        }
        let width = len / radix;
        // The AVX2 single-precision plans for short rows with a factor of 13
        // are slow enough that another radix wins.
        if avx_f32 && radix == 13 && width < 128 && width.is_multiple_of(13) {
            continue;
        }
        smallest = Some(radix);
        // The shortest rows cost too much on Apple cores. Only a factor of 3
        // leaves rows long enough at these lengths; the widest radix, with the
        // fewest rows to transform, is the next best.
        if apple_f32 && len < 100 && !len.is_multiple_of(3) {
            break;
        }
        if width >= radix && !(apple_f32 && width < 16) {
            break;
        }
    }
    smallest
}

fn odd_complex_leaf<T: FftSample>(
    len: usize,
) -> Result<Option<Arc<dyn FftExecutor<T> + Send + Sync>>, ZaftError>
where
    f64: AsPrimitive<T>,
{
    // Preserve direct codelets before considering the shared prime policy.
    if let Some(fft) = Zaft::plan_butterfly(len, FftDirection::Inverse) {
        return fft.map(Some);
    }
    if PrimeFactors::from_number(len as u64).is_prime() {
        #[cfg(not(target_arch = "wasm32"))]
        let use_bluestein = Zaft::prime_uses_bluestein(len);
        // The complex wasm planner already uses Bluestein for all remaining primes.
        #[cfg(target_arch = "wasm32")]
        let use_bluestein = true;
        if use_bluestein {
            return Ok(None);
        }
    }
    Zaft::strategy(len, FftDirection::Inverse).map(Some)
}

fn odd_bluestein_leaf<T: FftSample>(
    len: usize,
) -> Result<Arc<dyn C2RFftExecutor<T> + Send + Sync>, ZaftError>
where
    f64: AsPrimitive<T>,
{
    let min_len = crate::util::checked_bluestein_rfft_convolution_len(len)?;
    let inner_len = crate::bluestein::choose_bluestein_inner_len(min_len)?;
    let inner = Zaft::strategy(inner_len, FftDirection::Inverse)?;
    Ok(Arc::new(BluesteinC2r::new(len, inner)?))
}

pub(crate) fn strategy_c2r<T: FftSample + C2RTwiddlesFactory<T>>(
    len: usize,
) -> Result<Arc<dyn C2RFftExecutor<T> + Send + Sync>, ZaftError>
where
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    if len == 0 {
        return Err(ZaftError::ZeroSizedFft);
    }
    if len == 1 {
        return Ok(Arc::new(OneSizedRealFft {
            phantom_data: Default::default(),
        }));
    }
    if len.is_multiple_of(2) {
        C2RFftEvenInterceptor::install(len, Zaft::strategy(len / 2, FftDirection::Inverse)?)
            .map(|x| Arc::new(x) as Arc<dyn C2RFftExecutor<T> + Send + Sync>)
    } else {
        if let Some(radix) = rows_first_radix::<T>(len) {
            let rows = Zaft::strategy(len / radix, FftDirection::Inverse)?;
            if let Some(plan) = T::c2r_rows_first(radix, rows)? {
                return Ok(plan);
            }
        }
        // Primes with a codelet keep it, and 43 keeps the complex inverse where
        // that measured faster.
        #[cfg(not(target_arch = "wasm32"))]
        if len > LARGEST_PRIME_CODELET
            && !(len == 43 && is_apple_f32::<T>())
            && PrimeFactors::from_number(len as u64).is_prime()
            && !Zaft::prime_uses_bluestein(len)
        {
            return Ok(Arc::new(RadersC2r::new(
                len,
                strategy_r2c(len - 1)?,
                strategy_c2r(len - 1)?,
            )?));
        }

        match odd_complex_leaf(len)? {
            Some(complex) => Ok(Arc::new(C2RFftOddInterceptor::install(len, complex)?)),
            None => odd_bluestein_leaf(len),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Zaft;
    use num_complex::Complex;

    #[test]
    fn test_odd_c2r_keeps_quiet_samples() {
        let n = 2187;
        let plan = Zaft::make_c2r_fft_f32(n).unwrap();
        let mut input = vec![Complex::default(); plan.complex_length()];
        input[1].re = 1.0;
        input[5].re = 1e7;
        input[5 + n / 3].re = -1e7;
        let mut output = vec![f32::NAN; n];
        plan.execute(&input, &mut output).unwrap();

        // The two large bins differ by n/3, so they cancel at every third sample.
        for (index, &actual) in output.iter().enumerate().step_by(3) {
            let angle = std::f64::consts::TAU * index as f64 / n as f64;
            let expected = (2.0 * angle.cos()) as f32;
            assert!(
                (actual - expected).abs() < 1e-4,
                "sample {index}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn test_odd_c2r_roundtrip() {
        for n in [45usize, 105, 315, 511, 513, 789, 1527, 6561, 59049] {
            let source: Vec<_> = (0..n * 2).map(|i| (i % 97) as f64 / 97.0 - 0.5).collect();
            let forward = Zaft::make_r2c_fft_f64(n).unwrap();
            let mut spectra = vec![Complex::default(); forward.complex_length() * 2];
            forward.execute(&source, &mut spectra).unwrap();
            let mut output = vec![f64::NAN; source.len()];
            Zaft::make_c2r_fft_f64(n)
                .unwrap()
                .execute(&spectra, &mut output)
                .unwrap();
            for (a, b) in source.iter().zip(&output) {
                assert!((a - b / n as f64).abs() < 1e-12, "f64 n {n}");
            }

            let source: Vec<_> = source.iter().map(|&x| x as f32).collect();
            let forward = Zaft::make_r2c_fft_f32(n).unwrap();
            let mut spectra = vec![Complex::default(); forward.complex_length() * 2];
            forward.execute(&source, &mut spectra).unwrap();
            let mut output = vec![f32::NAN; source.len()];
            Zaft::make_c2r_fft_f32(n)
                .unwrap()
                .execute(&spectra, &mut output)
                .unwrap();
            for (a, b) in source.iter().zip(&output) {
                assert!((a - b / n as f32).abs() < 1e-5, "f32 n {n}");
            }
        }
    }

    #[test]
    fn test_odd_c2r_plans_match_complex_inverse() {
        // Every route: codelets, rows-first stages, Rader, Bluestein.
        for n in (1..=701usize).step_by(2).chain([
            845, 1009, 1183, 1451, 1517, 2001, 3125, 4001, 6561, 9009, 12289, 50625, 65537,
        ]) {
            let mut input = (0..n / 2 + 1)
                .map(|i| {
                    Complex::new(
                        ((i * 7919 + 13) % 1009) as f64 / 504.5 - 1.0,
                        ((i * 6101 + 5) % 997) as f64 / 498.5 - 1.0,
                    )
                })
                .collect::<Vec<_>>();
            input[0].im = 0.0;
            let mut reference = vec![input[0]; n];
            for k in 1..input.len() {
                reference[k] = input[k];
                reference[n - k] = input[k].conj();
            }
            Zaft::make_inverse_fft_f64(n)
                .unwrap()
                .execute(&mut reference)
                .unwrap();
            let mut output = vec![0.0f64; n];
            Zaft::make_c2r_fft_f64(n)
                .unwrap()
                .execute(&input, &mut output)
                .unwrap();
            let input = input
                .iter()
                .map(|v| Complex::new(v.re as f32, v.im as f32))
                .collect::<Vec<_>>();
            let mut output_f32 = vec![0.0f32; n];
            Zaft::make_c2r_fft_f32(n)
                .unwrap()
                .execute(&input, &mut output_f32)
                .unwrap();
            let (mut error, mut error_f32, mut norm) = (0.0f64, 0.0f64, 0.0f64);
            for ((r, &a), &b) in reference.iter().zip(&output).zip(&output_f32) {
                error += (r.re - a).powi(2);
                error_f32 += (r.re - b as f64).powi(2);
                norm += r.re.powi(2);
            }
            assert!((error / norm).sqrt() < 1e-14, "f64 n {n}");
            assert!((error_f32 / norm).sqrt() < 3e-6, "f32 n {n}");
        }
    }
}
