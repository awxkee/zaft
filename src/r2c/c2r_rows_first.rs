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
//! Odd mixed-radix real inverse that transforms its rows first.
//!
//! For N = R*W with R odd, take every R-th bin starting at q:
//!
//! ```text
//! Z_q[w] = sum_m X[q + R*m] * exp(2*pi*i*m*w/W)
//! x[w + W*r] = sum_q exp(2*pi*i*q*(w + W*r)/N) * Z_q[w]
//! ```
//!
//! X is Hermitian, which makes the twiddled rows q and R - q conjugates of
//! each other. Only (R + 1)/2 complex inverses of length W are needed, and the
//! radix-R butterflies down the columns produce real samples. This is the
//! odd real forward stage run backwards.
use crate::err::try_vec;
use crate::util::{compute_twiddle, validate_oof_block_sizes, validate_scratch};
use crate::{C2RFftExecutor, FftDirection, FftExecutor, FftSample, ZaftError};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};
use std::sync::Arc;

/// Real samples of neighbouring columns, processed together.
pub(crate) trait Lanes<T>: Copy {
    const COUNT: usize;
    /// # Safety
    /// `ptr` must be readable for one value, and the CPU must support the
    /// lanes' instructions, here and in every method below.
    unsafe fn splat(ptr: *const T) -> Self;
    /// # Safety
    /// `ptr` must be readable for `COUNT` values.
    unsafe fn load(ptr: *const T) -> Self;
    /// Real and imaginary parts of `COUNT` complex values.
    /// # Safety
    /// `ptr` must be readable for `COUNT` values.
    unsafe fn load_complex(ptr: *const Complex<T>) -> (Self, Self);
    /// # Safety
    /// `ptr` must be writable for `COUNT` values.
    unsafe fn store(self, ptr: *mut T);
    /// # Safety
    /// See [`Lanes::splat`].
    unsafe fn add(self, other: Self) -> Self;
    /// # Safety
    /// See [`Lanes::splat`].
    unsafe fn sub(self, other: Self) -> Self;
    /// # Safety
    /// See [`Lanes::splat`].
    unsafe fn mul(self, other: Self) -> Self;
    /// `self + a * b`
    /// # Safety
    /// See [`Lanes::splat`].
    unsafe fn add_mul(self, a: Self, b: Self) -> Self;
    /// `self - a * b`
    /// # Safety
    /// See [`Lanes::splat`].
    unsafe fn sub_mul(self, a: Self, b: Self) -> Self;
}

/// One column at a time, for the columns that do not fill a vector.
#[derive(Copy, Clone)]
struct Single<T>(T);

impl<T: FftSample> Lanes<T> for Single<T> {
    const COUNT: usize = 1;
    #[inline(always)]
    unsafe fn splat(ptr: *const T) -> Self {
        unsafe { Single(*ptr) }
    }
    #[inline(always)]
    unsafe fn load(ptr: *const T) -> Self {
        unsafe { Single(*ptr) }
    }
    #[inline(always)]
    unsafe fn load_complex(ptr: *const Complex<T>) -> (Self, Self) {
        let value = unsafe { *ptr };
        (Single(value.re), Single(value.im))
    }
    #[inline(always)]
    unsafe fn store(self, ptr: *mut T) {
        unsafe { *ptr = self.0 }
    }
    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        Single(self.0 + other.0)
    }
    #[inline(always)]
    unsafe fn sub(self, other: Self) -> Self {
        Single(self.0 - other.0)
    }
    #[inline(always)]
    unsafe fn mul(self, other: Self) -> Self {
        Single(self.0 * other.0)
    }
    #[inline(always)]
    unsafe fn add_mul(self, a: Self, b: Self) -> Self {
        Single(self.0 + a.0 * b.0)
    }
    #[inline(always)]
    unsafe fn sub_mul(self, a: Self, b: Self) -> Self {
        Single(self.0 - a.0 * b.0)
    }
}

macro_rules! vector_lanes {
    ($name: ident, $ty: ty, $vector: ty, $count: expr, $splat: expr, $load: expr, $complex: expr,
     $store: expr, $add: expr, $sub: expr, $mul: expr, $add_mul: expr, $sub_mul: expr) => {
        #[derive(Copy, Clone)]
        pub(crate) struct $name($vector);

        impl Lanes<$ty> for $name {
            const COUNT: usize = $count;
            #[inline(always)]
            unsafe fn splat(ptr: *const $ty) -> Self {
                unsafe { $name($splat(ptr)) }
            }
            #[inline(always)]
            unsafe fn load(ptr: *const $ty) -> Self {
                unsafe { $name($load(ptr)) }
            }
            #[inline(always)]
            unsafe fn load_complex(ptr: *const Complex<$ty>) -> (Self, Self) {
                let (re, im) = unsafe { $complex(ptr.cast::<$ty>()) };
                ($name(re), $name(im))
            }
            #[inline(always)]
            unsafe fn store(self, ptr: *mut $ty) {
                unsafe { $store(ptr, self.0) }
            }
            #[inline(always)]
            unsafe fn add(self, other: Self) -> Self {
                unsafe { $name($add(self.0, other.0)) }
            }
            #[inline(always)]
            unsafe fn sub(self, other: Self) -> Self {
                unsafe { $name($sub(self.0, other.0)) }
            }
            #[inline(always)]
            unsafe fn mul(self, other: Self) -> Self {
                unsafe { $name($mul(self.0, other.0)) }
            }
            #[inline(always)]
            unsafe fn add_mul(self, a: Self, b: Self) -> Self {
                unsafe { $name($add_mul(self.0, a.0, b.0)) }
            }
            #[inline(always)]
            unsafe fn sub_mul(self, a: Self, b: Self) -> Self {
                unsafe { $name($sub_mul(self.0, a.0, b.0)) }
            }
        }
    };
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
mod vectors {
    use super::{Complex, Lanes};
    use std::arch::aarch64::*;

    vector_lanes!(
        LanesF32,
        f32,
        float32x4_t,
        4,
        |p| vld1q_dup_f32(p),
        |p| vld1q_f32(p),
        |p| {
            let v = vld2q_f32(p);
            (v.0, v.1)
        },
        |p, v| vst1q_f32(p, v),
        |a, b| vaddq_f32(a, b),
        |a, b| vsubq_f32(a, b),
        |a, b| vmulq_f32(a, b),
        |c, a, b| vfmaq_f32(c, a, b),
        |c, a, b| vfmsq_f32(c, a, b)
    );
    vector_lanes!(
        LanesF64,
        f64,
        float64x2_t,
        2,
        |p| vld1q_dup_f64(p),
        |p| vld1q_f64(p),
        |p| {
            let v = vld2q_f64(p);
            (v.0, v.1)
        },
        |p, v| vst1q_f64(p, v),
        |a, b| vaddq_f64(a, b),
        |a, b| vsubq_f64(a, b),
        |a, b| vmulq_f64(a, b),
        |c, a, b| vfmaq_f64(c, a, b),
        |c, a, b| vfmsq_f64(c, a, b)
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
mod vectors {
    use super::{Complex, Lanes};
    use std::arch::x86_64::*;

    vector_lanes!(
        LanesF32,
        f32,
        __m256,
        8,
        |p: *const f32| _mm256_broadcast_ss(&*p),
        |p| _mm256_loadu_ps(p),
        |p: *const f32| {
            let a = _mm256_loadu_ps(p);
            let b = _mm256_loadu_ps(p.add(8));
            let lo = _mm256_permute2f128_ps::<0x20>(a, b);
            let hi = _mm256_permute2f128_ps::<0x31>(a, b);
            (
                _mm256_shuffle_ps::<0b10_00_10_00>(lo, hi),
                _mm256_shuffle_ps::<0b11_01_11_01>(lo, hi),
            )
        },
        |p, v| _mm256_storeu_ps(p, v),
        |a, b| _mm256_add_ps(a, b),
        |a, b| _mm256_sub_ps(a, b),
        |a, b| _mm256_mul_ps(a, b),
        |c, a, b| _mm256_fmadd_ps(a, b, c),
        |c, a, b| _mm256_fnmadd_ps(a, b, c)
    );
    vector_lanes!(
        LanesF64,
        f64,
        __m256d,
        4,
        |p: *const f64| _mm256_broadcast_sd(&*p),
        |p| _mm256_loadu_pd(p),
        |p: *const f64| {
            let a = _mm256_loadu_pd(p);
            let b = _mm256_loadu_pd(p.add(4));
            let lo = _mm256_permute2f128_pd::<0x20>(a, b);
            let hi = _mm256_permute2f128_pd::<0x31>(a, b);
            (_mm256_unpacklo_pd(lo, hi), _mm256_unpackhi_pd(lo, hi))
        },
        |p, v| _mm256_storeu_pd(p, v),
        |a, b| _mm256_add_pd(a, b),
        |a, b| _mm256_sub_pd(a, b),
        |a, b| _mm256_mul_pd(a, b),
        |c, a, b| _mm256_fmadd_pd(a, b, c),
        |c, a, b| _mm256_fnmadd_pd(a, b, c)
    );
}

/// Sample types with [`Lanes`] on this target.
pub(crate) trait RowsFirstSample: FftSample {
    type Vector: Lanes<Self> + Send + Sync + 'static;
}
impl RowsFirstSample for f32 {
    type Vector = vectors::LanesF32;
}
impl RowsFirstSample for f64 {
    type Vector = vectors::LanesF64;
}

/// Cosines and sines of `2*pi*q*r/R` for q and r in 1..=R/2, by `[r][q]`.
struct Coefficients<T, const R: usize> {
    cos: [[T; R]; R],
    sin: [[T; R]; R],
}

/// Butterflies for columns `start..` while a whole `V` fits.
///
/// # Safety
///
/// `rows` holds R/2 + 1 rows and `output` R rows of `width` values;
/// `twiddles` holds R/2 pairs of `V` for each step. The CPU must support `V`.
#[inline(always)]
unsafe fn real_columns<T: FftSample, V: Lanes<T>, const R: usize>(
    rows: *const Complex<T>,
    output: *mut T,
    twiddles: *const T,
    coefficients: &Coefficients<T, R>,
    width: usize,
    start: usize,
) -> usize {
    unsafe {
        let mut column = start;
        let mut twiddles = twiddles;
        while column + V::COUNT <= width {
            let first = V::load_complex(rows.add(column)).0;
            let mut re = [first; R];
            let mut im = [first; R];
            let mut sum = first;
            for q in 1..=R / 2 {
                let (a, b) = V::load_complex(rows.add(q * width + column));
                let c = V::load(twiddles);
                let s = V::load(twiddles.add(V::COUNT));
                twiddles = twiddles.add(2 * V::COUNT);
                re[q] = a.mul(c).sub_mul(b, s);
                im[q] = a.mul(s).add_mul(b, c);
                sum = sum.add(re[q]);
            }
            sum.store(output.add(column));
            for r in 1..=R / 2 {
                let (cos, sin) = (&coefficients.cos[r], &coefficients.sin[r]);
                let mut even = first.add_mul(re[1], V::splat(&cos[1]));
                let mut odd = im[1].mul(V::splat(&sin[1]));
                for q in 2..=R / 2 {
                    even = even.add_mul(re[q], V::splat(&cos[q]));
                    odd = odd.add_mul(im[q], V::splat(&sin[q]));
                }
                even.sub(odd).store(output.add(r * width + column));
                even.add(odd).store(output.add((R - r) * width + column));
            }
            column += V::COUNT;
        }
        column
    }
}

/// [`real_columns`] over all columns.
///
/// # Safety
///
/// As there, with the twiddles of the single trailing columns following.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe fn all_columns<T: RowsFirstSample, const R: usize>(
    rows: *const Complex<T>,
    output: *mut T,
    twiddles: *const T,
    coefficients: &Coefficients<T, R>,
    width: usize,
) {
    unsafe {
        let done = real_columns::<T, T::Vector, R>(rows, output, twiddles, coefficients, width, 0);
        let twiddles = twiddles.add(done * (R / 2) * 2);
        real_columns::<T, Single<T>, R>(rows, output, twiddles, coefficients, width, done);
    }
}

pub(crate) struct RowsFirstC2r<T, const R: usize> {
    rows: Arc<dyn FftExecutor<T> + Send + Sync>,
    /// Twice the twiddles: rows q and R - q contribute the same real part.
    twiddles: Vec<T>,
    coefficients: Coefficients<T, R>,
    width: usize,
    /// Scratch for the rows, 0 if they can use the output.
    rows_scratch_length: usize,
}

impl<T: RowsFirstSample, const R: usize> RowsFirstC2r<T, R>
where
    f64: AsPrimitive<T>,
{
    /// `rows` is an odd-length inverse FFT. On x86 the caller has checked
    /// for AVX2 and FMA.
    pub(crate) fn new(rows: Arc<dyn FftExecutor<T> + Send + Sync>) -> Result<Self, ZaftError> {
        const { assert!(R % 2 == 1 && R >= 3) };
        let width = rows.length();
        assert!(!width.is_multiple_of(2), "the row length must be odd");
        assert_eq!(rows.direction(), FftDirection::Inverse);
        #[cfg(target_arch = "x86_64")]
        assert!(crate::util::has_valid_avx());
        let length = width.checked_mul(R).ok_or(ZaftError::Overflow)?;
        // Two scalars per twiddle and R / 2 twiddles per column: less than `length`.
        let count = T::Vector::COUNT;
        let mut twiddles = try_vec![T::zero(); width * (R / 2) * 2];
        let vectors = width - width % count;
        let mut position = 0;
        let mut column = 0;
        while column < width {
            let lanes = if column < vectors { count } else { 1 };
            for q in 1..=R / 2 {
                for lane in 0..lanes {
                    let w =
                        compute_twiddle::<T>(q * (column + lane), length, FftDirection::Inverse);
                    twiddles[position + lane] = w.re + w.re;
                    twiddles[position + lanes + lane] = w.im + w.im;
                }
                position += 2 * lanes;
            }
            column += lanes;
        }

        let mut coefficients = Coefficients {
            cos: [[T::zero(); R]; R],
            sin: [[T::zero(); R]; R],
        };
        for r in 1..=R / 2 {
            for q in 1..=R / 2 {
                let w = compute_twiddle::<T>(q * r % R, R, FftDirection::Inverse);
                coefficients.cos[r][q] = w.re;
                coefficients.sin[r][q] = w.im;
            }
        }

        let rows_scratch_length = if rows.scratch_length() <= length / 2 {
            0
        } else {
            rows.scratch_length()
        };
        Ok(Self {
            rows,
            twiddles,
            coefficients,
            width,
            rows_scratch_length,
        })
    }

    /// Row q takes bins q, q + R, ...; those past the stored half are
    /// conjugates of bins of column R - q.
    fn gather_rows(&self, src: &[Complex<T>], rows: &mut [Complex<T>]) {
        let width = self.width;
        assert_eq!(src.len(), self.complex_length());
        assert_eq!(rows.len(), (R / 2 + 1) * width);
        let (columns, center) = src.as_chunks::<R>();
        for (m, column) in columns.iter().enumerate() {
            // SAFETY: m < width / 2, and every row index is at most R / 2.
            unsafe {
                *rows.get_unchecked_mut(m) = column[0];
                for q in 1..=R / 2 {
                    *rows.get_unchecked_mut(q * width + m) = column[q];
                    *rows.get_unchecked_mut(q * width + width - 1 - m) = column[R - q].conj();
                }
            }
        }
        for (q, &value) in center.iter().enumerate() {
            rows[q * width + width / 2] = value;
        }
        // Row 0 is Hermitian by itself, and its DC is taken as real.
        rows[0].im = T::zero();
        let (lower, upper) = rows[1..width].split_at_mut(width / 2);
        for (dst, src) in upper.iter_mut().rev().zip(lower) {
            *dst = src.conj();
        }
    }
}

impl<T: RowsFirstSample, const R: usize> C2RFftExecutor<T> for RowsFirstC2r<T, R>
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
        let mut scratch = try_vec![Complex::zero(); self.complex_scratch_length()];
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
        let scratch = validate_scratch!(scratch, self.complex_scratch_length());
        let (rows, rows_scratch) = scratch.split_at_mut((R / 2 + 1) * self.width);
        for (src, dst) in input
            .chunks_exact(self.complex_length())
            .zip(output.chunks_exact_mut(self.real_length()))
        {
            self.gather_rows(src, rows);
            let rows_scratch = if self.rows_scratch_length == 0 {
                // SAFETY: Complex<T> is repr(C) with two adjacent T fields,
                // and the odd last sample is left out.
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len() / 2) }
            } else {
                &mut *rows_scratch
            };
            self.rows.execute_with_scratch(rows, rows_scratch)?;
            // SAFETY: the slices have the lengths checked above, the twiddles
            // were laid out for this width, and `new` checked the CPU.
            unsafe {
                all_columns::<T, R>(
                    rows.as_ptr(),
                    dst.as_mut_ptr(),
                    self.twiddles.as_ptr(),
                    &self.coefficients,
                    self.width,
                );
            }
        }
        Ok(())
    }

    #[inline]
    fn real_length(&self) -> usize {
        self.width * R
    }

    #[inline]
    fn complex_length(&self) -> usize {
        self.real_length() / 2 + 1
    }

    #[inline]
    fn complex_scratch_length(&self) -> usize {
        (R / 2 + 1) * self.width + self.rows_scratch_length
    }
}

/// The stage for one of the radices it is compiled for, if the CPU can run it.
pub(crate) fn rows_first_stage<T: RowsFirstSample>(
    radix: usize,
    rows: Arc<dyn FftExecutor<T> + Send + Sync>,
) -> Result<Option<Arc<dyn C2RFftExecutor<T> + Send + Sync>>, ZaftError>
where
    f64: AsPrimitive<T>,
{
    #[cfg(target_arch = "x86_64")]
    if !crate::util::has_valid_avx() {
        return Ok(None);
    }
    macro_rules! stages {
        ($($radix: literal),*) => {
            match radix {
                $($radix => Ok(Some(Arc::new(RowsFirstC2r::<T, $radix>::new(rows)?))),)*
                _ => Ok(None),
            }
        };
    }
    stages!(3, 5, 7, 9, 11, 13, 17, 19, 23, 29, 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Zaft;
    use crate::dft::Dft;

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
    fn test_rows_first_c2r() {
        // Widths of 1 and up leave every count of trailing columns, and 47 is
        // a row length whose scratch does not fit in the output of radix 3.
        for radix in [3usize, 5, 7, 9, 11, 13, 17, 19, 23, 29, 31] {
            for width in [1usize, 3, 5, 7, 9, 11, 15, 25, 47] {
                let n = radix * width;
                let rows = Zaft::make_inverse_fft_f64(width).unwrap();
                if let Some(plan) = rows_first_stage::<f64>(radix, rows).unwrap() {
                    check!(f64, n, plan, 1e-13);
                }
                let rows = Zaft::make_inverse_fft_f32(width).unwrap();
                if let Some(plan) = rows_first_stage::<f32>(radix, rows).unwrap() {
                    check!(f32, n, plan, 2e-6);
                }
            }
        }
    }

    #[test]
    fn test_unsupported_radix_has_no_stage() {
        let rows = Zaft::make_inverse_fft_f32(9).unwrap();
        assert!(rows_first_stage::<f32>(15, rows).unwrap().is_none());
    }
}
