/*
 * // Copyright (c) Radzivon Bartoshyk 11/2025. All rights reserved.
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
#![allow(clippy::needless_range_loop)]

use crate::avx::butterflies::shared::{boring_avx_butterfly, gen_butterfly_twiddles_f64};
use crate::avx::mixed::{AvxStoreD, ColumnButterfly5d, ColumnButterfly7d};
use crate::avx::transpose::transpose_f64x2_2x2;
use crate::store::BidirectionalStore;
use crate::util::inline_array;
use crate::{FftDirection, FftExecutor, ZaftError};
use num_complex::Complex;
use std::arch::x86_64::_mm256_undefined_pd;
use std::mem::MaybeUninit;

pub(crate) struct AvxButterfly35d {
    direction: FftDirection,
    bf5: ColumnButterfly5d,
    bf7: ColumnButterfly7d,
    twiddles: [[AvxStoreD; 2]; 16],
}

impl AvxButterfly35d {
    pub(crate) fn new(fft_direction: FftDirection) -> Self {
        unsafe { Self::new_init(fft_direction) }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn new_init(fft_direction: FftDirection) -> Self {
        Self {
            direction: fft_direction,
            twiddles: inline_array(
                gen_butterfly_twiddles_f64(7, 5, fft_direction, 35)
                    .iter()
                    .map(|x| x.split())
                    .collect(),
            ),
            bf7: ColumnButterfly7d::new(fft_direction),
            bf5: ColumnButterfly5d::new(fft_direction),
        }
    }
}

boring_avx_butterfly!(AvxButterfly35d, f64, 35);

#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn transpose_6x5(
    rows0: [AvxStoreD; 5],
    rows1: [AvxStoreD; 5],
    rows2: [AvxStoreD; 5],
) -> [AvxStoreD; 18] {
    let a0 = transpose_f64x2_2x2(rows0[0].v, rows0[1].v);
    let d0 = transpose_f64x2_2x2(rows0[2].v, rows0[3].v);
    let g0 = transpose_f64x2_2x2(rows0[4].v, _mm256_undefined_pd());

    let b0 = transpose_f64x2_2x2(rows1[0].v, rows1[1].v);
    let e0 = transpose_f64x2_2x2(rows1[2].v, rows1[3].v);
    let h0 = transpose_f64x2_2x2(rows1[4].v, _mm256_undefined_pd());

    let c0 = transpose_f64x2_2x2(rows2[0].v, rows2[1].v);
    let f0 = transpose_f64x2_2x2(rows2[2].v, rows2[3].v);
    let i0 = transpose_f64x2_2x2(rows2[4].v, _mm256_undefined_pd());
    [
        // row 0
        AvxStoreD::raw(a0.0),
        AvxStoreD::raw(a0.1),
        AvxStoreD::raw(b0.0),
        AvxStoreD::raw(b0.1),
        AvxStoreD::raw(c0.0),
        AvxStoreD::raw(c0.1),
        AvxStoreD::raw(d0.0),
        AvxStoreD::raw(d0.1),
        AvxStoreD::raw(e0.0),
        AvxStoreD::raw(e0.1),
        AvxStoreD::raw(f0.0),
        AvxStoreD::raw(f0.1),
        AvxStoreD::raw(g0.0),
        AvxStoreD::raw(g0.1),
        AvxStoreD::raw(h0.0),
        AvxStoreD::raw(h0.1),
        AvxStoreD::raw(i0.0),
        AvxStoreD::raw(i0.1),
    ]
}

impl AvxButterfly35d {
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) fn run<S: BidirectionalStore<Complex<f64>>>(&self, chunk: &mut S) {
        let mut rows0: [AvxStoreD; 5] = [AvxStoreD::zero(); 5];
        let mut rows1: [AvxStoreD; 5] = [AvxStoreD::zero(); 5];
        let mut rows2: [AvxStoreD; 5] = [AvxStoreD::zero(); 5];
        let mut rows7: [AvxStoreD; 7] = [AvxStoreD::zero(); 7];
        let mut scratch = [MaybeUninit::<Complex<f64>>::uninit(); 35];
        unsafe {
            // columns
            {
                for i in 0..5 {
                    rows0[i] = AvxStoreD::from_complex_ref(chunk.slice_from(i * 7..));
                    rows1[i] = AvxStoreD::from_complex_ref(chunk.slice_from(i * 7 + 2..));
                    rows2[i] = AvxStoreD::from_complex_ref(chunk.slice_from(i * 7 + 4..));
                }

                rows0 = self.bf5.exec(rows0);
                rows1 = self.bf5.exec(rows1);
                rows2 = self.bf5.exec(rows2);

                for i in 1..5 {
                    rows0[i] = AvxStoreD::mul_by_split(rows0[i], self.twiddles[i - 1]);
                    rows1[i] = AvxStoreD::mul_by_split(rows1[i], self.twiddles[i - 1 + 4]);
                    rows2[i] = AvxStoreD::mul_by_split(rows2[i], self.twiddles[i - 1 + 8]);
                }

                let transposed = transpose_6x5(rows0, rows1, rows2);

                for i in 0..6 {
                    transposed[i].write_u(scratch.get_unchecked_mut(i * 5..));
                    transposed[i + 6].write_u(scratch.get_unchecked_mut(i * 5 + 2..));
                    transposed[i + 12].write_lou(scratch.get_unchecked_mut(i * 5 + 4..));
                }
            }

            {
                let k = 6;
                for i in 0..5 {
                    rows0[i] = AvxStoreD::from_complex(chunk.index(i * 7 + k));
                }

                rows0 = self.bf5.exec(rows0);

                for i in 1..5 {
                    rows0[i] = AvxStoreD::mul_by_split(rows0[i], self.twiddles[i - 1 + 12]);
                }

                let a0 = transpose_f64x2_2x2(rows0[0].v, rows0[1].v);
                let d0 = transpose_f64x2_2x2(rows0[2].v, rows0[3].v);
                let g0 = transpose_f64x2_2x2(rows0[4].v, _mm256_undefined_pd());

                AvxStoreD::raw(a0.0).write_u(scratch.get_unchecked_mut(6 * 5..));
                AvxStoreD::raw(d0.0).write_u(scratch.get_unchecked_mut(6 * 5 + 2..));
                AvxStoreD::raw(g0.0).write_lou(scratch.get_unchecked_mut(6 * 5 + 4..));
            }

            // rows

            for k in 0..2 {
                for i in 0..7 {
                    rows7[i] = AvxStoreD::from_complex_refu(scratch.get_unchecked(i * 5 + k * 2..));
                }
                rows7 = self.bf7.exec(rows7);
                for i in 0..7 {
                    rows7[i].write(chunk.slice_from_mut(i * 5 + k * 2..));
                }
            }
            {
                let k = 2;
                for i in 0..7 {
                    rows7[i] = AvxStoreD::from_complexu(scratch.get_unchecked(i * 5 + k * 2));
                }
                rows7 = self.bf7.exec(rows7);
                for i in 0..7 {
                    rows7[i].write_lo(chunk.slice_from_mut(i * 5 + k * 2..));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avx::butterflies::test_avx_butterfly;

    test_avx_butterfly!(test_avx_butterfly35_f64, f64, AvxButterfly35d, 35, 1e-3);
}
