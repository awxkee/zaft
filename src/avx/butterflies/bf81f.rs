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

use crate::avx::butterflies::shared::{boring_avx_butterfly, gen_butterfly_twiddles_f32};
use crate::avx::mixed::{AvxStoreF, ColumnButterfly9f};
use crate::avx::transpose::transpose_4x9;
use crate::store::BidirectionalStore;
use crate::util::heap_array;
use crate::{FftDirection, FftExecutor, ZaftError};
use num_complex::Complex;
use std::mem::MaybeUninit;

pub(crate) struct AvxButterfly81f {
    direction: FftDirection,
    bf9: ColumnButterfly9f,
    twiddles: Box<[[AvxStoreF; 2]; 24]>,
}

impl AvxButterfly81f {
    pub(crate) fn new(fft_direction: FftDirection) -> Self {
        unsafe { Self::new_init(fft_direction) }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn new_init(fft_direction: FftDirection) -> Self {
        Self {
            direction: fft_direction,
            twiddles: heap_array(
                gen_butterfly_twiddles_f32(9, 9, fft_direction, 81)
                    .iter()
                    .map(|x| x.split())
                    .collect(),
            ),
            bf9: ColumnButterfly9f::new(fft_direction),
        }
    }
}

boring_avx_butterfly!(AvxButterfly81f, f32, 81);

impl AvxButterfly81f {
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) fn run<S: BidirectionalStore<Complex<f32>>>(&self, chunk: &mut S) {
        let mut rows: [AvxStoreF; 9] = [AvxStoreF::zero(); 9];
        let mut scratch = [MaybeUninit::<Complex<f32>>::uninit(); 81];
        unsafe {
            // columns
            for k in 0..2 {
                for i in 0..9 {
                    rows[i] = AvxStoreF::from_complex_ref(chunk.slice_from(i * 9 + k * 4..));
                }

                rows = self.bf9.exec(rows);

                for i in 1..9 {
                    rows[i] = AvxStoreF::mul_by_split(rows[i], self.twiddles[i - 1 + 8 * k]);
                }

                let transposed = transpose_4x9(rows);

                for i in 0..2 {
                    transposed[i * 4].write_u(scratch.get_unchecked_mut(k * 4 * 9 + i * 4..));
                    transposed[i * 4 + 1]
                        .write_u(scratch.get_unchecked_mut((k * 4 + 1) * 9 + i * 4..));
                    transposed[i * 4 + 2]
                        .write_u(scratch.get_unchecked_mut((k * 4 + 2) * 9 + i * 4..));
                    transposed[i * 4 + 3]
                        .write_u(scratch.get_unchecked_mut((k * 4 + 3) * 9 + i * 4..));
                }

                transposed[4 * 2].write_lo1u(scratch.get_unchecked_mut(k * 4 * 9 + 8..));
                transposed[4 * 2 + 1].write_lo1u(scratch.get_unchecked_mut((k * 4 + 1) * 9 + 8..));
                transposed[4 * 2 + 2].write_lo1u(scratch.get_unchecked_mut((k * 4 + 2) * 9 + 8..));
                transposed[4 * 2 + 3].write_lo1u(scratch.get_unchecked_mut((k * 4 + 3) * 9 + 8..));
            }

            {
                for i in 0..9 {
                    rows[i] = AvxStoreF::from_complex(chunk.index(i * 9 + 8));
                }

                rows = self.bf9.exec(rows);

                for i in 1..9 {
                    rows[i] = AvxStoreF::mul_by_split(rows[i], self.twiddles[i - 1 + 8 * 2]);
                }

                let transposed = transpose_4x9(rows);

                for i in 0..2 {
                    transposed[i * 4].write_u(scratch.get_unchecked_mut(8 * 9 + i * 4..));
                }

                transposed[4 * 2].write_lo1u(scratch.get_unchecked_mut(8 * 9 + 8..));
            }

            // rows

            for k in 0..2 {
                for i in 0..9 {
                    rows[i] = AvxStoreF::from_complex_refu(scratch.get_unchecked(i * 9 + k * 4..));
                }
                rows = self.bf9.exec(rows);
                for i in 0..9 {
                    rows[i].write(chunk.slice_from_mut(i * 9 + k * 4..));
                }
            }

            {
                for i in 0..9 {
                    rows[i] = AvxStoreF::from_complexu(scratch.get_unchecked(i * 9 + 8));
                }
                rows = self.bf9.exec(rows);
                for i in 0..9 {
                    rows[i].write_lo1(chunk.slice_from_mut(i * 9 + 8..));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avx::butterflies::{test_avx_butterfly, test_oof_avx_butterfly};

    test_avx_butterfly!(test_avx_butterfly81, f32, AvxButterfly81f, 81, 1e-3);
    test_oof_avx_butterfly!(test_oof_avx_butterfly100, f32, AvxButterfly81f, 81, 1e-3);
}
