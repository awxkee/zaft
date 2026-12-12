/*
 * // Copyright (c) Radzivon Bartoshyk 12/2025. All rights reserved.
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

use crate::avx::butterflies::shared::{
    boring_avx_butterfly, gen_butterfly_separate_cols_twiddles_f64, gen_butterfly_twiddles_f64,
};
use crate::avx::mixed::{AvxStoreD, ColumnButterfly5d};
use crate::avx::transpose::transpose_f64x2_2x5;
use crate::store::BidirectionalStore;
use crate::util::heap_array;
use crate::{FftDirection, FftExecutor, ZaftError};
use num_complex::Complex;
use std::mem::MaybeUninit;

pub(crate) struct ColumnButterfly25d {
    bf5: ColumnButterfly5d,
    twiddles: [AvxStoreD; 9],
}

impl ColumnButterfly25d {
    pub(crate) fn new(fft_direction: FftDirection) -> Self {
        unsafe { Self::new_init(fft_direction) }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    fn new_init(fft_direction: FftDirection) -> Self {
        let old = gen_butterfly_separate_cols_twiddles_f64(5, 5, fft_direction, 25);
        let twiddles = [
            old[4], old[5], old[6], old[7], // s1 twiddles / s2[1] / s3[1] / s4[1]
            old[10], old[11], // s2[3], s2[4] / s3[2] / s4[2]
            old[14], old[15], // s3[3], s3[4] / s4[3]
            old[19], // s4[4]
        ];
        Self {
            twiddles,
            bf5: ColumnButterfly5d::new(fft_direction),
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    fn exec(&self, src: &[MaybeUninit<Complex<f64>>], dst: &mut [Complex<f64>]) {
        macro_rules! load {
            ($src: expr, $idx: expr) => {{ unsafe { AvxStoreD::from_complex_refu($src.get_unchecked($idx * 5..)) } }};
        }

        macro_rules! store {
            ($v: expr, $idx: expr, $dst: expr) => {{ unsafe { $v.write($dst.get_unchecked_mut($idx * 5..)) } }};
        }

        let mut s1 = self.bf5.exec([
            load!(src, 1),
            load!(src, 6),
            load!(src, 11),
            load!(src, 16),
            load!(src, 21),
        ]);
        for i in 1..5 {
            s1[i] = AvxStoreD::mul_by_complex(s1[i], self.twiddles[i - 1]);
        }
        let mut s2 = self.bf5.exec([
            load!(src, 2),
            load!(src, 7),
            load!(src, 12),
            load!(src, 17),
            load!(src, 22),
        ]);
        s2[1] = AvxStoreD::mul_by_complex(s2[1], self.twiddles[1]);
        s2[2] = AvxStoreD::mul_by_complex(s2[2], self.twiddles[3]);
        s2[3] = AvxStoreD::mul_by_complex(s2[3], self.twiddles[4]);
        s2[4] = AvxStoreD::mul_by_complex(s2[4], self.twiddles[5]);
        let mut s3 = self.bf5.exec([
            load!(src, 3),
            load!(src, 8),
            load!(src, 13),
            load!(src, 18),
            load!(src, 23),
        ]);
        s3[1] = AvxStoreD::mul_by_complex(s3[1], self.twiddles[2]);
        s3[2] = AvxStoreD::mul_by_complex(s3[2], self.twiddles[4]);
        s3[3] = AvxStoreD::mul_by_complex(s3[3], self.twiddles[6]);
        s3[4] = AvxStoreD::mul_by_complex(s3[4], self.twiddles[7]);
        let mut s4 = self.bf5.exec([
            load!(src, 4),
            load!(src, 9),
            load!(src, 14),
            load!(src, 19),
            load!(src, 24),
        ]);
        s4[1] = AvxStoreD::mul_by_complex(s4[1], self.twiddles[3]);
        s4[2] = AvxStoreD::mul_by_complex(s4[2], self.twiddles[5]);
        s4[3] = AvxStoreD::mul_by_complex(s4[3], self.twiddles[7]);
        s4[4] = AvxStoreD::mul_by_complex(s4[4], self.twiddles[8]);

        let s0 = self.bf5.exec([
            load!(src, 0),
            load!(src, 5),
            load!(src, 10),
            load!(src, 15),
            load!(src, 20),
        ]);

        let z0 = self.bf5.exec([s0[0], s1[0], s2[0], s3[0], s4[0]]);
        for i in 0..5 {
            store!(z0[i], i * 5, dst);
        }
        let z1 = self.bf5.exec([s0[1], s1[1], s2[1], s3[1], s4[1]]);
        for i in 0..5 {
            store!(z1[i], i * 5 + 1, dst);
        }
        let z2 = self.bf5.exec([s0[2], s1[2], s2[2], s3[2], s4[2]]);
        for i in 0..5 {
            store!(z2[i], i * 5 + 2, dst);
        }
        let z3 = self.bf5.exec([s0[3], s1[3], s2[3], s3[3], s4[3]]);
        for i in 0..5 {
            store!(z3[i], i * 5 + 3, dst);
        }
        let z4 = self.bf5.exec([s0[4], s1[4], s2[4], s3[4], s4[4]]);
        for i in 0..5 {
            store!(z4[i], i * 5 + 4, dst);
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    fn exech(&self, src: &[MaybeUninit<Complex<f64>>], dst: &mut [Complex<f64>]) {
        macro_rules! load {
            ($src: expr, $idx: expr) => {{ unsafe { AvxStoreD::from_complexu($src.get_unchecked($idx * 5)) } }};
        }

        macro_rules! store {
            ($v: expr, $idx: expr, $dst: expr) => {{ unsafe { $v.write_lo($dst.get_unchecked_mut($idx * 5..)) } }};
        }

        let mut s1 = self.bf5.exec([
            load!(src, 1),
            load!(src, 6),
            load!(src, 11),
            load!(src, 16),
            load!(src, 21),
        ]);
        for i in 1..5 {
            s1[i] = AvxStoreD::mul_by_complex(s1[i], self.twiddles[i - 1]);
        }
        let mut s2 = self.bf5.exec([
            load!(src, 2),
            load!(src, 7),
            load!(src, 12),
            load!(src, 17),
            load!(src, 22),
        ]);
        s2[1] = AvxStoreD::mul_by_complex(s2[1], self.twiddles[1]);
        s2[2] = AvxStoreD::mul_by_complex(s2[2], self.twiddles[3]);
        s2[3] = AvxStoreD::mul_by_complex(s2[3], self.twiddles[4]);
        s2[4] = AvxStoreD::mul_by_complex(s2[4], self.twiddles[5]);
        let mut s3 = self.bf5.exec([
            load!(src, 3),
            load!(src, 8),
            load!(src, 13),
            load!(src, 18),
            load!(src, 23),
        ]);
        s3[1] = AvxStoreD::mul_by_complex(s3[1], self.twiddles[2]);
        s3[2] = AvxStoreD::mul_by_complex(s3[2], self.twiddles[4]);
        s3[3] = AvxStoreD::mul_by_complex(s3[3], self.twiddles[6]);
        s3[4] = AvxStoreD::mul_by_complex(s3[4], self.twiddles[7]);
        let mut s4 = self.bf5.exec([
            load!(src, 4),
            load!(src, 9),
            load!(src, 14),
            load!(src, 19),
            load!(src, 24),
        ]);
        s4[1] = AvxStoreD::mul_by_complex(s4[1], self.twiddles[3]);
        s4[2] = AvxStoreD::mul_by_complex(s4[2], self.twiddles[5]);
        s4[3] = AvxStoreD::mul_by_complex(s4[3], self.twiddles[7]);
        s4[4] = AvxStoreD::mul_by_complex(s4[4], self.twiddles[8]);

        let s0 = self.bf5.exec([
            load!(src, 0),
            load!(src, 5),
            load!(src, 10),
            load!(src, 15),
            load!(src, 20),
        ]);

        let z0 = self.bf5.exec([s0[0], s1[0], s2[0], s3[0], s4[0]]);
        for i in 0..5 {
            store!(z0[i], i * 5, dst);
        }
        let z1 = self.bf5.exec([s0[1], s1[1], s2[1], s3[1], s4[1]]);
        for i in 0..5 {
            store!(z1[i], i * 5 + 1, dst);
        }
        let z2 = self.bf5.exec([s0[2], s1[2], s2[2], s3[2], s4[2]]);
        for i in 0..5 {
            store!(z2[i], i * 5 + 2, dst);
        }
        let z3 = self.bf5.exec([s0[3], s1[3], s2[3], s3[3], s4[3]]);
        for i in 0..5 {
            store!(z3[i], i * 5 + 3, dst);
        }
        let z4 = self.bf5.exec([s0[4], s1[4], s2[4], s3[4], s4[4]]);
        for i in 0..5 {
            store!(z4[i], i * 5 + 4, dst);
        }
    }
}

pub(crate) struct AvxButterfly125d {
    direction: FftDirection,
    bf25: ColumnButterfly25d,
    twiddles: Box<[AvxStoreD; 52]>,
}

impl AvxButterfly125d {
    pub(crate) fn new(fft_direction: FftDirection) -> Self {
        unsafe { Self::new_init(fft_direction) }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    fn new_init(fft_direction: FftDirection) -> Self {
        Self {
            direction: fft_direction,
            twiddles: heap_array(gen_butterfly_twiddles_f64(25, 5, fft_direction, 125)),
            bf25: ColumnButterfly25d::new(fft_direction),
        }
    }
}

boring_avx_butterfly!(AvxButterfly125d, f64, 125);

impl AvxButterfly125d {
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) fn run<S: BidirectionalStore<Complex<f64>>>(&self, chunk: &mut S) {
        let mut rows: [AvxStoreD; 5] = [AvxStoreD::zero(); 5];
        let mut scratch = [MaybeUninit::<Complex<f64>>::uninit(); 125];
        unsafe {
            // columns
            for k in 0..12 {
                for i in 0..5 {
                    rows[i] = AvxStoreD::from_complex_ref(chunk.slice_from(i * 25 + k * 2..));
                }

                rows = self.bf25.bf5.exec(rows);

                for i in 1..5 {
                    rows[i] = AvxStoreD::mul_by_complex(rows[i], self.twiddles[i - 1 + 4 * k]);
                }

                let transposed = transpose_f64x2_2x5(rows);

                for i in 0..2 {
                    transposed[i * 2].write_u(scratch.get_unchecked_mut(k * 2 * 5 + i * 2..));
                    transposed[i * 2 + 1]
                        .write_u(scratch.get_unchecked_mut((k * 2 + 1) * 5 + i * 2..));
                }

                transposed[4].write_lou(scratch.get_unchecked_mut(k * 2 * 5 + 4..));
                transposed[5].write_lou(scratch.get_unchecked_mut((k * 2 + 1) * 5 + 4..));
            }

            {
                let k = 12;
                for i in 0..5 {
                    rows[i] = AvxStoreD::from_complex(chunk.index(i * 25 + k * 2));
                }

                rows = self.bf25.bf5.exec(rows);

                for i in 1..5 {
                    rows[i] = AvxStoreD::mul_by_complex(rows[i], self.twiddles[i - 1 + 4 * k]);
                }

                let transposed = transpose_f64x2_2x5(rows);

                transposed[0].write_u(scratch.get_unchecked_mut(k * 2 * 5..));
                transposed[2].write_u(scratch.get_unchecked_mut(k * 2 * 5 + 2..));
                transposed[4].write_lou(scratch.get_unchecked_mut(k * 2 * 5 + 4..));
            }

            // rows

            for k in 0..2 {
                self.bf25.exec(
                    scratch.get_unchecked(k * 2..),
                    chunk.slice_from_mut(k * 2..),
                );
            }

            {
                let k = 2;
                self.bf25.exech(
                    scratch.get_unchecked(k * 2..),
                    chunk.slice_from_mut(k * 2..),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avx::butterflies::{test_avx_butterfly, test_oof_avx_butterfly};

    test_avx_butterfly!(test_neon_butterfly125, f64, AvxButterfly125d, 125, 1e-4);
    test_oof_avx_butterfly!(test_oof_neon_butterfly125, f64, AvxButterfly125d, 125, 1e-4);
}
