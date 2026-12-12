/*
 * // Copyright (c) Radzivon Bartoshyk 01/2026. All rights reserved.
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

use crate::neon::butterflies::shared::{boring_neon_butterfly, gen_butterfly_twiddles_f32};
use crate::neon::mixed::NeonStoreF;
use crate::neon::transpose::transpose_2x12;
use crate::store::BidirectionalStore;
use crate::util::heap_array;
use crate::{FftDirection, FftExecutor, ZaftError};
use num_complex::Complex;
use std::mem::MaybeUninit;

macro_rules! gen_bf216f {
    ($name: ident, $features: literal, $internal_bf18: ident, $internal_bf12: ident, $mul: ident) => {
        use crate::neon::mixed::{$internal_bf12, $internal_bf18};

        pub(crate) struct $name {
            direction: FftDirection,
            bf18: $internal_bf18,
            bf12: $internal_bf12,
            twiddles: Box<[NeonStoreF; 99]>,
        }

        impl $name {
            pub(crate) fn new(fft_direction: FftDirection) -> Self {
                Self {
                    direction: fft_direction,
                    twiddles: heap_array(gen_butterfly_twiddles_f32(18, 12, fft_direction, 216)),
                    bf18: $internal_bf18::new(fft_direction),
                    bf12: $internal_bf12::new(fft_direction),
                }
            }
        }

        boring_neon_butterfly!($name, $features, f32, 216);

        impl $name {
            #[inline]
            #[target_feature(enable = $features)]
            pub(crate) fn run<S: BidirectionalStore<Complex<f32>>>(&self, chunk: &mut S) {
                let mut rows12: [NeonStoreF; 12] = [NeonStoreF::default(); 12];
                let mut rows18: [NeonStoreF; 18] = [NeonStoreF::default(); 18];
                let mut scratch = [MaybeUninit::<Complex<f32>>::uninit(); 216];
                unsafe {
                    // columns
                    for k in 0..9 {
                        for i in 0..12 {
                            rows12[i] =
                                NeonStoreF::from_complex_ref(chunk.slice_from(i * 18 + k * 2..));
                        }

                        rows12 = self.bf12.exec(rows12);

                        for i in 1..12 {
                            rows12[i] = NeonStoreF::$mul(rows12[i], self.twiddles[i - 1 + 11 * k]);
                        }

                        let transposed = transpose_2x12(rows12);

                        for i in 0..6 {
                            transposed[i * 2]
                                .write_uninit(scratch.get_unchecked_mut(k * 2 * 12 + i * 2..));
                            transposed[i * 2 + 1].write_uninit(
                                scratch.get_unchecked_mut((k * 2 + 1) * 12 + i * 2..),
                            );
                        }
                    }

                    // rows

                    for k in 0..6 {
                        for i in 0..18 {
                            rows18[i] = NeonStoreF::from_complex_refu(
                                scratch.get_unchecked(i * 12 + k * 2..),
                            );
                        }
                        rows18 = self.bf18.exec(rows18);
                        for i in 0..18 {
                            rows18[i].write(chunk.slice_from_mut(i * 12 + k * 2..));
                        }
                    }
                }
            }
        }
    };
}

gen_bf216f!(
    NeonButterfly216f,
    "neon",
    ColumnButterfly18f,
    ColumnButterfly12f,
    mul_by_complex
);
#[cfg(feature = "fcma")]
gen_bf216f!(
    NeonFcmaButterfly216f,
    "fcma",
    ColumnFcmaButterfly18f,
    ColumnFcmaButterfly12f,
    fcmul_fcma
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::butterflies::{test_butterfly, test_oof_butterfly};
    #[cfg(feature = "fcma")]
    use crate::neon::butterflies::test_fcma_butterfly;

    test_butterfly!(test_neon_butterfly216, f32, NeonButterfly216f, 216, 1e-3);

    test_oof_butterfly!(
        test_neon_butterfly216_oof,
        f32,
        NeonButterfly216f,
        216,
        1e-3
    );

    #[cfg(feature = "fcma")]
    test_fcma_butterfly!(
        test_fcma_butterfly216,
        f32,
        NeonFcmaButterfly216f,
        216,
        1e-3
    );
}
