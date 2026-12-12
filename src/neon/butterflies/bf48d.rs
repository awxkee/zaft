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

use crate::neon::butterflies::shared::{boring_neon_butterfly, gen_butterfly_twiddles_f64};
use crate::neon::mixed::NeonStoreD;
use crate::store::BidirectionalStore;
use crate::util::heap_array;
use crate::{FftDirection, FftExecutor, ZaftError};
use num_complex::Complex;
use std::mem::MaybeUninit;

macro_rules! gen_bf48d {
    ($name: ident, $features: literal, $internal_bf4: ident, $internal_bf12: ident, $mul: ident) => {
        use crate::neon::mixed::{$internal_bf4, $internal_bf12};

        pub(crate) struct $name {
            direction: FftDirection,
            bf4: $internal_bf4,
            bf12: $internal_bf12,
            twiddles: Box<[NeonStoreD; 36]>,
        }

        impl $name {
            pub(crate) fn new(fft_direction: FftDirection) -> Self {
                Self {
                    direction: fft_direction,
                    twiddles: heap_array(gen_butterfly_twiddles_f64(12, 4, fft_direction, 48)),
                    bf12: $internal_bf12::new(fft_direction),
                    bf4: $internal_bf4::new(fft_direction),
                }
            }
        }

        boring_neon_butterfly!($name, $features, f64, 48);

        impl $name {
            #[inline]
            #[target_feature(enable = $features)]
            pub(crate) fn run<S: BidirectionalStore<Complex<f64>>>(&self, chunk: &mut S) {
                let mut rows0: [NeonStoreD; 4] = [NeonStoreD::default(); 4];
                let mut rows1: [NeonStoreD; 4] = [NeonStoreD::default(); 4];
                let mut rows2: [NeonStoreD; 4] = [NeonStoreD::default(); 4];
                let mut rows12: [NeonStoreD; 12] = [NeonStoreD::default(); 12];

                let mut scratch = [MaybeUninit::<Complex<f64>>::uninit(); 48];

                unsafe {
                    // columns
                    for k in 0..4 {
                        for i in 0..4 {
                            rows0[i] = NeonStoreD::from_complex_ref(chunk.slice_from(i * 12 + k..));
                            rows1[i] =
                                NeonStoreD::from_complex_ref(chunk.slice_from(i * 12 + k + 4..));
                            rows2[i] =
                                NeonStoreD::from_complex_ref(chunk.slice_from(i * 12 + k + 8..));
                        }

                        rows0 = self.bf4.exec(rows0);
                        rows1 = self.bf4.exec(rows1);
                        rows2 = self.bf4.exec(rows2);

                        for i in 1..4 {
                            rows0[i] = NeonStoreD::$mul(rows0[i], self.twiddles[i - 1 + 3 * k]);
                            rows1[i] =
                                NeonStoreD::$mul(rows1[i], self.twiddles[i - 1 + 3 * k + 12]);
                            rows2[i] =
                                NeonStoreD::$mul(rows2[i], self.twiddles[i - 1 + 3 * k + 24]);
                        }

                        for i in 0..4 {
                            rows0[i].write_uninit(scratch.get_unchecked_mut(k * 4 + i..));
                            rows1[i].write_uninit(scratch.get_unchecked_mut((k + 4) * 4 + i..));
                            rows2[i].write_uninit(scratch.get_unchecked_mut((k + 8) * 4 + i..));
                        }
                    }

                    // rows

                    for k in 0..4 {
                        for i in 0..12 {
                            rows12[i] =
                                NeonStoreD::from_complex_refu(scratch.get_unchecked(i * 4 + k..));
                        }
                        rows12 = self.bf12.exec(rows12);
                        for i in 0..12 {
                            rows12[i].write(chunk.slice_from_mut(i * 4 + k..));
                        }
                    }
                }
            }
        }
    };
}

gen_bf48d!(
    NeonButterfly48d,
    "neon",
    ColumnButterfly4d,
    ColumnButterfly12d,
    mul_by_complex
);
#[cfg(feature = "fcma")]
gen_bf48d!(
    NeonFcmaButterfly48d,
    "fcma",
    ColumnFcmaButterfly4d,
    ColumnFcmaButterfly12d,
    fcmul_fcma
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::butterflies::test_butterfly;
    #[cfg(feature = "fcma")]
    use crate::neon::butterflies::test_fcma_butterfly;

    test_butterfly!(test_neon_butterfly48_f64, f64, NeonButterfly48d, 48, 1e-7);

    #[cfg(feature = "fcma")]
    test_fcma_butterfly!(
        test_fcma_butterfly48_f64,
        f64,
        NeonFcmaButterfly48d,
        48,
        1e-7
    );
}
