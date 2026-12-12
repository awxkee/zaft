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

macro_rules! gen_bf1024d {
    ($name: ident, $features: literal, $internal_bf32: ident, $internal_bf16: ident, $mul: ident) => {
        #[allow(unused_imports)]
        use crate::neon::mixed::$internal_bf16 as _;
        pub(crate) struct $name {
            direction: FftDirection,
            bf32: crate::neon::mixed::$internal_bf32,
            twiddles: Box<[NeonStoreD; 992]>,
        }

        impl $name {
            pub(crate) fn new(fft_direction: FftDirection) -> Self {
                Self {
                    direction: fft_direction,
                    twiddles: heap_array(gen_butterfly_twiddles_f64(32, 32, fft_direction, 1024)),
                    bf32: crate::neon::mixed::$internal_bf32::new(fft_direction),
                }
            }
        }

        impl $name {
            #[inline]
            #[target_feature(enable = $features)]
            pub(crate) fn run<S: BidirectionalStore<Complex<f64>>>(&self, chunk: &mut S) {
                let mut scratch = [MaybeUninit::<Complex<f64>>::uninit(); 1024];
                unsafe {
                    // columns: 32 rows of 32, written out transposed
                    for k in 0..32 {
                        let twiddles = self.twiddles.get_unchecked(31 * k..);
                        self.bf32.exec_streaming(
                            |i| NeonStoreD::from_complex_ref(chunk.slice_from(i * 32 + k..)),
                            |i, value| {
                                let value = if i == 0 {
                                    value
                                } else {
                                    NeonStoreD::$mul(value, *twiddles.get_unchecked(i - 1))
                                };
                                value.write_uninit(scratch.get_unchecked_mut(k * 32 + i..));
                            },
                        );
                    }

                    // rows
                    for k in 0..32 {
                        self.bf32.exec_streaming(
                            |i| NeonStoreD::from_complex_refu(scratch.get_unchecked(i * 32 + k..)),
                            |i, value| value.write(chunk.slice_from_mut(i * 32 + k..)),
                        );
                    }
                }
            }
        }

        boring_neon_butterfly!($name, $features, f64, 1024);
    };
}

gen_bf1024d!(
    NeonButterfly1024d,
    "neon",
    ColumnButterfly32d,
    ColumnButterfly16d,
    mul_by_complex
);
#[cfg(feature = "fcma")]
gen_bf1024d!(
    NeonFcmaButterfly1024d,
    "fcma",
    ColumnFcmaButterfly32d,
    ColumnFcmaButterfly16d,
    fcmul_fcma
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::butterflies::{test_butterfly, test_oof_butterfly};
    #[cfg(feature = "fcma")]
    use crate::neon::butterflies::{test_fcma_butterfly, test_oof_fcma_butterfly};

    test_butterfly!(
        test_neon_butterfly1024_f64,
        f64,
        NeonButterfly1024d,
        1024,
        1e-7
    );
    test_oof_butterfly!(
        test_oof_neon_butterfly1024_f64,
        f64,
        NeonButterfly1024d,
        1024,
        1e-7
    );

    #[cfg(feature = "fcma")]
    test_fcma_butterfly!(
        test_fcma_butterfly1024_f64,
        f64,
        NeonFcmaButterfly1024d,
        1024,
        1e-7
    );
    #[cfg(feature = "fcma")]
    test_oof_fcma_butterfly!(
        test_oof_fcma_butterfly1024_f64,
        f64,
        NeonFcmaButterfly1024d,
        1024,
        1e-7
    );
}
