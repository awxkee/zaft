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
use num_complex::Complex;
use num_traits::Zero;
use std::marker::PhantomData;

pub(crate) trait TransposeExecutor<T> {
    fn transpose(
        &self,
        input: &[Complex<T>],
        output: &mut [Complex<T>],
        width: usize,
        height: usize,
    );
    fn transpose_strided(
        &self,
        input: &[Complex<T>],
        input_stride: usize,
        output: &mut [Complex<T>],
        output_stride: usize,
        width: usize,
        height: usize,
    );
}

pub(crate) trait TransposeExecutorReal<T> {
    fn transpose(&self, input: &[T], output: &mut [Complex<T>], width: usize, height: usize);
}

#[allow(unused)]
pub(crate) trait TransposeExecutorRealInv<T> {
    fn transpose(&self, input: &[Complex<T>], output: &mut [T], width: usize, height: usize);
}

pub(crate) trait TransposeFactory<T> {
    fn transpose_strategy(
        width: usize,
        height: usize,
    ) -> Box<dyn TransposeExecutor<T> + Send + Sync>;
    fn transpose_strategy_real(
        width: usize,
        height: usize,
    ) -> Box<dyn TransposeExecutorReal<T> + Send + Sync>;
    #[allow(unused)]
    fn transpose_strategy_real_inv(
        width: usize,
        height: usize,
    ) -> Box<dyn TransposeExecutorRealInv<T> + Send + Sync>;
}

impl TransposeFactory<f32> for f32 {
    fn transpose_strategy(
        _width: usize,
        _height: usize,
    ) -> Box<dyn TransposeExecutor<f32> + Send + Sync> {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        if !neon_prefers_column_kernel::<f32>(_width, _height, 20) {
            if _width.is_multiple_of(7) && _height.is_multiple_of(7) {
                use crate::neon::NeonTranspose7x7F32;
                return Box::new(NeonTranspose7x7F32::default());
            }
            if _width.is_multiple_of(6) && _height.is_multiple_of(4) {
                use crate::neon::NeonTranspose6x4F32;
                return Box::new(NeonTranspose6x4F32::default());
            }
            if _width.is_multiple_of(6) && _height.is_multiple_of(5) {
                use crate::neon::NeonTranspose6x5F32;
                return Box::new(NeonTranspose6x5F32::default());
            }
            if _width.is_multiple_of(11) && _height.is_multiple_of(2) {
                use crate::neon::NeonTranspose11x2F32;
                return Box::new(NeonTranspose11x2F32::default());
            }
            if _width.is_multiple_of(7) && _height.is_multiple_of(6) {
                use crate::neon::NeonTranspose7x6F32;
                return Box::new(NeonTranspose7x6F32::default());
            }
            if _width.is_multiple_of(7) && _height.is_multiple_of(5) {
                use crate::neon::NeonTranspose7x5F32;
                return Box::new(NeonTranspose7x5F32::default());
            }
            if _width.is_multiple_of(4) && _height.is_multiple_of(4) {
                use crate::neon::NeonTranspose4x4F32;
                return Box::new(NeonTranspose4x4F32::default());
            }
            if _width.is_multiple_of(2) && _height.is_multiple_of(2) {
                use crate::neon::NeonTranspose2x2F32;
                return Box::new(NeonTranspose2x2F32::default());
            }
            if _width.is_multiple_of(5) && _height.is_multiple_of(7) {
                use crate::neon::NeonTranspose5x7F32;
                return Box::new(NeonTranspose5x7F32::default());
            }
            if _width.is_multiple_of(9) && _height.is_multiple_of(2) {
                use crate::neon::NeonTranspose9x2F32;
                return Box::new(NeonTranspose9x2F32::default());
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            // generic N height multiplies
            if _height.is_multiple_of(20) {
                use crate::neon::NeonTransposeNx20F32;
                return Box::new(NeonTransposeNx20F32::default());
            }
            if _height.is_multiple_of(19) {
                use crate::neon::NeonTransposeNx19F32;
                return Box::new(NeonTransposeNx19F32::default());
            }
            if _height.is_multiple_of(18) {
                use crate::neon::NeonTransposeNx18F32;
                return Box::new(NeonTransposeNx18F32::default());
            }
            if _height.is_multiple_of(17) {
                use crate::neon::NeonTransposeNx17F32;
                return Box::new(NeonTransposeNx17F32::default());
            }
            if _height.is_multiple_of(16) {
                use crate::neon::NeonTransposeNx16F32;
                return Box::new(NeonTransposeNx16F32::default());
            }
            if _height.is_multiple_of(15) {
                use crate::neon::NeonTransposeNx15F32;
                return Box::new(NeonTransposeNx15F32::default());
            }
            if _height.is_multiple_of(14) {
                use crate::neon::NeonTransposeNx14F32;
                return Box::new(NeonTransposeNx14F32::default());
            }
            if _height.is_multiple_of(13) {
                use crate::neon::NeonTransposeNx13F32;
                return Box::new(NeonTransposeNx13F32::default());
            }
            if _height.is_multiple_of(12) {
                use crate::neon::NeonTransposeNx12F32;
                return Box::new(NeonTransposeNx12F32::default());
            }
            if _height.is_multiple_of(11) {
                use crate::neon::NeonTransposeNx11F32;
                return Box::new(NeonTransposeNx11F32::default());
            }
            if _height.is_multiple_of(10) {
                use crate::neon::NeonTransposeNx10F32;
                return Box::new(NeonTransposeNx10F32::default());
            }
            if _height.is_multiple_of(9) {
                use crate::neon::NeonTransposeNx9F32;
                return Box::new(NeonTransposeNx9F32::default());
            }
            if _height.is_multiple_of(8) {
                use crate::neon::NeonTransposeNx8F32;
                return Box::new(NeonTransposeNx8F32::default());
            }
            if _height.is_multiple_of(7) {
                use crate::neon::NeonTransposeNx7F32;
                return Box::new(NeonTransposeNx7F32::default());
            }
            if _height.is_multiple_of(6) {
                use crate::neon::NeonTransposeNx6F32;
                return Box::new(NeonTransposeNx6F32::default());
            }
            if _height.is_multiple_of(5) {
                use crate::neon::NeonTransposeNx5F32;
                return Box::new(NeonTransposeNx5F32::default());
            }
            if _height.is_multiple_of(4) {
                use crate::neon::NeonTransposeNx4F32;
                return Box::new(NeonTransposeNx4F32::default());
            }
            if _height.is_multiple_of(3) {
                use crate::neon::NeonTransposeNx3F32;
                return Box::new(NeonTransposeNx3F32::default());
            }
            if _height.is_multiple_of(2) {
                use crate::neon::NeonTransposeNx2F32;
                return Box::new(NeonTransposeNx2F32::default());
            }
            if _width > 2 && _height > 2 {
                return Box::new(NeonDefaultExecutorSingle {});
            }
            Box::new(TransposeTiny {
                phantom_data: Default::default(),
            })
        }
        #[cfg(all(target_arch = "wasm32", feature = "wasm"))]
        {
            if _height.is_multiple_of(9) {
                use crate::wasm::WasmTransposeNx9F32;
                return Box::new(WasmTransposeNx9F32::default());
            }
            if _height.is_multiple_of(8) {
                use crate::wasm::WasmTransposeNx8F32;
                return Box::new(WasmTransposeNx8F32::default());
            }
            if _height.is_multiple_of(7) {
                use crate::wasm::WasmTransposeNx7F32;
                return Box::new(WasmTransposeNx7F32::default());
            }
            if _height.is_multiple_of(5) {
                use crate::wasm::WasmTransposeNx5F32;
                return Box::new(WasmTransposeNx5F32::default());
            }
            if _height.is_multiple_of(4) {
                use crate::wasm::WasmTransposeNx4F32;
                return Box::new(WasmTransposeNx4F32::default());
            }
            if _height.is_multiple_of(3) {
                use crate::wasm::WasmTransposeNx3F32;
                return Box::new(WasmTransposeNx3F32::default());
            }
            if _height.is_multiple_of(2) {
                use crate::wasm::WasmTransposeNx2F32;
                return Box::new(WasmTransposeNx2F32::default());
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                if _width.is_multiple_of(7) && _height.is_multiple_of(7) {
                    use crate::avx::AvxTransposeF327x7;
                    return Box::new(AvxTransposeF327x7::default());
                }
                if _width.is_multiple_of(5) && _height.is_multiple_of(5) {
                    use crate::avx::AvxTransposeF325x5;
                    return Box::new(AvxTransposeF325x5::default());
                }
                if _width.is_multiple_of(7) && _height.is_multiple_of(5) {
                    use crate::avx::AvxTransposeF327x5;
                    return Box::new(AvxTransposeF327x5::default());
                }
                if _width.is_multiple_of(7) && _height.is_multiple_of(6) {
                    use crate::avx::AvxTransposeF327x6;
                    return Box::new(AvxTransposeF327x6::default());
                }
                // generic multiple of N
                if _height.is_multiple_of(16) {
                    use crate::avx::AvxTransposeNx16F32;
                    return Box::new(AvxTransposeNx16F32::default());
                }
                if _height.is_multiple_of(15) {
                    use crate::avx::AvxTransposeNx15F32;
                    return Box::new(AvxTransposeNx15F32::default());
                }
                if _height.is_multiple_of(14) {
                    use crate::avx::AvxTransposeNx14F32;
                    return Box::new(AvxTransposeNx14F32::default());
                }
                if _height.is_multiple_of(13) {
                    use crate::avx::AvxTransposeNx13F32;
                    return Box::new(AvxTransposeNx13F32::default());
                }
                if _height.is_multiple_of(12) {
                    use crate::avx::AvxTransposeNx12F32;
                    return Box::new(AvxTransposeNx12F32::default());
                }
                if _height.is_multiple_of(11) {
                    use crate::avx::AvxTransposeNx11F32;
                    return Box::new(AvxTransposeNx11F32::default());
                }
                if _height.is_multiple_of(10) {
                    use crate::avx::AvxTransposeNx10F32;
                    return Box::new(AvxTransposeNx10F32::default());
                }
                if _height.is_multiple_of(9) {
                    use crate::avx::AvxTransposeNx9F32;
                    return Box::new(AvxTransposeNx9F32::default());
                }
                if _height.is_multiple_of(8) {
                    use crate::avx::AvxTransposeNx8F32;
                    return Box::new(AvxTransposeNx8F32::default());
                }
                if _height.is_multiple_of(7) {
                    use crate::avx::AvxTransposeNx7F32;
                    return Box::new(AvxTransposeNx7F32::default());
                }
                if _height.is_multiple_of(6) {
                    use crate::avx::AvxTransposeNx6F32;
                    return Box::new(AvxTransposeNx6F32::default());
                }
                if _height.is_multiple_of(5) {
                    use crate::avx::AvxTransposeNx5F32;
                    return Box::new(AvxTransposeNx5F32::default());
                }
                if _height.is_multiple_of(4) {
                    use crate::avx::AvxTransposeNx4F32;
                    return Box::new(AvxTransposeNx4F32::default());
                }
                if _height.is_multiple_of(3) {
                    use crate::avx::AvxTransposeNx3F32;
                    return Box::new(AvxTransposeNx3F32::default());
                }
                if _height.is_multiple_of(2) {
                    use crate::avx::AvxTransposeNx2F32;
                    return Box::new(AvxTransposeNx2F32::default());
                }

                return Box::new(AvxDefaultExecutorSingle {});
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            if _width > 31 && _height > 31 {
                use crate::transpose_arbitrary::TransposeArbitrary;
                return Box::new(TransposeArbitrary {
                    phantom_data: Default::default(),
                });
            }
            Box::new(TransposeTiny {
                phantom_data: Default::default(),
            })
        }
    }

    fn transpose_strategy_real(
        _width: usize,
        _height: usize,
    ) -> Box<dyn TransposeExecutorReal<f32> + Send + Sync> {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::NeonTransposeReal4x4;
            Box::new(NeonTransposeReal4x4 {})
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::avx::AvxTransposeFReal4x4;
                return Box::new(AvxTransposeFReal4x4 {});
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            if _width > 31 && _height > 31 {
                use crate::transpose_arbitrary::TransposeArbitrary;
                return Box::new(TransposeArbitrary {
                    phantom_data: Default::default(),
                });
            }
            Box::new(TransposeTiny {
                phantom_data: Default::default(),
            })
        }
    }

    fn transpose_strategy_real_inv(
        _width: usize,
        _height: usize,
    ) -> Box<dyn TransposeExecutorRealInv<f32> + Send + Sync> {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if _height.is_multiple_of(11) {
                use crate::neon::NeonTransposeRealInvNx11F32;
                return Box::new(NeonTransposeRealInvNx11F32::default());
            }
            if _height.is_multiple_of(9) {
                use crate::neon::NeonTransposeRealInvNx9F32;
                return Box::new(NeonTransposeRealInvNx9F32::default());
            }
            if _height.is_multiple_of(7) {
                use crate::neon::NeonTransposeRealInvNx7F32;
                return Box::new(NeonTransposeRealInvNx7F32::default());
            }
            if _height.is_multiple_of(5) {
                use crate::neon::NeonTransposeRealInvNx5F32;
                return Box::new(NeonTransposeRealInvNx5F32::default());
            }
            if _height.is_multiple_of(3) {
                use crate::neon::NeonTransposeRealInvNx3F32;
                return Box::new(NeonTransposeRealInvNx3F32::default());
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                if _height.is_multiple_of(11) {
                    use crate::avx::AvxTransposeRealInvNx11F32;
                    return Box::new(AvxTransposeRealInvNx11F32::default());
                }
                if _height.is_multiple_of(9) {
                    use crate::avx::AvxTransposeRealInvNx9F32;
                    return Box::new(AvxTransposeRealInvNx9F32::default());
                }
                if _height.is_multiple_of(7) {
                    use crate::avx::AvxTransposeRealInvNx7F32;
                    return Box::new(AvxTransposeRealInvNx7F32::default());
                }
                if _height.is_multiple_of(5) {
                    use crate::avx::AvxTransposeRealInvNx5F32;
                    return Box::new(AvxTransposeRealInvNx5F32::default());
                }
                if _height.is_multiple_of(3) {
                    use crate::avx::AvxTransposeRealInvNx3F32;
                    return Box::new(AvxTransposeRealInvNx3F32::default());
                }
            }
        }
        Box::new(TransposeTiny {
            phantom_data: Default::default(),
        })
    }
}

impl TransposeFactory<f64> for f64 {
    fn transpose_strategy(
        _width: usize,
        _height: usize,
    ) -> Box<dyn TransposeExecutor<f64> + Send + Sync> {
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                if _height.is_multiple_of(16) {
                    use crate::avx::AvxTransposeNx16F64;
                    return Box::new(AvxTransposeNx16F64::default());
                }
                if _height.is_multiple_of(15) {
                    use crate::avx::AvxTransposeNx15F64;
                    return Box::new(AvxTransposeNx15F64::default());
                }
                if _height.is_multiple_of(14) {
                    use crate::avx::AvxTransposeNx14F64;
                    return Box::new(AvxTransposeNx14F64::default());
                }
                if _height.is_multiple_of(13) {
                    use crate::avx::AvxTransposeNx13F64;
                    return Box::new(AvxTransposeNx13F64::default());
                }
                if _height.is_multiple_of(12) {
                    use crate::avx::AvxTransposeNx12F64;
                    return Box::new(AvxTransposeNx12F64::default());
                }
                if _height.is_multiple_of(11) {
                    use crate::avx::AvxTransposeNx11F64;
                    return Box::new(AvxTransposeNx11F64::default());
                }
                if _height.is_multiple_of(10) {
                    use crate::avx::AvxTransposeNx10F64;
                    return Box::new(AvxTransposeNx10F64::default());
                }
                if _height.is_multiple_of(9) {
                    use crate::avx::AvxTransposeNx9F64;
                    return Box::new(AvxTransposeNx9F64::default());
                }
                if _height.is_multiple_of(8) {
                    use crate::avx::AvxTransposeNx8F64;
                    return Box::new(AvxTransposeNx8F64::default());
                }
                if _height.is_multiple_of(7) {
                    use crate::avx::AvxTransposeNx7F64;
                    return Box::new(AvxTransposeNx7F64::default());
                }
                if _height.is_multiple_of(6) {
                    use crate::avx::AvxTransposeNx6F64;
                    return Box::new(AvxTransposeNx6F64::default());
                }
                if _height.is_multiple_of(5) {
                    use crate::avx::AvxTransposeNx5F64;
                    return Box::new(AvxTransposeNx5F64::default());
                }
                if _width.is_multiple_of(4) && _height.is_multiple_of(4) {
                    use crate::avx::AvxTransposeF644x4;
                    return Box::new(AvxTransposeF644x4::default());
                }
                if _height.is_multiple_of(4) {
                    use crate::avx::AvxTransposeNx4F64;
                    return Box::new(AvxTransposeNx4F64::default());
                }
                if _height.is_multiple_of(3) {
                    use crate::avx::AvxTransposeNx3F64;
                    return Box::new(AvxTransposeNx3F64::default());
                }
                if _height.is_multiple_of(2) {
                    use crate::avx::AvxTransposeNx2F64;
                    return Box::new(AvxTransposeNx2F64::default());
                }

                return Box::new(AvxDefaultExecutorDouble {});
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        if !neon_prefers_column_kernel::<f64>(_width, _height, 19) {
            if _width.is_multiple_of(4) && _height.is_multiple_of(4) {
                use crate::neon::NeonTranspose4x4F64;
                return Box::new(NeonTranspose4x4F64::default());
            }
            if _width.is_multiple_of(2) && _height.is_multiple_of(2) {
                use crate::neon::NeonTranspose2x2F64;
                return Box::new(NeonTranspose2x2F64::default());
            }
            if _width.is_multiple_of(4) && _height.is_multiple_of(3) {
                use crate::neon::NeonTranspose4x3F64;
                return Box::new(NeonTranspose4x3F64::default());
            }
        }
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            // generic N height multiplies
            if _height.is_multiple_of(19) {
                use crate::neon::NeonTransposeNx19F64;
                return Box::new(NeonTransposeNx19F64::default());
            }
            if _height.is_multiple_of(18) {
                use crate::neon::NeonTransposeNx18F64;
                return Box::new(NeonTransposeNx18F64::default());
            }
            if _height.is_multiple_of(17) {
                use crate::neon::NeonTransposeNx17F64;
                return Box::new(NeonTransposeNx17F64::default());
            }
            if _height.is_multiple_of(16) {
                use crate::neon::NeonTransposeNx16F64;
                return Box::new(NeonTransposeNx16F64::default());
            }
            if _height.is_multiple_of(15) {
                use crate::neon::NeonTransposeNx15F64;
                return Box::new(NeonTransposeNx15F64::default());
            }
            if _height.is_multiple_of(14) {
                use crate::neon::NeonTransposeNx14F64;
                return Box::new(NeonTransposeNx14F64::default());
            }
            if _height.is_multiple_of(13) {
                use crate::neon::NeonTransposeNx13F64;
                return Box::new(NeonTransposeNx13F64::default());
            }
            if _height.is_multiple_of(12) {
                use crate::neon::NeonTransposeNx12F64;
                return Box::new(NeonTransposeNx12F64::default());
            }
            if _height.is_multiple_of(11) {
                use crate::neon::NeonTransposeNx11F64;
                return Box::new(NeonTransposeNx11F64::default());
            }
            if _height.is_multiple_of(10) {
                use crate::neon::NeonTransposeNx10F64;
                return Box::new(NeonTransposeNx10F64::default());
            }
            if _height.is_multiple_of(9) {
                use crate::neon::NeonTransposeNx9F64;
                return Box::new(NeonTransposeNx9F64::default());
            }
            if _height.is_multiple_of(8) {
                use crate::neon::NeonTransposeNx8F64;
                return Box::new(NeonTransposeNx8F64::default());
            }
            if _height.is_multiple_of(7) {
                use crate::neon::NeonTransposeNx7F64;
                return Box::new(NeonTransposeNx7F64::default());
            }
            if _height.is_multiple_of(6) {
                use crate::neon::NeonTransposeNx6F64;
                return Box::new(NeonTransposeNx6F64::default());
            }
            if _height.is_multiple_of(5) {
                use crate::neon::NeonTransposeNx5F64;
                return Box::new(NeonTransposeNx5F64::default());
            }
            if _height.is_multiple_of(4) {
                use crate::neon::NeonTransposeNx4F64;
                return Box::new(NeonTransposeNx4F64::default());
            }
            if _height.is_multiple_of(3) {
                use crate::neon::NeonTransposeNx3F64;
                return Box::new(NeonTransposeNx3F64::default());
            }
            if _height.is_multiple_of(2) {
                use crate::neon::NeonTransposeNx2F64;
                return Box::new(NeonTransposeNx2F64::default());
            }
            if _width > 2 && _height > 2 {
                return Box::new(NeonDefaultExecutorDouble {});
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        if _width > 31 && _height > 31 {
            use crate::transpose_arbitrary::TransposeArbitrary;
            return Box::new(TransposeArbitrary {
                phantom_data: Default::default(),
            });
        }
        Box::new(TransposeTiny {
            phantom_data: Default::default(),
        })
    }

    fn transpose_strategy_real(
        _width: usize,
        _height: usize,
    ) -> Box<dyn TransposeExecutorReal<f64> + Send + Sync> {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            use crate::neon::NeonTransposeDReal4x4;
            Box::new(NeonTransposeDReal4x4 {})
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                use crate::avx::AvxTransposeDReal4x4;
                return Box::new(AvxTransposeDReal4x4 {});
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "neon")))]
        {
            if _width > 31 && _height > 31 {
                use crate::transpose_arbitrary::TransposeArbitrary;
                return Box::new(TransposeArbitrary {
                    phantom_data: Default::default(),
                });
            }
            Box::new(TransposeTiny {
                phantom_data: Default::default(),
            })
        }
    }

    fn transpose_strategy_real_inv(
        _width: usize,
        _height: usize,
    ) -> Box<dyn TransposeExecutorRealInv<f64> + Send + Sync> {
        #[cfg(all(target_arch = "aarch64", feature = "neon"))]
        {
            if _height.is_multiple_of(11) {
                use crate::neon::NeonTransposeRealInvNx11F64;
                return Box::new(NeonTransposeRealInvNx11F64::default());
            }
            if _height.is_multiple_of(9) {
                use crate::neon::NeonTransposeRealInvNx9F64;
                return Box::new(NeonTransposeRealInvNx9F64::default());
            }
            if _height.is_multiple_of(7) {
                use crate::neon::NeonTransposeRealInvNx7F64;
                return Box::new(NeonTransposeRealInvNx7F64::default());
            }
            if _height.is_multiple_of(5) {
                use crate::neon::NeonTransposeRealInvNx5F64;
                return Box::new(NeonTransposeRealInvNx5F64::default());
            }
            if _height.is_multiple_of(3) {
                use crate::neon::NeonTransposeRealInvNx3F64;
                return Box::new(NeonTransposeRealInvNx3F64::default());
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "avx"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                if _height.is_multiple_of(11) {
                    use crate::avx::AvxTransposeRealInvNx11F64;
                    return Box::new(AvxTransposeRealInvNx11F64::default());
                }
                if _height.is_multiple_of(9) {
                    use crate::avx::AvxTransposeRealInvNx9F64;
                    return Box::new(AvxTransposeRealInvNx9F64::default());
                }
                if _height.is_multiple_of(7) {
                    use crate::avx::AvxTransposeRealInvNx7F64;
                    return Box::new(AvxTransposeRealInvNx7F64::default());
                }
                if _height.is_multiple_of(5) {
                    use crate::avx::AvxTransposeRealInvNx5F64;
                    return Box::new(AvxTransposeRealInvNx5F64::default());
                }
                if _height.is_multiple_of(3) {
                    use crate::avx::AvxTransposeRealInvNx3F64;
                    return Box::new(AvxTransposeRealInvNx3F64::default());
                }
            }
        }
        Box::new(TransposeTiny {
            phantom_data: Default::default(),
        })
    }
}

struct TransposeTiny<T> {
    phantom_data: PhantomData<T>,
}

impl<T: Copy> TransposeExecutor<T> for TransposeTiny<T> {
    fn transpose(
        &self,
        input: &[Complex<T>],
        output: &mut [Complex<T>],
        width: usize,
        height: usize,
    ) {
        for x in 0..width {
            for y in 0..height {
                let input_index = x + y * width;
                let output_index = y + x * height;

                unsafe {
                    *output.get_unchecked_mut(output_index) = *input.get_unchecked(input_index);
                }
            }
        }
    }

    fn transpose_strided(
        &self,
        input: &[Complex<T>],
        input_stride: usize,
        output: &mut [Complex<T>],
        output_stride: usize,
        width: usize,
        height: usize,
    ) {
        for x in 0..width {
            for y in 0..height {
                let input_index = x + y * input_stride;
                let output_index = y + x * output_stride;

                unsafe {
                    *output.get_unchecked_mut(output_index) = *input.get_unchecked(input_index);
                }
            }
        }
    }
}

impl<T: Copy + Zero> TransposeExecutorReal<T> for TransposeTiny<T> {
    fn transpose(&self, input: &[T], output: &mut [Complex<T>], width: usize, height: usize) {
        for x in 0..width {
            for y in 0..height {
                let input_index = x + y * width;
                let output_index = y + x * height;

                unsafe {
                    *output.get_unchecked_mut(output_index) =
                        Complex::new(*input.get_unchecked(input_index), T::zero());
                }
            }
        }
    }
}

impl<T: Copy + Zero> TransposeExecutorRealInv<T> for TransposeTiny<T> {
    fn transpose(&self, input: &[Complex<T>], output: &mut [T], width: usize, height: usize) {
        for x in 0..width {
            for y in 0..height {
                let input_index = x + y * width;
                let output_index = y + x * height;

                unsafe {
                    *output.get_unchecked_mut(output_index) = input.get_unchecked(input_index).re;
                }
            }
        }
    }
}

#[allow(dead_code)]
/// Whether a `width` x `height` transpose should use the column kernel that
/// takes all `height` rows at once instead of a smaller block kernel.
///
/// A block kernel shorter than the matrix goes over the output once per block
/// of rows; the column kernel writes every output row once, front to back.
/// That is faster wherever such a kernel exists (`height <= tallest`), with
/// one exception: on Apple cores, rows a multiple of 4 KiB apart land in the
/// same cache set, and reading more than a few of them at once evicts them.
#[cfg(all(target_arch = "aarch64", feature = "neon"))]
fn neon_prefers_column_kernel<T>(width: usize, height: usize, tallest: usize) -> bool {
    if height > tallest {
        return false;
    }
    let row_bytes = width * size_of::<Complex<T>>();
    let rows_alias = cfg!(target_vendor = "apple") && height > 4 && row_bytes.is_multiple_of(4096);
    !rows_alias
}

/// Copies the columns a block kernel could not cover, one element at a time.
///
/// Kept out of line: inlined into the block loop it makes the optimiser carry
/// its pointers through every block, which costs more than the kernel's own
/// arithmetic for the small blocks.
#[cold]
#[inline(never)]
#[allow(unused)]
pub(crate) fn transpose_leftover_columns<V: Copy>(
    input: &[Complex<V>],
    input_stride: usize,
    output: &mut [Complex<V>],
    output_stride: usize,
    columns: std::ops::Range<usize>,
    rows: std::ops::Range<usize>,
) {
    for x in columns {
        for y in rows.clone() {
            unsafe {
                let val = *input.get_unchecked(x + input_stride * y);
                *output.get_unchecked_mut(y + output_stride * x) = val;
            }
        }
    }
}

pub(crate) trait TransposeBlock<V> {
    unsafe fn transpose_block(
        &self,
        src: &[Complex<V>],
        src_stride: usize,
        dst: &mut [Complex<V>],
        dst_stride: usize,
    );
}

#[allow(dead_code)]
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
#[target_feature(enable = "avx2")]
pub(crate) fn transpose_executor<V: Copy + Default, const BLOCK_SIZE: usize>(
    input: &[Complex<V>],
    input_stride: usize,
    output: &mut [Complex<V>],
    output_stride: usize,
    width: usize,
    height: usize,
    start_y: usize,
    exec: impl TransposeBlock<V>,
) -> usize {
    let mut y = start_y;

    let mut src_buffer = vec![Complex::<V>::default(); BLOCK_SIZE * BLOCK_SIZE];
    let mut dst_buffer = vec![Complex::<V>::default(); BLOCK_SIZE * BLOCK_SIZE];

    unsafe {
        while y + BLOCK_SIZE < height {
            let input_y = y;

            let src = input.get_unchecked(input_stride * input_y..);

            let mut x = 0usize;

            while x + BLOCK_SIZE < width {
                let output_x = x;

                let src = src.get_unchecked(x..);
                let dst = output.get_unchecked_mut(y + output_stride * output_x..);

                exec.transpose_block(src, input_stride, dst, output_stride);

                x += BLOCK_SIZE;
            }

            if x < width {
                let rem_x = width - x;
                assert!(
                    rem_x <= BLOCK_SIZE,
                    "Remainder is expected to be less than {BLOCK_SIZE}, but got {rem_x}"
                );

                let output_x = x;
                let src = src.get_unchecked(x..);

                for j in 0..BLOCK_SIZE {
                    std::ptr::copy_nonoverlapping(
                        src.get_unchecked(j * input_stride..).as_ptr(),
                        src_buffer
                            .get_unchecked_mut(j * (BLOCK_SIZE)..)
                            .as_mut_ptr(),
                        rem_x,
                    );
                }

                exec.transpose_block(
                    src_buffer.as_slice(),
                    BLOCK_SIZE,
                    dst_buffer.as_mut_slice(),
                    BLOCK_SIZE,
                );

                let dst = output.get_unchecked_mut(y + output_stride * output_x..);

                for j in 0..rem_x {
                    std::ptr::copy_nonoverlapping(
                        dst_buffer
                            .get_unchecked_mut(j * (BLOCK_SIZE)..)
                            .as_mut_ptr(),
                        dst.get_unchecked_mut(j * output_stride..).as_mut_ptr(),
                        BLOCK_SIZE,
                    );
                }
            }

            y += BLOCK_SIZE;
        }
    }

    y
}

#[allow(dead_code)]
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
#[target_feature(enable = "avx2")]
pub(crate) fn transpose_executor2d<
    V: Copy + Default,
    const X_BLOCK_SIZE: usize,
    const Y_BLOCK_SIZE: usize,
>(
    input: &[Complex<V>],
    input_stride: usize,
    output: &mut [Complex<V>],
    output_stride: usize,
    width: usize,
    height: usize,
    start_y: usize,
    exec: impl TransposeBlock<V>,
) -> usize {
    let mut y = start_y;

    let mut src_buffer = vec![Complex::<V>::default(); X_BLOCK_SIZE * Y_BLOCK_SIZE];
    let mut dst_buffer = vec![Complex::<V>::default(); X_BLOCK_SIZE * Y_BLOCK_SIZE];

    unsafe {
        while y + Y_BLOCK_SIZE <= height {
            let input_y = y;

            let src = input.get_unchecked(input_stride * input_y..);

            let mut x = 0usize;

            while x + X_BLOCK_SIZE <= width {
                let output_x = x;

                let src = src.get_unchecked(x..);
                let dst = output.get_unchecked_mut(y + output_stride * output_x..);

                exec.transpose_block(src, input_stride, dst, output_stride);

                x += X_BLOCK_SIZE;
            }

            if x < width {
                let rem_x = width - x;
                assert!(
                    rem_x <= X_BLOCK_SIZE,
                    "Remainder is expected to be less than {X_BLOCK_SIZE}, but got {rem_x}"
                );

                let output_x = x;
                let src = src.get_unchecked(x..);

                for j in 0..Y_BLOCK_SIZE {
                    std::ptr::copy_nonoverlapping(
                        src.get_unchecked(j * input_stride..).as_ptr(),
                        src_buffer
                            .get_unchecked_mut(j * (X_BLOCK_SIZE)..)
                            .as_mut_ptr(),
                        rem_x,
                    );
                }

                exec.transpose_block(
                    src_buffer.as_slice(),
                    X_BLOCK_SIZE,
                    dst_buffer.as_mut_slice(),
                    Y_BLOCK_SIZE,
                );

                let dst = output.get_unchecked_mut(y + output_stride * output_x..);

                for j in 0..rem_x {
                    std::ptr::copy_nonoverlapping(
                        dst_buffer
                            .get_unchecked_mut(j * (Y_BLOCK_SIZE)..)
                            .as_mut_ptr(),
                        dst.get_unchecked_mut(j * output_stride..).as_mut_ptr(),
                        Y_BLOCK_SIZE,
                    );
                }
            }

            y += Y_BLOCK_SIZE;
        }
    }

    y
}

#[allow(dead_code)]
#[cfg(not(all(target_arch = "x86_64", feature = "avx")))]
pub(crate) fn transpose_executor<V: Copy + Default, const BLOCK_SIZE: usize>(
    input: &[Complex<V>],
    input_stride: usize,
    output: &mut [Complex<V>],
    output_stride: usize,
    width: usize,
    height: usize,
    start_y: usize,
    exec: impl TransposeBlock<V>,
) -> usize {
    let mut y = start_y;

    let mut src_buffer = [Complex::<V>::default(); 16];
    let mut dst_buffer = [Complex::<V>::default(); 16];

    unsafe {
        while y + BLOCK_SIZE <= height {
            let input_y = y;

            let src = input.get_unchecked(input_stride * input_y..);

            let mut x = 0usize;

            while x + BLOCK_SIZE <= width {
                let output_x = x;

                let src = src.get_unchecked(x..);
                let dst = output.get_unchecked_mut(y + output_stride * output_x..);

                exec.transpose_block(src, input_stride, dst, output_stride);

                x += BLOCK_SIZE;
            }

            if x < width {
                let rem_x = width - x;
                assert!(
                    rem_x <= BLOCK_SIZE,
                    "Remainder is expected to be less than {BLOCK_SIZE}, but got {rem_x}"
                );

                let output_x = x;
                let src = src.get_unchecked(x..);

                for j in 0..BLOCK_SIZE {
                    std::ptr::copy_nonoverlapping(
                        src.get_unchecked(j * input_stride..).as_ptr(),
                        src_buffer
                            .get_unchecked_mut(j * (BLOCK_SIZE)..)
                            .as_mut_ptr(),
                        rem_x,
                    );
                }

                exec.transpose_block(
                    src_buffer.as_slice(),
                    BLOCK_SIZE,
                    dst_buffer.as_mut_slice(),
                    BLOCK_SIZE,
                );

                let dst = output.get_unchecked_mut(y + output_stride * output_x..);

                for j in 0..rem_x {
                    std::ptr::copy_nonoverlapping(
                        dst_buffer
                            .get_unchecked_mut(j * (BLOCK_SIZE)..)
                            .as_mut_ptr(),
                        dst.get_unchecked_mut(j * output_stride..).as_mut_ptr(),
                        BLOCK_SIZE,
                    );
                }
            }

            y += BLOCK_SIZE;
        }
    }

    y
}

#[allow(dead_code)]
pub(crate) fn transpose_section<V: Copy>(
    input: &[V],
    input_stride: usize,
    output: &mut [V],
    output_stride: usize,
    width: usize,
    height: usize,
    start_y: usize,
) {
    for y in start_y..height {
        for x in 0..width {
            let input_index = x + y * input_stride;
            let output_index = y + x * output_stride;

            unsafe {
                *output.get_unchecked_mut(output_index) = *input.get_unchecked(input_index);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
struct TransposeBlockAvx2x2F32x2 {}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
impl TransposeBlock<f32> for TransposeBlockAvx2x2F32x2 {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose_block(
        &self,
        src: &[Complex<f32>],
        src_stride: usize,
        dst: &mut [Complex<f32>],
        dst_stride: usize,
    ) {
        use crate::avx::avx_transpose_f32x2_2x2;
        avx_transpose_f32x2_2x2(src, src_stride, dst, dst_stride);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
struct TransposeBlockAvx4x4F32x4 {}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
impl TransposeBlock<f32> for TransposeBlockAvx4x4F32x4 {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose_block(
        &self,
        src: &[Complex<f32>],
        src_stride: usize,
        dst: &mut [Complex<f32>],
        dst_stride: usize,
    ) {
        use crate::avx::avx2_transpose_f32x2_4x4;
        avx2_transpose_f32x2_4x4(src, src_stride, dst, dst_stride);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
struct TransposeBlockAvx8x4F32x2 {}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
impl TransposeBlock<f32> for TransposeBlockAvx8x4F32x2 {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose_block(
        &self,
        src: &[Complex<f32>],
        src_stride: usize,
        dst: &mut [Complex<f32>],
        dst_stride: usize,
    ) {
        use crate::avx::avx2_transpose_f32x2_8x4;
        avx2_transpose_f32x2_8x4(src, src_stride, dst, dst_stride);
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
struct TransposeBlockNeon4x4F32x2 {}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
impl TransposeBlock<f32> for TransposeBlockNeon4x4F32x2 {
    #[inline(always)]
    unsafe fn transpose_block(
        &self,
        src: &[Complex<f32>],
        src_stride: usize,
        dst: &mut [Complex<f32>],
        dst_stride: usize,
    ) {
        use crate::neon::neon_transpose_f32x2_4x4;
        neon_transpose_f32x2_4x4(src, src_stride, dst, dst_stride);
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
struct TransposeBlockNeon2x2F32x2 {}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
impl TransposeBlock<f32> for TransposeBlockNeon2x2F32x2 {
    #[inline(always)]
    unsafe fn transpose_block(
        &self,
        src: &[Complex<f32>],
        src_stride: usize,
        dst: &mut [Complex<f32>],
        dst_stride: usize,
    ) {
        use crate::neon::block_transpose_f32x2_2x2;
        block_transpose_f32x2_2x2(src, src_stride, dst, dst_stride);
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
struct TransposeBlockNeon2x2F64x2 {}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
impl TransposeBlock<f64> for TransposeBlockNeon2x2F64x2 {
    #[inline(always)]
    unsafe fn transpose_block(
        &self,
        src: &[Complex<f64>],
        src_stride: usize,
        dst: &mut [Complex<f64>],
        dst_stride: usize,
    ) {
        use crate::neon::neon_transpose_f64x2_2x2;
        neon_transpose_f64x2_2x2(src, src_stride, dst, dst_stride);
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
struct NeonDefaultExecutorSingle {}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
impl TransposeExecutor<f32> for NeonDefaultExecutorSingle {
    fn transpose(
        &self,
        input: &[Complex<f32>],
        output: &mut [Complex<f32>],
        width: usize,
        height: usize,
    ) {
        self.transpose_strided(input, width, output, height, width, height);
    }

    fn transpose_strided(
        &self,
        input: &[Complex<f32>],
        input_stride: usize,
        output: &mut [Complex<f32>],
        output_stride: usize,
        width: usize,
        height: usize,
    ) {
        let mut y = 0usize;

        y = transpose_executor::<f32, 4>(
            input,
            input_stride,
            output,
            output_stride,
            width,
            height,
            y,
            TransposeBlockNeon4x4F32x2 {},
        );

        y = transpose_executor::<f32, 2>(
            input,
            input_stride,
            output,
            output_stride,
            width,
            height,
            y,
            TransposeBlockNeon2x2F32x2 {},
        );

        transpose_section::<Complex<f32>>(
            input,
            input_stride,
            output,
            output_stride,
            width,
            height,
            y,
        );
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
struct NeonDefaultExecutorDouble {}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
impl TransposeExecutor<f64> for NeonDefaultExecutorDouble {
    fn transpose(
        &self,
        input: &[Complex<f64>],
        output: &mut [Complex<f64>],
        width: usize,
        height: usize,
    ) {
        self.transpose_strided(input, width, output, height, width, height);
    }

    fn transpose_strided(
        &self,
        input: &[Complex<f64>],
        input_stride: usize,
        output: &mut [Complex<f64>],
        output_stride: usize,
        width: usize,
        height: usize,
    ) {
        let mut y = 0usize;

        y = transpose_executor::<f64, 2>(
            input,
            input_stride,
            output,
            output_stride,
            width,
            height,
            y,
            TransposeBlockNeon2x2F64x2 {},
        );

        transpose_section::<Complex<f64>>(
            input,
            input_stride,
            output,
            output_stride,
            width,
            height,
            y,
        );
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
struct AvxDefaultExecutorSingle {}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
impl TransposeExecutor<f32> for AvxDefaultExecutorSingle {
    fn transpose(
        &self,
        input: &[Complex<f32>],
        output: &mut [Complex<f32>],
        width: usize,
        height: usize,
    ) {
        self.transpose_strided(input, width, output, height, width, height);
    }

    fn transpose_strided(
        &self,
        input: &[Complex<f32>],
        input_stride: usize,
        output: &mut [Complex<f32>],
        output_stride: usize,
        width: usize,
        height: usize,
    ) {
        let mut y = 0usize;

        unsafe {
            y = transpose_executor2d::<f32, 8, 4>(
                input,
                input_stride,
                output,
                output_stride,
                width,
                height,
                y,
                TransposeBlockAvx8x4F32x2 {},
            );
        }

        unsafe {
            y = transpose_executor::<f32, 4>(
                input,
                input_stride,
                output,
                output_stride,
                width,
                height,
                y,
                TransposeBlockAvx4x4F32x4 {},
            );
        }

        unsafe {
            y = transpose_executor::<f32, 2>(
                input,
                input_stride,
                output,
                output_stride,
                width,
                height,
                y,
                TransposeBlockAvx2x2F32x2 {},
            );
        }

        transpose_section::<Complex<f32>>(
            input,
            input_stride,
            output,
            output_stride,
            width,
            height,
            y,
        );
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
struct TransposeBlockAvx2x2F64x2 {}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
impl TransposeBlock<f64> for TransposeBlockAvx2x2F64x2 {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose_block(
        &self,
        src: &[Complex<f64>],
        src_stride: usize,
        dst: &mut [Complex<f64>],
        dst_stride: usize,
    ) {
        use crate::avx::avx_transpose_f64x2_2x2;
        avx_transpose_f64x2_2x2(src, src_stride, dst, dst_stride);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
struct TransposeBlockAvx4x4F64x2 {}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
impl TransposeBlock<f64> for TransposeBlockAvx4x4F64x2 {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose_block(
        &self,
        src: &[Complex<f64>],
        src_stride: usize,
        dst: &mut [Complex<f64>],
        dst_stride: usize,
    ) {
        use crate::avx::avx_transpose_f64x2_4x4;
        avx_transpose_f64x2_4x4(src, src_stride, dst, dst_stride);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
struct AvxDefaultExecutorDouble {}

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
impl TransposeExecutor<f64> for AvxDefaultExecutorDouble {
    fn transpose(
        &self,
        input: &[Complex<f64>],
        output: &mut [Complex<f64>],
        width: usize,
        height: usize,
    ) {
        self.transpose_strided(input, width, output, height, width, height);
    }

    fn transpose_strided(
        &self,
        input: &[Complex<f64>],
        input_stride: usize,
        output: &mut [Complex<f64>],
        output_stride: usize,
        width: usize,
        height: usize,
    ) {
        let mut y = 0usize;

        unsafe {
            y = transpose_executor::<f64, 4>(
                input,
                input_stride,
                output,
                output_stride,
                width,
                height,
                y,
                TransposeBlockAvx4x4F64x2 {},
            );
        }

        unsafe {
            y = transpose_executor::<f64, 2>(
                input,
                input_stride,
                output,
                output_stride,
                width,
                height,
                y,
                TransposeBlockAvx2x2F64x2 {},
            );
        }

        transpose_section::<Complex<f64>>(
            input,
            input_stride,
            output,
            output_stride,
            width,
            height,
            y,
        );
    }
}
