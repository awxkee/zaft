/*
 * // Copyright (c) Radzivon Bartoshyk 1/2026. All rights reserved.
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
use crate::r2c::R2CFftEvenInterceptor;
use crate::r2c::R2CFftOddInterceptor;
use crate::r2c::mixed_radix_r2c::MixedRadixR2cOdd;
use crate::{FftDirection, FftSample, R2CFftExecutor, Zaft, ZaftError};
use num_traits::AsPrimitive;
use std::sync::Arc;

/// Odd lengths where the complex codelet over the real input measured faster
/// than the Rader, Bluestein or mixed-radix R2C plan (Apple M3 NEON without
/// FCMA, AMD EPYC AVX2). Other lengths were slower or level on those hosts.
#[cfg(not(target_arch = "wasm32"))]
fn small_odd_uses_codelet<T: FftSample>(len: usize) -> bool {
    let single = std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>();
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    let avx = crate::util::has_valid_avx();
    #[cfg(not(all(target_arch = "x86_64", feature = "avx")))]
    let avx = false;
    let neon = cfg!(all(target_arch = "aarch64", feature = "neon"));
    match len {
        11 | 13 | 15 | 17 | 19 | 23 => true,
        21 | 27 | 29 | 31 | 37 => avx || (single && neon),
        25 => single && (avx || neon),
        35 | 41 | 49 => single && avx,
        _ => false,
    }
}

pub(crate) fn r2c_butterflies<T: FftSample>(
    len: usize,
) -> Option<Arc<dyn R2CFftExecutor<T> + Send + Sync>> {
    match len {
        1 => Some(T::r2c_butterfly1()),
        2 => Some(T::r2c_butterfly2()),
        3 => Some(T::r2c_butterfly3()),
        4 => Some(T::r2c_butterfly4()),
        5 => Some(T::r2c_butterfly5()),
        6 => Some(T::r2c_butterfly6()),
        7 => Some(T::r2c_butterfly7()),
        8 => Some(T::r2c_butterfly8()),
        9 => Some(T::r2c_butterfly9()),
        10 => Some(T::r2c_butterfly10()),
        #[cfg(target_arch = "wasm32")]
        11 => Some(T::r2c_butterfly11()),
        #[cfg(target_arch = "wasm32")]
        13 => Some(T::r2c_butterfly13()),
        16 => Some(T::r2c_butterfly16()),
        32 => Some(T::r2c_butterfly32()),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn make_prime<T: FftSample>(n: usize) -> Result<Arc<dyn R2CFftExecutor<T> + Send + Sync>, ZaftError>
where
    f64: AsPrimitive<T>,
{
    if Zaft::prime_uses_bluestein(n) {
        T::r2c_bluestein(n)
    } else {
        T::r2c_raders(n)
    }
}

pub(crate) fn strategy_r2c<T: FftSample>(
    len: usize,
) -> Result<Arc<dyn R2CFftExecutor<T> + Send + Sync>, ZaftError>
where
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    if len == 0 {
        return Err(ZaftError::ZeroSizedFft);
    }
    if let Some(butterfly) = r2c_butterflies(len) {
        return Ok(butterfly);
    }

    fn pick_odd_factor(number: u64, factors: &[(u64, u32)]) -> u64 {
        // we want to pick some of smooth and very fast factors first, to perform fast first stage
        // and remove reasonable amount of work then, as well we want to consider that strided
        // copying of very small sizes as 2 is not effective so it's better to take
        // a bit bigger factors first, if there are none,
        // well, pick something we have
        static FACTORS: [u64; 30] = [
            16, 27, 8, 9, 10, 12, 25, 22, 15, 20, 24, 14, 21, 18, 28, 30, 26, 11, 13, 6, 7, 5, 4,
            3, 2, 17, 19, 23, 29, 31,
        ];
        for factor in FACTORS {
            if number.is_multiple_of(factor) {
                return factor;
            }
        }
        factors[0].0
    }

    if len.is_multiple_of(2) {
        if let Some(fused) = T::fused_even_r2c(len)? {
            return Ok(fused);
        }
        R2CFftEvenInterceptor::plan(len)
            .map(|x| Arc::new(x) as Arc<dyn R2CFftExecutor<T> + Send + Sync>)
    } else {
        // A direct complex codelet over the real input beats building a Rader,
        // Bluestein or mixed-radix stage for these lengths.
        #[cfg(not(target_arch = "wasm32"))]
        if small_odd_uses_codelet::<T>(len)
            && let Some(fft) = Zaft::plan_butterfly(len, FftDirection::Forward)
        {
            return R2CFftOddInterceptor::install(len, fft?)
                .map(|x| Arc::new(x) as Arc<dyn R2CFftExecutor<T> + Send + Sync>);
        }
        let prime_factors = PrimeFactors::from_number(len as u64);
        if prime_factors.is_prime() {
            #[cfg(not(target_arch = "wasm32"))]
            return make_prime(len);
            #[cfg(target_arch = "wasm32")]
            return R2CFftOddInterceptor::install(len, Zaft::strategy(len, FftDirection::Forward)?)
                .map(|x| Arc::new(x) as Arc<dyn R2CFftExecutor<T> + Send + Sync>);
        }

        if Zaft::could_do_split_mixed_radix() {
            if len.is_multiple_of(9)
                && let Some(mx9) =
                    T::r2c_mixed_radix9(Zaft::strategy(len / 9, FftDirection::Forward)?)?
            {
                return Ok(mx9);
            }
            if len.is_multiple_of(5)
                && let Some(mx5) =
                    T::r2c_mixed_radix5(Zaft::strategy(len / 5, FftDirection::Forward)?)?
            {
                return Ok(mx5);
            }
            if len.is_multiple_of(7)
                && let Some(mx7) =
                    T::r2c_mixed_radix7(Zaft::strategy(len / 7, FftDirection::Forward)?)?
            {
                return Ok(mx7);
            }
            if len.is_multiple_of(11)
                && let Some(mx7) =
                    T::r2c_mixed_radix11(Zaft::strategy(len / 11, FftDirection::Forward)?)?
            {
                return Ok(mx7);
            }
            if len.is_multiple_of(13)
                && let Some(mx13) =
                    T::r2c_mixed_radix13(Zaft::strategy(len / 13, FftDirection::Forward)?)?
            {
                return Ok(mx13);
            }
            if len.is_multiple_of(3)
                && let Some(mx3) =
                    T::r2c_mixed_radix3(Zaft::strategy(len / 3, FftDirection::Forward)?)?
            {
                return Ok(mx3);
            }
        }

        let factor_out = pick_odd_factor(len as u64, &prime_factors.factorization);
        Ok(Arc::new(MixedRadixR2cOdd::new(
            Zaft::strategy((len as u64 / factor_out) as usize, FftDirection::Forward)?,
            Zaft::strategy(factor_out as usize, FftDirection::Forward)?,
        )?))
    }
}
