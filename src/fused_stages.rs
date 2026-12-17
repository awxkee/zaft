/*
 * // Copyright (c) Radzivon Bartoshyk 7/2026. All rights reserved.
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
//! Nested column stages with a single transposition.
//!
//! A column stage is: butterflies down the columns, the child transform on
//! every row, a transposition. Nested, each level transposes the whole buffer
//! again. Here every level runs only its column pass, the codelet then runs on
//! all rows at once, and one pass moves each element straight to its final
//! place: the composition of all the per-level transpositions.
use crate::err::try_vec;
use crate::transpose::{TransposeExecutor, TransposeFactory};
use crate::util::{validate_oof_sizes, validate_scratch};
use crate::{FftDirection, FftExecutor, ZaftError};
use num_complex::Complex;
use num_traits::Zero;
use std::sync::Arc;

/// A mixed-radix stage that can run its column pass alone, without its
/// child and transposition.
pub(crate) trait ColumnStage<T>: FftExecutor<T> {
    /// Applies the butterflies and twiddles down the columns of one chunk,
    /// in place.
    ///
    /// # Panics
    ///
    /// If `chunk` is not exactly one transform long.
    fn process_columns(&self, chunk: &mut [Complex<T>]);
    /// The same from `src` into `dst`.
    ///
    /// # Panics
    ///
    /// If `src` or `dst` is not exactly one transform long.
    fn process_columns_out_of_place(&self, src: &[Complex<T>], dst: &mut [Complex<T>]);
}

pub(crate) type Stage<T> = Arc<dyn ColumnStage<T> + Send + Sync>;

/// A plan as the planner passes it around: the executor, and the column
/// stages it is made of when it is a chain of them. The executor alone
/// cannot tell, and the chain is what [`Plan::fuse`] needs.
pub(crate) struct Plan<T> {
    pub(crate) executor: Arc<dyn FftExecutor<T> + Send + Sync>,
    /// Outermost first. Empty unless `executor` is a chain of column stages
    /// over `leaf`, fused or not.
    stages: Vec<Stage<T>>,
    /// What the innermost stage runs on its rows; `executor` itself when
    /// there are no stages.
    leaf: Arc<dyn FftExecutor<T> + Send + Sync>,
}

impl<T> From<Arc<dyn FftExecutor<T> + Send + Sync>> for Plan<T> {
    fn from(executor: Arc<dyn FftExecutor<T> + Send + Sync>) -> Self {
        Plan {
            leaf: executor.clone(),
            executor,
            stages: Vec::new(),
        }
    }
}

impl<T> Plan<T> {
    /// `stage`, which was built over `child.executor`.
    pub(crate) fn staged(stage: Stage<T>, child: Plan<T>) -> Self {
        let mut stages = Vec::with_capacity(child.stages.len() + 1);
        stages.push(stage.clone());
        stages.extend(child.stages);
        Plan {
            executor: stage,
            stages,
            leaf: child.leaf,
        }
    }
}

/// The longest power-of-two transform that gets the single transposition.
/// Output runs of these sit a power of two apart, and once the buffers
/// outgrow the second-level cache the single pass measured slower than the
/// nested ones.
#[cfg(target_arch = "x86_64")]
// Only some targets have a limit that depends on the element size.
#[allow(clippy::extra_unused_type_parameters)]
fn longest_power_of_two<T>() -> usize {
    (512 << 10) / size_of::<Complex<T>>()
}
/// Measured with [`transpose_band`], without which the limit would be lower.
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
// Only some targets have a limit that depends on the element size.
#[allow(clippy::extra_unused_type_parameters)]
fn longest_power_of_two<T>() -> usize {
    if size_of::<T>() == 4 {
        1 << 20
    } else {
        1 << 22
    }
}
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_vendor = "apple")
)))]
// Only some targets have a limit that depends on the element size.
#[allow(clippy::extra_unused_type_parameters)]
fn longest_power_of_two<T>() -> usize {
    usize::MAX
}

/// How many codelet outputs the single transposition handles at a time.
///
/// Each step adds a few elements to every output row of the band. For long
/// powers of two all those rows compete for the same cache sets, so with
/// the whole codelet as one band a cache line is evicted and fetched again
/// before it is full. A shift of the buffers does not help: the conflict is
/// between rows of one buffer.
fn transpose_band<T>(length: usize, leaf: usize) -> usize {
    if !length.is_power_of_two() {
        return leaf;
    }
    let single = size_of::<T>() == 4;
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    let band = match single {
        true if length >= 1 << 18 => 32,
        false if length >= 1 << 19 => 8,
        _ => leaf,
    };
    #[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
    let band = if single && length >= 1 << 14 {
        32
    } else {
        leaf
    };
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    let band = if single && length >= 1 << 14 && !crate::util::has_valid_avx512vl() {
        32
    } else {
        leaf
    };
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", feature = "avx"))))]
    let band = {
        let _ = single;
        leaf
    };
    band.min(leaf)
}

pub(crate) struct FusedStages<T> {
    /// Outermost first; each runs on the rows of the one before it.
    stages: Vec<Stage<T>>,
    leaf: Arc<dyn FftExecutor<T> + Send + Sync>,
    /// Rows of the outermost stage.
    outer_rows: usize,
    /// `(inner, reversed)`: the block of rows `inner * leaf..` of every outer
    /// row lands at `reversed`, which is `inner` with its per-level digits
    /// reversed. Sorted by `reversed`, so every output run continues where
    /// the previous one ended.
    order: Vec<(u32, u32)>,
    transpose_executor: Box<dyn TransposeExecutor<T> + Send + Sync>,
    /// See [`transpose_band`].
    band: usize,
    length: usize,
    direction: FftDirection,
}

impl<T: Copy + num_traits::Num + TransposeFactory<T> + 'static> Plan<T> {
    /// Gives a chain of two or more column stages a single transposition.
    /// Anything else is returned unchanged.
    pub(crate) fn fuse(self) -> Result<Plan<T>, ZaftError> {
        let length = self.executor.length();
        if self.stages.len() < 2 || u32::try_from(length).is_err() {
            return Ok(self);
        }
        if length.is_power_of_two() && length > longest_power_of_two::<T>() {
            return Ok(self);
        }
        let band = transpose_band::<T>(length, self.leaf.length());
        self.fuse_with_band(band)
    }

    /// [`Plan::fuse`] for a chain of at least two stages.
    fn fuse_with_band(self, band: usize) -> Result<Plan<T>, ZaftError> {
        let length = self.executor.length();
        let Plan {
            executor,
            stages,
            leaf,
        } = self;
        let outer_rows = stages[0].length() / stages[1].length();
        // Rows of each inner level, outermost first.
        let inner_rows: Vec<usize> = stages[1..]
            .iter()
            .enumerate()
            .map(|(below, stage)| {
                let child = stages
                    .get(below + 2)
                    .map_or(leaf.length(), |next| next.length());
                stage.length() / child
            })
            .collect();
        let inner_count: usize = inner_rows.iter().product();
        let mut order = try_vec![(0u32, 0u32); inner_count];
        for inner in 0..inner_count {
            let (mut rest, mut weight, mut position) = (inner, 1usize, 0usize);
            // The innermost level is the least significant digit of `inner`
            // and becomes the most significant one.
            let mut digits = [0usize; usize::BITS as usize];
            for (digit, &rows) in digits.iter_mut().zip(inner_rows.iter().rev()) {
                *digit = rest % rows;
                rest /= rows;
            }
            for (&digit, &rows) in digits[..inner_rows.len()]
                .iter()
                .rev()
                .zip(inner_rows.iter())
            {
                position += digit * weight;
                weight *= rows;
            }
            order[position] = (inner as u32, position as u32);
        }
        let fused = Arc::new(FusedStages {
            order,
            transpose_executor: T::transpose_strategy(leaf.length(), outer_rows),
            band,
            length,
            direction: executor.direction(),
            stages: stages.clone(),
            leaf: leaf.clone(),
            outer_rows,
        });
        Ok(Plan {
            executor: fused,
            stages,
            leaf,
        })
    }
}

impl<T: Copy + num_traits::Num + TransposeFactory<T> + 'static> FusedStages<T> {
    /// Column passes of `level` and below on one chunk of that level, then
    /// the codelet on its rows, into `buffer`. Each level finishes a chunk
    /// before moving to the next one, so the inner levels stay in cache.
    fn descend(
        &self,
        level: usize,
        chunk: &mut [Complex<T>],
        buffer: &mut [Complex<T>],
        leaf_scratch: &mut [Complex<T>],
    ) -> Result<(), ZaftError> {
        self.stages[level].process_columns(chunk);
        let Some(next) = self.stages.get(level + 1) else {
            return self
                .leaf
                .execute_destructive_with_scratch(chunk, buffer, leaf_scratch);
        };
        for (chunk, buffer) in chunk
            .chunks_exact_mut(next.length())
            .zip(buffer.chunks_exact_mut(next.length()))
        {
            self.descend(level + 1, chunk, buffer, leaf_scratch)?;
        }
        Ok(())
    }

    /// The same with the codelet running in place. `columns_done` skips the
    /// column pass of `level` itself.
    fn descend_in_place(
        &self,
        level: usize,
        columns_done: bool,
        chunk: &mut [Complex<T>],
        leaf_scratch: &mut [Complex<T>],
    ) -> Result<(), ZaftError> {
        if !columns_done {
            self.stages[level].process_columns(chunk);
        }
        let Some(next) = self.stages.get(level + 1) else {
            return self.leaf.execute_with_scratch(chunk, leaf_scratch);
        };
        for chunk in chunk.chunks_exact_mut(next.length()) {
            self.descend_in_place(level + 1, false, chunk, leaf_scratch)?;
        }
        Ok(())
    }

    /// `output[leaf][inner reversed][outer] = input[outer][inner][leaf]`
    fn transpose(&self, input: &[Complex<T>], output: &mut [Complex<T>]) {
        let leaf = self.leaf.length();
        let inner_count = self.order.len();
        let output_stride = inner_count * self.outer_rows;
        for x in (0..leaf).step_by(self.band) {
            for &(inner, reversed) in self.order.iter() {
                self.transpose_executor.transpose_strided(
                    &input[inner as usize * leaf + x..],
                    inner_count * leaf,
                    &mut output[x * output_stride + reversed as usize * self.outer_rows..],
                    output_stride,
                    self.band.min(leaf - x),
                    self.outer_rows,
                );
            }
        }
    }

    fn check_length(&self, len: usize) -> Result<(), ZaftError> {
        if !len.is_multiple_of(self.length) {
            return Err(ZaftError::InvalidSizeMultiplier(len, self.length));
        }
        Ok(())
    }
}

impl<T: Copy + num_traits::Num + TransposeFactory<T> + 'static> FftExecutor<T> for FusedStages<T> {
    fn execute(&self, in_place: &mut [Complex<T>]) -> Result<(), ZaftError> {
        let mut scratch = try_vec![Complex::zero(); self.scratch_length()];
        self.execute_with_scratch(in_place, &mut scratch)
    }

    fn execute_with_scratch(
        &self,
        in_place: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
    ) -> Result<(), ZaftError> {
        self.check_length(in_place.len())?;
        let scratch = validate_scratch!(scratch, self.scratch_length());
        let (buffer, leaf_scratch) = scratch.split_at_mut(self.length);
        for chunk in in_place.chunks_exact_mut(self.length) {
            self.descend(0, chunk, buffer, leaf_scratch)?;
            self.transpose(buffer, chunk);
        }
        Ok(())
    }

    fn execute_out_of_place(
        &self,
        src: &[Complex<T>],
        dst: &mut [Complex<T>],
    ) -> Result<(), ZaftError> {
        let mut scratch = try_vec![Complex::zero(); self.out_of_place_scratch_length()];
        self.execute_out_of_place_with_scratch(src, dst, &mut scratch)
    }

    fn execute_out_of_place_with_scratch(
        &self,
        src: &[Complex<T>],
        dst: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
    ) -> Result<(), ZaftError> {
        validate_oof_sizes!(src, dst, self.length);
        let scratch = validate_scratch!(scratch, self.out_of_place_scratch_length());
        let (buffer, leaf_scratch) = scratch.split_at_mut(self.length);
        for (src, dst) in src
            .chunks_exact(self.length)
            .zip(dst.chunks_exact_mut(self.length))
        {
            self.stages[0].process_columns_out_of_place(src, buffer);
            self.descend_in_place(0, true, buffer, leaf_scratch)?;
            self.transpose(buffer, dst);
        }
        Ok(())
    }

    fn execute_destructive_with_scratch(
        &self,
        src: &mut [Complex<T>],
        dst: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
    ) -> Result<(), ZaftError> {
        validate_oof_sizes!(src, dst, self.length);
        let scratch = validate_scratch!(scratch, self.destructive_scratch_length());
        for (src, dst) in src
            .chunks_exact_mut(self.length)
            .zip(dst.chunks_exact_mut(self.length))
        {
            self.descend_in_place(0, false, src, scratch)?;
            self.transpose(src, dst);
        }
        Ok(())
    }

    fn direction(&self) -> FftDirection {
        self.direction
    }

    fn length(&self) -> usize {
        self.length
    }

    fn scratch_length(&self) -> usize {
        self.length + self.leaf.destructive_scratch_length()
    }

    fn out_of_place_scratch_length(&self) -> usize {
        self.length + self.leaf.scratch_length()
    }

    fn destructive_scratch_length(&self) -> usize {
        self.leaf.scratch_length()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FftSample, Zaft};
    use num_traits::AsPrimitive;

    fn stage<T: FftSample>(radix: usize, child: Plan<T>) -> Option<Plan<T>>
    where
        f64: AsPrimitive<T>,
    {
        Zaft::stage(radix, child).unwrap()
    }

    fn leaf_plan<T: FftSample>(n: usize, direction: FftDirection) -> Plan<T>
    where
        f64: AsPrimitive<T>,
    {
        Plan::from(Zaft::strategy::<T>(n, direction).unwrap())
    }

    /// The fused plan must reproduce the nested one exactly: it moves the
    /// same values through the same arithmetic.
    fn fused_matches_nested<T: FftSample + PartialEq + std::fmt::Debug>(
        radices: &[usize],
        leaf: usize,
        band: usize,
    ) where
        f64: AsPrimitive<T>,
    {
        for direction in [FftDirection::Forward, FftDirection::Inverse] {
            let mut plan = leaf_plan::<T>(leaf, direction);
            for &radix in radices.iter().rev() {
                match stage(radix, plan) {
                    Some(staged) => plan = staged,
                    // No vector stage for this radix on this target.
                    None => return,
                }
            }
            let nested = plan.executor.clone();
            let fused = plan.fuse_with_band(band).unwrap().executor;
            assert!(!Arc::ptr_eq(&nested, &fused), "{radices:?} was not fused");
            let n = nested.length();
            let src: Vec<Complex<T>> = (0..2 * n)
                .map(|i| {
                    Complex::new(
                        ((i * 7 % 13) as f64 * 0.1 - 0.5).as_(),
                        ((i * 5 % 11) as f64 * 0.1 - 0.4).as_(),
                    )
                })
                .collect();
            let mut expected = src.clone();
            nested.execute(&mut expected).unwrap();

            let mut in_place = src.clone();
            fused.execute(&mut in_place).unwrap();
            assert_eq!(expected, in_place, "in place, {radices:?} over {leaf}");

            let mut out_of_place = vec![Complex::zero(); src.len()];
            fused.execute_out_of_place(&src, &mut out_of_place).unwrap();
            assert_eq!(
                expected, out_of_place,
                "out of place, {radices:?} over {leaf}"
            );

            let mut destroyed = src.clone();
            let mut destructive = vec![Complex::zero(); src.len()];
            let mut scratch = vec![Complex::zero(); fused.destructive_scratch_length()];
            fused
                .execute_destructive_with_scratch(&mut destroyed, &mut destructive, &mut scratch)
                .unwrap();
            assert_eq!(
                expected, destructive,
                "destructive, {radices:?} over {leaf}"
            );
        }
    }

    #[test]
    fn test_fused_stages() {
        for (radices, leaf) in [
            (&[4usize, 8][..], 16usize),
            (&[8, 4], 9),
            (&[3, 5], 7),
            (&[5, 3], 32),
            (&[2, 7, 4], 6),
            (&[4, 3, 2, 5], 5),
            (&[16, 8], 25),
            (&[7, 16, 2], 3),
        ] {
            for band in [leaf, 1, 3, 4, 8] {
                fused_matches_nested::<f32>(radices, leaf, band.min(leaf));
                fused_matches_nested::<f64>(radices, leaf, band.min(leaf));
            }
        }
    }

    /// The plans the planner really makes for long powers of two.
    fn long_powers_match_nested<T: FftSample + PartialEq>(exponents: std::ops::RangeInclusive<u32>)
    where
        f64: AsPrimitive<T>,
    {
        for exponent in exponents {
            let n = 1usize << exponent;
            let plan = Zaft::plan::<T>(n, FftDirection::Forward).unwrap();
            let Some(nested) = plan.stages.first() else {
                continue;
            };
            let src: Vec<Complex<T>> = (0..n)
                .map(|i| {
                    Complex::new(
                        ((i * 7919 % 1013) as f64 * 1e-3 - 0.5).as_(),
                        ((i * 6101 % 997) as f64 * 1e-3 - 0.5).as_(),
                    )
                })
                .collect();
            let mut expected = src.clone();
            nested.execute(&mut expected).unwrap();
            let mut actual = src.clone();
            plan.executor.execute(&mut actual).unwrap();
            assert_eq!(expected, actual, "in place, 2^{exponent}");
            plan.executor
                .execute_out_of_place(&src, &mut actual)
                .unwrap();
            assert_eq!(expected, actual, "out of place, 2^{exponent}");
        }
    }

    #[test]
    fn test_long_powers_of_two() {
        long_powers_match_nested::<f32>(17..=20);
        long_powers_match_nested::<f64>(17..=20);
    }

    fn two_stages() -> Option<Plan<f32>> {
        stage(8, stage(4, leaf_plan(16, FftDirection::Forward))?)
    }

    #[test]
    fn test_unequal_batches_keep_their_error() {
        let Some(nested) = two_stages() else { return };
        let fused = nested.fuse().unwrap().executor;
        let n = fused.length();
        let mut src = vec![Complex::<f32>::zero(); 2 * n];
        let mut dst = vec![Complex::<f32>::zero(); n];
        assert!(matches!(
            fused.execute_out_of_place(&src, &mut dst),
            Err(ZaftError::OutOfPlaceSizeDoesntMatch(_, _))
        ));
        let mut scratch = vec![Complex::zero(); fused.destructive_scratch_length()];
        assert!(matches!(
            fused.execute_destructive_with_scratch(&mut src, &mut dst, &mut scratch),
            Err(ZaftError::OutOfPlaceSizeDoesntMatch(_, _))
        ));
    }

    #[test]
    #[should_panic]
    fn test_column_stage_rejects_short_chunk() {
        let Some(nested) = two_stages() else {
            panic!("no vector stages on this target")
        };
        let outer = &nested.stages[0];
        let mut short = vec![Complex::<f32>::zero(); outer.length() - 1];
        outer.process_columns(&mut short);
    }

    #[test]
    #[should_panic]
    fn test_column_stage_rejects_short_destination() {
        let Some(nested) = two_stages() else {
            panic!("no vector stages on this target")
        };
        let outer = &nested.stages[0];
        let src = vec![Complex::<f32>::zero(); outer.length()];
        let mut short = vec![Complex::<f32>::zero(); outer.length() - 1];
        outer.process_columns_out_of_place(&src, &mut short);
    }

    /// The planner hands its chains over fused, whichever rule built them.
    #[test]
    fn test_planner_chains_are_fused() {
        let mut chains = 0;
        for n in [32768usize, 59049, 46080, 3 * 65536] {
            for direction in [FftDirection::Forward, FftDirection::Inverse] {
                let plan = Zaft::plan::<f32>(n, direction).unwrap();
                assert_eq!(plan.executor.length(), n);
                if plan.stages.len() < 2 {
                    continue;
                }
                chains += 1;
                let outer: Arc<dyn FftExecutor<f32> + Send + Sync> = plan.stages[0].clone();
                assert!(!Arc::ptr_eq(&outer, &plan.executor), "{n} is not fused");
                let rows: usize = plan
                    .stages
                    .windows(2)
                    .map(|pair| pair[0].length() / pair[1].length())
                    .product();
                let last = plan.stages.last().unwrap().length();
                assert_eq!(rows * last, n);
                assert_eq!(last % plan.leaf.length(), 0);
            }
        }
        if cfg!(all(target_arch = "aarch64", feature = "neon")) {
            assert_eq!(chains, 8);
        }
    }

    #[test]
    fn test_single_stage_is_left_alone() {
        let Some(single) = stage(4, leaf_plan::<f32>(16, FftDirection::Forward)) else {
            return;
        };
        let nested = single.executor.clone();
        assert!(Arc::ptr_eq(&nested, &single.fuse().unwrap().executor));
    }
}
