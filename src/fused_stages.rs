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
use crate::util::validate_scratch;
use crate::{FftDirection, FftExecutor, ZaftError};
use num_complex::Complex;
use num_traits::Zero;
use std::sync::Arc;

/// The column pass of a mixed-radix stage, without its child and transposition.
pub trait ColumnStage<T> {
    /// Applies the butterflies and twiddles down the columns of one
    /// `length()`-sized chunk, in place.
    fn process_columns(&self, chunk: &mut [Complex<T>]);
    /// The same from `src` into `dst`.
    fn process_columns_out_of_place(&self, src: &[Complex<T>], dst: &mut [Complex<T>]);
    fn child(&self) -> &Arc<dyn FftExecutor<T> + Send + Sync>;
}

pub(crate) struct FusedStages<T> {
    /// Outermost first; each is the child of the one before it.
    stages: Vec<Arc<dyn FftExecutor<T> + Send + Sync>>,
    leaf: Arc<dyn FftExecutor<T> + Send + Sync>,
    /// Rows of the outermost stage.
    outer_rows: usize,
    /// Where the block of rows `inner * leaf..` of every outer row lands:
    /// `inner` with its per-level digits reversed.
    reversed_inner: Vec<u32>,
    transpose_executor: Box<dyn TransposeExecutor<T> + Send + Sync>,
    length: usize,
    direction: FftDirection,
}

impl<T: Copy + num_traits::Num + TransposeFactory<T> + 'static> FusedStages<T> {
    /// Fuses `plan` with its nested column stages, or returns it unchanged
    /// when it has fewer than two of them.
    pub(crate) fn fuse(
        plan: Arc<dyn FftExecutor<T> + Send + Sync>,
    ) -> Result<Arc<dyn FftExecutor<T> + Send + Sync>, ZaftError> {
        let mut stages = Vec::new();
        let mut current = plan.clone();
        while let Some(child) = current.column_stage().map(|stage| stage.child().clone()) {
            stages.push(current);
            current = child;
        }
        if stages.len() < 2 || u32::try_from(plan.length()).is_err() {
            return Ok(plan);
        }
        let leaf = current;
        let outer_rows = stages[0].length() / stages[1].length();
        // Rows of each inner level, outermost first.
        let inner_rows: Vec<usize> = stages[1..]
            .iter()
            .map(|stage| stage.length() / stage.column_stage().unwrap().child().length())
            .collect();
        let inner_count: usize = inner_rows.iter().product();
        let mut reversed_inner = try_vec![0u32; inner_count];
        for (inner, reversed) in reversed_inner.iter_mut().enumerate() {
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
            *reversed = position as u32;
        }
        Ok(Arc::new(FusedStages {
            transpose_executor: T::transpose_strategy(leaf.length(), outer_rows),
            length: plan.length(),
            direction: plan.direction(),
            stages,
            leaf,
            outer_rows,
            reversed_inner,
        }))
    }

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
        self.stages[level]
            .column_stage()
            .unwrap()
            .process_columns(chunk);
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
            self.stages[level]
                .column_stage()
                .unwrap()
                .process_columns(chunk);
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
        let inner_count = self.reversed_inner.len();
        for (inner, &reversed) in self.reversed_inner.iter().enumerate() {
            self.transpose_executor.transpose_strided(
                &input[inner * leaf..],
                inner_count * leaf,
                &mut output[reversed as usize * self.outer_rows..],
                inner_count * self.outer_rows,
                leaf,
                self.outer_rows,
            );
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
        self.check_length(src.len())?;
        if src.len() != dst.len() {
            return Err(ZaftError::InvalidSizeMultiplier(dst.len(), src.len()));
        }
        let scratch = validate_scratch!(scratch, self.out_of_place_scratch_length());
        let (buffer, leaf_scratch) = scratch.split_at_mut(self.length);
        for (src, dst) in src
            .chunks_exact(self.length)
            .zip(dst.chunks_exact_mut(self.length))
        {
            self.stages[0]
                .column_stage()
                .unwrap()
                .process_columns_out_of_place(src, buffer);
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
        self.check_length(src.len())?;
        if src.len() != dst.len() {
            return Err(ZaftError::InvalidSizeMultiplier(dst.len(), src.len()));
        }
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

    fn stage<T: FftSample>(
        radix: usize,
        child: Arc<dyn FftExecutor<T> + Send + Sync>,
    ) -> Option<Arc<dyn FftExecutor<T> + Send + Sync>>
    where
        f64: AsPrimitive<T>,
    {
        match radix {
            2 => T::mixed_radix_butterfly2(child),
            3 => T::mixed_radix_butterfly3(child),
            4 => T::mixed_radix_butterfly4(child),
            5 => T::mixed_radix_butterfly5(child),
            7 => T::mixed_radix_butterfly7(child),
            8 => T::mixed_radix_butterfly8(child),
            _ => T::mixed_radix_butterfly16(child),
        }
        .unwrap()
    }

    /// The fused plan must reproduce the nested one exactly: it moves the
    /// same values through the same arithmetic.
    fn fused_matches_nested<T: FftSample + PartialEq + std::fmt::Debug>(
        radices: &[usize],
        leaf: usize,
    ) where
        f64: AsPrimitive<T>,
    {
        for direction in [FftDirection::Forward, FftDirection::Inverse] {
            let mut nested = Zaft::strategy::<T>(leaf, direction).unwrap();
            for &radix in radices.iter().rev() {
                match stage(radix, nested) {
                    Some(staged) => nested = staged,
                    // No vector stage for this radix on this target.
                    None => return,
                }
            }
            let fused = FusedStages::fuse(nested.clone()).unwrap();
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
            fused_matches_nested::<f32>(radices, leaf);
            fused_matches_nested::<f64>(radices, leaf);
        }
    }

    #[test]
    fn test_single_stage_is_left_alone() {
        let leaf = Zaft::strategy::<f32>(16, FftDirection::Forward).unwrap();
        let Some(single) = stage(4, leaf) else { return };
        let fused = FusedStages::fuse(single.clone()).unwrap();
        assert!(Arc::ptr_eq(&single, &fused));
    }
}
