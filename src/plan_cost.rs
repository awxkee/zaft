/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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
//! Chooses the split of a composite length from estimated costs.
//!
//! A plan here is a chain of radix 2..=13 or 16 column stages over one codelet.
//! Each stage is estimated as `radix * cost(child) + stage[radix] * length`,
//! less a saving when its child is a stage too (the chain is fused and
//! transposes once), with the codelet's cost at the bottom. The cheapest chain
//! wins.
//!
//! The tables are nanoseconds fitted by least squares to timings of one- and
//! two-stage plans over every codelet, on one machine per backend: Apple M3 Pro
//! and Neoverse V2 for NEON, each with and without FCMA, AMD EPYC 7R13 for
//! AVX2+FMA, Intel Xeon Platinum 8168 for AVX-512VL. Only their ratios matter.
//! Backends without a table keep the rule-based planner.
use crate::err::ZaftError;
use crate::{FftDirection, FftExecutor, FftSample, Zaft};
use num_traits::AsPrimitive;
use std::any::TypeId;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

/// Longest length planned from the estimates. The stage costs were measured on
/// data that fits the cache and were checked against the rule-based planner up
/// to this length only.
const MAX_ESTIMATED_LENGTH: usize = 131_072;

const MIN_RADIX: usize = 2;
const MAX_RADIX: usize = 13;
/// One more stage, outside the contiguous range: it halves the number of
/// levels for lengths with many factors of two.
const WIDE_RADIX: usize = 16;

struct CostTable {
    /// Codelet length and its cost as the child of a stage, sorted by length.
    leaf: &'static [(u16, f32)],
    /// Cost per output element of a column stage, for radix 2..=13.
    stage: [f32; MAX_RADIX - MIN_RADIX + 1],
    /// Cost per output element of the radix-16 column stage; infinite where
    /// the backend has none.
    stage16: f32,
    /// Extra cost per element of a stage wider than the cache associativity
    /// whose rows are a multiple of `alias_period` elements apart: its rows
    /// then compete for the same cache sets.
    aliased_stage: f32,
    /// The same penalty for the radix-16 stage, which has twice the rows.
    aliased_stage16: f32,
    alias_period: usize,
    /// Cost per element a stage saves when its child is a stage too: the
    /// two are fused and share one transposition.
    fused_saving: f32,
    /// Sorted lengths where the rule-based plan measured at least 6% faster
    /// than the estimated one in two runs.
    keep_rules: &'static [u32],
    /// Sorted `(length, outer radix)` pairs where a directly timed one-stage
    /// plan beat the estimated choice by more than 4%.
    pinned: &'static [(u32, u8)],
}

/// Stages up to this radix keep one row per cache way.
const CACHE_WAYS: usize = 8;

impl CostTable {
    fn leaf(&self, n: usize) -> Option<f32> {
        let key = u16::try_from(n).ok()?;
        self.leaf
            .binary_search_by_key(&key, |x| x.0)
            .ok()
            .map(|i| self.leaf[i].1)
    }

    fn stage(&self, radix: usize, n: usize) -> f32 {
        let mut per_element = if radix == WIDE_RADIX {
            self.stage16
        } else {
            self.stage[radix - MIN_RADIX]
        };
        if radix > CACHE_WAYS && (n / radix).is_multiple_of(self.alias_period) {
            per_element += if radix == WIDE_RADIX {
                self.aliased_stage16
            } else {
                self.aliased_stage
            };
        }
        per_element * n as f32
    }

    /// Estimated cost of `n` and the outer radix that achieves it; radix 0 marks a codelet.
    fn estimate(&self, n: usize, memo: &mut HashMap<usize, (f32, usize)>) -> (f32, usize) {
        if let Some(cost) = self.leaf(n) {
            return (cost, 0);
        }
        if let Some(&known) = memo.get(&n) {
            return known;
        }
        let pinned = u32::try_from(n)
            .ok()
            .and_then(|key| self.pinned.binary_search_by_key(&key, |x| x.0).ok())
            .map(|i| self.pinned[i].1 as usize);
        let mut best = (f32::INFINITY, 0);
        for radix in (MIN_RADIX..=MAX_RADIX).chain([WIDE_RADIX]) {
            if pinned.is_some_and(|x| x != radix) {
                continue;
            }
            if n.is_multiple_of(radix) && n / radix > 1 {
                let (child, child_radix) = self.estimate(n / radix, memo);
                let mut cost = radix as f32 * child + self.stage(radix, n);
                if child_radix != 0 {
                    cost -= self.fused_saving * n as f32;
                }
                if cost < best.0 {
                    best = (cost, radix);
                }
            }
        }
        memo.insert(n, best);
        best
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon", target_vendor = "apple"))]
static NEON_F32: CostTable = CostTable {
    leaf: &[
        (9, 7.01),
        (10, 6.87),
        (11, 7.96),
        (12, 7.72),
        (13, 9.31),
        (14, 9.29),
        (15, 11.47),
        (16, 9.17),
        (17, 14.10),
        (18, 11.72),
        (19, 17.00),
        (20, 12.75),
        (21, 16.92),
        (23, 37.68),
        (24, 17.24),
        (25, 20.30),
        (27, 21.76),
        (28, 19.21),
        (29, 64.72),
        (30, 20.97),
        (31, 69.28),
        (32, 20.69),
        (35, 30.07),
        (36, 21.44),
        (37, 69.16),
        (40, 31.25),
        (41, 86.26),
        (42, 30.40),
        (48, 29.23),
        (49, 42.81),
        (54, 38.09),
        (64, 47.40),
        (72, 68.24),
        (81, 84.52),
        (96, 82.04),
        (100, 91.88),
        (121, 147.24),
        (125, 145.00),
        (128, 115.61),
        (144, 114.78),
        (169, 209.60),
        (192, 186.94),
        (216, 212.56),
        (243, 296.10),
        (256, 236.04),
        (512, 565.85),
        (1024, 1511.58),
        (2048, 3207.93),
    ],
    stage: [
        0.174, 0.186, 0.150, 0.249, 0.200, 0.309, 0.267, 0.321, 0.315, 0.404, 0.297, 0.474,
    ],
    stage16: 0.394,
    aliased_stage: 1.020,
    aliased_stage16: 1.555,
    alias_period: 2048,
    fused_saving: -0.057,
    keep_rules: &[150, 195, 325, 800, 1728, 917504],
    pinned: &[
        (45, 5),
        (75, 5),
        (90, 9),
        (112, 7),
        (120, 10),
        (140, 10),
        (200, 8),
        (288, 8),
        (324, 9),
        (400, 16),
        (576, 16),
        (648, 3),
        (729, 3),
    ],
};

#[cfg(all(target_arch = "aarch64", feature = "neon", target_vendor = "apple"))]
static NEON_F64: CostTable = CostTable {
    leaf: &[
        (9, 6.78),
        (10, 6.41),
        (11, 9.01),
        (12, 7.18),
        (13, 10.99),
        (14, 8.97),
        (15, 7.99),
        (16, 9.72),
        (17, 18.85),
        (18, 19.66),
        (19, 28.58),
        (20, 12.16),
        (21, 25.85),
        (23, 56.31),
        (24, 28.23),
        (25, 23.81),
        (27, 25.84),
        (28, 28.43),
        (29, 89.86),
        (30, 28.20),
        (31, 91.58),
        (32, 29.11),
        (35, 41.47),
        (36, 35.28),
        (37, 99.40),
        (40, 45.05),
        (41, 123.46),
        (42, 46.59),
        (48, 48.99),
        (49, 62.14),
        (54, 63.13),
        (64, 74.58),
        (72, 97.87),
        (81, 119.30),
        (96, 116.76),
        (100, 132.65),
        (121, 196.83),
        (125, 218.25),
        (128, 192.33),
        (144, 190.68),
        (169, 322.32),
        (192, 300.23),
        (216, 339.00),
        (243, 494.92),
        (256, 472.66),
        (512, 1206.78),
        (1024, 2595.98),
    ],
    stage: [
        0.387, 0.496, 0.516, 0.693, 0.633, 0.840, 0.787, 0.918, 0.855, 1.058, 0.836, 1.212,
    ],
    stage16: 1.111,
    aliased_stage: 1.926,
    aliased_stage16: 3.437,
    alias_period: 1024,
    fused_saving: 0.018,
    keep_rules: &[400, 20480],
    pinned: &[
        (70, 7),
        (110, 11),
        (112, 7),
        (156, 13),
        (324, 6),
        (384, 12),
        (648, 3),
        (729, 3),
        (768, 8),
        (864, 4),
    ],
};

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
static AVX2_F32: CostTable = CostTable {
    leaf: &[
        (9, 13.33),
        (10, 12.81),
        (11, 16.96),
        (12, 9.14),
        (13, 28.48),
        (14, 17.31),
        (15, 18.71),
        (16, 7.73),
        (17, 30.08),
        (18, 22.22),
        (19, 35.09),
        (20, 15.23),
        (21, 23.18),
        (23, 48.63),
        (24, 17.81),
        (25, 27.33),
        (27, 26.50),
        (28, 18.83),
        (29, 83.09),
        (30, 26.70),
        (31, 94.35),
        (32, 17.55),
        (35, 33.47),
        (36, 23.75),
        (37, 105.14),
        (40, 28.22),
        (41, 125.09),
        (42, 32.09),
        (48, 33.83),
        (49, 46.68),
        (54, 48.86),
        (64, 39.77),
        (72, 41.33),
        (81, 78.56),
        (96, 56.16),
        (100, 70.15),
        (121, 131.46),
        (125, 133.30),
        (128, 81.47),
        (144, 78.19),
        (169, 219.91),
        (192, 110.44),
        (216, 149.42),
        (243, 265.12),
        (256, 174.78),
        (512, 375.81),
        (1024, 862.90),
    ],
    stage: [
        0.250, 0.299, 0.239, 0.329, 0.275, 0.403, 0.311, 0.393, 0.368, 0.604, 0.337, 0.746,
    ],
    stage16: f32::INFINITY,
    aliased_stage: 0.474,
    aliased_stage16: 0.000,
    alias_period: 512,
    fused_saving: -0.003,
    keep_rules: &[60, 340, 380, 460, 820, 1280, 1312],
    pinned: &[
        (50, 5),
        (110, 10),
        (240, 5),
        (320, 5),
        (336, 7),
        (480, 10),
        (486, 2),
        (729, 3),
        (972, 4),
        (1296, 6),
    ],
};

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
static AVX2_F64: CostTable = CostTable {
    leaf: &[
        (9, 11.75),
        (10, 8.91),
        (11, 20.07),
        (12, 10.02),
        (13, 22.77),
        (14, 13.00),
        (15, 20.17),
        (16, 11.21),
        (17, 33.13),
        (18, 17.30),
        (19, 38.93),
        (20, 20.87),
        (21, 29.21),
        (23, 97.25),
        (24, 23.76),
        (25, 35.48),
        (27, 41.69),
        (28, 29.84),
        (29, 104.86),
        (30, 31.36),
        (31, 127.42),
        (32, 32.51),
        (35, 44.76),
        (36, 29.23),
        (37, 110.65),
        (40, 46.92),
        (41, 149.83),
        (42, 47.00),
        (48, 47.01),
        (49, 76.15),
        (54, 50.44),
        (64, 66.95),
        (72, 84.44),
        (81, 109.22),
        (96, 95.27),
        (100, 106.58),
        (121, 228.37),
        (125, 204.69),
        (128, 140.62),
        (144, 137.48),
        (169, 499.94),
        (192, 220.80),
        (216, 240.18),
        (243, 402.44),
        (256, 322.45),
        (512, 749.58),
        (1024, 1907.55),
    ],
    stage: [
        0.347, 0.464, 0.464, 0.595, 0.514, 0.789, 0.644, 0.743, 0.717, 1.067, 0.690, 1.333,
    ],
    stage16: f32::INFINITY,
    aliased_stage: 0.722,
    aliased_stage16: 0.000,
    alias_period: 256,
    fused_saving: -0.154,
    keep_rules: &[
        90, 99, 110, 126, 130, 147, 378, 380, 580, 650, 676, 928, 1392, 1536, 1984, 2704, 2900,
        3510,
    ],
    pinned: &[
        (60, 6),
        (70, 7),
        (84, 7),
        (120, 10),
        (135, 5),
        (196, 4),
        (245, 5),
        (250, 10),
        (320, 10),
        (384, 2),
        (432, 2),
        (2048, 4),
    ],
};

#[cfg(all(
    target_arch = "aarch64",
    feature = "neon",
    feature = "fcma",
    target_vendor = "apple"
))]
static NEON_FCMA_F32: CostTable = CostTable {
    leaf: &[
        (9, 5.91),
        (10, 5.87),
        (11, 7.09),
        (12, 6.59),
        (13, 8.78),
        (14, 8.24),
        (15, 9.60),
        (16, 7.47),
        (17, 12.78),
        (18, 9.56),
        (19, 16.07),
        (20, 11.22),
        (21, 14.56),
        (23, 33.94),
        (24, 13.73),
        (25, 17.33),
        (27, 18.25),
        (28, 15.92),
        (29, 56.76),
        (30, 17.59),
        (31, 58.89),
        (32, 16.07),
        (35, 25.16),
        (36, 18.49),
        (37, 60.65),
        (40, 22.62),
        (41, 64.75),
        (42, 25.65),
        (48, 23.90),
        (49, 36.96),
        (54, 28.13),
        (64, 34.83),
        (72, 44.34),
        (81, 57.30),
        (96, 54.43),
        (100, 69.58),
        (121, 117.08),
        (125, 112.05),
        (128, 81.02),
        (144, 89.19),
        (169, 178.39),
        (192, 129.42),
        (216, 136.26),
        (243, 231.16),
        (256, 188.52),
        (512, 444.59),
        (1024, 1279.15),
        (2048, 2516.85),
    ],
    stage: [
        0.182, 0.175, 0.146, 0.236, 0.194, 0.286, 0.221, 0.270, 0.282, 0.377, 0.241, 0.441,
    ],
    stage16: 0.304,
    aliased_stage: 1.221,
    aliased_stage16: 2.020,
    alias_period: 2048,
    fused_saving: -0.021,
    keep_rules: &[90, 288, 432, 992, 3072],
    pinned: &[
        (45, 5),
        (63, 7),
        (75, 5),
        (90, 9),
        (110, 11),
        (112, 7),
        (126, 7),
        (130, 13),
        (160, 5),
        (168, 6),
        (200, 2),
        (240, 12),
        (252, 9),
        (280, 8),
        (288, 4),
        (320, 10),
        (480, 12),
        (640, 16),
        (768, 6),
        (960, 5),
        (1152, 8),
        (1536, 12),
    ],
};

#[cfg(all(
    target_arch = "aarch64",
    feature = "neon",
    feature = "fcma",
    target_vendor = "apple"
))]
static NEON_FCMA_F64: CostTable = CostTable {
    leaf: &[
        (9, 5.43),
        (10, 6.17),
        (11, 8.88),
        (12, 6.24),
        (13, 11.59),
        (14, 9.53),
        (15, 9.81),
        (16, 9.72),
        (17, 18.47),
        (18, 11.74),
        (19, 23.10),
        (20, 13.10),
        (21, 17.59),
        (23, 33.72),
        (24, 16.49),
        (25, 20.18),
        (27, 22.40),
        (28, 23.43),
        (29, 77.32),
        (30, 25.39),
        (31, 80.77),
        (32, 22.83),
        (35, 34.87),
        (36, 27.13),
        (37, 79.54),
        (40, 37.68),
        (41, 106.10),
        (42, 39.61),
        (48, 40.20),
        (49, 54.37),
        (54, 49.16),
        (64, 55.68),
        (72, 71.54),
        (81, 89.51),
        (96, 92.88),
        (100, 110.11),
        (121, 189.13),
        (125, 173.09),
        (128, 136.86),
        (144, 149.48),
        (169, 287.70),
        (192, 231.56),
        (216, 268.89),
        (243, 374.43),
        (256, 381.48),
        (512, 921.15),
        (1024, 1847.81),
    ],
    stage: [
        0.373, 0.398, 0.399, 0.544, 0.481, 0.678, 0.576, 0.665, 0.694, 0.880, 0.625, 1.034,
    ],
    stage16: 0.783,
    aliased_stage: 2.224,
    aliased_stage16: 3.804,
    alias_period: 1024,
    fused_saving: 0.049,
    keep_rules: &[147, 180, 480, 492, 1089, 7424, 30000],
    pinned: &[
        (63, 7),
        (84, 7),
        (108, 12),
        (112, 7),
        (117, 13),
        (126, 7),
        (162, 9),
        (168, 7),
        (176, 16),
        (180, 10),
        (189, 7),
        (196, 7),
        (270, 10),
        (288, 8),
        (324, 9),
        (384, 4),
        (768, 6),
        (864, 4),
        (1152, 9),
        (1296, 16),
        (2048, 2),
    ],
};

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
static AVX512VL_F32: CostTable = CostTable {
    leaf: &[
        (9, 13.27),
        (10, 13.20),
        (11, 17.21),
        (12, 11.18),
        (13, 34.05),
        (14, 17.90),
        (15, 19.08),
        (16, 10.37),
        (17, 33.55),
        (18, 22.39),
        (19, 40.90),
        (20, 18.60),
        (21, 25.88),
        (23, 56.92),
        (24, 21.95),
        (25, 32.02),
        (27, 29.54),
        (28, 22.57),
        (29, 98.21),
        (30, 31.02),
        (31, 116.14),
        (32, 20.16),
        (35, 38.29),
        (36, 26.30),
        (37, 118.70),
        (40, 59.84),
        (41, 211.40),
        (42, 38.83),
        (48, 29.30),
        (49, 52.91),
        (54, 52.74),
        (64, 43.82),
        (72, 51.47),
        (81, 93.17),
        (96, 70.99),
        (100, 91.72),
        (121, 163.81),
        (125, 181.18),
        (128, 105.08),
        (144, 97.42),
        (169, 305.72),
        (192, 147.35),
        (216, 200.18),
        (243, 349.03),
        (256, 237.52),
        (512, 523.32),
        (1024, 1340.78),
        (2048, 3697.64),
    ],
    stage: [
        0.353, 0.439, 0.353, 0.481, 0.394, 0.590, 0.452, 0.519, 0.523, 0.765, 0.458, 0.894,
    ],
    stage16: 0.557,
    aliased_stage: 0.345,
    aliased_stage16: 0.517,
    alias_period: 512,
    fused_saving: -0.065,
    keep_rules: &[380, 460, 5408],
    pinned: &[(45, 5), (60, 5), (75, 5)],
};

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
static AVX512VL_F64: CostTable = CostTable {
    leaf: &[
        (9, 13.52),
        (10, 11.86),
        (11, 17.60),
        (12, 13.12),
        (13, 23.22),
        (14, 15.42),
        (15, 22.32),
        (16, 12.49),
        (17, 39.56),
        (18, 19.08),
        (19, 46.13),
        (20, 23.09),
        (21, 30.77),
        (23, 104.23),
        (24, 26.41),
        (25, 39.47),
        (27, 39.30),
        (28, 34.03),
        (29, 127.53),
        (30, 33.77),
        (31, 144.79),
        (32, 32.51),
        (35, 57.70),
        (36, 37.16),
        (37, 152.95),
        (40, 53.99),
        (41, 186.46),
        (42, 59.20),
        (48, 51.17),
        (49, 87.52),
        (54, 70.17),
        (64, 85.21),
        (72, 110.80),
        (81, 133.98),
        (96, 137.42),
        (100, 147.81),
        (121, 348.50),
        (125, 347.75),
        (128, 211.46),
        (144, 203.82),
        (169, 483.75),
        (192, 327.44),
        (216, 393.20),
        (243, 574.36),
        (256, 488.22),
        (512, 1129.87),
        (1024, 2804.50),
        (2048, 8187.25),
    ],
    stage: [
        0.548, 0.727, 0.724, 0.935, 0.815, 1.160, 0.939, 1.052, 1.024, 1.533, 1.034, 1.866,
    ],
    stage16: 1.244,
    aliased_stage: 0.692,
    aliased_stage16: 1.079,
    alias_period: 256,
    fused_saving: -0.145,
    keep_rules: &[
        45, 75, 156, 648, 770, 816, 2925, 3872, 5632, 5929, 7700, 7744, 28125, 37500, 54432, 57624,
        72000, 98784, 109375,
    ],
    pinned: &[
        (56, 4),
        (60, 6),
        (112, 7),
        (126, 7),
        (224, 7),
        (300, 3),
        (432, 3),
        (1536, 12),
        (1944, 8),
        (3072, 6),
    ],
};

#[cfg(all(
    target_arch = "aarch64",
    feature = "neon",
    not(target_vendor = "apple")
))]
static NEON_V2_F32: CostTable = CostTable {
    leaf: &[
        (9, 12.34),
        (10, 10.48),
        (11, 12.15),
        (12, 12.83),
        (13, 15.76),
        (14, 14.70),
        (15, 20.19),
        (16, 13.58),
        (17, 22.93),
        (18, 19.13),
        (19, 28.16),
        (20, 20.54),
        (21, 26.74),
        (23, 63.38),
        (24, 26.31),
        (25, 31.07),
        (27, 36.64),
        (28, 28.49),
        (29, 90.13),
        (30, 32.53),
        (31, 106.53),
        (32, 27.82),
        (35, 44.88),
        (36, 34.37),
        (37, 112.86),
        (40, 46.36),
        (41, 140.48),
        (42, 47.72),
        (48, 45.17),
        (49, 69.29),
        (54, 67.45),
        (64, 70.31),
        (72, 104.78),
        (81, 141.26),
        (96, 121.11),
        (100, 134.59),
        (121, 224.79),
        (125, 243.23),
        (128, 170.69),
        (144, 184.85),
        (169, 340.96),
        (192, 264.66),
        (216, 317.38),
        (243, 536.70),
        (256, 360.15),
        (512, 788.28),
        (1024, 2255.59),
        (2048, 5172.22),
    ],
    stage: [
        0.368, 0.457, 0.408, 0.551, 0.514, 0.653, 0.589, 0.761, 0.619, 0.733, 0.573, 0.874,
    ],
    stage16: 0.648,
    aliased_stage: 0.204,
    aliased_stage16: 0.415,
    alias_period: 512,
    fused_saving: -0.076,
    keep_rules: &[136, 147, 384],
    pinned: &[(288, 3), (320, 16), (576, 4), (1280, 5)],
};

#[cfg(all(
    target_arch = "aarch64",
    feature = "neon",
    not(target_vendor = "apple")
))]
static NEON_V2_F64: CostTable = CostTable {
    leaf: &[
        (9, 11.60),
        (10, 10.43),
        (11, 13.93),
        (12, 11.57),
        (13, 19.40),
        (14, 14.98),
        (15, 17.13),
        (16, 16.35),
        (17, 31.59),
        (18, 21.47),
        (19, 39.22),
        (20, 20.97),
        (21, 36.24),
        (23, 57.04),
        (24, 39.70),
        (25, 44.42),
        (27, 48.97),
        (28, 47.19),
        (29, 140.60),
        (30, 58.45),
        (31, 164.15),
        (32, 43.56),
        (35, 77.56),
        (36, 63.78),
        (37, 173.03),
        (40, 82.87),
        (41, 209.12),
        (42, 88.56),
        (48, 79.31),
        (49, 113.76),
        (54, 124.70),
        (64, 119.96),
        (72, 174.10),
        (81, 224.69),
        (96, 205.25),
        (100, 216.76),
        (121, 343.50),
        (125, 364.02),
        (128, 294.93),
        (144, 304.83),
        (169, 521.50),
        (192, 438.03),
        (216, 539.39),
        (243, 842.05),
        (256, 609.93),
        (512, 1759.17),
        (1024, 4384.16),
    ],
    stage: [
        0.709, 1.009, 0.942, 1.268, 1.196, 1.482, 1.364, 1.701, 1.460, 1.646, 1.305, 1.998,
    ],
    stage16: 1.532,
    aliased_stage: 0.288,
    aliased_stage16: 0.530,
    alias_period: 256,
    fused_saving: -0.024,
    keep_rules: &[120, 550, 580, 975, 1764, 6050],
    pinned: &[
        (63, 7),
        (99, 9),
        (147, 3),
        (176, 16),
        (294, 7),
        (1152, 6),
        (1536, 12),
    ],
};

#[cfg(all(
    target_arch = "aarch64",
    feature = "neon",
    feature = "fcma",
    not(target_vendor = "apple")
))]
static NEON_V2_FCMA_F32: CostTable = CostTable {
    leaf: &[
        (9, 11.40),
        (10, 9.78),
        (11, 12.28),
        (12, 11.67),
        (13, 14.45),
        (14, 14.15),
        (15, 18.00),
        (16, 12.08),
        (17, 21.76),
        (18, 16.12),
        (19, 27.19),
        (20, 18.08),
        (21, 24.41),
        (23, 57.21),
        (24, 22.42),
        (25, 27.16),
        (27, 31.37),
        (28, 25.93),
        (29, 97.02),
        (30, 27.66),
        (31, 102.71),
        (32, 26.14),
        (35, 39.79),
        (36, 28.02),
        (37, 110.75),
        (40, 39.58),
        (41, 132.58),
        (42, 45.28),
        (48, 37.61),
        (49, 61.48),
        (54, 59.43),
        (64, 56.27),
        (72, 80.45),
        (81, 113.35),
        (96, 94.54),
        (100, 108.87),
        (121, 192.28),
        (125, 189.98),
        (128, 135.02),
        (144, 142.21),
        (169, 277.61),
        (192, 205.33),
        (216, 246.70),
        (243, 415.21),
        (256, 298.30),
        (512, 653.52),
        (1024, 1756.82),
        (2048, 5676.89),
    ],
    stage: [
        0.454, 0.465, 0.406, 0.548, 0.523, 0.647, 0.516, 0.668, 0.611, 0.752, 0.560, 0.851,
    ],
    stage16: 0.607,
    aliased_stage: 0.178,
    aliased_stage16: 0.384,
    alias_period: 512,
    fused_saving: 0.021,
    keep_rules: &[74, 147, 148, 296, 340, 384, 400, 816, 3528, 5929],
    pinned: &[
        (56, 4),
        (90, 5),
        (160, 4),
        (162, 3),
        (168, 12),
        (280, 8),
        (320, 8),
        (360, 12),
        (864, 4),
        (1280, 5),
    ],
};

#[cfg(all(
    target_arch = "aarch64",
    feature = "neon",
    feature = "fcma",
    not(target_vendor = "apple")
))]
static NEON_V2_FCMA_F64: CostTable = CostTable {
    leaf: &[
        (9, 10.59),
        (10, 10.57),
        (11, 13.43),
        (12, 11.56),
        (13, 18.47),
        (14, 15.15),
        (15, 14.64),
        (16, 15.21),
        (17, 29.64),
        (18, 19.28),
        (19, 37.85),
        (20, 18.89),
        (21, 31.87),
        (23, 55.73),
        (24, 35.76),
        (25, 37.00),
        (27, 40.62),
        (28, 40.89),
        (29, 138.22),
        (30, 46.16),
        (31, 142.40),
        (32, 37.53),
        (35, 62.53),
        (36, 49.28),
        (37, 149.60),
        (40, 67.58),
        (41, 191.09),
        (42, 70.60),
        (48, 74.80),
        (49, 95.14),
        (54, 98.08),
        (64, 178.67),
        (72, 138.04),
        (81, 168.48),
        (96, 160.24),
        (100, 176.03),
        (121, 287.35),
        (125, 304.55),
        (128, 243.06),
        (144, 251.93),
        (169, 507.94),
        (192, 365.72),
        (216, 448.43),
        (243, 673.53),
        (256, 560.65),
        (512, 1515.34),
        (1024, 3816.35),
    ],
    stage: [
        0.745, 0.860, 0.817, 1.077, 0.992, 1.258, 1.089, 1.355, 1.253, 1.526, 1.148, 1.712,
    ],
    stage16: 1.304,
    aliased_stage: 0.306,
    aliased_stage16: 0.639,
    alias_period: 256,
    fused_saving: 0.026,
    keep_rules: &[
        63, 400, 572, 616, 624, 1029, 1088, 1155, 1188, 1859, 2100, 2187, 3500, 3528, 3645, 3780,
        4032, 6300, 6776,
    ],
    pinned: &[(60, 5), (108, 3), (208, 16), (324, 9), (336, 8), (384, 2)],
};

fn cost_table<T: 'static>() -> Option<&'static CostTable> {
    let single = TypeId::of::<T>() == TypeId::of::<f32>();
    if !single && TypeId::of::<T>() != TypeId::of::<f64>() {
        return None;
    }
    #[cfg(all(target_arch = "aarch64", feature = "neon"))]
    {
        // Apple cores have 16 KiB pages and much larger caches than the
        // rest, so they get tables of their own.
        #[cfg(target_vendor = "apple")]
        {
            #[cfg(feature = "fcma")]
            if std::arch::is_aarch64_feature_detected!("fcma") {
                return Some(if single {
                    &NEON_FCMA_F32
                } else {
                    &NEON_FCMA_F64
                });
            }
            Some(if single { &NEON_F32 } else { &NEON_F64 })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            #[cfg(feature = "fcma")]
            if std::arch::is_aarch64_feature_detected!("fcma") {
                return Some(if single {
                    &NEON_V2_FCMA_F32
                } else {
                    &NEON_V2_FCMA_F64
                });
            }
            Some(if single { &NEON_V2_F32 } else { &NEON_V2_F64 })
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        use crate::util::{has_valid_avx, has_valid_avx512vl};
        if !has_valid_avx() {
            return None;
        }
        // The AVX-512VL kernels are the AVX2 ones with 32 registers, timed on their own.
        Some(match (has_valid_avx512vl(), single) {
            (true, true) => &AVX512VL_F32,
            (true, false) => &AVX512VL_F64,
            (false, true) => &AVX2_F32,
            (false, false) => &AVX2_F64,
        })
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", feature = "neon"),
        all(target_arch = "x86_64", feature = "avx")
    )))]
    {
        let _ = single;
        None
    }
}

thread_local! {
    /// Number of enclosing plans on this thread that must keep the rule-based planner.
    static RULES_ONLY: Cell<u32> = const { Cell::new(0) };
}

/// While alive, [`plan_by_cost`] declines on this thread, so a length on a
/// `keep_rules` list gets the rule-based plan for its sub-plans as well. The
/// lists were measured against exactly that plan.
pub(crate) struct RuleScope;

impl Drop for RuleScope {
    fn drop(&mut self) {
        RULES_ONLY.with(|x| x.set(x.get() - 1));
    }
}

/// Starts a [`RuleScope`] if `n` is on this backend's `keep_rules` list.
pub(crate) fn rule_scope<T: 'static>(n: usize) -> Option<RuleScope> {
    let table = cost_table::<T>()?;
    let key = u32::try_from(n).ok()?;
    table.keep_rules.binary_search(&key).ok()?;
    RULES_ONLY.with(|x| x.set(x.get() + 1));
    Some(RuleScope)
}

/// Builds the cheapest estimated chain of column stages over a codelet for `n`,
/// or `None` when no table covers this backend or no such chain exists.
pub(crate) fn plan_by_cost<T: FftSample>(
    n: usize,
    direction: FftDirection,
) -> Result<Option<Arc<dyn FftExecutor<T> + Send + Sync>>, ZaftError>
where
    f64: AsPrimitive<T>,
{
    if n > MAX_ESTIMATED_LENGTH || RULES_ONLY.with(Cell::get) > 0 {
        return Ok(None);
    }
    let Some(table) = cost_table::<T>() else {
        return Ok(None);
    };
    let mut memo = HashMap::new();
    let (cost, mut radix) = table.estimate(n, &mut memo);
    if !cost.is_finite() || radix == 0 {
        return Ok(None);
    }
    let mut chain = Vec::new();
    let mut remainder = n;
    while radix != 0 {
        chain.push(radix);
        remainder /= radix;
        radix = table.estimate(remainder, &mut memo).1;
    }
    let Some(codelet) = Zaft::plan_butterfly::<T>(remainder, direction) else {
        return Ok(None);
    };
    let mut plan = codelet?;
    for &radix in chain.iter().rev() {
        let staged = match radix {
            2 => T::mixed_radix_butterfly2(plan),
            3 => T::mixed_radix_butterfly3(plan),
            4 => T::mixed_radix_butterfly4(plan),
            5 => T::mixed_radix_butterfly5(plan),
            6 => T::mixed_radix_butterfly6(plan),
            7 => T::mixed_radix_butterfly7(plan),
            8 => T::mixed_radix_butterfly8(plan),
            9 => T::mixed_radix_butterfly9(plan),
            10 => T::mixed_radix_butterfly10(plan),
            11 => T::mixed_radix_butterfly11(plan),
            12 => T::mixed_radix_butterfly12(plan),
            13 => T::mixed_radix_butterfly13(plan),
            _ => T::mixed_radix_butterfly16(plan),
        }?;
        match staged {
            Some(next) => plan = next,
            None => return Ok(None),
        }
    }
    plan = crate::fused_stages::FusedStages::fuse(plan)?;
    Ok(Some(plan))
}
