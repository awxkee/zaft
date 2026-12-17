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
//! transposes once), with the codelet's cost at the bottom. A stage over a
//! transform that has outgrown the cache pays extra per element, more the
//! larger it is. The cheapest chain wins.
//!
//! The tables are nanoseconds fitted by least squares to timings on one
//! machine per backend: Apple M3 Pro and Neoverse V2 for NEON, each with and
//! without FCMA, AMD EPYC 7R13 for AVX2+FMA, Intel Xeon Platinum 8168 for
//! AVX-512VL. Codelet and stage costs come from one- and two-stage plans over
//! every codelet, the out-of-cache costs from chains of 131072 to 4 million
//! points. Only their ratios matter. Backends without a table keep the
//! rule-based planner.
use crate::err::ZaftError;
use crate::{FftDirection, FftSample, Zaft};
use num_traits::AsPrimitive;
use std::any::TypeId;
use std::cell::Cell;
use std::collections::HashMap;

/// Longest length planned from the estimates: the chains were checked against
/// the rule-based planner up to this length only.
const MAX_ESTIMATED_LENGTH: usize = 4_194_304;

/// Sizes a stage can have for [`CostTable::out_of_cache`]: 128 KiB and each
/// doubling of it, the last standing for everything larger.
const CACHE_TIERS: usize = 9;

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
    /// Extra cost per element of a stage over a transform of at least
    /// `cache_elements << i` elements. Its column pass reads rows that no
    /// longer sit in the cache together, which costs the same whatever the
    /// radix, so long transforms favour fewer and wider stages.
    out_of_cache: [f32; CACHE_TIERS],
    /// Elements in 128 KiB.
    cache_elements: usize,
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
        if n >= self.cache_elements {
            let tier = (n / self.cache_elements).ilog2() as usize;
            per_element += self.out_of_cache[tier.min(CACHE_TIERS - 1)];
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
        (9, 5.40),
        (10, 5.10),
        (11, 6.07),
        (12, 5.63),
        (13, 7.47),
        (14, 7.03),
        (15, 9.15),
        (16, 7.25),
        (17, 11.35),
        (18, 8.85),
        (19, 13.35),
        (20, 10.44),
        (21, 13.35),
        (23, 31.04),
        (24, 13.32),
        (25, 16.32),
        (27, 17.97),
        (28, 15.63),
        (29, 53.97),
        (30, 16.69),
        (31, 57.18),
        (32, 16.08),
        (35, 24.35),
        (36, 17.99),
        (37, 61.98),
        (40, 24.79),
        (41, 75.02),
        (42, 24.84),
        (48, 23.49),
        (49, 35.20),
        (54, 34.36),
        (64, 40.35),
        (72, 57.16),
        (81, 68.85),
        (96, 68.81),
        (100, 74.77),
        (121, 120.94),
        (125, 125.60),
        (128, 101.62),
        (144, 104.99),
        (169, 178.64),
        (192, 159.05),
        (216, 181.75),
        (243, 275.10),
        (256, 210.83),
        (512, 448.98),
        (1024, 1220.02),
        (2048, 2601.45),
    ],
    stage: [
        0.180, 0.188, 0.172, 0.254, 0.217, 0.310, 0.268, 0.323, 0.309, 0.385, 0.287, 0.455,
    ],
    stage16: 0.386,
    aliased_stage: 0.868,
    aliased_stage16: 1.471,
    alias_period: 2048,
    fused_saving: -0.014,
    out_of_cache: [
        0.029, 0.044, 0.044, 0.096, 0.096, 0.096, 0.327, 0.373, 0.373,
    ],
    cache_elements: 16384,
    keep_rules: &[195, 325, 196608, 393216, 786432, 1310720],
    pinned: &[(45, 5), (63, 7), (75, 5), (90, 9), (126, 9), (168, 12)],
};

#[cfg(all(target_arch = "aarch64", feature = "neon", target_vendor = "apple"))]
static NEON_F64: CostTable = CostTable {
    leaf: &[
        (9, 5.69),
        (10, 5.83),
        (11, 7.90),
        (12, 6.34),
        (13, 10.26),
        (14, 8.81),
        (15, 9.71),
        (16, 10.66),
        (17, 16.03),
        (18, 12.65),
        (19, 20.82),
        (20, 12.70),
        (21, 19.99),
        (23, 32.44),
        (24, 20.63),
        (25, 23.21),
        (27, 24.60),
        (28, 24.53),
        (29, 76.38),
        (30, 26.92),
        (31, 80.36),
        (32, 25.35),
        (35, 35.49),
        (36, 30.11),
        (37, 88.14),
        (40, 39.94),
        (41, 110.94),
        (42, 41.20),
        (48, 43.49),
        (49, 56.47),
        (54, 55.48),
        (64, 68.83),
        (72, 84.16),
        (81, 102.82),
        (96, 107.52),
        (100, 112.51),
        (121, 176.20),
        (125, 183.09),
        (128, 160.27),
        (144, 167.42),
        (169, 281.71),
        (192, 270.89),
        (216, 297.92),
        (243, 424.24),
        (256, 404.68),
        (512, 976.94),
        (1024, 2071.44),
    ],
    stage: [
        0.352, 0.406, 0.434, 0.583, 0.520, 0.697, 0.653, 0.787, 0.711, 0.879, 0.679, 1.020,
    ],
    stage16: 0.917,
    aliased_stage: 1.614,
    aliased_stage16: 2.919,
    alias_period: 1024,
    fused_saving: 0.003,
    out_of_cache: [
        0.039, 0.089, 0.089, 0.089, 0.221, 0.221, 0.586, 1.008, 1.008,
    ],
    cache_elements: 8192,
    keep_rules: &[20480, 256000, 1002375, 1310720, 1386000, 4032000],
    pinned: &[],
};

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
static AVX2_F32: CostTable = CostTable {
    leaf: &[
        (9, 13.13),
        (10, 12.62),
        (11, 17.06),
        (12, 8.71),
        (13, 28.11),
        (14, 17.29),
        (15, 17.66),
        (16, 8.43),
        (17, 30.07),
        (18, 23.33),
        (19, 35.04),
        (20, 15.16),
        (21, 23.84),
        (23, 48.31),
        (24, 18.70),
        (25, 27.96),
        (27, 26.98),
        (28, 18.85),
        (29, 82.56),
        (30, 34.31),
        (31, 91.42),
        (32, 17.48),
        (35, 34.11),
        (36, 22.63),
        (37, 90.25),
        (40, 27.12),
        (41, 108.48),
        (42, 33.93),
        (48, 26.33),
        (49, 48.36),
        (54, 45.67),
        (64, 37.19),
        (72, 46.76),
        (81, 78.25),
        (96, 55.79),
        (100, 74.32),
        (121, 133.63),
        (125, 132.37),
        (128, 79.31),
        (144, 78.76),
        (169, 216.37),
        (192, 115.86),
        (216, 156.06),
        (243, 273.53),
        (256, 179.55),
        (512, 398.10),
        (1024, 837.42),
    ],
    stage: [
        0.260, 0.312, 0.263, 0.354, 0.298, 0.423, 0.341, 0.415, 0.399, 0.562, 0.387, 0.694,
    ],
    stage16: f32::INFINITY,
    aliased_stage: 0.436,
    aliased_stage16: 0.000,
    alias_period: 512,
    fused_saving: 0.102,
    out_of_cache: [
        0.064, 0.115, 0.150, 0.203, 0.203, 0.327, 0.894, 1.261, 1.261,
    ],
    cache_elements: 16384,
    keep_rules: &[
        110, 150, 340, 360, 380, 460, 1820, 2730, 2744, 2900, 3100, 3700, 3780, 4100, 4116, 22680,
        40824,
    ],
    pinned: &[
        (99, 11),
        (112, 7),
        (160, 10),
        (240, 6),
        (294, 6),
        (320, 10),
        (336, 12),
        (360, 10),
        (384, 2),
        (486, 2),
        (729, 3),
        (1296, 6),
        (1728, 8),
        (2048, 8),
    ],
};

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
static AVX2_F64: CostTable = CostTable {
    leaf: &[
        (9, 11.92),
        (10, 9.27),
        (11, 16.88),
        (12, 10.33),
        (13, 19.59),
        (14, 13.49),
        (15, 23.78),
        (16, 11.51),
        (17, 32.25),
        (18, 16.20),
        (19, 38.12),
        (20, 20.29),
        (21, 26.72),
        (23, 95.40),
        (24, 22.70),
        (25, 32.31),
        (27, 36.34),
        (28, 30.55),
        (29, 101.18),
        (30, 31.35),
        (31, 123.91),
        (32, 27.48),
        (35, 47.75),
        (36, 34.07),
        (37, 107.32),
        (40, 43.27),
        (41, 145.04),
        (42, 47.38),
        (48, 41.78),
        (49, 71.30),
        (54, 53.66),
        (64, 68.64),
        (72, 81.42),
        (81, 107.28),
        (96, 98.09),
        (100, 108.02),
        (121, 217.08),
        (125, 205.24),
        (128, 139.32),
        (144, 145.97),
        (169, 430.53),
        (192, 223.13),
        (216, 258.68),
        (243, 424.42),
        (256, 338.22),
        (512, 764.96),
        (1024, 1827.95),
    ],
    stage: [
        0.442, 0.544, 0.539, 0.678, 0.599, 0.860, 0.710, 0.815, 0.770, 1.137, 0.760, 1.394,
    ],
    stage16: f32::INFINITY,
    aliased_stage: 0.764,
    aliased_stage16: 0.000,
    alias_period: 256,
    fused_saving: 0.130,
    out_of_cache: [
        0.000, 0.000, 0.113, 0.233, 0.398, 0.484, 1.394, 2.507, 3.028,
    ],
    cache_elements: 8192,
    keep_rules: &[
        120, 165, 195, 336, 338, 1144, 1155, 1215, 1372, 1536, 2535, 2695, 2860, 3380, 3549, 4056,
        4225, 4290, 4563, 5070, 5544, 5577, 5850, 5915, 6435, 6760, 6825, 7350, 7436, 7605, 7700,
        8190, 10290, 30030, 36288, 37632, 107163, 653184, 2370816,
    ],
    pinned: &[
        (45, 3),
        (60, 6),
        (90, 3),
        (108, 3),
        (180, 10),
        (196, 4),
        (250, 2),
        (280, 7),
        (320, 8),
        (384, 2),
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
        (9, 4.39),
        (10, 4.13),
        (11, 5.35),
        (12, 4.59),
        (13, 6.70),
        (14, 5.74),
        (15, 6.84),
        (16, 5.05),
        (17, 10.66),
        (18, 7.38),
        (19, 13.26),
        (20, 9.09),
        (21, 11.83),
        (23, 29.89),
        (24, 10.88),
        (25, 14.20),
        (27, 15.07),
        (28, 12.38),
        (29, 45.90),
        (30, 13.54),
        (31, 50.57),
        (32, 11.97),
        (35, 20.11),
        (36, 14.32),
        (37, 51.59),
        (40, 19.56),
        (41, 61.10),
        (42, 19.15),
        (48, 18.01),
        (49, 29.55),
        (54, 25.82),
        (64, 27.51),
        (72, 36.72),
        (81, 46.62),
        (96, 46.69),
        (100, 52.59),
        (121, 93.21),
        (125, 89.21),
        (128, 61.30),
        (144, 68.17),
        (169, 145.40),
        (192, 104.05),
        (216, 126.39),
        (243, 191.39),
        (256, 152.08),
        (512, 360.75),
        (1024, 1062.83),
        (2048, 2044.29),
    ],
    stage: [
        0.208, 0.202, 0.178, 0.255, 0.219, 0.302, 0.242, 0.288, 0.299, 0.380, 0.265, 0.433,
    ],
    stage16: 0.319,
    aliased_stage: 1.093,
    aliased_stage16: 1.879,
    alias_period: 2048,
    fused_saving: 0.031,
    out_of_cache: [
        0.029, 0.044, 0.044, 0.096, 0.096, 0.096, 0.327, 0.373, 0.373,
    ],
    cache_elements: 16384,
    keep_rules: &[325, 550, 2925, 3072, 3575, 256000, 393216, 786432, 1310720],
    pinned: &[
        (45, 5),
        (63, 7),
        (90, 9),
        (110, 11),
        (120, 12),
        (126, 9),
        (140, 10),
        (162, 9),
        (168, 12),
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
        (9, 5.26),
        (10, 6.01),
        (11, 8.05),
        (12, 6.11),
        (13, 10.33),
        (14, 9.26),
        (15, 9.20),
        (16, 9.24),
        (17, 16.71),
        (18, 11.31),
        (19, 20.95),
        (20, 12.36),
        (21, 16.69),
        (23, 32.83),
        (24, 16.98),
        (25, 20.17),
        (27, 19.38),
        (28, 20.21),
        (29, 65.09),
        (30, 22.37),
        (31, 71.08),
        (32, 19.55),
        (35, 30.33),
        (36, 24.28),
        (37, 70.56),
        (40, 31.99),
        (41, 91.74),
        (42, 34.12),
        (48, 34.26),
        (49, 44.82),
        (54, 41.65),
        (64, 49.25),
        (72, 62.51),
        (81, 74.42),
        (96, 78.15),
        (100, 96.53),
        (121, 157.41),
        (125, 151.45),
        (128, 120.51),
        (144, 132.88),
        (169, 256.41),
        (192, 203.62),
        (216, 230.45),
        (243, 340.27),
        (256, 316.11),
        (512, 749.56),
        (1024, 1565.06),
    ],
    stage: [
        0.299, 0.315, 0.321, 0.438, 0.390, 0.545, 0.460, 0.535, 0.554, 0.721, 0.499, 0.846,
    ],
    stage16: 0.631,
    aliased_stage: 1.798,
    aliased_stage16: 3.355,
    alias_period: 1024,
    fused_saving: 0.002,
    out_of_cache: [
        0.039, 0.089, 0.089, 0.089, 0.221, 0.221, 0.586, 1.008, 1.008,
    ],
    cache_elements: 8192,
    keep_rules: &[
        140, 160, 924, 196608, 393216, 1002375, 1134000, 1310720, 1386000, 3984288, 4032000,
    ],
    pinned: &[(60, 5), (63, 7), (84, 7), (108, 12), (126, 9), (4096, 16)],
};

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
static AVX512VL_F32: CostTable = CostTable {
    leaf: &[
        (9, 13.76),
        (10, 13.91),
        (11, 17.95),
        (12, 11.90),
        (13, 34.93),
        (14, 19.15),
        (15, 21.22),
        (16, 11.71),
        (17, 35.42),
        (18, 24.70),
        (19, 40.90),
        (20, 20.66),
        (21, 28.31),
        (23, 58.84),
        (24, 23.71),
        (25, 32.85),
        (27, 32.08),
        (28, 25.67),
        (29, 113.55),
        (30, 34.18),
        (31, 121.65),
        (32, 23.47),
        (35, 41.25),
        (36, 30.35),
        (37, 125.75),
        (40, 36.48),
        (41, 144.64),
        (42, 41.34),
        (48, 33.51),
        (49, 56.42),
        (54, 57.16),
        (64, 48.85),
        (72, 60.79),
        (81, 100.48),
        (96, 79.94),
        (100, 103.92),
        (121, 179.90),
        (125, 200.10),
        (128, 120.00),
        (144, 109.20),
        (169, 319.33),
        (192, 164.59),
        (216, 219.80),
        (243, 373.77),
        (256, 263.82),
        (512, 549.54),
        (1024, 1408.35),
        (2048, 3727.57),
    ],
    stage: [
        0.293, 0.380, 0.308, 0.438, 0.366, 0.550, 0.408, 0.487, 0.478, 0.775, 0.427, 0.984,
    ],
    stage16: 0.514,
    aliased_stage: 0.397,
    aliased_stage16: 0.553,
    alias_period: 512,
    fused_saving: -0.037,
    out_of_cache: [
        0.115, 0.301, 0.382, 0.671, 0.740, 1.066, 2.117, 3.665, 3.665,
    ],
    cache_elements: 16384,
    keep_rules: &[
        120, 150, 196, 290, 340, 370, 380, 460, 464, 592, 6435, 411600,
    ],
    pinned: &[
        (45, 5),
        (60, 5),
        (84, 3),
        (112, 7),
        (150, 6),
        (160, 10),
        (360, 10),
        (384, 2),
        (2304, 12),
    ],
};

#[cfg(all(target_arch = "x86_64", feature = "avx"))]
static AVX512VL_F64: CostTable = CostTable {
    leaf: &[
        (9, 15.31),
        (10, 12.81),
        (11, 19.09),
        (12, 13.65),
        (13, 23.79),
        (14, 16.59),
        (15, 23.93),
        (16, 14.11),
        (17, 41.40),
        (18, 20.19),
        (19, 47.57),
        (20, 24.54),
        (21, 32.38),
        (23, 105.86),
        (24, 28.15),
        (25, 41.15),
        (27, 40.92),
        (28, 36.00),
        (29, 144.05),
        (30, 35.30),
        (31, 166.17),
        (32, 34.10),
        (35, 59.27),
        (36, 40.46),
        (37, 167.81),
        (40, 59.27),
        (41, 196.85),
        (42, 61.97),
        (48, 57.63),
        (49, 89.08),
        (54, 77.71),
        (64, 99.44),
        (72, 119.43),
        (81, 144.91),
        (96, 146.13),
        (100, 155.97),
        (121, 303.40),
        (125, 297.68),
        (128, 222.76),
        (144, 220.08),
        (169, 488.25),
        (192, 331.31),
        (216, 394.73),
        (243, 603.82),
        (256, 536.89),
        (512, 1177.27),
        (1024, 2836.31),
        (2048, 8178.00),
    ],
    stage: [
        0.475, 0.678, 0.664, 0.865, 0.722, 1.109, 0.882, 0.976, 0.966, 1.535, 0.967, 1.826,
    ],
    stage16: 1.187,
    aliased_stage: 0.624,
    aliased_stage16: 1.043,
    alias_period: 256,
    fused_saving: -0.162,
    out_of_cache: [
        0.286, 0.574, 0.791, 0.828, 1.402, 1.746, 3.737, 7.390, 8.714,
    ],
    cache_elements: 8192,
    keep_rules: &[
        147, 160, 280, 290, 340, 380, 410, 550, 572, 580, 650, 676, 858, 1001, 1050, 1470, 1800,
        2310, 2880, 3500, 4800, 4860, 5500, 6000, 6500, 7056, 12500, 14400, 30030, 54432, 98784,
        132300, 2555904,
    ],
    pinned: &[
        (45, 5),
        (50, 5),
        (60, 5),
        (75, 5),
        (90, 5),
        (98, 7),
        (105, 5),
        (108, 6),
        (112, 7),
        (120, 10),
        (126, 9),
        (132, 12),
        (288, 2),
        (576, 6),
        (640, 5),
    ],
};

#[cfg(all(
    target_arch = "aarch64",
    feature = "neon",
    not(target_vendor = "apple")
))]
static NEON_V2_F32: CostTable = CostTable {
    leaf: &[
        (9, 12.22),
        (10, 10.65),
        (11, 12.06),
        (12, 12.71),
        (13, 15.41),
        (14, 14.59),
        (15, 20.13),
        (16, 13.47),
        (17, 22.72),
        (18, 19.39),
        (19, 27.64),
        (20, 20.99),
        (21, 26.74),
        (23, 63.22),
        (24, 26.22),
        (25, 30.98),
        (27, 36.73),
        (28, 28.42),
        (29, 93.12),
        (30, 32.61),
        (31, 105.44),
        (32, 27.85),
        (35, 46.05),
        (36, 35.07),
        (37, 112.73),
        (40, 45.68),
        (41, 138.30),
        (42, 47.73),
        (48, 44.65),
        (49, 68.90),
        (54, 67.02),
        (64, 69.06),
        (72, 104.13),
        (81, 141.87),
        (96, 121.91),
        (100, 135.15),
        (121, 221.81),
        (125, 241.68),
        (128, 169.90),
        (144, 186.91),
        (169, 341.10),
        (192, 267.22),
        (216, 317.05),
        (243, 539.15),
        (256, 365.59),
        (512, 794.30),
        (1024, 2212.76),
        (2048, 5137.43),
    ],
    stage: [
        0.369, 0.438, 0.405, 0.560, 0.531, 0.656, 0.590, 0.770, 0.622, 0.727, 0.574, 0.877,
    ],
    stage16: 0.660,
    aliased_stage: 0.201,
    aliased_stage16: 0.459,
    alias_period: 512,
    fused_saving: -0.061,
    out_of_cache: [
        0.191, 0.281, 0.335, 0.587, 0.648, 0.747, 0.793, 0.854, 0.854,
    ],
    cache_elements: 16384,
    keep_rules: &[
        147, 150, 246, 294, 296, 340, 464, 1573, 3150, 3528, 5145, 20580, 34020,
    ],
    pinned: &[(50, 5), (150, 6), (270, 10), (300, 3), (320, 16), (1280, 5)],
};

#[cfg(all(
    target_arch = "aarch64",
    feature = "neon",
    not(target_vendor = "apple")
))]
static NEON_V2_F64: CostTable = CostTable {
    leaf: &[
        (9, 11.28),
        (10, 11.00),
        (11, 14.06),
        (12, 11.50),
        (13, 19.08),
        (14, 14.43),
        (15, 16.18),
        (16, 15.97),
        (17, 31.90),
        (18, 21.81),
        (19, 38.90),
        (20, 20.51),
        (21, 35.44),
        (23, 57.05),
        (24, 39.83),
        (25, 43.19),
        (27, 48.74),
        (28, 47.09),
        (29, 140.59),
        (30, 58.27),
        (31, 164.83),
        (32, 43.49),
        (35, 76.70),
        (36, 62.74),
        (37, 171.60),
        (40, 80.84),
        (41, 207.24),
        (42, 87.97),
        (48, 78.77),
        (49, 112.81),
        (54, 123.76),
        (64, 118.06),
        (72, 173.22),
        (81, 223.91),
        (96, 204.41),
        (100, 213.98),
        (121, 338.54),
        (125, 364.75),
        (128, 290.26),
        (144, 305.98),
        (169, 535.52),
        (192, 437.16),
        (216, 539.28),
        (243, 841.19),
        (256, 611.18),
        (512, 1772.38),
        (1024, 4451.44),
    ],
    stage: [
        0.689, 1.000, 0.938, 1.291, 1.203, 1.497, 1.361, 1.737, 1.493, 1.670, 1.342, 2.014,
    ],
    stage16: 1.559,
    aliased_stage: 0.238,
    aliased_stage16: 0.504,
    alias_period: 256,
    fused_saving: -0.008,
    out_of_cache: [
        0.389, 0.753, 0.861, 0.929, 1.185, 1.379, 1.379, 1.379, 1.379,
    ],
    cache_elements: 8192,
    keep_rules: &[
        85, 525, 550, 1715, 3234, 3276, 4032, 5577, 5929, 6240, 6500, 481572, 2515968, 2981888,
        3612672,
    ],
    pinned: &[
        (63, 7),
        (110, 10),
        (336, 7),
        (384, 2),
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
        (9, 13.65),
        (10, 9.08),
        (11, 13.91),
        (12, 10.44),
        (13, 13.00),
        (14, 15.43),
        (15, 17.39),
        (16, 10.59),
        (17, 20.43),
        (18, 15.67),
        (19, 25.54),
        (20, 17.26),
        (21, 25.92),
        (23, 54.50),
        (24, 22.32),
        (25, 25.87),
        (27, 37.84),
        (28, 27.97),
        (29, 93.98),
        (30, 29.16),
        (31, 100.52),
        (32, 22.98),
        (35, 43.03),
        (36, 28.80),
        (37, 108.98),
        (40, 38.47),
        (41, 130.18),
        (42, 48.70),
        (48, 37.74),
        (49, 65.04),
        (54, 58.50),
        (64, 50.29),
        (72, 81.88),
        (81, 133.45),
        (96, 96.07),
        (100, 104.15),
        (121, 212.90),
        (125, 184.20),
        (128, 122.86),
        (144, 144.14),
        (169, 262.11),
        (192, 203.65),
        (216, 248.27),
        (243, 467.68),
        (256, 287.22),
        (512, 659.68),
        (1024, 1721.28),
        (2048, 3955.92),
    ],
    stage: [
        0.503, 0.471, 0.448, 0.737, 0.608, 0.764, 0.560, 0.720, 0.845, 0.809, 0.637, 0.856,
    ],
    stage16: 0.652,
    aliased_stage: 0.189,
    aliased_stage16: 0.431,
    alias_period: 512,
    fused_saving: 0.077,
    out_of_cache: [
        0.191, 0.281, 0.335, 0.587, 0.648, 0.747, 0.793, 0.854, 0.854,
    ],
    cache_elements: 16384,
    keep_rules: &[
        162, 380, 405, 484, 726, 770, 840, 858, 910, 960, 984, 1260, 1575, 1680, 1890, 1920, 1960,
        1980, 2156, 2240, 2340, 2662, 2744, 3087, 3185, 3234, 3300, 3528, 3600, 3640, 3645, 3773,
        3920, 4410, 5324, 5390, 5460, 5488, 5880, 6370, 7000, 7020, 7644, 7840, 7875, 8190, 9800,
        11025, 11760, 14175, 14700, 15435, 22050, 24000, 27440, 32805, 51030, 58800, 62720, 64827,
        96040, 102900, 108045, 324135, 382725, 411600, 481572, 771750, 806400, 891800, 905520,
    ],
    pinned: &[
        (50, 5),
        (56, 4),
        (70, 2),
        (80, 5),
        (126, 7),
        (135, 5),
        (140, 4),
        (160, 5),
        (168, 4),
        (180, 9),
        (196, 4),
        (200, 5),
        (280, 8),
        (320, 8),
        (640, 10),
        (648, 12),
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
        (9, 10.79),
        (10, 10.74),
        (11, 12.90),
        (12, 10.50),
        (13, 17.16),
        (14, 15.33),
        (15, 15.29),
        (16, 15.25),
        (17, 28.39),
        (18, 18.48),
        (19, 35.80),
        (20, 19.29),
        (21, 31.60),
        (23, 58.02),
        (24, 35.83),
        (25, 36.66),
        (27, 40.56),
        (28, 41.64),
        (29, 135.97),
        (30, 46.25),
        (31, 144.97),
        (32, 38.64),
        (35, 62.75),
        (36, 50.67),
        (37, 150.30),
        (40, 67.60),
        (41, 191.97),
        (42, 71.62),
        (48, 76.02),
        (49, 95.19),
        (54, 99.27),
        (64, 180.24),
        (72, 137.31),
        (81, 167.30),
        (96, 162.90),
        (100, 178.08),
        (121, 290.55),
        (125, 303.26),
        (128, 244.16),
        (144, 254.50),
        (169, 495.55),
        (192, 367.01),
        (216, 448.54),
        (243, 676.89),
        (256, 562.19),
        (512, 1501.28),
        (1024, 3675.72),
    ],
    stage: [
        0.736, 0.859, 0.811, 1.060, 0.984, 1.249, 1.063, 1.362, 1.221, 1.498, 1.141, 1.702,
    ],
    stage16: 1.292,
    aliased_stage: 0.335,
    aliased_stage16: 0.672,
    alias_period: 256,
    fused_saving: -0.002,
    out_of_cache: [
        0.389, 0.753, 0.861, 0.929, 1.185, 1.379, 1.379, 1.379, 1.379,
    ],
    cache_elements: 8192,
    keep_rules: &[
        286, 539, 572, 616, 648, 1170, 1248, 1320, 1560, 2145, 2400, 3432, 3640, 3675, 6864, 7392,
        7776, 9472, 891800, 3612672,
    ],
    pinned: &[
        (60, 6),
        (63, 7),
        (84, 7),
        (108, 9),
        (175, 5),
        (176, 16),
        (224, 7),
        (324, 9),
        (336, 7),
        (384, 2),
        (400, 16),
        (648, 12),
    ],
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

/// Whether a [`RuleScope`] is alive on this thread.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn in_rule_scope() -> bool {
    RULES_ONLY.with(Cell::get) > 0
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
) -> Result<Option<crate::fused_stages::Plan<T>>, ZaftError>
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
    let mut plan = crate::fused_stages::Plan::from(codelet?);
    for &radix in chain.iter().rev() {
        match Zaft::stage(radix, plan)? {
            Some(next) => plan = next,
            None => return Ok(None),
        }
    }
    Ok(Some(plan))
}
