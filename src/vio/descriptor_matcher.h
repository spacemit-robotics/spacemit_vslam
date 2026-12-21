/**
 * @file descriptor_matcher.h
 * @brief Find mutual descriptor matches with a ratio test and optional BLAS acceleration.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef DESCRIPTOR_MATCHER_H
#define DESCRIPTOR_MATCHER_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace spacemit_vslam::localization {

// One verified correspondence between a stored view descriptor and a query
// descriptor. `distance` is the Euclidean descriptor distance, matching what the
// generic feature matcher reports for a float descriptor.
struct MatchedPair {
    std::uint32_t view_index = 0;
    std::uint32_t query_index = 0;
    float distance = 0.0F;
};

enum class MatcherBackend {
    // Vendor BLAS when it was compiled in, otherwise the reference loop.
    kAuto = 0,
    // Explicit GEMM path; unavailable builds fall back to the reference loop.
    kGemm = 1,
    // Plain pairwise loop, kept as the correctness oracle and as the portable path.
    kReference = 2,
};

// Matches every stored view descriptor against the query set.
//
// For each view descriptor the nearest query descriptor is kept when it passes the
// ratio test and is also the nearest view neighbour of that query descriptor. That is
// the same mutual-nearest contract the generic matcher enforces, expressed as two
// sweeps over one distance matrix.
//
// `query` is query_count x dimension and `view` is view_count x dimension, both row
// major and tightly packed. `scratch` is reused across calls so a search over many
// views does not pay an allocation per view.
std::vector<MatchedPair> MatchDescriptors(const float* query, std::size_t query_count,
    const float* view, std::size_t view_count, std::size_t dimension, float ratio,
    std::vector<float>& scratch, MatcherBackend backend = MatcherBackend::kAuto,
    float maximum_distance = -1.0F);

// Whether the build can use the BLAS path at all.
bool HasBlasMatcher();

}  // namespace spacemit_vslam::localization

#endif  // DESCRIPTOR_MATCHER_H
