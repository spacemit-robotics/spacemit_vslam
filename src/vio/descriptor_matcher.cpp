/**
 * @file descriptor_matcher.cpp
 * @brief Find mutual descriptor matches with a ratio test and optional BLAS acceleration.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/descriptor_matcher.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#if defined(SPACEMIT_VSLAM_HAVE_CBLAS)
#include <cblas.h>
#endif

namespace spacemit_vslam::localization {
namespace {

// Squared Euclidean distance stays within a small multiple of the representation
// error of the descriptors, so a negative result can only be cancellation noise.
float SquaredDistance(const float* first, const float* second, std::size_t dimension) {
    float sum = 0.0F;
    for (std::size_t index = 0; index < dimension; ++index) {
        const float difference = first[index] - second[index];
        sum += difference * difference;
    }
    return sum;
}

float SquaredNorm(const float* values, std::size_t dimension) {
    float sum = 0.0F;
    for (std::size_t index = 0; index < dimension; ++index)
        sum += values[index] * values[index];
    return sum;
}

// Everything below consumes a row-major squared-distance matrix of
// query_count x view_count, so the two backends differ only in how they fill it.
void FillReference(const float* query, std::size_t query_count, const float* view,
    std::size_t view_count, std::size_t dimension, float* squared) {
    for (std::size_t row = 0; row < query_count; ++row)
        for (std::size_t column = 0; column < view_count; ++column)
            squared[row * view_count + column] =
                SquaredDistance(query + row * dimension, view + column * dimension, dimension);
}

#if defined(SPACEMIT_VSLAM_HAVE_CBLAS)
// One product yields every query/view pair; the generic matcher instead redoes the
// same accumulation per pair, which is what makes a dense map miss its deadline.
void FillGemm(const float* query, std::size_t query_count, const float* view,
    std::size_t view_count, std::size_t dimension, float* squared, std::vector<float>& query_norms,
    std::vector<float>& view_norms) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(query_count),
        static_cast<int>(view_count), static_cast<int>(dimension), 1.0F, query,
        static_cast<int>(dimension), view, static_cast<int>(dimension), 0.0F, squared,
        static_cast<int>(view_count));
    query_norms.resize(query_count);
    view_norms.resize(view_count);
    for (std::size_t row = 0; row < query_count; ++row)
        query_norms[row] = SquaredNorm(query + row * dimension, dimension);
    for (std::size_t column = 0; column < view_count; ++column)
        view_norms[column] = SquaredNorm(view + column * dimension, dimension);
    // |q - v|^2 = |q|^2 + |v|^2 - 2 q.v
    for (std::size_t row = 0; row < query_count; ++row)
        for (std::size_t column = 0; column < view_count; ++column) {
            float& cell = squared[row * view_count + column];
            cell = std::max(0.0F, query_norms[row] + view_norms[column] - 2.0F * cell);
        }
}
#endif

}  // namespace

bool HasBlasMatcher() {
#if defined(SPACEMIT_VSLAM_HAVE_CBLAS)
    return true;
#else
    return false;
#endif
}

std::vector<MatchedPair> MatchDescriptors(const float* query, std::size_t query_count,
    const float* view, std::size_t view_count, std::size_t dimension, float ratio,
    std::vector<float>& scratch, MatcherBackend backend, float maximum_distance) {
    std::vector<MatchedPair> matches;
    // Two query descriptors are the minimum for a ratio test.
    if (query == nullptr || view == nullptr || query_count < 2 || view_count == 0 || dimension == 0)
        return matches;
    scratch.resize(query_count * view_count);
    float* squared = scratch.data();
    bool used_blas = false;
#if defined(SPACEMIT_VSLAM_HAVE_CBLAS)
    if (backend != MatcherBackend::kReference) {
        std::vector<float> query_norms, view_norms;
        FillGemm(query, query_count, view, view_count, dimension, squared, query_norms, view_norms);
        used_blas = true;
    }
#endif
    if (!used_blas)
        FillReference(query, query_count, view, view_count, dimension, squared);

    // Nearest and runner-up query descriptor for every stored view descriptor. The
    // ratio test runs on distances, so the squared ordering is enough: comparing
    // d0^2 < ratio^2 d1^2 is the same predicate without the square roots.
    const float squared_ratio = ratio * ratio;
    std::vector<std::uint32_t> column_best(view_count, 0), column_second(view_count, 0);
    std::vector<float> column_best_distance(view_count, 0.0F),
        column_second_distance(view_count, 0.0F);
    // Nearest stored view descriptor for every query descriptor, for the mutual check.
    std::vector<std::uint32_t> row_best(query_count, 0);
    std::vector<float> row_best_distance(query_count, 0.0F);
    for (std::size_t row = 0; row < query_count; ++row) {
        row_best_distance[row] = squared[row * view_count];
        for (std::size_t column = 1; column < view_count; ++column) {
            const float distance = squared[row * view_count + column];
            if (distance < row_best_distance[row]) {
                row_best_distance[row] = distance;
                row_best[row] = static_cast<std::uint32_t>(column);
            }
        }
    }
    for (std::size_t column = 0; column < view_count; ++column) {
        std::uint32_t best = 0, second = 0;
        float best_distance = squared[column];
        float second_distance = -1.0F;
        for (std::size_t row = 1; row < query_count; ++row) {
            const float distance = squared[row * view_count + column];
            if (distance < best_distance) {
                second_distance = best_distance;
                second = best;
                best_distance = distance;
                best = static_cast<std::uint32_t>(row);
            } else if (second_distance < 0.0F || distance < second_distance) {
                second_distance = distance;
                second = static_cast<std::uint32_t>(row);
            }
        }
        column_best[column] = best;
        column_second[column] = second;
        column_best_distance[column] = best_distance;
        column_second_distance[column] = second_distance;
    }
    matches.reserve(view_count);
    for (std::size_t column = 0; column < view_count; ++column) {
        if (column_second_distance[column] < 0.0F || column_second_distance[column] <= 0.0F)
            continue;
        if (!(column_best_distance[column] < squared_ratio * column_second_distance[column]))
            continue;
        // Mutual nearest: the winning query descriptor must also point back here.
        if (row_best[column_best[column]] != column)
            continue;
        // An absolute bound, disabled by a negative value. Verification against a
        // landmark pool needs it because the same physical point appears once per
        // contributing keyframe: the near-duplicate second neighbour defeats a ratio
        // test, so a distance bound is what separates real correspondences.
        if (maximum_distance >= 0.0F &&
            column_best_distance[column] > maximum_distance * maximum_distance)
            continue;
        MatchedPair pair;
        pair.view_index = static_cast<std::uint32_t>(column);
        pair.query_index = column_best[column];
        pair.distance = std::sqrt(column_best_distance[column]);
        matches.push_back(pair);
    }
    return matches;
}

}  // namespace spacemit_vslam::localization
