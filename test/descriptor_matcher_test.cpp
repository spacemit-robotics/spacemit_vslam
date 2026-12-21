/**
 * @file descriptor_matcher_test.cpp
 * @brief Compare BLAS and reference descriptor match decisions.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "vio/descriptor_matcher.h"

namespace lc = spacemit_vslam::localization;

void Require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

// Compares the two backends through their observable output.
void CheckBackendsAgree(const std::vector<float>& query, std::size_t query_count,
    const std::vector<float>& view, std::size_t view_count, std::size_t dimension, float ratio) {
    std::vector<float> first_scratch, second_scratch;
    const auto reference = lc::MatchDescriptors(query.data(), query_count, view.data(), view_count,
        dimension, ratio, first_scratch, lc::MatcherBackend::kReference);
    const auto gemm = lc::MatchDescriptors(query.data(), query_count, view.data(), view_count,
        dimension, ratio, second_scratch, lc::MatcherBackend::kGemm);
    Require(reference.size() == gemm.size(), "backend match counts differ");
    for (std::size_t index = 0; index < reference.size(); ++index) {
        Require(
            reference[index].view_index == gemm[index].view_index, "backend view order differs");
        Require(
            reference[index].query_index == gemm[index].query_index, "backend query index differs");
        // The GEMM path reaches the same distance through norms, so allow the noise
        // that cancellation introduces and nothing more.
        const float tolerance = 1e-3F * std::max(1.0F, reference[index].distance);
        Require(std::abs(reference[index].distance - gemm[index].distance) <= tolerance,
            "backend distance differs");
    }
}

void CheckBackendAgreement() {
    std::mt19937 generator(20261126);
    std::normal_distribution<float> noise(0.0F, 1.0F);
    const std::size_t dimension = 32;
    // One planted correspondence per view with no two views sharing a source: any
    // repetition would make the nearest neighbour a tie, and a tie is decided by
    // rounding rather than by the matching contract.
    const std::size_t query_count = 24;
    std::vector<float> query(query_count * dimension);
    for (auto& value : query)
        value = noise(generator);
    std::vector<float> planted(query_count * dimension);
    for (std::size_t column = 0; column < query_count; ++column)
        for (std::size_t element = 0; element < dimension; ++element)
            planted[column * dimension + element] =
                query[column * dimension + element] + 0.05F * noise(generator);
    // Unrelated descriptors exercise the reject path: nothing should match them.
    std::vector<float> unrelated(query_count * dimension);
    for (auto& value : unrelated)
        value = 5.0F + 3.0F * noise(generator);
    for (const float ratio : {0.6F, 0.72F, 0.9F}) {
        CheckBackendsAgree(query, query_count, planted, query_count, dimension, ratio);
        CheckBackendsAgree(query, query_count, unrelated, query_count, dimension, ratio);
    }
    // More queries than views: each view still owns exactly one source.
    constexpr std::size_t kSampleStride = 3;
    const std::size_t wide_queries = query_count * kSampleStride;
    std::vector<float> wide(wide_queries * dimension);
    for (auto& value : wide)
        value = noise(generator);
    std::vector<float> subset(query_count * dimension);
    for (std::size_t column = 0; column < query_count; ++column)
        for (std::size_t element = 0; element < dimension; ++element)
            subset[column * dimension + element] =
                wide.at(column * kSampleStride * dimension + element) + 0.05F * noise(generator);
    CheckBackendsAgree(wide, wide_queries, subset, query_count, dimension, 0.72F);
}

void CheckMutualNearestContract() {
    std::mt19937 generator(7);
    std::normal_distribution<float> noise(0.0F, 1.0F);
    const std::size_t dimension = 16, query_count = 8, view_count = 12;
    std::vector<float> query(query_count * dimension), view(view_count * dimension);
    for (auto& value : query)
        value = noise(generator);
    for (auto& value : view)
        value = noise(generator);
    for (const auto backend : {lc::MatcherBackend::kReference, lc::MatcherBackend::kGemm}) {
        std::vector<float> scratch;
        const auto matches = lc::MatchDescriptors(
            query.data(), query_count, view.data(), view_count, dimension, 0.72F, scratch, backend);
        for (const auto& match : matches) {
            Require(match.view_index < view_count, "view index out of range");
            Require(match.query_index < query_count, "query index out of range");
            Require(match.distance > 0.0F, "distance must be positive");
            // No other view descriptor may claim this query descriptor more closely.
            const float* source = query.data() + match.query_index * dimension;
            float best = 0.0F;
            std::size_t best_column = 0;
            for (std::size_t column = 0; column < view_count; ++column) {
                float sum = 0.0F;
                for (std::size_t element = 0; element < dimension; ++element) {
                    const float difference = source[element] - view[column * dimension + element];
                    sum += difference * difference;
                }
                if (column == 0 || sum < best) {
                    best = sum;
                    best_column = column;
                }
            }
            Require(best_column == match.view_index, "matching pair is not mutual nearest");
        }
    }
}

void CheckDegenerateInputs() {
    std::vector<float> scratch;
    const std::vector<float> values(64, 1.0F);
    // Fewer than two query descriptors cannot support a ratio test.
    Require(lc::MatchDescriptors(values.data(), 1, values.data(), 8, 8, 0.72F, scratch).empty(),
        "single query descriptor must not match");
    Require(lc::MatchDescriptors(values.data(), 8, values.data(), 0, 8, 0.72F, scratch).empty(),
        "empty view must not match");
    Require(lc::MatchDescriptors(values.data(), 8, values.data(), 8, 0, 0.72F, scratch).empty(),
        "zero dimension must not match");
    // Identical descriptors leave the ratio test with nothing to discriminate on.
    Require(lc::MatchDescriptors(values.data(), 8, values.data(), 8, 8, 0.72F, scratch).empty(),
        "identical descriptors must not match without a strict ratio");
}

int main() {
    try {
        CheckBackendAgreement();
        CheckMutualNearestContract();
        CheckDegenerateInputs();
        std::cout << "Descriptor matcher backends agree, mutual-nearest holds, degenerate inputs "
                    "rejected PASS"
                << (lc::HasBlasMatcher() ? " (BLAS path compiled in)" : " (reference only)")
                << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
