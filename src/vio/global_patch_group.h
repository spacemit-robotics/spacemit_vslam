/**
 * @file global_patch_group.h
 * @brief Validate loop proposals with multiscale patch correlation.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef GLOBAL_PATCH_GROUP_H
#define GLOBAL_PATCH_GROUP_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "vio/patch_moments.h"

namespace vio {
struct GlobalPatchGroup {
    struct Level {
        std::array<std::uint8_t, 81> pixels{};
        std::int64_t variance = 0;  // 81^2 times population variance
        cv::Point2f phase;          // feature offset from integer template center
    };

    std::array<Level, 3> levels{};
};

namespace global_patch_detail {
// Also accept TrackingPyramid::levels(), which interleaves CV_16SC2 derivatives.
inline int LevelStride(const std::vector<cv::Mat>& pyramid) {
    const int stride = pyramid.size() >= 2 && pyramid[1].type() == CV_16SC2 ? 2 : 1;
    if (pyramid.size() <= static_cast<std::size_t>(2 * stride))
        return 0;
    for (int level = 0; level < 3; ++level) {
        const auto& im = pyramid[level * stride];
        if (im.dims != 2 || im.type() != CV_8UC1 || im.cols < 9 || im.rows < 9)
            return 0;
        if (level) {
            const auto& prev = pyramid[(level - 1) * stride];
            if (im.cols != (prev.cols - 1) / 2 + 1 || im.rows != (prev.rows - 1) / 2 + 1)
                return 0;
        }
    }
    return stride;
}

inline bool IsInImage(cv::Point2f pixel, const cv::Mat& im) {
    return pixel.x >= 0 && pixel.y >= 0 && static_cast<double>(pixel.x) < im.cols &&
        static_cast<double>(pixel.y) < im.rows;
}

constexpr std::int64_t kMinVariance = 81 * 81 * 4 * 4;  // intensity stddev >= 4
}  // namespace global_patch_detail

// Input/output positions use level-zero pixels. Never publish a partial group or match.
inline bool BuildGlobalPatchGroup(
    const std::vector<cv::Mat>& pyramid, cv::Point2f pixel, GlobalPatchGroup& out) {
    const int stride = global_patch_detail::LevelStride(pyramid);
    if (!stride || !global_patch_detail::IsInImage(pixel, pyramid[0]))
        return false;
    GlobalPatchGroup group;
    for (int level = 0; level < 3; ++level) {
        const auto& im = pyramid[level * stride];
        const auto level_pixel = pixel * (1.f / (1 << level));
        const cv::Point center(cvRound(level_pixel.x), cvRound(level_pixel.y));
        if (center.x < 4 || center.x >= im.cols - 4 || center.y < 4 || center.y >= im.rows - 4)
            return false;
        auto& patch = group.levels[level];
        patch.phase = level_pixel - cv::Point2f(center);
        for (int row = 0; row < 9; ++row)
            std::copy_n(im.ptr<std::uint8_t>(center.y - 4 + row) + center.x - 4, 9,
                patch.pixels.begin() + 9 * row);
        std::int64_t covariance;
        PatchMomentsScalar(
            patch.pixels.data(), 9, patch.pixels.data(), 9, 9, 9, 1, &covariance, &patch.variance);
        if (patch.variance < global_patch_detail::kMinVariance)
            return false;
    }
    out = group;
    return true;
}

// Search and acceptance valves for one patch match. The defaults reproduce the historical
// 12 / 2 / 0.75 / 0.05 behaviour bit for bit, so single-sequence contracts that assert the
// per-level search boundaries keep holding. Recall work is opt-in: a loop candidate may
// widen the coarse radius or lower the uniqueness gap, and PnP-RANSAC then decides.
struct PatchMatchConfig {
    // Radii are in each level's own pixels. The coarse radius covers the drift between the
    // prediction and the true position (12 coarse px = 48 input px); refinement only cleans up.
    int coarse_radius = 12, refinement_radius = 2;
    double minimum_ncc = 0.75;
    // Reject when a rival peak inside the same window comes within this gap of the best one.
    // This is the precision valve: it is the single strongest recall limiter on textured,
    // self-similar indoor scenes, where a 48 px window routinely contains a second peak.
    double uniqueness_gap = 0.05;
    // Plateau guard: an exact tie on an adjacent sample is never a unique measurement.
    double plateau_gap = 1e-6;
    // Keep the 3x3 exemption so a peak shared with its immediate neighbours is not a rival.
    bool adjacent_is_rival = false;
};

// Per-call rejection reasons, so a run can say which valve actually refused a match instead
// of only reporting that matching was poor.
struct PatchMatchStats {
    int attempts = 0, out_of_image = 0, low_variance = 0, low_ncc = 0, ambiguous = 0;
};

inline bool MatchGlobalPatchGroup(const GlobalPatchGroup& group,
    const std::vector<cv::Mat>& pyramid, cv::Point2f predicted, cv::Point2f& matched,
    const PatchMatchConfig& config = {}, PatchMatchStats* stats = nullptr) {
    if (stats)
        ++stats->attempts;
    const int stride = global_patch_detail::LevelStride(pyramid);
    if (!stride || !global_patch_detail::IsInImage(predicted, pyramid[0])) {
        if (stats)
            ++stats->out_of_image;
        return false;
    }
    // A wider coarse window must not silently truncate: the score buffer covers the largest
    // radius the backend is allowed to request.
    constexpr int kMaxSearchRadius = 20;
    const int coarse_radius = std::clamp(config.coarse_radius, 1, kMaxSearchRadius);
    const int refinement_radius = std::clamp(config.refinement_radius, 1, kMaxSearchRadius);
    constexpr int kMaxSpan = 2 * kMaxSearchRadius + 1;
    for (int level = 2; level >= 0; --level) {
        const auto& im = pyramid[level * stride];
        const auto& patch = group.levels[level];
        const int scale = 1 << level;
        const auto level_pixel = predicted * (1.f / scale) - patch.phase;
        if (patch.variance < global_patch_detail::kMinVariance ||
            !global_patch_detail::IsInImage(level_pixel, im)) {
            if (stats)
                ++(patch.variance < global_patch_detail::kMinVariance ? stats->low_variance
                                                                    : stats->out_of_image);
            return false;
        }
        const cv::Point center(cvRound(level_pixel.x), cvRound(level_pixel.y));
        const int radius = level == 2 ? coarse_radius : refinement_radius;
        const int left = std::max(4, center.x - radius), top = std::max(4, center.y - radius);
        const int right = std::min(im.cols - 5 - center.x, radius) + center.x;
        const int bottom = std::min(im.rows - 5 - center.y, radius) + center.y;
        if (left >= right || top >= bottom)
            return false;
        const int width = right - left + 1;
        std::array<double, kMaxSpan * kMaxSpan> scores;
        double best = -2.;
        cv::Point pos;
        for (int y = top; y <= bottom; ++y) {
            std::array<std::int64_t, kMaxSpan> cov, var;
            PatchMomentsScalar(patch.pixels.data(), 9, im.ptr<std::uint8_t>(y - 4) + left - 4,
                im.step[0], 9, 9, width, cov.data(), var.data());
            for (int x = left; x <= right; ++x) {
                const int i = x - left;
                const double score = var[i] < global_patch_detail::kMinVariance
                    ? -2.
                    : cov[i] / std::sqrt(static_cast<double>(patch.variance) * var[i]);
                scores[(y - top) * width + i] = score;
                if (score > best) {
                    best = score;
                    pos = {x, y};
                }
            }
        }
        if (best < config.minimum_ncc) {
            if (stats)
                ++stats->low_ncc;
            return false;
        }
        for (int y = top; y <= bottom; ++y)
            for (int x = left; x <= right; ++x) {
                if (x == pos.x && y == pos.y)
                    continue;
                // Adjacent samples can share a peak; reject exact plateaus even there.
                const double gap = best - scores[(y - top) * width + x - left];
                const bool neighbour = std::abs(x - pos.x) <= 1 && std::abs(y - pos.y) <= 1;
                const bool rival = !neighbour || config.adjacent_is_rival;
                if (gap < config.plateau_gap || (rival && gap < config.uniqueness_gap)) {
                    if (stats)
                        ++stats->ambiguous;
                    return false;
                }
            }
        predicted = (cv::Point2f(pos) + patch.phase) * static_cast<float>(scale);
    }
    matched = predicted;
    return true;
}
}  // namespace vio
#endif  // GLOBAL_PATCH_GROUP_H
