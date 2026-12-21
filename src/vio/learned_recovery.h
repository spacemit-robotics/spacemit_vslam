/**
 * @file learned_recovery.h
 * @brief Measure geometric support for recovered learned correspondences.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LEARNED_RECOVERY_H
#define LEARNED_RECOVERY_H
#include <cstddef>
#include <opencv2/core.hpp>
#include <vector>

namespace vio {
// Quality diagnostic only: no temporal validation or recovery authorization.
struct LearnedSupport {
    std::size_t inliers = 0, previous_cells = 0, current_cells = 0;
    double fraction = 0;
    bool count_pass = false, majority_pass = false, spatial_pass = false;

    bool HasSufficientSupport() const {
        return count_pass && majority_pass && spatial_pass;
    }
};

LearnedSupport AssessLearnedSupport(const std::vector<cv::Point2f>& previous,
    const std::vector<cv::Point2f>& current, cv::Size previous_size, cv::Size current_size,
    const std::vector<std::size_t>& inlier_indices);
}  // namespace vio

#endif  // LEARNED_RECOVERY_H
