/**
 * @file learned_recovery.cpp
 * @brief Measure geometric support for recovered learned correspondences.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/learned_recovery.h"

#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace vio {
LearnedSupport AssessLearnedSupport(const std::vector<cv::Point2f>& previous,
    const std::vector<cv::Point2f>& current, cv::Size previous_size, cv::Size current_size,
    const std::vector<std::size_t>& inlier_indices) {
    if (previous.size() != current.size() || previous_size.width <= 0 ||
        previous_size.height <= 0 || current_size.width <= 0 || current_size.height <= 0)
        throw std::runtime_error("invalid learned support dimensions");
    auto cell = [](cv::Point2f point, cv::Size size) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0 || point.y < 0 ||
            point.x >= size.width || point.y >= size.height)
            throw std::runtime_error("invalid learned support pixel");
        return static_cast<int>(point.y * 3.0 / size.height) * 4 +
            static_cast<int>(point.x * 4.0 / size.width);
    };
    std::set<std::pair<float, float>> previous_unique, current_unique;
    for (std::size_t i = 0; i < previous.size(); ++i) {
        cell(previous[i], previous_size);
        cell(current[i], current_size);
        if (!previous_unique.emplace(previous[i].x, previous[i].y).second ||
            !current_unique.emplace(current[i].x, current[i].y).second)
            throw std::runtime_error("ambiguous learned support pixel correspondence");
    }
    std::set<std::size_t> unique;
    std::set<int> previous_cells, current_cells;
    for (auto index : inlier_indices) {
        if (index >= previous.size() || !unique.insert(index).second)
            throw std::runtime_error("invalid learned support inlier index");
        previous_cells.insert(cell(previous[index], previous_size));
        current_cells.insert(cell(current[index], current_size));
    }
    LearnedSupport result;
    result.inliers = unique.size();
    result.previous_cells = previous_cells.size();
    result.current_cells = current_cells.size();
    result.fraction =
        previous.empty() ? 0.0 : static_cast<double>(result.inliers) / previous.size();
    result.count_pass = result.inliers >= 12;
    result.majority_pass = result.inliers > previous.size() / 2;
    result.spatial_pass = result.previous_cells >= 6 && result.current_cells >= 6;
    return result;
}
}  // namespace vio
