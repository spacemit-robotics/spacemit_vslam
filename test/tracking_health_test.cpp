/**
 * @file tracking_health_test.cpp
 * @brief Exercise recovery deadlines, forced keyframes and VO fallback frame alignment.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <iostream>
#include <limits>
#include <stdexcept>

#include "vio/tracking_health.h"

namespace {
void Check(bool condition, const char* error) {
    if (!condition)
        throw std::runtime_error(error);
}

void CheckBudgets() {
    constexpr vio::TimeNs kSecond = 1'000'000'000;
    Check(!vio::KeyframeIntervalOverdue(4 * kSecond, 5 * kSecond),
        "keyframe overdue before its guard margin");
    Check(vio::KeyframeIntervalOverdue(4 * kSecond + 1, 5 * kSecond),
        "missed pending keyframe guard");
    Check(vio::KeyframeIntervalOverdue(std::numeric_limits<vio::TimeNs>::max(), 5 * kSecond),
        "pending interval overflow");
    Check(!vio::RebuildAfterEstimatorRejection("outlier", kSecond, 4 * kSecond),
        "short visual rejection changed the world frame");
    Check(vio::RebuildAfterEstimatorRejection("outlier", kSecond, 4 * kSecond + 1),
        "persistent rejection left the estimator stalled");
    Check(vio::RebuildAfterEstimatorRejection("IMU exceeds bounded budget", kSecond, kSecond),
        "an exhausted IMU budget requires immediate recovery");
    Check(vio::FrontendRetryAllowed(0) && vio::FrontendRetryAllowed(1) &&
            !vio::FrontendRetryAllowed(2) && vio::FrontendRetryAllowed(vio::kFrontendRetryStride),
        "frontend retry spacing changed");
}

void CheckFallbackFrame() {
    vio::PoseSample visual;
    visual.time_ns = 100;
    visual.position = {1, 2, 3};
    visual.orientation = Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX());
    vio::PoseSample fused = visual;
    fused.position = {-2, -1, 4};
    fused.orientation = Eigen::AngleAxisd(-0.75, Eigen::Vector3d::UnitY());
    const auto alignment = vio::VisualToWorldAlignment(fused, visual);
    const auto reference = vio::PoseIsometry(visual);
    visual.time_ns += 10;
    visual.position += Eigen::Vector3d(0.2, 0.1, -0.4);
    visual.orientation *= Eigen::Quaterniond(Eigen::AngleAxisd(0.05, Eigen::Vector3d::UnitZ()));
    const auto fallback = vio::AlignVisualFallbackPose(visual, alignment);
    const auto expected =
        vio::PoseIsometry(fused) * reference.inverse() * vio::PoseIsometry(visual);
    Check(fallback.time_ns == visual.time_ns && vio::PoseIsometry(fallback).isApprox(expected),
        "VO fallback did not preserve the latest timestamp and relative camera motion");
}
}  // namespace

int main() {
    try {
        CheckBudgets();
        CheckFallbackFrame();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
