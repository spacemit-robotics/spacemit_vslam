/**
 * @file temporal_recovery.cpp
 * @brief Validate recovered temporal tracks against the current image and active IDs.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/temporal_recovery.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>
#ifdef VIO_RECOVERY_ID_AUDIT
#include <iostream>
#endif
namespace vio {
namespace {
void ValidatePixel(cv::Point2f pixel, cv::Size size) {
    if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y) || pixel.x < 0 || pixel.y < 0 ||
        pixel.x >= size.width || pixel.y >= size.height)
        throw std::runtime_error("recovery pixel outside image");
}
}  // namespace

void ValidateRecoveryRequest(const RecoveryRequest& request) {
    if (request.source_time_ns < 0 || request.target_time_ns <= request.source_time_ns ||
        request.target_time_ns - request.source_time_ns > 500000000)
        throw std::runtime_error("recovery source stale or timestamps invalid");
    if (request.source_gray.empty() || request.target_gray.empty() ||
        request.source_gray.type() != CV_8UC1 || request.target_gray.type() != CV_8UC1)
        throw std::runtime_error("recovery requires mono8 frames");
    if (request.anchors.size() < 12 || request.anchors.size() > 576)
        throw std::runtime_error("recovery anchor count outside 12..576");
    std::set<std::uint64_t> ids;
    std::set<std::pair<float, float>> pixels;
    for (const auto& anchor : request.anchors) {
        ValidatePixel(anchor.pixel, request.source_gray.size());
        if (!anchor.id || !ids.insert(anchor.id).second ||
            !pixels.emplace(anchor.pixel.x, anchor.pixel.y).second || !anchor.point.allFinite() ||
            anchor.point.z() <= 0)
            throw std::runtime_error("recovery invalid anchor identity or depth");
    }
}

ValidatedRecovery ValidateTemporalRecovery(const RecoveryRequest& request,
    const RecoveryResponse& response, const StereoIntrinsics& camera,
    const MotionOptions& options) {
    ValidateRecoveryRequest(request);
    ValidateMotionOptions(options);
    if (!std::isfinite(camera.fx) || !std::isfinite(camera.fy) || !std::isfinite(camera.cx) ||
        !std::isfinite(camera.cy) || camera.fx <= 0 || camera.fy <= 0)
        throw std::runtime_error("recovery invalid camera intrinsics");
    for (const auto& anchor : request.anchors) {
        const double u = camera.fx * anchor.point.x() / anchor.point.z() + camera.cx,
                    v = camera.fy * anchor.point.y() / anchor.point.z() + camera.cy;
        if (std::hypot(u - anchor.pixel.x, v - anchor.pixel.y) > options.threshold_px)
            throw std::runtime_error("recovery source depth detached from source pixel");
    }
    if (response.source_time_ns != request.source_time_ns ||
        response.target_time_ns != request.target_time_ns)
        throw std::runtime_error("recovery response timestamp mismatch");
    if (response.matches.size() < 12 || response.matches.size() > request.anchors.size())
        throw std::runtime_error("recovery insufficient or excessive candidates");
    std::set<std::uint64_t> ids;
    std::vector<Eigen::Vector3d> object;
    std::vector<cv::Point2f> previous, current;
    for (const auto& recovery_match : response.matches) {
        ValidatePixel(recovery_match.target_pixel, request.target_gray.size());
        const auto anchor = std::find_if(request.anchors.begin(), request.anchors.end(),
            [&](const auto& v) { return v.id == recovery_match.source_id; });
        if (anchor == request.anchors.end() || !ids.insert(recovery_match.source_id).second ||
            !std::isfinite(recovery_match.probability) || recovery_match.probability < 0 ||
            recovery_match.probability > 1)
            throw std::runtime_error("recovery invalid candidate identity or probability");
        object.push_back(anchor->point);
        previous.push_back(anchor->pixel);
        current.push_back(recovery_match.target_pixel);
    }
    // Validate all candidate coordinates/uniqueness before invoking geometry.
    AssessLearnedSupport(
        previous, current, request.source_gray.size(), request.target_gray.size(), {});
    ValidatedRecovery result;
    result.candidates = response.matches.size();
    result.motion = EstimateCameraMotion(object, current, camera, options);
    const auto& motion = result.motion;
    if ((motion.rotation.transpose() * motion.rotation - Eigen::Matrix3d::Identity()).norm() >
            1e-6 ||
        std::abs(motion.rotation.determinant() - 1) > 1e-6)
        throw std::runtime_error("recovery invalid rotation");
    const double dt = static_cast<double>(request.target_time_ns - request.source_time_ns) * 1e-9;
    const double angle = std::acos(std::clamp((motion.rotation.trace() - 1) * 0.5, -1.0, 1.0));
    if (motion.translation.norm() > 5 * dt || angle > 3 * dt)
        throw std::runtime_error("recovery motion exceeds fixed speed bound");
    // Reclassify against final LM pose, not just pre-refinement consensus.
    std::vector<std::size_t> refined;
    for (auto index : motion.inlier_indices) {
        const auto p = (motion.rotation * object.at(index) + motion.translation).eval();
        if (!p.allFinite() || p.z() <= 0)
            throw std::runtime_error("recovery refined negative depth");
        const double u = camera.fx * p.x() / p.z() + camera.cx,
                    v = camera.fy * p.y() / p.z() + camera.cy;
        if (std::hypot(u - current[index].x, v - current[index].y) <= options.threshold_px)
            refined.push_back(index);
    }
    result.support = AssessLearnedSupport(
        previous, current, request.source_gray.size(), request.target_gray.size(), refined);
    if (!result.support.HasSufficientSupport())
        throw std::runtime_error("recovery refined support or spatial coverage insufficient");
    for (auto i : refined)
        result.tracks.push_back({response.matches[i].source_id, current[i], 0});
    result.motion.inlier_indices = std::move(refined);
    result.motion.inliers = result.tracks.size();
#ifdef VIO_RECOVERY_ID_AUDIT
    std::cerr << "recovery_identity: source_time_ns=" << request.source_time_ns
            << " target_time_ns=" << request.target_time_ns << " source_ids=";
    for (std::size_t i = 0; i < request.anchors.size(); ++i)
        std::cerr << (i ? "," : "") << request.anchors[i].id;
    std::cerr << " candidate_ids=";
    for (std::size_t i = 0; i < response.matches.size(); ++i)
        std::cerr << (i ? "," : "") << response.matches[i].source_id;
    std::cerr << " final_inlier_ids=";
    for (std::size_t i = 0; i < result.tracks.size(); ++i)
        std::cerr << (i ? "," : "") << result.tracks[i].id;
    std::cerr << '\n';
#endif
    return result;
}
}  // namespace vio
