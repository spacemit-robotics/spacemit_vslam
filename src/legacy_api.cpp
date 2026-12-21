/**
 * @file legacy_api.cpp
 * @brief Preserve the original SDK symbols while sharing the current session implementation.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "spacemit_vslam.h"

#include <utility>

namespace spacemit_vslam::localization {
std::vector<float> project_depth_disparity(const float* depth, std::size_t float_count,
    std::size_t stride_floats, const CameraIntrinsics& source, const Pose& left_from_depth,
    const StereoProjection& target) {
    return ProjectDepthDisparity(
        depth, float_count, stride_floats, source, left_from_depth, target);
}

bool PlaceOptions::enabled() const {
    return IsEnabled();
}

bool ObservationSnapshot::empty() const noexcept {
    return IsEmpty();
}

std::int64_t ObservationSnapshot::timestamp_ns() const noexcept {
    return GetTimestampNs();
}

std::uint64_t Session::capabilities() noexcept {
    return GetCapabilities();
}

void Session::reset() {
    Reset();
}

void Session::submit_imu(const InertialSample& sample) {
    SubmitImu(sample);
}

bool Session::submit_intermediate_image(const InputImage& image) {
    return SubmitIntermediateImage(image);
}

void Session::submit_disparity(const ReadyStereoDisparity& disparity) {
    SubmitDisparity(disparity);
}

StereoProjection Session::stereo_projection() const {
    return GetStereoProjection();
}

TrackingResult Session::process(
    const std::vector<InputImage>& images, const std::vector<InputImage>& masks) {
    return Process(images, masks);
}

TrackingResult Session::process(const std::vector<InputImage>& images,
    const std::vector<InputImage>& masks, const ReadyStereoDisparity& disparity) {
    return Process(images, masks, disparity);
}

std::vector<FeatureObservation> Session::features(std::uint32_t camera) const {
    return GetFeatures(camera);
}

std::vector<FeatureObservation> Session::pose_inputs(std::uint32_t camera) const {
    return GetPoseInputs(camera);
}

std::vector<TimedPose> Session::trajectory(std::uint32_t maximum_poses) const {
    return GetTrajectory(maximum_poses);
}

std::vector<TimedPose> Session::loop_closures() const {
    return GetLoopClosures();
}

MapStatistics Session::map_stats() const {
    return GetMapStats();
}

ObservationSnapshot Session::capture_observation(const std::vector<InputImage>& images) const {
    return CaptureObservation(images);
}

TaskId Session::relocalize(
    const RelocalizationRequest& request, std::function<void(LocalizationOutcome)> completion) {
    return Relocalize(request, std::move(completion));
}

TaskId Session::save_map(
    const MapExportRequest& request, std::function<void(SaveOutcome)> completion) {
    return SaveMap(request, std::move(completion));
}
}  // namespace spacemit_vslam::localization
