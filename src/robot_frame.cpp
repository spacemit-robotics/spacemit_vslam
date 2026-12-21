/**
 * @file robot_frame.cpp
 * @brief Convert fused rig poses into a fixed gravity-aligned base frame.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "robot_frame.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "spacemit_vslam.h"

namespace spacemit_vslam::localization {
namespace {
template <class Values>
bool IsFinite(const Values& values) {
    return std::all_of(
        values.begin(), values.end(), [](auto value) { return std::isfinite(value); });
}

template <class Pose>
Eigen::Isometry3d ReadTransform(const Pose& pose) {
    const auto& orientation = pose.orientation_xyzw;
    Eigen::Quaterniond rotation(orientation[3], orientation[0], orientation[1], orientation[2]);
    if (!IsFinite(orientation) || !IsFinite(pose.translation_m) ||
        std::abs(rotation.norm() - 1.0) > 1e-5)
        throw std::invalid_argument(
            "Robot frame requires finite coordinates and a unit quaternion");
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    result.linear() = rotation.normalized().toRotationMatrix();
    const auto& position = pose.translation_m;
    result.translation() = Eigen::Vector3d(position[0], position[1], position[2]);
    return result;
}

RobotPose ExportTransform(const Eigen::Isometry3d& pose) {
    const Eigen::Quaterniond rotation(pose.rotation());
    const auto& position = pose.translation();
    return {{position.x(), position.y(), position.z()},
        {rotation.x(), rotation.y(), rotation.z(), rotation.w()}};
}
}  // namespace

RobotFrame::RobotFrame(const RobotFrameConfig& config)
    : rig_from_base_(ReadTransform(config.rig_from_base)), frame_(rig_from_base_) {}

void RobotFrame::Reset() {
    frame_.Reset();
    reference_.reset();
    ClearCurrent();
}

void RobotFrame::ClearCurrent() {
    pose_.reset();
    availability_ = reference_ ? RobotFrameAvailability::kUnavailable
                                : RobotFrameAvailability::kAwaitingInertialAlignment;
}

void RobotFrame::Observe(const TrackingResult& result) {
    ClearCurrent();
    if (!result.imu_fusion_active || !result.image_pose.tracking_from_body || !result.gravity)
        return;
    try {
        const auto tracking_from_rig = ReadTransform(*result.image_pose.tracking_from_body);
        const auto& gravity = *result.gravity;
        if (!IsFinite(gravity))
            throw std::invalid_argument("Nonfinite rig-frame gravity");
        const vio::PoseSample rig_pose{result.image_pose.timestamp_ns,
            tracking_from_rig.translation(), Eigen::Quaterniond(tracking_from_rig.rotation())};
        if (!reference_) {
            // SDK gravity is expressed in rig axes, not tracking/world axes.
            const Eigen::Vector3d gravity_tracking =
                tracking_from_rig.rotation() * Eigen::Vector3d(gravity[0], gravity[1], gravity[2]);
            frame_.Initialize(rig_pose, gravity_tracking);
            const auto initial = frame_.Convert(rig_pose);
            Eigen::Isometry3d odom_from_base = Eigen::Isometry3d::Identity();
            odom_from_base.linear() = initial.orientation.toRotationMatrix();
            odom_from_base.translation() = initial.position;
            reference_ =
                ExportTransform(odom_from_base * (tracking_from_rig * rig_from_base_).inverse());
        }
        const auto converted = frame_.Convert(rig_pose);
        Eigen::Isometry3d odom_from_base = Eigen::Isometry3d::Identity();
        odom_from_base.linear() = converted.orientation.toRotationMatrix();
        odom_from_base.translation() = converted.position;
        pose_ = ExportTransform(odom_from_base);
        availability_ = RobotFrameAvailability::kAvailable;
    } catch (const std::runtime_error&) {
        availability_ = RobotFrameAvailability::kInvalidAlignment;
    } catch (const std::invalid_argument&) {
        availability_ = RobotFrameAvailability::kInvalidAlignment;
    }
}
}  // namespace spacemit_vslam::localization
