/**
 * @file robot_frame_test.cpp
 * @brief Check measured base extrinsics, alignment and reset behavior.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "robot_frame.h"
#include "spacemit_vslam.h"

namespace sl = spacemit_vslam::localization;

void Require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

Eigen::Isometry3d Transform(
    const Eigen::Vector3d& position, double yaw, double pitch, double roll) {
    Eigen::Isometry3d value = Eigen::Isometry3d::Identity();
    value.linear() = (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
                        .toRotationMatrix();
    value.translation() = position;
    return value;
}

sl::RobotPose Export(const Eigen::Isometry3d& value) {
    const auto& position = value.translation();
    const Eigen::Quaterniond q(value.rotation());
    return {{position.x(), position.y(), position.z()}, {q.x(), q.y(), q.z(), q.w()}};
}

void RequirePose(const sl::RobotPose& actual, const Eigen::Isometry3d& expected) {
    const auto& position = actual.translation_m;
    const auto& orientation = actual.orientation_xyzw;
    const Eigen::Quaterniond rotation(
        orientation[3], orientation[0], orientation[1], orientation[2]);
    Require(
        (Eigen::Vector3d(position[0], position[1], position[2]) - expected.translation()).norm() <
            2e-6,
        "Robot translation disagrees with independent transform composition");
    Require((rotation.toRotationMatrix() - expected.rotation()).norm() < 2e-6,
        "Robot attitude disagrees with independent transform composition");
}

sl::TrackingResult Result(
    const Eigen::Isometry3d& tracking_from_rig, const Eigen::Vector3d& gravity_tracking) {
    sl::TrackingResult result;
    const auto value = Export(tracking_from_rig);
    sl::Pose pose;
    for (int i = 0; i < 3; ++i)
        pose.translation_m[i] = static_cast<float>(value.translation_m[i]);
    for (int i = 0; i < 4; ++i)
        pose.orientation_xyzw[i] = static_cast<float>(value.orientation_xyzw[i]);
    result.image_pose.tracking_from_body = pose;
    result.imu_fusion_active = true;
    const Eigen::Vector3d local_gravity =
        tracking_from_rig.rotation().transpose() * gravity_tracking;
    result.gravity = std::array<float, 3>{static_cast<float>(local_gravity.x()),
        static_cast<float>(local_gravity.y()), static_cast<float>(local_gravity.z())};
    return result;
}

void CheckFullExtrinsicsAndFixedReference() {
    const auto rig_from_base = Transform({0.3, -0.2, 0.5}, 0.8, -0.3, 0.4);
    const auto tracking_from_odom = Transform({4, 5, 6}, -0.7, 0.35, -0.2);
    const auto first_odom_from_base = Transform({0, 0, 0}, 0, 0.2, -0.1);
    const Eigen::Vector3d gravity = tracking_from_odom.rotation() * Eigen::Vector3d(0, 0, -9.81);
    const auto first_rig = tracking_from_odom * first_odom_from_base * rig_from_base.inverse();
    sl::RobotFrame adapter({Export(rig_from_base)});
    auto sample = Result(first_rig, gravity);
    adapter.Observe(sample);
    Require(adapter.GetAvailability() == sl::RobotFrameAvailability::kAvailable &&
            adapter.GetPose() && adapter.GetReference(),
        "Initial robot alignment failed");
    RequirePose(*adapter.GetPose(), first_odom_from_base);
    RequirePose(*adapter.GetReference(), tracking_from_odom.inverse());

    const auto second_odom_from_base = Transform({2, -1, 0.7}, 0.5, -0.15, 0.25);
    const auto second_rig = tracking_from_odom * second_odom_from_base * rig_from_base.inverse();
    // Deliberately vary subsequent gravity: the established odom must stay fixed.
    sample = Result(second_rig, gravity + Eigen::Vector3d(1, -0.5, 0.2));
    sample.image_pose.timestamp_ns = 100000000;
    adapter.Observe(sample);
    RequirePose(*adapter.GetPose(), second_odom_from_base);
    RequirePose(*adapter.GetReference(), tracking_from_odom.inverse());
    Require(std::abs(adapter.GetPose()->translation_m[2] - 0.7) < 2e-6,
        "Real height change was flattened");

    sample.gravity.reset();
    adapter.Observe(sample);
    Require(!adapter.GetPose() && adapter.GetReference() &&
            adapter.GetAvailability() == sl::RobotFrameAvailability::kUnavailable,
        "Missing inertial alignment retained a current pose");
    sample = Result(second_rig, gravity);
    sample.image_pose.tracking_from_body->orientation_xyzw[0] =
        std::numeric_limits<float>::quiet_NaN();
    adapter.Observe(sample);
    Require(!adapter.GetPose() && adapter.GetReference() &&
            adapter.GetAvailability() == sl::RobotFrameAvailability::kInvalidAlignment,
        "Invalid attitude retained a current robot pose");
    adapter.Reset();
    Require(!adapter.GetPose() && !adapter.GetReference() &&
            adapter.GetAvailability() == sl::RobotFrameAvailability::kAwaitingInertialAlignment,
        "Reset retained previous odom reference");
    adapter.Observe(Result(second_rig, gravity));
    Require(adapter.GetPose() && adapter.GetPose()->translation_m[0] == 0 &&
            adapter.GetPose()->translation_m[1] == 0 && adapter.GetPose()->translation_m[2] == 0,
        "New reset did not establish its own origin");
}

void CheckInvalidAlignment() {
    sl::RobotFrame adapter({});
    adapter.Observe(Result(Eigen::Isometry3d::Identity(), {0, 0, 0}));
    Require(!adapter.GetPose() && !adapter.GetReference() &&
            adapter.GetAvailability() == sl::RobotFrameAvailability::kInvalidAlignment,
        "Zero gravity accepted");
    adapter.Observe(Result(Transform({0, 0, 0}, 0, std::acos(-1.0) / 2, 0), {0, 0, -9.81}));
    Require(
        !adapter.GetPose() && !adapter.GetReference(), "Vertical forward defined a false heading");
    auto sample = Result(Eigen::Isometry3d::Identity(), {0, 0, -9.81});
    sample.imu_fusion_active = false;
    adapter.Observe(sample);
    Require(!adapter.GetPose() && !adapter.GetReference(), "Visual-only input defined robot odom");
    sample.imu_fusion_active = true;
    adapter.Observe(sample);
    Require(adapter.GetPose().has_value(), "Valid observation could not recover initial alignment");
    sl::RobotFrameConfig invalid;
    invalid.rig_from_base.orientation_xyzw = {0, 0, 0, 0};
    bool rejected = false;
    try {
        sl::RobotFrame bad(invalid);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Require(rejected, "Nonrigid installation accepted");
}

int main() {
    try {
        CheckFullExtrinsicsAndFixedReference();
        CheckInvalidAlignment();
        std::cout << "Robot full extrinsics, fixed reference, height and invalidation PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
