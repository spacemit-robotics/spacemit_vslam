/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file navigation_frame.h
 * @brief Gravity-aligned navigation output frame.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NAVIGATION_FRAME_H
#define NAVIGATION_FRAME_H

#include <cmath>
#include <stdexcept>

#include "vio/foundation.h"

namespace vio {
// imu_from_robot maps the robot FLU frame and origin into the IMU frame.
class NavigationFrame {
public:
    explicit NavigationFrame(const Eigen::Isometry3d& imu_from_robot)
        : imu_from_robot_(imu_from_robot) {
        const Eigen::Matrix3d r = imu_from_robot.rotation();
        if (!imu_from_robot.matrix().allFinite() ||
            (r.transpose() * r - Eigen::Matrix3d::Identity()).norm() > 1e-6 ||
            std::abs(r.determinant() - 1.0) > 1e-6 ||
            (imu_from_robot.matrix().row(3) - Eigen::RowVector4d(0, 0, 0, 1)).norm() > 1e-6)
            throw std::runtime_error("invalid imu_from_robot rigid transform");
    }

    void Reset() {
        ready_ = false;
    }

    void Initialize(const PoseSample& imu_pose, const Eigen::Vector3d& gravity) {
        if (!gravity.allFinite() || gravity.norm() < 1e-6 || !imu_pose.position.allFinite() ||
            !imu_pose.orientation.coeffs().allFinite() ||
            std::abs(imu_pose.orientation.norm() - 1.0) > 1e-6)
            throw std::runtime_error("invalid initial pose or gravity");
        const Eigen::Matrix3d world_from_robot =
            imu_pose.orientation.toRotationMatrix() * imu_from_robot_.rotation();
        const Eigen::Vector3d up = -gravity.normalized();
        Eigen::Vector3d forward = world_from_robot.col(0) - up * up.dot(world_from_robot.col(0));
        if (forward.norm() < 1e-3)
            throw std::runtime_error("robot forward is too close to vertical to define heading");
        forward.normalize();
        const Eigen::Vector3d left = up.cross(forward).normalized();
        world_from_navigation_.col(0) = forward;
        world_from_navigation_.col(1) = left;
        world_from_navigation_.col(2) = up;
        origin_ = imu_pose.position + imu_pose.orientation * imu_from_robot_.translation();
        ready_ = true;
    }

    PoseSample Convert(const PoseSample& imu_pose) const {
        if (!ready_)
            throw std::runtime_error("navigation frame not initialized");
        PoseSample result = imu_pose;
        const Eigen::Matrix3d navigation_from_world = world_from_navigation_.transpose();
        result.position = navigation_from_world *
            (imu_pose.position + imu_pose.orientation * imu_from_robot_.translation() - origin_);
        result.orientation = Eigen::Quaterniond(navigation_from_world *
            imu_pose.orientation.toRotationMatrix() * imu_from_robot_.rotation())
                                .normalized();
        return result;
    }

private:
    Eigen::Isometry3d imu_from_robot_;
    Eigen::Matrix3d world_from_navigation_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();
    bool ready_ = false;
};
}  // namespace vio
#endif  // NAVIGATION_FRAME_H
