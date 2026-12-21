/**
 * @file factors.h
 * @brief Linearize camera reprojection constraints in body coordinates.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef FACTORS_H
#define FACTORS_H
#include <stdexcept>

#include "vio/foundation.h"

namespace vio {
// Finite geometric data whose projection has left the camera's valid domain.
class ProjectionFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct CameraExtrinsics {
    Eigen::Quaterniond body_from_camera = Eigen::Quaterniond::Identity();
    Eigen::Vector3d camera_origin_in_body = Eigen::Vector3d::Zero();
};

struct ReprojectionFactor {
    Eigen::Vector2d residual = Eigen::Vector2d::Zero();
    // Columns: right body orientation perturbation, world body translation.
    Eigen::Matrix<double, 2, 6> pose_jacobian = Eigen::Matrix<double, 2, 6>::Zero();
    Eigen::Matrix<double, 2, 3> point_jacobian = Eigen::Matrix<double, 2, 3>::Zero();
};

ReprojectionFactor Reproject(const InertialState& state, const Eigen::Vector3d& world_point,
    const Eigen::Vector2d& observed_pixel, const StereoIntrinsics& camera,
    const CameraExtrinsics& extrinsics, double pixel_sigma = 1.0);
// Convert a world-from-camera pose using a calibrated fixed lever arm.
PoseSample CameraPoseToBody(const PoseSample& pose, const CameraExtrinsics& extrinsics);

struct InertialFactor {
    Eigen::Matrix<double, 15, 1> residual = Eigen::Matrix<double, 15, 1>::Zero();
    Eigen::Matrix<double, 15, 15> first_jacobian = Eigen::Matrix<double, 15, 15>::Zero();
    Eigen::Matrix<double, 15, 15> second_jacobian = Eigen::Matrix<double, 15, 15>::Zero();
};

// State increments: right theta, world velocity, world position, bg, ba.
// Requires positive-definite full_covariance when whiten=true; no jitter.
InertialFactor LinearizeImu(const InertialState& first, const InertialState& second,
    const ImuPreintegration& measurement, const Eigen::Vector3d& gravity, bool whiten = true);
}  // namespace vio

#endif  // FACTORS_H
