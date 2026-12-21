/**
 * @file line_factor.h
 * @brief Linearize projected spatial lines against observed image segments.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LINE_FACTOR_H
#define LINE_FACTOR_H
#include "vio/factors.h"

namespace vio {
struct SpatialLine {
    Eigen::Vector3d direction = Eigen::Vector3d::UnitX();
    Eigen::Vector3d closest = Eigen::Vector3d(0, 0, 5);
};

struct LineReprojectionFactor {
    Eigen::Vector2d residual;
    Eigen::Matrix<double, 2, 6> pose_jacobian;
    Eigen::Matrix<double, 2, 4> line_jacobian;
};

void ValidateSpatialLine(const SpatialLine& line);
SpatialLine RetractLine(const SpatialLine& line, const Eigen::Vector4d& delta);
SpatialLine FitSpatialLine(
    const std::vector<Eigen::Vector3d>& points, double min_span = 0.1, double max_error = 0.03);
LineReprojectionFactor ReprojectLine(const InertialState& state, const SpatialLine& line,
    const Eigen::Vector2d& first, const Eigen::Vector2d& second, const StereoIntrinsics& camera,
    const CameraExtrinsics& extrinsics, double sigma = 2.0);
}  // namespace vio

#endif  // LINE_FACTOR_H
