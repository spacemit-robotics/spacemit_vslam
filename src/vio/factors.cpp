/**
 * @file factors.cpp
 * @brief Linearize camera reprojection constraints in body coordinates.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/factors.h"

#include <cmath>
#include <stdexcept>

namespace vio {
namespace {
void ValidateRotation(const Eigen::Quaterniond& q) {
    if (!q.coeffs().allFinite() || std::abs(q.norm() - 1) > 1e-8)
        throw std::runtime_error("invalid factor rotation");
}

void ValidateExtrinsics(const CameraExtrinsics& e) {
    ValidateRotation(e.body_from_camera);
    if (!e.camera_origin_in_body.allFinite())
        throw std::runtime_error("invalid camera lever arm");
}

Eigen::Matrix3d Skew(const Eigen::Vector3d& p) {
    Eigen::Matrix3d m;
    m << 0, -p.z(), p.y(), p.z(), 0, -p.x(), -p.y(), p.x(), 0;
    return m;
}
}  // namespace

PoseSample CameraPoseToBody(const PoseSample& p, const CameraExtrinsics& e) {
    ValidateRotation(p.orientation);
    ValidateExtrinsics(e);
    if (!p.position.allFinite() || p.time_ns < 0)
        throw std::runtime_error("invalid camera pose");
    PoseSample result;
    result.time_ns = p.time_ns;
    result.orientation = p.orientation * e.body_from_camera.conjugate();
    result.position = p.position - result.orientation * e.camera_origin_in_body;
    return result;
}

ReprojectionFactor Reproject(const InertialState& state, const Eigen::Vector3d& point,
    const Eigen::Vector2d& pixel, const StereoIntrinsics& camera, const CameraExtrinsics& e,
    double sigma) {
    ValidateRotation(state.world_from_body);
    ValidateExtrinsics(e);
    if (!state.position.allFinite() || !point.allFinite() || !pixel.allFinite() ||
        !std::isfinite(sigma) || sigma <= 0 || !std::isfinite(camera.fx) ||
        !std::isfinite(camera.fy) || !std::isfinite(camera.cx) || !std::isfinite(camera.cy) ||
        camera.fx <= 0 || camera.fy <= 0)
        throw std::runtime_error("invalid reprojection input");
    const Eigen::Matrix3d rbw = state.world_from_body.toRotationMatrix().transpose();
    const Eigen::Matrix3d rcb = e.body_from_camera.toRotationMatrix().transpose();
    const Eigen::Vector3d body_point = rbw * (point - state.position);
    const Eigen::Vector3d camera_point = rcb * (body_point - e.camera_origin_in_body);
    if (!camera_point.allFinite())
        throw std::runtime_error("point behind camera or too close");
    if (camera_point.z() < 1e-6)
        throw ProjectionFailure("point behind camera or too close");
    const double iz = 1.0 / camera_point.z(), x = camera_point.x() * iz, y = camera_point.y() * iz;
    ReprojectionFactor factor;
    factor.residual =
        (Eigen::Vector2d(camera.fx * x + camera.cx, camera.fy * y + camera.cy) - pixel) / sigma;
    Eigen::Matrix<double, 2, 3> projection;
    projection << camera.fx * iz, 0, -camera.fx * x * iz, 0, camera.fy * iz, -camera.fy * y * iz;
    projection /= sigma;
    factor.point_jacobian = projection * rcb * rbw;
    factor.pose_jacobian.leftCols<3>() = projection * rcb * Skew(body_point);
    factor.pose_jacobian.rightCols<3>() = -factor.point_jacobian;
    if (!factor.residual.allFinite() || !factor.pose_jacobian.allFinite() ||
        !factor.point_jacobian.allFinite())
        throw std::runtime_error("nonfinite reprojection factor");
    return factor;
}
}  // namespace vio
