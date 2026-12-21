/**
 * @file line_factor.cpp
 * @brief Linearize projected spatial lines against observed image segments.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/line_factor.h"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <stdexcept>

namespace vio {
namespace {
Eigen::Matrix3d Skew(const Eigen::Vector3d& p) {
    Eigen::Matrix3d m;
    m << 0, -p.z(), p.y(), p.z(), 0, -p.x(), -p.y(), p.x(), 0;
    return m;
}

Eigen::Matrix<double, 3, 2> Basis(const Eigen::Vector3d& d) {
    Eigen::Index index;
    d.cwiseAbs().minCoeff(&index);
    const Eigen::Vector3d axis = Eigen::Vector3d::Unit(index);
    Eigen::Matrix<double, 3, 2> b;
    b.col(0) = d.cross(axis).normalized();
    b.col(1) = d.cross(b.col(0));
    return b;
}
}  // namespace

void ValidateSpatialLine(const SpatialLine& line) {
    if (!line.direction.allFinite() || !line.closest.allFinite() ||
        std::abs(line.direction.norm() - 1) > 1e-8 ||
        std::abs(line.direction.dot(line.closest)) > 1e-8 * std::max(1.0, line.closest.norm()))
        throw std::runtime_error("invalid four-DOF spatial line");
}

SpatialLine RetractLine(const SpatialLine& line, const Eigen::Vector4d& delta) {
    ValidateSpatialLine(line);
    if (!delta.allFinite())
        throw std::runtime_error("invalid line increment");
    const auto b = Basis(line.direction);
    const Eigen::Vector3d tangent = b * delta.head<2>();
    const double angle = tangent.norm();
    SpatialLine out;
    out.direction = angle < 1e-10
        ? (line.direction + tangent).normalized()
        : (std::cos(angle) * line.direction + std::sin(angle) / angle * tangent).normalized();
    const Eigen::Vector3d p = line.closest + b * delta.tail<2>();
    out.closest = p - out.direction * out.direction.dot(p);
    ValidateSpatialLine(out);
    return out;
}

SpatialLine FitSpatialLine(
    const std::vector<Eigen::Vector3d>& points, double min_span, double max_error) {
    if (points.size() < 3 || points.size() > 1000 || !std::isfinite(min_span) || min_span <= 0 ||
        !std::isfinite(max_error) || max_error <= 0)
        throw std::runtime_error("invalid line fit input");
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto& p : points) {
        if (!p.allFinite())
            throw std::runtime_error("nonfinite line support");
        mean += p;
    }
    mean /= points.size();
    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
    for (const auto& p : points) {
        const Eigen::Vector3d d = p - mean;
        scatter.noalias() += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(scatter);
    if (eigen.info() != Eigen::Success)
        throw std::runtime_error("line fit decomposition failed");
    SpatialLine line;
    line.direction = eigen.eigenvectors().col(2);
    Eigen::Index index;
    line.direction.cwiseAbs().maxCoeff(&index);
    if (line.direction[index] < 0)
        line.direction = -line.direction;
    line.closest = mean - line.direction * line.direction.dot(mean);
    double lo = 1e300, hi = -1e300;
    for (const auto& p : points) {
        const double t = line.direction.dot(p - line.closest);
        lo = std::min(lo, t);
        hi = std::max(hi, t);
        if ((p - line.closest - t * line.direction).norm() > max_error)
            throw std::runtime_error("noncollinear line support");
    }
    if (hi - lo < min_span ||
        eigen.eigenvalues()[2] <= 25 * std::max(1e-12, eigen.eigenvalues()[1]))
        throw std::runtime_error("unobservable spatial line span");
    ValidateSpatialLine(line);
    return line;
}

LineReprojectionFactor ReprojectLine(const InertialState& s, const SpatialLine& line,
    const Eigen::Vector2d& first, const Eigen::Vector2d& second, const StereoIntrinsics& k,
    const CameraExtrinsics& e, double sigma) {
    ValidateSpatialLine(line);
    if (!first.allFinite() || !second.allFinite() || (second - first).norm() < 1 ||
        !std::isfinite(sigma) || sigma <= 0 || !std::isfinite(k.fx) || !std::isfinite(k.fy) ||
        !std::isfinite(k.cx) || !std::isfinite(k.cy) || k.fx <= 0 || k.fy <= 0 ||
        !s.world_from_body.coeffs().allFinite() || std::abs(s.world_from_body.norm() - 1) > 1e-8 ||
        !e.body_from_camera.coeffs().allFinite() ||
        std::abs(e.body_from_camera.norm() - 1) > 1e-8 || !s.position.allFinite() ||
        !e.camera_origin_in_body.allFinite())
        throw std::runtime_error("invalid line projection input");
    const Eigen::Matrix3d rbw = s.world_from_body.toRotationMatrix().transpose();
    const Eigen::Matrix3d rcb = e.body_from_camera.toRotationMatrix().transpose();
    const Eigen::Matrix3d r = rcb * rbw;
    const Eigen::Vector3d bp = rbw * (line.closest - s.position), bd = rbw * line.direction;
    const Eigen::Vector3d p = rcb * (bp - e.camera_origin_in_body), d = rcb * bd;
    Eigen::Matrix3d kinv;
    kinv << 1 / k.fx, 0, -k.cx / k.fx, 0, 1 / k.fy, -k.cy / k.fy, 0, 0, 1;
    const Eigen::Matrix3d map = kinv.transpose();
    const Eigen::Vector3d moment = p.cross(d), image = map * moment;
    const double norm = image.head<2>().norm();
    if (!std::isfinite(norm) || norm < 1e-9 || moment.norm() < 1e-8)
        throw std::runtime_error("line projection passes through camera center");
    // Verify the observed rays intersect the spatial line in front of camera;
    // a fitted infinite line's arbitrary closest point need not have positive z.
    for (const auto& pixel : {first, second}) {
        const Eigen::Vector3d ray = kinv * Eigen::Vector3d(pixel.x(), pixel.y(), 1);
        const double a = ray.squaredNorm(), b = ray.dot(d), den = a - b * b;
        if (den < 1e-12)
            throw std::runtime_error("line endpoint ray parallel to spatial line");
        const double depth = (ray.dot(p) - b * d.dot(p)) / den;
        if (!std::isfinite(depth) || depth <= 1e-6)
            throw std::runtime_error("observed line behind camera");
    }
    Eigen::Matrix<double, 3, 6> dp, dd;
    dp.leftCols<3>() = rcb * Skew(bp);
    dp.rightCols<3>() = -r;
    dd.leftCols<3>() = rcb * Skew(bd);
    dd.rightCols<3>().setZero();
    const Eigen::Matrix<double, 3, 6> dm = -Skew(d) * dp + Skew(p) * dd;
    const auto basis = Basis(line.direction);
    Eigen::Matrix<double, 3, 4> lp, ld;
    lp.leftCols<2>() = -line.direction * (line.closest.transpose() * basis);
    lp.rightCols<2>() = basis;
    ld.leftCols<2>() = basis;
    ld.rightCols<2>().setZero();
    const Eigen::Matrix<double, 3, 4> lm = -Skew(d) * r * lp + Skew(p) * r * ld;
    LineReprojectionFactor f;
    int row = 0;
    for (const auto& pixel : {first, second}) {
        const Eigen::Vector3d x(pixel.x(), pixel.y(), 1);
        const double value = x.dot(image) / norm;
        Eigen::RowVector3d dr = x.transpose() / norm;
        dr.head<2>() -= value * image.head<2>().transpose() / (norm * norm);
        dr /= sigma;
        f.residual[row] = value / sigma;
        f.pose_jacobian.row(row) = dr * map * dm;
        f.line_jacobian.row(row) = dr * map * lm;
        ++row;
    }
    if (!f.residual.allFinite() || !f.pose_jacobian.allFinite() || !f.line_jacobian.allFinite())
        throw std::runtime_error("nonfinite line factor");
    return f;
}
}  // namespace vio
