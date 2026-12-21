/**
 * @file imu_factor.cpp
 * @brief Evaluate inertial residuals and Jacobians for consecutive poses.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>

#include "vio/factors.h"

namespace vio {
namespace {
Eigen::Matrix3d Skew(const Eigen::Vector3d& p) {
    Eigen::Matrix3d m;
    m << 0, -p.z(), p.y(), p.z(), 0, -p.x(), -p.y(), p.x(), 0;
    return m;
}

Eigen::Matrix3d LeftInverse(const Eigen::Vector3d& p) {
    const double t = p.norm(), t2 = p.squaredNorm();
    const double a =
        t < 1e-5 ? 1.0 / 12 + t2 / 720 + t2 * t2 / 30240 : (1 - 0.5 * t / std::tan(0.5 * t)) / t2;
    const auto s = Skew(p);
    return Eigen::Matrix3d::Identity() - 0.5 * s + a * s * s;
}

Eigen::Matrix3d Right(const Eigen::Vector3d& p) {
    const double t = p.norm(), t2 = p.squaredNorm();
    const double a = t < 1e-5 ? 0.5 - t2 / 24 : (1 - std::cos(t)) / t2;
    const double b = t < 1e-5 ? 1.0 / 6 - t2 / 120 : (t - std::sin(t)) / (t2 * t);
    const auto s = Skew(p);
    return Eigen::Matrix3d::Identity() - a * s + b * s * s;
}

Eigen::Quaterniond Exp(const Eigen::Vector3d& p) {
    const double t = p.norm();
    if (t < 1e-12)
        return Eigen::Quaterniond(1, p.x() / 2, p.y() / 2, p.z() / 2).normalized();
    return Eigen::Quaterniond(Eigen::AngleAxisd(t, p / t));
}
}  // namespace

InertialFactor LinearizeImu(const InertialState& first_state, const InertialState& second_state,
    const ImuPreintegration& preintegration, const Eigen::Vector3d& gravity, bool whiten) {
    InertialFactor factor;
    factor.residual = ImuFactorResidual(first_state, second_state, preintegration,
        preintegration.linearized_gyro_bias, preintegration.linearized_accel_bias, gravity);
    const double dt = preintegration.delta.duration_s;
    const Eigen::Matrix3d ri = first_state.world_from_body.toRotationMatrix().transpose();
    Eigen::Matrix<double, 6, 1> bias;
    bias.head<3>() = first_state.gyro_bias - preintegration.linearized_gyro_bias;
    bias.tail<3>() = first_state.accel_bias - preintegration.linearized_accel_bias;
    const Eigen::Vector3d correction = preintegration.bias_jacobian.topRows<3>() * bias;
    const Eigen::Matrix3d corrected_rotation =
        (preintegration.delta.rotation * Exp(correction)).toRotationMatrix();
    const Eigen::Vector3d rv = ri * (second_state.velocity - first_state.velocity - gravity * dt);
    const Eigen::Vector3d rp = ri *
        (second_state.position - first_state.position - first_state.velocity * dt -
            gravity * (0.5 * dt * dt));
    const Eigen::Matrix3d inverse_left = LeftInverse(factor.residual.head<3>());
    factor.first_jacobian.block<3, 3>(0, 0) = -inverse_left * corrected_rotation.transpose();
    factor.second_jacobian.block<3, 3>(0, 0) = LeftInverse(-factor.residual.head<3>());
    factor.first_jacobian.block<3, 6>(0, 9) =
        -inverse_left * Right(correction) * preintegration.bias_jacobian.topRows<3>();
    factor.first_jacobian.block<3, 3>(3, 0) = Skew(rv);
    factor.first_jacobian.block<3, 3>(6, 0) = Skew(rp);
    factor.first_jacobian.block<3, 3>(3, 3) = -ri;
    factor.second_jacobian.block<3, 3>(3, 3) = ri;
    factor.first_jacobian.block<3, 3>(6, 3) = -ri * dt;
    factor.first_jacobian.block<3, 3>(6, 6) = -ri;
    factor.second_jacobian.block<3, 3>(6, 6) = ri;
    factor.first_jacobian.block<6, 6>(3, 9) = -preintegration.bias_jacobian.bottomRows<6>();
    factor.first_jacobian.bottomRightCorner<6, 6>() = -Eigen::Matrix<double, 6, 6>::Identity();
    factor.second_jacobian.bottomRightCorner<6, 6>() = Eigen::Matrix<double, 6, 6>::Identity();
    if (whiten) {
        if (!preintegration.full_covariance.allFinite() ||
            (preintegration.full_covariance - preintegration.full_covariance.transpose()).norm() >
                1e-12 * (1 + preintegration.full_covariance.norm()))
            throw std::runtime_error("invalid IMU factor covariance");
        Eigen::LLT<Eigen::Matrix<double, 15, 15>> llt(preintegration.full_covariance);
        if (llt.info() != Eigen::Success)
            throw std::runtime_error("IMU covariance not positive definite");
        factor.residual = llt.matrixL().solve(factor.residual).eval();
        factor.first_jacobian = llt.matrixL().solve(factor.first_jacobian).eval();
        factor.second_jacobian = llt.matrixL().solve(factor.second_jacobian).eval();
    }
    if (!factor.residual.allFinite() || !factor.first_jacobian.allFinite() ||
        !factor.second_jacobian.allFinite())
        throw std::runtime_error("nonfinite IMU linearization");
    return factor;
}
}  // namespace vio
