/**
 * @file window_prior.cpp
 * @brief Linearize the retained prior at the current window state.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <stdexcept>

#include "vio/window.h"

namespace vio {
PriorLinearization LinearizeWindowPrior(
    const WindowPrior& p, const std::vector<InertialState>& states) {
    const int columns = 15 * p.anchors.size();
    if (p.anchors.empty() || p.state_indices.size() != p.anchors.size() ||
        p.quadratic.jacobian.cols() != columns ||
        p.quadratic.jacobian.rows() != p.quadratic.residual.size() ||
        !p.quadratic.jacobian.allFinite() || !p.quadratic.residual.allFinite() ||
        !std::isfinite(p.quadratic.constant))
        throw std::runtime_error("invalid window prior layout");
    Eigen::VectorXd delta(columns);
    Eigen::MatrixXd chart = Eigen::MatrixXd::Identity(columns, columns);
    std::vector<bool> seen(states.size(), false);
    for (std::size_t i = 0; i < p.anchors.size(); ++i) {
        const auto index = p.state_indices[i];
        if (index >= states.size() || seen[index])
            throw std::runtime_error("invalid window prior index");
        seen[index] = true;
        const auto& a = p.anchors[i];
        const auto& s = states[index];
        for (const auto* state : {&a, &s})
            if (!state->world_from_body.coeffs().allFinite() ||
                std::abs(state->world_from_body.norm() - 1) > 1e-8 ||
                !state->position.allFinite() || !state->velocity.allFinite() ||
                !state->gyro_bias.allFinite() || !state->accel_bias.allFinite())
                throw std::runtime_error("invalid prior state");
        const Eigen::AngleAxisd rotation(a.world_from_body.conjugate() * s.world_from_body);
        const Eigen::Vector3d angle = rotation.angle() * rotation.axis();
        if (rotation.angle() > 3.13)
            throw std::runtime_error("prior chart too close to rotation cut");
        delta.segment<3>(15 * i) = angle;
        delta.segment<3>(15 * i + 3) = s.velocity - a.velocity;
        delta.segment<3>(15 * i + 6) = s.position - a.position;
        delta.segment<3>(15 * i + 9) = s.gyro_bias - a.gyro_bias;
        delta.segment<3>(15 * i + 12) = s.accel_bias - a.accel_bias;
        Eigen::Matrix3d skew;
        skew << 0, -angle.z(), angle.y(), angle.z(), 0, -angle.x(), -angle.y(), angle.x(), 0;
        const double t = rotation.angle(), t2 = t * t;
        const double coefficient =
            t < 1e-5 ? 1.0 / 12 + t2 / 720 : (1 - 0.5 * t / std::tan(0.5 * t)) / t2;
        chart.block<3, 3>(15 * i, 15 * i) =
            Eigen::Matrix3d::Identity() + 0.5 * skew + coefficient * skew * skew;
    }
    PriorLinearization result;
    result.residual = p.quadratic.jacobian * delta + p.quadratic.residual;
    result.jacobian = Eigen::MatrixXd::Zero(result.residual.size(), 15 * states.size());
    const Eigen::MatrixXd local = p.quadratic.jacobian * chart;
    for (std::size_t i = 0; i < p.anchors.size(); ++i)
        result.jacobian.middleCols<15>(15 * p.state_indices[i]) = local.middleCols<15>(15 * i);
    result.constant = p.quadratic.constant;
    return result;
}
}  // namespace vio
