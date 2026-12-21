/**
 * @file initialization_refinement.cpp
 * @brief Refine visual-inertial alignment with robust position and velocity residuals.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/initialization_refinement.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vio {
namespace {
// Position and velocity observations are whitened three-vectors. The Gaussian
// accelerometer-bias prior (last three rows) always retains its full weight.
double HuberCost(const Eigen::VectorXd& residual) {
    double cost = .5 * residual.tail<3>().squaredNorm();
    for (Eigen::Index row = 0; row < residual.size() - 3; row += 3) {
        const double norm = residual.segment<3>(row).norm();
        cost += norm <= 1.0 ? .5 * norm * norm : norm - .5;
    }
    return cost;
}
}  // namespace

InitializationResult RefineAlignment(const Eigen::MatrixXd& alignment, const Eigen::VectorXd& rhs,
    const InitializationOptions& options, InitializationResult seed) {
    const int count = static_cast<int>(seed.states.size());
    const int velocity_size = 3 * count;
    const int variables = velocity_size + 6;
    const int rows = static_cast<int>(alignment.rows());
    Eigen::MatrixXd design = Eigen::MatrixXd::Zero(rows + 3, variables);
    Eigen::VectorXd target = Eigen::VectorXd::Zero(rows + 3);
    for (int row = 0; row < rows; row += 3) {
        const double sigma = row % 6 == 0 ? options.position_sigma_m : options.velocity_sigma_m_s;
        design.middleRows(row, 3) = alignment.middleRows(row, 3) / sigma;
        target.segment<3>(row) = rhs.segment<3>(row) / sigma;
    }
    design.bottomRightCorner<3, 3>() =
        Eigen::Matrix3d::Identity() / options.accel_bias_prior_sigma_m_s2;
    Eigen::VectorXd state(variables);
    for (int i = 0; i < count; ++i)
        state.segment<3>(3 * i) = seed.states[i].velocity;
    state.segment<3>(velocity_size) = seed.gravity.normalized() * options.gravity_magnitude;
    state.tail<3>() = seed.states.front().accel_bias;

    // First four Gauss-Newton updates on the gravity sphere, then joint robust
    // LM on velocities, gravity direction and bias. Rejected steps leave the seed intact.
    double lambda = 1.;
    for (int iteration = 0; iteration < 44; ++iteration) {
        const bool polish = iteration >= 4;
        // All four gravity updates use the specified bias prior. In the LM
        // objective, keep it only for fallback or explicitly prior-based fits.
        if (iteration == 4 && seed.accel_bias_observable)
            design.bottomRightCorner<3, 3>().setZero();
        const Eigen::Vector3d gravity = state.segment<3>(velocity_size);
        Eigen::Matrix<double, 3, 2> tangent;
        tangent.col(0) = gravity.unitOrthogonal();
        tangent.col(1) = gravity.normalized().cross(tangent.col(0));
        Eigen::MatrixXd jacobian(design.rows(), variables - 1);
        jacobian.leftCols(velocity_size) = design.leftCols(velocity_size);
        jacobian.middleCols(velocity_size, 2) = design.middleCols(velocity_size, 3) * tangent;
        jacobian.rightCols(3) = design.rightCols(3);
        Eigen::VectorXd residual = design * state - target;
        const double cost = polish ? HuberCost(residual) : .5 * residual.squaredNorm();
        if (polish) {
            for (int row = 0; row < rows; row += 3) {
                const double norm = residual.segment<3>(row).norm();
                if (norm > 1.) {
                    const double weight = 1. / std::sqrt(norm);
                    jacobian.middleRows(row, 3) *= weight;
                    residual.segment<3>(row) *= weight;
                }
            }
        }
        Eigen::MatrixXd normal = jacobian.transpose() * jacobian;
        if (polish)
            normal.diagonal() += lambda * normal.diagonal().cwiseMax(1e-12).eval();
        const Eigen::VectorXd step = normal.ldlt().solve(-jacobian.transpose() * residual);
        if (!step.allFinite())
            throw std::runtime_error("VI initialization: nonfinite gravity refinement");
        Eigen::VectorXd trial = state;
        trial.head(velocity_size) += step.head(velocity_size);
        trial.segment<3>(velocity_size) =
            (gravity + tangent * step.segment<2>(velocity_size)).normalized() *
            options.gravity_magnitude;
        trial.tail<3>() += step.tail<3>();
        const Eigen::VectorXd trial_residual = design * trial - target;
        const double trial_cost =
            polish ? HuberCost(trial_residual) : .5 * trial_residual.squaredNorm();
        if (!std::isfinite(trial_cost))
            throw std::runtime_error("VI initialization: nonfinite refinement cost");
        if (trial_cost <= cost) {
            state = std::move(trial);
            if (polish) {
                if (step.norm() < 1e-9 || cost - trial_cost < 1e-13 * (1. + cost))
                    break;
                lambda = std::max(1e-12, .3 * lambda);
            }
        } else if (polish) {
            lambda *= 10.;
            if (lambda > 1e12)
                break;
        }
    }
    seed.gravity = state.segment<3>(velocity_size);
    const Eigen::Vector3d bias = state.tail<3>();
    const Eigen::VectorXd error = alignment * state - rhs;
    if (!state.allFinite() || !error.allFinite() || bias.norm() > options.max_accel_bias ||
        std::abs(seed.gravity.norm() - options.gravity_magnitude) > options.gravity_tolerance)
        throw std::runtime_error("VI initialization: invalid refined gravity or bias");
    seed.position_rms = seed.velocity_rms = 0.;
    for (int i = 0; i + 1 < count; ++i) {
        seed.position_rms += error.segment<3>(6 * i).squaredNorm();
        seed.velocity_rms += error.segment<3>(6 * i + 3).squaredNorm();
    }
    seed.position_rms = std::sqrt(seed.position_rms / (count - 1));
    seed.velocity_rms = std::sqrt(seed.velocity_rms / (count - 1));
    if (seed.position_rms > options.max_position_rms ||
        seed.velocity_rms > options.max_velocity_rms)
        throw std::runtime_error("VI initialization: refined visual/inertial residual gate");
    for (int i = 0; i < count; ++i) {
        seed.states[i].velocity = state.segment<3>(3 * i);
        seed.states[i].accel_bias = bias;
    }
    return seed;
}
}  // namespace vio
