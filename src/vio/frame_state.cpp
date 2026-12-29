/**
 * @file frame_state.cpp
 * @brief Optimize the newest inertial state while holding the earlier window fixed.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "vio/window.h"

namespace vio {
namespace {
using Matrix = Eigen::Matrix<double, 15, 15>;
using Vector = Eigen::Matrix<double, 15, 1>;

struct Normal {
    Matrix h = Matrix::Zero();
    Vector g = Vector::Zero();
    double cost = 0;
};

Normal BuildNormalSystem(const WindowProblem& problem, const InertialState& current, double huber) {
    Normal system;
    const auto last = problem.states.size() - 1;
    const auto& edge = problem.imu.back();
    const auto imu =
        LinearizeImu(problem.states[edge.first], current, edge.measurement, problem.gravity);
    system.h = imu.second_jacobian.transpose() * imu.second_jacobian;
    system.g = imu.second_jacobian.transpose() * imu.residual;
    system.cost = 0.5 * imu.residual.squaredNorm();
    for (const auto& obs : problem.observations) {
        if (obs.state != last)
            continue;
        const auto& camera_model = problem.cameras.at(obs.camera);
        const auto factor = Reproject(current, problem.points.at(obs.point), obs.pixel,
            camera_model.intrinsics, camera_model.extrinsics, obs.sigma);
        const double norm = factor.residual.norm(),
                    weight = norm > huber ? std::sqrt(huber / norm) : 1;
        Eigen::Matrix<double, 2, 15> j = Eigen::Matrix<double, 2, 15>::Zero();
        j.leftCols<3>() = weight * factor.pose_jacobian.leftCols<3>();
        j.middleCols<3>(6) = weight * factor.pose_jacobian.rightCols<3>();
        system.h.noalias() += j.transpose() * j;
        system.g.noalias() += j.transpose() * (weight * factor.residual);
        system.cost += norm <= huber ? 0.5 * norm * norm : huber * (norm - 0.5 * huber);
    }
    for (const auto& obs : problem.line_observations) {
        if (obs.state != last)
            continue;
        const auto& camera_model = problem.cameras.at(obs.camera);
        const auto factor = ReprojectLine(current, problem.lines.at(obs.line), obs.first,
            obs.second, camera_model.intrinsics, camera_model.extrinsics, obs.sigma);
        const double norm = factor.residual.norm(),
                    weight = norm > huber ? std::sqrt(huber / norm) : 1;
        Eigen::Matrix<double, 2, 15> j = Eigen::Matrix<double, 2, 15>::Zero();
        j.leftCols<3>() = weight * factor.pose_jacobian.leftCols<3>();
        j.middleCols<3>(6) = weight * factor.pose_jacobian.rightCols<3>();
        system.h.noalias() += j.transpose() * j;
        system.g.noalias() += j.transpose() * (weight * factor.residual);
        system.cost += norm <= huber ? 0.5 * norm * norm : huber * (norm - 0.5 * huber);
    }
    if (!system.h.allFinite() || !system.g.allFinite() || !std::isfinite(system.cost))
        throw std::runtime_error("invalid current-state normal equations");
    return system;
}

double Gradient(const Normal& system) {
    return (system.g.cwiseAbs().array() / system.h.diagonal().cwiseMax(1e-30).array().sqrt())
        .maxCoeff();
}

InertialState Updated(InertialState updated_state, const Vector& d) {
    const double angle = d.head<3>().norm();
    if (angle > 0)
        updated_state.world_from_body = (updated_state.world_from_body *
            Eigen::Quaterniond(Eigen::AngleAxisd(angle, d.head<3>() / angle)))
                                            .normalized();
    updated_state.velocity += d.segment<3>(3);
    updated_state.position += d.segment<3>(6);
    updated_state.gyro_bias += d.segment<3>(9);
    updated_state.accel_bias += d.segment<3>(12);
    return updated_state;
}
}  // namespace

WindowResult OptimizeCurrentState(
    WindowProblem* problem, const WindowOptions& options, std::size_t min_observations) {
    ConfigureNumericalExecution();
    if (!problem || problem->states.size() < 2 || problem->states.size() > 20 ||
        problem->imu.empty() || problem->imu.back().first + 2 != problem->states.size() ||
        problem->imu.back().second + 1 != problem->states.size() || options.max_iterations < 1 ||
        options.max_iterations > 100 || !std::isfinite(options.huber) || options.huber <= 0 ||
        !std::isfinite(options.initial_damping) || options.initial_damping <= 0 ||
        !std::isfinite(options.gradient_tolerance) || options.gradient_tolerance <= 0)
        throw std::runtime_error("invalid current-state optimization input");
    std::size_t visual = 0;
    for (const auto& obs : problem->observations)
        if (obs.state + 1 == problem->states.size()) {
            if (obs.point >= problem->points.size() || obs.camera >= problem->cameras.size())
                throw std::runtime_error("current-state observation index");
            ++visual;
        }
    if (min_observations < 1 || min_observations > 12)
        throw std::runtime_error("invalid current-state observation floor");
    if (visual < min_observations)
        throw std::runtime_error("current-state solve requires >=" +
            std::to_string(min_observations) + " visual observations");
    auto current = problem->states.back();
    auto normal = BuildNormalSystem(*problem, current, options.huber);
    WindowResult result;
    result.initial_cost = result.final_cost = normal.cost;
    double damping = options.initial_damping;
    for (int i = 0; i < options.max_iterations; ++i) {
        if (Gradient(normal) < options.gradient_tolerance) {
            result.converged = true;
            result.stop = WindowStop::kGradient;
            break;
        }
        ++result.iterations;
        bool accepted = false;
        for (int attempt = 0; attempt < 10; ++attempt) {
            Matrix h = normal.h;
            h.diagonal() += damping * normal.h.diagonal().cwiseMax(1.0);
            Eigen::LLT<Matrix> llt(h);
            if (llt.info() != Eigen::Success) {
                damping *= 10;
                ++result.rejected_steps;
                continue;
            }
            const Vector d = llt.solve(-normal.g);
            if (!d.allFinite())
                throw std::runtime_error("invalid current-state step");
            try {
                auto trial = Updated(current, d);
                auto next = BuildNormalSystem(*problem, trial, options.huber);
                if (next.cost < normal.cost) {
                    current = trial;
                    normal = next;
                    result.final_cost = normal.cost;
                    ++result.accepted_steps;
                    damping = std::max(1e-12, damping / 3);
                    accepted = true;
                    if (d.squaredNorm() < 1e-16) {
                        result.converged = Gradient(normal) < options.gradient_tolerance;
                        result.stop = WindowStop::kStep;
                    }
                    break;
                }
            } catch (const std::runtime_error&) { /* Retain last accepted geometry. */
            }
            damping *= 10;
            ++result.rejected_steps;
        }
        if (!accepted) {
            result.stop = WindowStop::kStalled;
            break;
        }
        if (result.stop == WindowStop::kStep || result.converged)
            break;
    }
    result.final_gradient_inf = normal.g.cwiseAbs().maxCoeff();
    result.final_scaled_gradient_inf = Gradient(normal);
    if (result.final_scaled_gradient_inf < options.gradient_tolerance) {
        result.converged = true;
        result.stop = WindowStop::kGradient;
    }
    problem->states.back() = current;
    return result;
}
}  // namespace vio
