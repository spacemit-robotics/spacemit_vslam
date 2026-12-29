/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file global_solver.cpp
 * @brief Self-written square-root point elimination and relative pose refinement.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/global_solver.h"
#include "vio/global_backend.h"
#ifdef VIO_GLOBAL_EXPLICIT_QR
#include "vio/global_qr.h"
#endif

#include <Eigen/QR>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vio {
namespace {
using Vector6 = Eigen::Matrix<double, 6, 1>;

// Zero (including numerical noise) denotes a caller without an IMU gravity estimate.
Eigen::Vector3d GravityAxis(const Eigen::Vector3d& gravity_world) {
    const double norm = gravity_world.norm();
    if (!std::isfinite(norm))
        throw std::runtime_error("nonfinite global gravity");
    if (norm <= 1e-6)
        return Eigen::Vector3d::Zero();
    return gravity_world / norm;
}

using PoseDelta = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 6, 1>;

PoseSample Increment(PoseSample pose, const PoseDelta& delta, const Eigen::Vector3d& gravity_axis) {
    if (delta.size() == 4) {
        // Left multiplication: the rotation axis is fixed in the map, not in the rig.
        if (delta[0] != 0)
            pose.orientation =
                (Eigen::AngleAxisd(delta[0], gravity_axis) * pose.orientation).normalized();
    } else {
        const double angle = delta.head<3>().norm();
        if (angle > 0)
            pose.orientation =
                (pose.orientation * Eigen::AngleAxisd(angle, delta.head<3>() / angle)).normalized();
    }
    pose.position += delta.tail<3>();
    return pose;
}

Vector6 EdgeError(const std::vector<PoseSample>& poses, const GlobalEdge& edge) {
    const auto predicted = RelativeGlobalPose(poses[edge.first], poses[edge.second]);
    Eigen::Quaterniond error =
        edge.first_from_second.orientation.conjugate() * predicted.orientation;
    if (error.w() < 0)
        error.coeffs() *= -1;
    const Eigen::AngleAxisd log(error);
    Vector6 residual;
    residual.head<3>() = log.axis() * log.angle() / edge.rotation_sigma;
    residual.tail<3>() =
        (predicted.position - edge.first_from_second.position) / edge.translation_sigma;
    return residual;
}

double RobustCost(double norm, double huber) {
    return norm <= huber ? 0.5 * norm * norm : huber * (norm - 0.5 * huber);
}

double Weight(double norm, double huber) {
    return norm <= huber ? 1.0 : std::sqrt(huber / norm);
}

ReprojectionFactor Visual(const GlobalProblem& problem, const WindowObservation& observation) {
    InertialState state;
    state.position = problem.poses[observation.state].position;
    state.world_from_body = problem.poses[observation.state].orientation;
    const auto& camera = problem.cameras[observation.camera];
    return Reproject(state, problem.points[observation.point].position, observation.pixel,
        camera.intrinsics, camera.extrinsics, observation.sigma);
}

double Cost(const GlobalProblem& problem, const GlobalSolverOptions& options) {
    double cost = 0;
    if (!options.bundle_adjustment || options.graph_regularizer)
        for (const auto& edge : problem.edges) {
            const double norm = EdgeError(problem.poses, edge).norm();
            if (edge.loop && options.switchable_loops) {
                const double lambda = options.loop_switch_scale * options.loop_switch_scale;
                cost += 0.5 * lambda * norm * norm / (lambda + norm * norm);
            } else {
                cost += edge.loop ? RobustCost(norm, options.huber) : 0.5 * norm * norm;
            }
        }
    if (options.bundle_adjustment)
        for (const auto& observation : problem.observations)
            cost += RobustCost(Visual(problem, observation).residual.norm(), options.huber);
    if (!std::isfinite(cost))
        throw std::runtime_error("nonfinite global objective");
    return cost;
}

void ValidatePose(const PoseSample& pose) {
    if (!pose.position.allFinite() || !pose.orientation.coeffs().allFinite() ||
        std::abs(pose.orientation.norm() - 1) > 1e-7)
        throw std::runtime_error("invalid global pose");
}

void ValidateGlobalProblem(const GlobalProblem& problem, const GlobalSolverOptions& options) {
    // Offline PGO retains the full trajectory. Keep the smaller bound for joint BA.
    const auto pose_limit = options.bundle_adjustment ? 256 : GlobalBackendOptions::kMaxKeyframeLimit;
    if (problem.poses.empty() || problem.poses.size() > pose_limit || problem.points.size() > 8192 ||
        problem.observations.size() > 131072 || problem.edges.size() > 4096 ||
        options.iterations < 1 || options.iterations > 100 || !std::isfinite(options.damping) ||
        options.damping <= 0 || !std::isfinite(options.huber) || options.huber <= 0 ||
        !std::isfinite(options.loop_switch_scale) || options.loop_switch_scale <= 0)
        throw std::runtime_error("invalid global solver budgets");
    for (const auto& pose : problem.poses)
        ValidatePose(pose);
    for (const auto& point : problem.points)
        if (!point.position.allFinite())
            throw std::runtime_error("invalid global point");
    if (!problem.fixed_poses.empty() &&
        (problem.fixed_poses.size() != problem.poses.size() ||
            std::find(problem.fixed_poses.begin(), problem.fixed_poses.end(), true) ==
                problem.fixed_poses.end()))
        throw std::runtime_error("invalid global boundary mask");
    std::vector<bool> reached = problem.fixed_poses;
    if (reached.empty()) {
        reached.resize(problem.poses.size());
        reached[0] = true;
    }
    for (const auto& edge : problem.edges) {
        if (edge.first >= problem.poses.size() || edge.second >= problem.poses.size() ||
            edge.first == edge.second || !std::isfinite(edge.translation_sigma) ||
            !std::isfinite(edge.rotation_sigma) || edge.translation_sigma <= 0 ||
            edge.rotation_sigma <= 0)
            throw std::runtime_error("invalid global edge");
        ValidatePose(edge.first_from_second);
    }
    for (std::size_t pass = 0; pass < problem.poses.size(); ++pass)
        for (const auto& edge : problem.edges)
            if (reached[edge.first] || reached[edge.second])
                reached[edge.first] = reached[edge.second] = true;
    if (std::find(reached.begin(), reached.end(), false) != reached.end())
        throw std::runtime_error("disconnected global graph");
    for (const auto& obs : problem.observations)
        if (obs.state >= problem.poses.size() || obs.point >= problem.points.size() ||
            obs.camera >= problem.cameras.size() || !obs.pixel.allFinite() ||
            !std::isfinite(obs.sigma) || obs.sigma <= 0)
            throw std::runtime_error("invalid global observation");
}

template <typename Scalar>
GlobalSolverResult Solve(GlobalProblem* problem, const GlobalSolverOptions& options,
    const Eigen::Vector3d& gravity_axis) {
    using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

    struct PointBlock {
        std::size_t point;
        Matrix upper, cross;
        Vector residual;
    };

    GlobalSolverResult result;
    result.initial_cost = result.final_cost = Cost(*problem, options);
    std::vector<int> offsets(problem->poses.size(), -1);
    const int pose_dof = !options.bundle_adjustment && !gravity_axis.isZero() ? 4 : 6;
    int columns = 0;
    for (std::size_t node = 0; node < offsets.size(); ++node) {
        if (problem->fixed_poses.empty() ? node == 0 : problem->fixed_poses[node])
            continue;
        offsets[node] = columns;
        columns += pose_dof;
    }
    if (!columns) {
        result.converged = true;
        return result;
    }
    double damping = options.damping;
    std::vector<std::vector<std::size_t>> by_point(problem->points.size());
    for (std::size_t i = 0; i < problem->observations.size(); ++i)
        by_point[problem->observations[i].point].push_back(i);
    for (int iteration = 0; iteration < options.iterations; ++iteration) {
        const int max_rows = 6 * problem->edges.size() +
            (options.bundle_adjustment ? 2 * problem->observations.size() : 0) + columns;
        Matrix reduced = Matrix::Zero(max_rows, columns);
        Vector residual = Vector::Zero(max_rows);
        int rows = 0;
        if (!options.bundle_adjustment || options.graph_regularizer)
            for (const auto& edge : problem->edges) {
                const Vector6 error = EdgeError(problem->poses, edge);
                const double lambda = options.loop_switch_scale * options.loop_switch_scale;
                // Alternating minimization: exact switch update then fixed-switch QR.
                const double weight = !edge.loop ? 1
                    : options.switchable_loops   ? lambda / (lambda + error.squaredNorm())
                                                : Weight(error.norm(), options.huber);
                residual.segment(rows, 6) = (weight * error).template cast<Scalar>();
                for (std::size_t node : {edge.first, edge.second}) {
                    if (offsets[node] < 0)
                        continue;
                    auto poses = problem->poses;
                    for (int axis = 0; axis < pose_dof; ++axis) {
                        PoseDelta delta = PoseDelta::Zero(pose_dof);
                        delta[axis] = 1e-6;
                        poses[node] = Increment(problem->poses[node], delta, gravity_axis);
                        const Vector6 plus = EdgeError(poses, edge);
                        poses[node] = Increment(problem->poses[node], -delta, gravity_axis);
                        const Vector6 minus = EdgeError(poses, edge);
                        reduced.block(rows, offsets[node] + axis, 6, 1) =
                            (weight * (plus - minus) / 2e-6).template cast<Scalar>();
                    }
                }
                rows += 6;
            }
        std::vector<PointBlock> point_blocks;
        double point_gradient = 0;
        if (options.bundle_adjustment)
            for (std::size_t point = 0; point < by_point.size(); ++point) {
                const auto& indices = by_point[point];
                if (indices.empty())
                    continue;
                const int count = 2 * indices.size();
                Matrix landmark(count + 3, 3), cross = Matrix::Zero(count + 3, columns);
                Vector local = Vector::Zero(count + 3);
                landmark.setZero();
                int row = 0;
                for (const auto index : indices) {
                    const auto& obs = problem->observations[index];
                    const auto factor = Visual(*problem, obs);
                    const double weight = Weight(factor.residual.norm(), options.huber);
                    landmark.block(row, 0, 2, 3) =
                        (weight * factor.point_jacobian).template cast<Scalar>();
                    if (offsets[obs.state] >= 0)
                        cross.block(row, offsets[obs.state], 2, 6) =
                            (weight * factor.pose_jacobian).template cast<Scalar>();
                    local.segment(row, 2) = (weight * factor.residual).template cast<Scalar>();
                    row += 2;
                }
                // Check geometry before damping, which must not hide rank deficiency.
                Eigen::ColPivHouseholderQR<Matrix> rank(landmark.topRows(count));
                rank.setThreshold(Scalar(1e-5));
                if (rank.rank() < 3) {
                    // Freeze an unobservable point, but retain its pose factors in
                    // the same objective used by the acceptance test.
                    reduced.middleRows(rows, count) = cross.topRows(count);
                    residual.segment(rows, count) = local.head(count);
                    rows += count;
                    continue;
                }
                point_gradient = std::max(point_gradient,
                    static_cast<double>((landmark.topRows(count).transpose() * local.head(count))
                            .template lpNorm<Eigen::Infinity>()));
                landmark.bottomRows(3).diagonal().array() = Scalar(std::sqrt(damping));
                Eigen::HouseholderQR<Matrix> qr(landmark);
                cross = (qr.householderQ().adjoint() * cross).eval();
                local = (qr.householderQ().adjoint() * local).eval();
                reduced.middleRows(rows, count) = cross.bottomRows(count);
                residual.segment(rows, count) = local.tail(count);
                point_blocks.push_back(
                    {point, qr.matrixQR().topRows(3).template triangularView<Eigen::Upper>(),
                        cross.topRows(3), local.head(3)});
                rows += count;
            }
        reduced.block(rows, 0, columns, columns).diagonal().array() = Scalar(std::sqrt(damping));
        rows += columns;
        Matrix active = reduced.topRows(rows);
        Vector rhs = -residual.head(rows);
        const double scaled_gradient =
            (active.transpose() * rhs).template cast<double>().template lpNorm<Eigen::Infinity>();
        if (std::max(scaled_gradient, point_gradient) < 1e-7) {
            result.converged = true;
            break;
        }
        Vector delta(columns);
#ifdef VIO_GLOBAL_EXPLICIT_QR
        SolveGlobalQr(active.data(), rhs.data(), delta.data(), active.rows(), active.cols());
#else
        Eigen::ColPivHouseholderQR<Matrix> qr(active);
        delta = qr.solve(rhs);
#endif
        if (!delta.allFinite())
            throw std::runtime_error("nonfinite square-root global step");
        GlobalProblem trial = *problem;
        for (std::size_t node = 0; node < trial.poses.size(); ++node)
            if (offsets[node] >= 0)
                trial.poses[node] = Increment(trial.poses[node],
                    delta.segment(offsets[node], pose_dof).template cast<double>(), gravity_axis);
        double step = delta.template cast<double>().squaredNorm();
        for (const auto& block : point_blocks) {
            const Vector back_rhs = -block.residual - block.cross * delta;
            const Vector change =
                block.upper.template triangularView<Eigen::Upper>().solve(back_rhs);
            trial.points[block.point].position += change.template cast<double>();
            step += change.template cast<double>().squaredNorm();
        }
        double cost = std::numeric_limits<double>::infinity();
        try {
            cost = Cost(trial, options);
        } catch (const std::runtime_error&) {
            // A point crossing the camera plane rejects this proposal.
        }
        if (cost < result.final_cost) {
            const double improvement = result.final_cost - cost;
            *problem = std::move(trial);
            result.final_cost = cost;
            ++result.accepted_steps;
            damping = std::max(1e-9, damping / 3);
            if (step < 1e-12 || improvement < 1e-10 * (1 + cost)) {
                result.converged = true;
                break;
            }
        } else {
            ++result.rejected_steps;
            damping *= 10;
            if (step < 1e-14)
                break;
        }
    }
    return result;
}
}  // namespace

PoseSample RelativeGlobalPose(const PoseSample& first, const PoseSample& second) {
    PoseSample relative;
    relative.orientation = first.orientation.conjugate() * second.orientation;
    relative.position = first.orientation.conjugate() * (second.position - first.position);
    return relative;
}

GlobalSolverResult OptimizeGlobalMap(GlobalProblem* problem, const GlobalSolverOptions& options,
    const Eigen::Vector3d& gravity_world) {
    const Eigen::Vector3d gravity_axis = GravityAxis(gravity_world);
    if (!problem)
        throw std::runtime_error("null global problem");
    ValidateGlobalProblem(*problem, options);
    const auto begin = std::chrono::steady_clock::now();
    GlobalProblem trial = *problem;
    GlobalSolverResult result;
    if (options.float_reduction) {
        try {
            result = Solve<float>(&trial, options, gravity_axis);
            if (!result.converged && result.rejected_steps > result.accepted_steps) {
                trial = *problem;
                result = Solve<double>(&trial, options, gravity_axis);
                result.float_fallback = true;
            }
        } catch (const std::runtime_error&) {
            trial = *problem;
            result = Solve<double>(&trial, options, gravity_axis);
            result.float_fallback = true;
        }
    } else {
        result = Solve<double>(&trial, options, gravity_axis);
    }
    *problem = std::move(trial);
    result.milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}

LoopQualityResult OptimizeVerifiedGlobalMap(GlobalProblem* problem,
    const GlobalSolverOptions& options, double translation_gate, double rotation_gate,
    double minimum_switch, const Eigen::Vector3d& gravity_world, double vertical_gate) {
    if (!problem || !std::isfinite(translation_gate) || translation_gate <= 0 ||
        !std::isfinite(rotation_gate) || rotation_gate <= 0 || !std::isfinite(minimum_switch) ||
        minimum_switch < 0 || minimum_switch > 1 || !(vertical_gate > 0))
        throw std::runtime_error("invalid loop quality gates");
    const Eigen::Vector3d gravity_axis = GravityAxis(gravity_world);
    const auto begin = std::chrono::steady_clock::now();
    const GlobalProblem original = *problem;
    GlobalProblem trial = original;
    LoopQualityResult result;
    for (std::size_t pass = 0; pass <= original.edges.size(); ++pass) {
        trial.poses = original.poses;
        trial.points = original.points;
        result.solver = OptimizeGlobalMap(&trial, options, gravity_world);
        const auto before = trial.edges.size();
        trial.edges.erase(
            std::remove_if(trial.edges.begin(), trial.edges.end(),
                [&](const GlobalEdge& edge) {
                    if (!edge.loop)
                        return false;
                    const Vector6 error = EdgeError(trial.poses, edge);
                    const double lambda = options.loop_switch_scale * options.loop_switch_scale;
                    const double weight = lambda / (lambda + error.squaredNorm());
                    const auto change =
                        (trial.poses[edge.second].position - original.poses[edge.second].position) -
                        (trial.poses[edge.first].position - original.poses[edge.first].position);
                    const double vertical = std::abs(gravity_axis.dot(change));
                    const bool reject = vertical > vertical_gate ||
                        error.tail<3>().norm() * edge.translation_sigma > translation_gate ||
                        error.head<3>().norm() * edge.rotation_sigma > rotation_gate ||
                        (options.switchable_loops && weight < minimum_switch);
                    if (reject)
                        result.rejected.push_back(
                            {edge, error.tail<3>().norm() * edge.translation_sigma,
                                error.head<3>().norm() * edge.rotation_sigma, weight, vertical});
                    return reject;
                }),
            trial.edges.end());
        if (before == trial.edges.size()) {
            *problem = std::move(trial);
            result.solver.milliseconds =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                    .count();
            return result;
        }
    }
    throw std::runtime_error("loop rejection failed to terminate");
}
}  // namespace vio
