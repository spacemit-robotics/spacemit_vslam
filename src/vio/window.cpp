/**
 * @file window.cpp
 * @brief Optimize and marginalize a sliding window of poses, points and inertial states.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/window.h"

#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#ifdef VIO_WINDOW_PACKED_VERIFY
#include <cstring>
#endif
#ifdef VIO_WINDOW_SPARSE_SCATTER
#include <cstdint>
#endif
#ifdef VIO_WINDOW_PHASE_AUDIT
#include <chrono>
#include <iostream>
#endif
namespace vio {
namespace {
#ifdef VIO_WINDOW_PHASE_AUDIT
using AuditClock = std::chrono::steady_clock;

double AuditElapsed(AuditClock::time_point start) {
    return std::chrono::duration<double, std::milli>(AuditClock::now() - start).count();
}

template <class F>
auto AuditCall(double& milliseconds, F&& function) {
    const auto start = AuditClock::now();
    try {
        auto value = function();
        milliseconds += AuditElapsed(start);
        return value;
    } catch (...) {
        milliseconds += AuditElapsed(start);
        throw;
    }
}
#endif
struct PointNormal {
    Eigen::Matrix3d h = Eigen::Matrix3d::Zero();
    Eigen::Vector3d g = Eigen::Vector3d::Zero();
    Eigen::MatrixXd cross;
    std::uint32_t observed_states = 0;
#ifdef VIO_WINDOW_SPARSE_SCATTER
    std::vector<int> observed_rows;
#endif
};

struct LineNormal {
    Eigen::Matrix4d h = Eigen::Matrix4d::Zero();
    Eigen::Vector4d g = Eigen::Vector4d::Zero();
    Eigen::MatrixXd cross;
};

struct Normal {
    Eigen::MatrixXd h;
    Eigen::VectorXd g;
    std::vector<PointNormal> points;
    std::vector<LineNormal> lines;
    double cost = 0;
    double constant = 0;
};

void ValidateWindowProblem(const WindowProblem& problem, const WindowOptions& options) {
    if (problem.states.size() < 2 || problem.states.size() > 20 || problem.points.size() > 1000 ||
        problem.lines.size() > 80 || problem.line_observations.size() > 3200 ||
        problem.cameras.empty() ||
        (problem.observations.empty() && problem.prior.anchors.empty()) ||
        !problem.gravity.allFinite() || options.max_iterations < 1 ||
        options.max_iterations > 100 || !std::isfinite(options.initial_damping) ||
        options.initial_damping <= 0 || !std::isfinite(options.huber) || options.huber <= 0 ||
        !std::isfinite(options.gradient_tolerance) || options.gradient_tolerance <= 0)
        throw std::runtime_error("invalid VI window");
    std::vector<bool> connected(problem.states.size(), false),
        edge_seen(problem.states.size(), false);
    if (problem.prior.anchors.empty())
        connected[0] = true;
    else {
        LinearizeWindowPrior(problem.prior, problem.states);
        for (auto index : problem.prior.state_indices)
            connected[index] = true;
    }
    for (const auto& edge : problem.imu) {
        if (edge.first >= problem.states.size() || edge.second >= problem.states.size() ||
            edge.second != edge.first + 1 || edge_seen[edge.first])
            throw std::runtime_error("invalid or duplicate IMU edge");
        edge_seen[edge.first] = true;
    }
    for (std::size_t pass = 0; pass < problem.states.size(); ++pass)
        for (const auto& edge : problem.imu)
            if (connected[edge.first] || connected[edge.second])
                connected[edge.first] = connected[edge.second] = true;
    for (bool is_connected : connected)
        if (!is_connected)
            throw std::runtime_error("state disconnected from anchor/prior");
    std::vector<int> counts(problem.points.size(), 0);
    for (const auto& obs : problem.observations) {
        if (obs.state >= problem.states.size() || obs.point >= problem.points.size() ||
            obs.camera >= problem.cameras.size())
            throw std::runtime_error("window observation index out of range");
        ++counts[obs.point];
    }
    for (auto count : counts)
        if (count < 2)
            throw std::runtime_error("landmark requires multiple observations");
    std::vector<int> line_counts(problem.lines.size(), 0);
    for (const auto& line : problem.lines)
        ValidateSpatialLine(line);
    for (const auto& obs : problem.line_observations) {
        if (obs.state >= problem.states.size() || obs.line >= problem.lines.size() ||
            obs.camera >= problem.cameras.size())
            throw std::runtime_error("line observation index out of range");
        ++line_counts[obs.line];
    }
    for (auto count : line_counts)
        if (count < 2)
            throw std::runtime_error("line requires multiple views");
}

Normal BuildNormalSystem(const WindowProblem& problem, double huber) {
    const int ns = static_cast<int>(problem.states.size()) * 15;
    Normal system;
    system.h = Eigen::MatrixXd::Zero(ns, ns);
    system.g = Eigen::VectorXd::Zero(ns);
    system.points.resize(problem.points.size());
    for (auto& point : system.points)
        point.cross = Eigen::MatrixXd::Zero(6 * problem.states.size(), 3);
    for (const auto& obs : problem.observations) {
        const auto& camera = problem.cameras[obs.camera];
        const auto factor = Reproject(problem.states[obs.state], problem.points[obs.point],
            obs.pixel, camera.intrinsics, camera.extrinsics, obs.sigma);
        const double norm = factor.residual.norm(),
                    weight = norm > huber ? std::sqrt(huber / norm) : 1.0;
        system.cost += norm <= huber ? 0.5 * norm * norm : huber * (norm - 0.5 * huber);
        // Visual factors touch rotation and position only. Keep their six
        // columns compact; velocity and bias columns receive IMU/prior terms.
        const Eigen::Matrix<double, 2, 6> js = factor.pose_jacobian * weight;
        const Eigen::Matrix<double, 2, 3> jp = factor.point_jacobian * weight;
        const Eigen::Vector2d residual = factor.residual * weight;
        const int offset = static_cast<int>(obs.state) * 15;
        const Eigen::Matrix<double, 6, 6> h = js.transpose() * js;
        const Eigen::Matrix<double, 6, 1> g = js.transpose() * residual;
        system.h.block<3, 3>(offset, offset) += h.topLeftCorner<3, 3>();
        system.h.block<3, 3>(offset, offset + 6) += h.topRightCorner<3, 3>();
        system.h.block<3, 3>(offset + 6, offset) += h.bottomLeftCorner<3, 3>();
        system.h.block<3, 3>(offset + 6, offset + 6) += h.bottomRightCorner<3, 3>();
        system.g.segment<3>(offset) += g.head<3>();
        system.g.segment<3>(offset + 6) += g.tail<3>();
        auto& point = system.points[obs.point];
        // Record which states actually observe this landmark. Rows of an
        // unobserved state stay exactly zero in cross, so the solver may form
        // the Schur contribution on the observed subset alone.
        point.observed_states |= std::uint32_t{1} << obs.state;
        point.h += jp.transpose() * jp;
        point.g += jp.transpose() * residual;
        point.cross.block<3, 3>(6 * obs.state, 0) += js.leftCols<3>().transpose() * jp;
        point.cross.block<3, 3>(6 * obs.state + 3, 0) += js.rightCols<3>().transpose() * jp;
    }
#ifdef VIO_WINDOW_SPARSE_SCATTER
    for (auto& point : system.points) {
        auto& rows = point.observed_rows;
        for (std::size_t state = 0; state < problem.states.size(); ++state)
            if (point.observed_states & (std::uint32_t{1} << state))
                for (int row = 0; row < 6; ++row)
                    rows.push_back(6 * state + row);
    }
#endif
    system.lines.resize(problem.lines.size());
    for (auto& line : system.lines)
        line.cross = Eigen::MatrixXd::Zero(6 * problem.states.size(), 4);
    for (const auto& obs : problem.line_observations) {
        const auto& camera = problem.cameras[obs.camera];
        const auto factor = ReprojectLine(problem.states[obs.state], problem.lines[obs.line],
            obs.first, obs.second, camera.intrinsics, camera.extrinsics, obs.sigma);
        const double norm = factor.residual.norm(),
                    weight = norm > huber ? std::sqrt(huber / norm) : 1;
        system.cost += norm <= huber ? 0.5 * norm * norm : huber * (norm - 0.5 * huber);
        const Eigen::Matrix<double, 2, 6> js = weight * factor.pose_jacobian;
        const Eigen::Matrix<double, 2, 4> jl = weight * factor.line_jacobian;
        const Eigen::Vector2d residual = weight * factor.residual;
        const Eigen::Matrix<double, 6, 6> h = js.transpose() * js;
        const Eigen::Matrix<double, 6, 1> g = js.transpose() * residual;
        const int offset = 15 * obs.state;
        system.h.block<3, 3>(offset, offset) += h.topLeftCorner<3, 3>();
        system.h.block<3, 3>(offset, offset + 6) += h.topRightCorner<3, 3>();
        system.h.block<3, 3>(offset + 6, offset) += h.bottomLeftCorner<3, 3>();
        system.h.block<3, 3>(offset + 6, offset + 6) += h.bottomRightCorner<3, 3>();
        system.g.segment<3>(offset) += g.head<3>();
        system.g.segment<3>(offset + 6) += g.tail<3>();
        auto& line = system.lines[obs.line];
        line.h.noalias() += jl.transpose() * jl;
        line.g.noalias() += jl.transpose() * residual;
        line.cross.block<3, 4>(6 * obs.state, 0).noalias() += js.leftCols<3>().transpose() * jl;
        line.cross.block<3, 4>(6 * obs.state + 3, 0).noalias() +=
            js.rightCols<3>().transpose() * jl;
    }
    for (const auto& edge : problem.imu) {
        const auto factor = LinearizeImu(problem.states[edge.first], problem.states[edge.second],
            edge.measurement, problem.gravity);
        const int first_offset = static_cast<int>(edge.first) * 15,
                second_offset = static_cast<int>(edge.second) * 15;
        system.cost += 0.5 * factor.residual.squaredNorm();
        system.h.block<15, 15>(first_offset, first_offset) +=
            factor.first_jacobian.transpose() * factor.first_jacobian;
        system.h.block<15, 15>(second_offset, second_offset) +=
            factor.second_jacobian.transpose() * factor.second_jacobian;
        const Eigen::Matrix<double, 15, 15> cross =
            factor.first_jacobian.transpose() * factor.second_jacobian;
        system.h.block<15, 15>(first_offset, second_offset) += cross;
        system.h.block<15, 15>(second_offset, first_offset) += cross.transpose();
        system.g.segment<15>(first_offset) += factor.first_jacobian.transpose() * factor.residual;
        system.g.segment<15>(second_offset) += factor.second_jacobian.transpose() * factor.residual;
    }
    if (!problem.prior.anchors.empty()) {
        const auto factor = LinearizeWindowPrior(problem.prior, problem.states);
        // Keep state-independent history out of LM comparisons. Adding it to
        // both trial costs can round away an otherwise resolvable decrease.
        system.cost += 0.5 * factor.residual.squaredNorm();
        system.constant = factor.constant;
        system.h += factor.jacobian.transpose() * factor.jacobian;
        system.g += factor.jacobian.transpose() * factor.residual;
    }
    if (!std::isfinite(system.cost) || !std::isfinite(system.cost + system.constant) ||
        !system.h.allFinite() || !system.g.allFinite())
        throw std::runtime_error("invalid window normal equations");
    return system;
}

QuadraticPrior BuildMarginalPrior(const WindowProblem& problem, double huber,
    const std::vector<int>& active, const std::vector<int>& eliminated) {
    const int ns = static_cast<int>(problem.states.size()) * 15;
    const int prior_rows =
        problem.prior.anchors.empty() ? 0 : problem.prior.quadratic.residual.size();
    const int maximum_rows = 2 * problem.observations.size() +
        2 * problem.line_observations.size() + 15 * problem.imu.size() + prior_rows;
    Eigen::MatrixXd j = Eigen::MatrixXd::Zero(maximum_rows, ns);
    Eigen::VectorXd residual = Eigen::VectorXd::Zero(maximum_rows);
    int cursor = 0;
    double constant = 0;
    std::vector<std::vector<const WindowObservation*>> groups(problem.points.size());
    for (const auto& obs : problem.observations)
        groups[obs.point].push_back(&obs);
    for (std::size_t point = 0; point < groups.size(); ++point) {
        const auto& observations = groups[point];
        // Only pose columns of states observing this point are nonzero.
        // Keep the eliminated point matrix and its rank decision unchanged.
        std::vector<int> slots(problem.states.size(), -1);
        for (const auto* observation : observations)
            slots[observation->state] = 0;
        int count = 0;
        for (auto& slot : slots)
            if (slot == 0)
                slot = count++;
        Eigen::MatrixXd local = Eigen::MatrixXd::Zero(2 * observations.size(), 3 + 6 * count);
        Eigen::VectorXd values(2 * observations.size());
        for (std::size_t i = 0; i < observations.size(); ++i) {
            const auto& obs = *observations[i];
            const auto& camera = problem.cameras[obs.camera];
            const auto factor = Reproject(problem.states[obs.state], problem.points[point],
                obs.pixel, camera.intrinsics, camera.extrinsics, obs.sigma);
            const double norm = factor.residual.norm(),
                        weight = norm > huber ? std::sqrt(huber / norm) : 1;
            const double cost = norm <= huber ? 0.5 * norm * norm : huber * (norm - 0.5 * huber);
            constant += cost - 0.5 * weight * weight * factor.residual.squaredNorm();
            local.block<2, 3>(2 * i, 0) = weight * factor.point_jacobian;
            local.block<2, 3>(2 * i, 3 + 6 * slots[obs.state]) =
                weight * factor.pose_jacobian.leftCols<3>();
            local.block<2, 3>(2 * i, 6 + 6 * slots[obs.state]) =
                weight * factor.pose_jacobian.rightCols<3>();
            values.segment<2>(2 * i) = weight * factor.residual;
        }
        const auto reduced = MarginalizeLeastSquares(local, values, 0, {0, 1, 2});
        for (std::size_t state = 0; state < slots.size(); ++state)
            if (slots[state] >= 0) {
                j.block(cursor, 15 * state, reduced.jacobian.rows(), 3) =
                    reduced.jacobian.middleCols(6 * slots[state], 3);
                j.block(cursor, 15 * state + 6, reduced.jacobian.rows(), 3) =
                    reduced.jacobian.middleCols(6 * slots[state] + 3, 3);
            }
        residual.segment(cursor, reduced.residual.size()) = reduced.residual;
        cursor += reduced.residual.size();
    }
    std::vector<std::vector<const WindowLineObservation*>> line_groups(problem.lines.size());
    for (const auto& obs : problem.line_observations)
        line_groups[obs.line].push_back(&obs);
    for (std::size_t line = 0; line < line_groups.size(); ++line) {
        const auto& observations = line_groups[line];
        Eigen::MatrixXd local = Eigen::MatrixXd::Zero(2 * observations.size(), 4 + ns);
        Eigen::VectorXd values(2 * observations.size());
        for (std::size_t i = 0; i < observations.size(); ++i) {
            const auto& obs = *observations[i];
            const auto& camera = problem.cameras[obs.camera];
            const auto factor = ReprojectLine(problem.states[obs.state], problem.lines[line],
                obs.first, obs.second, camera.intrinsics, camera.extrinsics, obs.sigma);
            const double norm = factor.residual.norm(),
                        weight = norm > huber ? std::sqrt(huber / norm) : 1;
            const double cost = norm <= huber ? 0.5 * norm * norm : huber * (norm - 0.5 * huber);
            constant += cost - 0.5 * weight * weight * factor.residual.squaredNorm();
            local.block<2, 4>(2 * i, 0) = weight * factor.line_jacobian;
            local.block<2, 3>(2 * i, 4 + 15 * obs.state) =
                weight * factor.pose_jacobian.leftCols<3>();
            local.block<2, 3>(2 * i, 10 + 15 * obs.state) =
                weight * factor.pose_jacobian.rightCols<3>();
            values.segment<2>(2 * i) = weight * factor.residual;
        }
        const auto reduced = MarginalizeLeastSquares(local, values, 0, {0, 1, 2, 3});
        j.middleRows(cursor, reduced.jacobian.rows()) = reduced.jacobian;
        residual.segment(cursor, reduced.residual.size()) = reduced.residual;
        cursor += reduced.residual.size();
    }
    for (const auto& edge : problem.imu) {
        const auto factor = LinearizeImu(problem.states[edge.first], problem.states[edge.second],
            edge.measurement, problem.gravity);
        j.block<15, 15>(cursor, 15 * edge.first) = factor.first_jacobian;
        j.block<15, 15>(cursor, 15 * edge.second) = factor.second_jacobian;
        residual.segment<15>(cursor) = factor.residual;
        cursor += 15;
    }
    if (!problem.prior.anchors.empty()) {
        const auto factor = LinearizeWindowPrior(problem.prior, problem.states);
        j.middleRows(cursor, factor.jacobian.rows()) = factor.jacobian;
        residual.segment(cursor, factor.residual.size()) = factor.residual;
        cursor += factor.residual.size();
        constant += factor.constant;
    }
    Eigen::MatrixXd selected(cursor, active.size());
    for (std::size_t i = 0; i < active.size(); ++i)
        selected.col(i) = j.col(active[i]).head(cursor);
    return MarginalizeLeastSquares(selected, residual.head(cursor), constant, eliminated);
}

void UpdateState(InertialState* state, const Eigen::Matrix<double, 15, 1>& d) {
    const double angle = d.head<3>().norm();
    if (angle > 0)
        state->world_from_body = (state->world_from_body *
            Eigen::Quaterniond(Eigen::AngleAxisd(angle, d.head<3>() / angle)))
                                    .normalized();
    state->velocity += d.segment<3>(3);
    state->position += d.segment<3>(6);
    state->gyro_bias += d.segment<3>(9);
    state->accel_bias += d.segment<3>(12);
}
}  // namespace

const char* WindowStopName(WindowStop stop) {
    switch (stop) {
        case WindowStop::kGradient:
            return "gradient";
        case WindowStop::kStep:
            return "step";
        case WindowStop::kStalled:
            return "stalled";
        case WindowStop::kIterationLimit:
            return "iteration_limit";
    }
    throw std::runtime_error("invalid window termination code");
}

WindowResult OptimizeWindow(WindowProblem* problem, const WindowOptions& options) {
#ifdef VIO_WINDOW_PHASE_AUDIT
    const auto audit_total = AuditClock::now();
    double audit_initial = 0, audit_schur = 0, audit_solve = 0, audit_apply = 0, audit_trial = 0;
    std::size_t audit_builds = 1, audit_attempts = 0;
#endif
    ConfigureNumericalExecution();
    if (!problem)
        throw std::runtime_error("null window");
    ValidateWindowProblem(*problem, options);
    const int size = static_cast<int>(problem->states.size()) * 15;
    std::vector<int> active;
    for (int i = 0; i < size; ++i)
        if (!problem->prior.anchors.empty() || !(i < 3 || (i >= 6 && i < 9)))
            active.push_back(i);
    const int reduced_size = static_cast<int>(active.size());
    std::vector<int> pose_columns;
    for (int i = 0; i < size; ++i)
        if (i % 15 < 3 || (i % 15 >= 6 && i % 15 < 9))
            pose_columns.push_back(i);
    WindowResult result;
#ifdef VIO_WINDOW_PHASE_AUDIT
    auto normal = AuditCall(
        audit_initial, [&]() { return BuildNormalSystem(*problem, options.huber); });
#else
    auto normal = BuildNormalSystem(*problem, options.huber);
#endif
    result.initial_cost = result.final_cost = normal.cost + normal.constant;
    auto scaled_gradient = [&](const Normal& system) {
        double value = 0;
        for (int i : active)
            value =
                std::max(value, std::abs(system.g[i]) / std::sqrt(std::max(1e-30, system.h(i, i))));
        for (const auto& point : system.points)
            for (int i = 0; i < 3; ++i)
                value = std::max(
                    value, std::abs(point.g[i]) / std::sqrt(std::max(1e-30, point.h(i, i))));
        for (const auto& line : system.lines)
            for (int i = 0; i < 4; ++i)
                value =
                    std::max(value, std::abs(line.g[i]) / std::sqrt(std::max(1e-30, line.h(i, i))));
        return value;
    };
    // Window topology is fixed throughout this solve. Reuse the per-landmark
    // Schur workspaces instead of allocating them for every point and trial.
    Eigen::MatrixXd projected(pose_columns.size(), 3);
    Eigen::MatrixXd contribution(pose_columns.size(), pose_columns.size());
    Eigen::VectorXd gradient_contribution(pose_columns.size());
    // Compact per-landmark workspaces: a landmark is observed by a handful of
    // states inside a six-state window, so the dense pose width is mostly zero.
    // Sizing them for the largest admitted window keeps the solve allocation
    // free while letting each landmark touch only its own rows.
    const Eigen::Index compact_width = 6 * static_cast<Eigen::Index>(problem->states.size()) + 6;
    Eigen::MatrixXd compact_cross(compact_width, 3);
    Eigen::MatrixXd compact_projected(compact_width, 3);
    Eigen::MatrixXd compact_contribution(compact_width, compact_width);
    Eigen::VectorXd compact_gradient(compact_width);
    std::vector<int> compact_states;
    compact_states.reserve(problem->states.size());
    std::vector<Eigen::Matrix3d> inverse;
    inverse.reserve(normal.points.size());
    std::vector<Eigen::Matrix4d> line_inverse;
    Eigen::MatrixXd line_projected(pose_columns.size(), 4);
    double damping = options.initial_damping;
    for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
        const double gradient = scaled_gradient(normal);
        if (gradient < options.gradient_tolerance) {
            result.converged = true;
            result.stop = WindowStop::kGradient;
            break;
        }
        ++result.iterations;
        bool accepted = false;
        for (int attempt = 0; attempt < 10; ++attempt) {
#ifdef VIO_WINDOW_PHASE_AUDIT
            auto audit_mark = AuditClock::now();
            ++audit_attempts;
#endif
            Eigen::MatrixXd schur = normal.h;
            Eigen::VectorXd g = normal.g;
            for (int i = 0; i < size; ++i)
                schur(i, i) += damping * std::max(1.0, normal.h(i, i));
#ifdef VIO_WINDOW_PACKED_UPDATE
            // Keep the point update order, but subtract into contiguous pose storage.
            // Non-pose IMU/prior blocks stay in schur. No Eigen ABI change is needed.
            const Eigen::Index pose_size = pose_columns.size();
            Eigen::MatrixXd packed(pose_size, pose_size);
            for (Eigen::Index col = 0; col < pose_size; ++col)
                for (Eigen::Index row = 0; row < pose_size; ++row)
                    packed(row, col) = schur(pose_columns[row], pose_columns[col]);
#ifdef VIO_WINDOW_PACKED_VERIFY
            Eigen::MatrixXd reference = packed;
#endif
#endif
            inverse.clear();
            for (const auto& point : normal.points) {
                Eigen::Matrix3d h = point.h;
                h.diagonal() += damping * point.h.diagonal().cwiseMax(1.0);
                Eigen::LLT<Eigen::Matrix3d> llt(h);
                if (llt.info() != Eigen::Success)
                    throw std::runtime_error("landmark block not positive definite");
                inverse.push_back(llt.solve(Eigen::Matrix3d::Identity()));
#ifdef VIO_WINDOW_PACKED_UPDATE
#if defined(VIO_WINDOW_PACKED_VERIFY)
                projected.noalias() = point.cross * inverse.back();
                contribution.noalias() = projected * point.cross.transpose();
                gradient_contribution.noalias() = projected * point.g;
                for (std::size_t row = 0; row < pose_columns.size(); ++row)
                    g[pose_columns[row]] -= gradient_contribution[row];
                for (Eigen::Index col = 0; col < pose_size; ++col)
                    for (Eigen::Index row = 0; row < pose_size; ++row)
                        reference(row, col) -= contribution(row, col);
                double* destination = packed.data();
                const double* source = contribution.data();
                for (Eigen::Index i = 0; i < packed.size(); ++i)
                    destination[i] -= source[i];
#else
                // Touch only the states that actually observe this landmark.
                // Unobserved rows of cross are exactly zero, so the compact
                // product and its scatter are bit-identical to the dense form
                // while the work shrinks from the window width to the local
                // observation count.
                compact_states.clear();
                for (std::size_t state = 0; state < problem->states.size(); ++state)
                    if (point.observed_states & (std::uint32_t{1} << state))
                        compact_states.push_back(static_cast<int>(state));
                const Eigen::Index rows = 6 * static_cast<Eigen::Index>(compact_states.size());
                if (rows > 0) {
                    for (std::size_t k = 0; k < compact_states.size(); ++k) {
                        const Eigen::Index source_base =
                            6 * static_cast<Eigen::Index>(compact_states[k]);
                        for (Eigen::Index row = 0; row < 6; ++row)
                            for (Eigen::Index col = 0; col < 3; ++col)
                                compact_cross(6 * static_cast<Eigen::Index>(k) + row, col) =
                                    point.cross(source_base + row, col);
                    }
                    const auto cross_rows = compact_cross.topLeftCorner(rows, 3);
                    auto projected_rows = compact_projected.topLeftCorner(rows, 3);
                    auto contribution_rows = compact_contribution.topLeftCorner(rows, rows);
                    auto gradient_rows = compact_gradient.head(rows);
                    projected_rows.noalias() = cross_rows * inverse.back();
                    contribution_rows.noalias() = projected_rows * cross_rows.transpose();
                    gradient_rows.noalias() = projected_rows * point.g;
                    for (std::size_t k = 0; k < compact_states.size(); ++k) {
                        const Eigen::Index row_base =
                            6 * static_cast<Eigen::Index>(compact_states[k]);
                        const Eigen::Index k_base = 6 * static_cast<Eigen::Index>(k);
                        for (Eigen::Index row = 0; row < 6; ++row)
                            g[pose_columns[row_base + row]] -= gradient_rows[k_base + row];
                        for (std::size_t j = 0; j < compact_states.size(); ++j) {
                            const Eigen::Index col_base =
                                6 * static_cast<Eigen::Index>(compact_states[j]);
                            const Eigen::Index j_base = 6 * static_cast<Eigen::Index>(j);
                            for (Eigen::Index col = 0; col < 6; ++col)
                                for (Eigen::Index row = 0; row < 6; ++row)
                                    packed(row_base + row, col_base + col) -=
                                        contribution_rows(k_base + row, j_base + col);
                        }
                    }
                }
#endif
#elif defined(VIO_WINDOW_SPARSE_SCATTER)
                projected.noalias() = point.cross * inverse.back();
                contribution.noalias() = projected * point.cross.transpose();
                gradient_contribution.noalias() = projected * point.g;
                for (int row : point.observed_rows)
                    g[pose_columns[row]] -= gradient_contribution[row];
                for (int col : point.observed_rows)
                    for (int row : point.observed_rows)
                        schur(pose_columns[row], pose_columns[col]) -= contribution(row, col);
#else
                projected.noalias() = point.cross * inverse.back();
                contribution.noalias() = projected * point.cross.transpose();
                gradient_contribution.noalias() = projected * point.g;
                for (std::size_t row = 0; row < pose_columns.size(); ++row)
                    g[pose_columns[row]] -= gradient_contribution[row];
                for (std::size_t col = 0; col < pose_columns.size(); ++col)
                    for (std::size_t row = 0; row < pose_columns.size(); ++row)
                        schur(pose_columns[row], pose_columns[col]) -= contribution(row, col);
#endif
            }
#ifdef VIO_WINDOW_PACKED_UPDATE
#ifdef VIO_WINDOW_PACKED_VERIFY
            if (std::memcmp(reference.data(), packed.data(), packed.size() * sizeof(double)))
                throw std::runtime_error("packed Schur differs from scalar reference");
#endif
            for (Eigen::Index col = 0; col < pose_size; ++col)
                for (Eigen::Index row = 0; row < pose_size; ++row)
                    schur(pose_columns[row], pose_columns[col]) = packed(row, col);
#endif
            line_inverse.clear();
            for (const auto& line : normal.lines) {
                Eigen::Matrix4d h = line.h;
                h.diagonal() += damping * line.h.diagonal().cwiseMax(1.0);
                Eigen::LLT<Eigen::Matrix4d> llt(h);
                if (llt.info() != Eigen::Success)
                    throw std::runtime_error("line Schur block not positive definite");
                line_inverse.push_back(llt.solve(Eigen::Matrix4d::Identity()));
                line_projected.noalias() = line.cross * line_inverse.back();
                contribution.noalias() = line_projected * line.cross.transpose();
                gradient_contribution.noalias() = line_projected * line.g;
                for (std::size_t row = 0; row < pose_columns.size(); ++row) {
                    g[pose_columns[row]] -= gradient_contribution[row];
                    for (std::size_t col = 0; col < pose_columns.size(); ++col)
                        schur(pose_columns[row], pose_columns[col]) -= contribution(row, col);
                }
            }
#ifdef VIO_WINDOW_PHASE_AUDIT
            audit_schur += AuditElapsed(audit_mark);
            audit_mark = AuditClock::now();
#endif
            Eigen::MatrixXd reduced(reduced_size, reduced_size);
            Eigen::VectorXd rhs(reduced_size);
            for (int row = 0; row < reduced_size; ++row) {
                rhs[row] = -g[active[row]];
                for (int col = 0; col < reduced_size; ++col)
                    reduced(row, col) = schur(active[row], active[col]);
            }
            reduced = (0.5 * (reduced + reduced.transpose())).eval();
            Eigen::LLT<Eigen::MatrixXd> llt(reduced);
            if (llt.info() != Eigen::Success) {
#ifdef VIO_WINDOW_PHASE_AUDIT
                audit_solve += AuditElapsed(audit_mark);
#endif
                damping *= 10;
                ++result.rejected_steps;
                continue;
            }
            const Eigen::VectorXd solution = llt.solve(rhs);
            Eigen::VectorXd step = Eigen::VectorXd::Zero(size);
            for (int row = 0; row < reduced_size; ++row)
                step[active[row]] = solution[row];
            if (!step.allFinite())
                throw std::runtime_error("invalid window step");
#ifdef VIO_WINDOW_PHASE_AUDIT
            audit_solve += AuditElapsed(audit_mark);
            audit_mark = AuditClock::now();
#endif
            WindowProblem candidate = *problem;
            for (std::size_t i = 0; i < candidate.states.size(); ++i)
                UpdateState(&candidate.states[i], step.segment<15>(15 * i));
            double step_norm = step.squaredNorm();
            Eigen::VectorXd pose_step(pose_columns.size());
            for (std::size_t i = 0; i < pose_columns.size(); ++i)
                pose_step[i] = step[pose_columns[i]];
            for (std::size_t i = 0; i < candidate.points.size(); ++i) {
                const Eigen::Vector3d d = -inverse[i] *
                    (normal.points[i].g + normal.points[i].cross.transpose() * pose_step);
                candidate.points[i] += d;
                step_norm += d.squaredNorm();
            }
            bool valid_lines = true;
            try {
                for (std::size_t i = 0; i < candidate.lines.size(); ++i) {
                    const Eigen::Vector4d d = -line_inverse[i] *
                        (normal.lines[i].g + normal.lines[i].cross.transpose() * pose_step);
                    candidate.lines[i] = RetractLine(candidate.lines[i], d);
                    step_norm += d.squaredNorm();
                }
            } catch (const std::runtime_error&) {
                valid_lines = false;
            }
            if (!valid_lines) {
                damping *= 10;
                ++result.rejected_steps;
                continue;
            }
#ifdef VIO_WINDOW_PHASE_AUDIT
            audit_apply += AuditElapsed(audit_mark);
#endif
            try {
#ifdef VIO_WINDOW_PHASE_AUDIT
                ++audit_builds;
                auto next = AuditCall(
                    audit_trial, [&]() { return BuildNormalSystem(candidate, options.huber); });
#else
                auto next = BuildNormalSystem(candidate, options.huber);
#endif
                if (next.cost < normal.cost) {
                    *problem = std::move(candidate);
                    normal = std::move(next);
                    result.final_cost = normal.cost + normal.constant;
                    ++result.accepted_steps;
                    damping = std::max(1e-12, damping / 3);
                    accepted = true;
                    if (step_norm < 1e-16) {
                        result.converged = scaled_gradient(normal) < options.gradient_tolerance;
                        result.stop = WindowStop::kStep;
                    }
                    break;
                }
            } catch (const std::runtime_error&) { /* Invalid trial geometry: keep accepted state. */
            }
            damping *= 10;
            ++result.rejected_steps;
        }
        if (!accepted) {
            result.stop = WindowStop::kStalled;
            break;
        }
        if (result.converged || result.stop == WindowStop::kStep)
            break;
    }
    for (int i : active)
        result.final_gradient_inf = std::max(result.final_gradient_inf, std::abs(normal.g[i]));
    for (const auto& point : normal.points)
        result.final_gradient_inf =
            std::max(result.final_gradient_inf, point.g.cwiseAbs().maxCoeff());
    for (const auto& line : normal.lines)
        result.final_gradient_inf =
            std::max(result.final_gradient_inf, line.g.cwiseAbs().maxCoeff());
    result.final_scaled_gradient_inf = scaled_gradient(normal);
    // The last accepted step may reach stationarity exactly at the iteration
    // budget. Report the criterion at the returned state without another step.
    if (result.final_scaled_gradient_inf < options.gradient_tolerance) {
        result.converged = true;
        result.stop = WindowStop::kGradient;
    }
#ifdef VIO_WINDOW_PHASE_AUDIT
    std::cerr << "window_phase: initial_build_ms=" << audit_initial << " schur_ms=" << audit_schur
            << " reduced_solve_ms=" << audit_solve << " trial_apply_ms=" << audit_apply
            << " trial_build_ms=" << audit_trial << " total_ms=" << AuditElapsed(audit_total)
            << " normal_builds=" << audit_builds << " attempts=" << audit_attempts
            << " states=" << problem->states.size() << " points=" << problem->points.size()
            << " observations=" << problem->observations.size()
            << " accepted_steps=" << result.accepted_steps
            << " rejected_steps=" << result.rejected_steps << '\n';
#endif
    return result;
}

WindowShiftResult MarginalizeOldest(WindowProblem* problem, double huber) {
    if (!problem || problem->states.size() < 3)
        throw std::runtime_error("shift requires at least three states");
    WindowOptions options;
    options.huber = huber;
    ValidateWindowProblem(*problem, options);
    WindowProblem consumed;
    consumed.states = problem->states;
    consumed.cameras = problem->cameras;
    consumed.gravity = problem->gravity;
    consumed.prior = problem->prior;
    std::vector<bool> drop(problem->points.size(), false);
    for (const auto& obs : problem->observations)
        if (obs.state == 0)
            drop[obs.point] = true;
    std::vector<int> removed_map(drop.size(), -1), kept_map(drop.size(), -1);
    WindowShiftResult result;
    WindowProblem shifted;
    shifted.cameras = problem->cameras;
    shifted.gravity = problem->gravity;
    shifted.states.assign(problem->states.begin() + 1, problem->states.end());
    for (std::size_t i = 0; i < drop.size(); ++i) {
        if (drop[i]) {
            removed_map[i] = consumed.points.size();
            consumed.points.push_back(problem->points[i]);
            ++result.removed_points;
        } else {
            kept_map[i] = shifted.points.size();
            shifted.points.push_back(problem->points[i]);
        }
    }
    for (auto obs : problem->observations) {
        if (drop[obs.point]) {
            obs.point = removed_map[obs.point];
            consumed.observations.push_back(obs);
            ++result.consumed_observations;
        } else {
            --obs.state;
            obs.point = kept_map[obs.point];
            shifted.observations.push_back(obs);
        }
    }
    std::vector<bool> drop_lines(problem->lines.size(), false);
    for (const auto& obs : problem->line_observations)
        if (obs.state == 0)
            drop_lines[obs.line] = true;
    std::vector<int> removed_lines(drop_lines.size(), -1), kept_lines(drop_lines.size(), -1);
    for (std::size_t i = 0; i < drop_lines.size(); ++i) {
        if (drop_lines[i]) {
            removed_lines[i] = consumed.lines.size();
            consumed.lines.push_back(problem->lines[i]);
            ++result.removed_lines;
        } else {
            kept_lines[i] = shifted.lines.size();
            shifted.lines.push_back(problem->lines[i]);
        }
    }
    for (auto obs : problem->line_observations) {
        if (drop_lines[obs.line]) {
            obs.line = removed_lines[obs.line];
            consumed.line_observations.push_back(obs);
            ++result.consumed_line_observations;
        } else {
            --obs.state;
            obs.line = kept_lines[obs.line];
            shifted.line_observations.push_back(obs);
        }
    }
    for (auto edge : problem->imu) {
        if (edge.first == 0) {
            consumed.imu.push_back(edge);
            ++result.consumed_imu;
        } else {
            --edge.first;
            --edge.second;
            shifted.imu.push_back(edge);
        }
    }
    std::vector<int> active;
    const int size = problem->states.size() * 15;
    for (int i = 0; i < size; ++i)
        if (!problem->prior.anchors.empty() || !(i < 3 || (i >= 6 && i < 9)))
            active.push_back(i);
    std::vector<int> eliminated;
    for (std::size_t i = 0; i < active.size(); ++i)
        if (active[i] < 15)
            eliminated.push_back(i);
    shifted.prior.quadratic = BuildMarginalPrior(consumed, huber, active, eliminated);
    shifted.prior.anchors = shifted.states;
    for (std::size_t i = 0; i < shifted.states.size(); ++i)
        shifted.prior.state_indices.push_back(i);
    ValidateWindowProblem(shifted, options);
    *problem = std::move(shifted);
    return result;
}
}  // namespace vio
