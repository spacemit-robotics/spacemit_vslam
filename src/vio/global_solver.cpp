/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file global_solver.cpp
 * @brief Self-written square-root point elimination and relative pose refinement.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/global_solver.h"
#ifdef VIO_GLOBAL_EXPLICIT_QR
#include "vio/global_qr.h"
#endif

#include <Eigen/Eigenvalues>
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
    if (problem.poses.empty() || problem.poses.size() > 512 || problem.points.size() > 8192 ||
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

struct PointSighting {
    std::size_t state = 0, camera = 0;
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
};
// Camera centre and unit ray in the map frame for one pixel observation.
bool PixelRay(const GlobalProblem& problem, const PointSighting& s, Eigen::Vector3d* centre,
    Eigen::Vector3d* ray) {
    const auto& camera = problem.cameras[s.camera];
    const auto& pose = problem.poses[s.state];
    const auto& k = camera.intrinsics;
    if (!std::isfinite(k.fx) || !std::isfinite(k.fy) || k.fx <= 0 || k.fy <= 0)
        return false;
    const Eigen::Vector3d camera_point(
        (s.pixel.x() - k.cx) / k.fx, (s.pixel.y() - k.cy) / k.fy, 1.0);
    const Eigen::Matrix3d world_from_camera =
        pose.orientation.toRotationMatrix() * camera.extrinsics.body_from_camera.toRotationMatrix();
    const Eigen::Vector3d origin = pose.position +
        pose.orientation.toRotationMatrix() * camera.extrinsics.camera_origin_in_body;
    const Eigen::Vector3d direction = world_from_camera * camera_point;
    if (!direction.allFinite() || direction.squaredNorm() <= 1e-12)
        return false;
    *centre = origin;
    *ray = direction.normalized();
    return true;
}

// Linear multi-view triangulation: the point minimising the sum of squared
// distances to every viewing ray. Closed form, no depth prior, no seed needed.
bool TriangulateLinear(const GlobalProblem& problem, const std::vector<PointSighting>& sightings,
    const std::vector<char>& active, Eigen::Vector3d* point) {
    Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    int used = 0;
    for (std::size_t i = 0; i < sightings.size(); ++i) {
        if (!active[i])
            continue;
        Eigen::Vector3d centre, ray;
        if (!PixelRay(problem, sightings[i], &centre, &ray))
            continue;
        const Eigen::Matrix3d projector = Eigen::Matrix3d::Identity() - ray * ray.transpose();
        normal += projector;
        rhs += projector * centre;
        ++used;
    }
    if (used < 2)
        return false;
    // A pair of nearly parallel rays leaves the depth direction unobservable.
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(normal);
    if (eigen.eigenvalues()(0) < 1e-9 * std::max(1.0, eigen.eigenvalues()(2)))
        return false;
    const Eigen::Vector3d solved = normal.ldlt().solve(rhs);
    if (!solved.allFinite())
        return false;
    *point = solved;
    return true;
}

double SightingResidualPx(
    const GlobalProblem& problem, const PointSighting& s, const Eigen::Vector3d& point) {
    InertialState state;
    state.position = problem.poses[s.state].position;
    state.world_from_body = problem.poses[s.state].orientation;
    const auto& camera = problem.cameras[s.camera];
    try {
        return Reproject(state, point, s.pixel, camera.intrinsics, camera.extrinsics, 1.0)
            .residual.norm();
    } catch (const std::runtime_error&) {
        return std::numeric_limits<double>::infinity();
    }
}

// Gauss-Newton polish of one point against its kept pixels, poses fixed.
void RefinePoint(const GlobalProblem& problem, const std::vector<PointSighting>& sightings,
    const std::vector<char>& active, Eigen::Vector3d* point) {
    for (int iteration = 0; iteration < 4; ++iteration) {
        Eigen::Matrix3d hessian = Eigen::Matrix3d::Zero();
        Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
        int used = 0;
        for (std::size_t i = 0; i < sightings.size(); ++i) {
            if (!active[i])
                continue;
            InertialState state;
            state.position = problem.poses[sightings[i].state].position;
            state.world_from_body = problem.poses[sightings[i].state].orientation;
            const auto& camera = problem.cameras[sightings[i].camera];
            ReprojectionFactor factor;
            try {
                factor = Reproject(
                    state, *point, sightings[i].pixel, camera.intrinsics, camera.extrinsics, 1.0);
            } catch (const std::runtime_error&) {
                continue;
            }
            hessian += factor.point_jacobian.transpose() * factor.point_jacobian;
            gradient += factor.point_jacobian.transpose() * factor.residual;
            ++used;
        }
        if (used < 2)
            return;
        hessian.diagonal().array() += 1e-9;
        const Eigen::Vector3d step = hessian.ldlt().solve(-gradient);
        if (!step.allFinite())
            return;
        *point += step;
        if (step.squaredNorm() < 1e-18)
            return;
    }
}
}  // namespace

PointRefinement RetriangulateGlobalPoints(
    GlobalProblem* problem, double max_residual_px, int minimum_observations) {
    if (!problem)
        throw std::runtime_error("null global problem");
    if (!std::isfinite(max_residual_px) || max_residual_px <= 0 || minimum_observations < 2 ||
        minimum_observations > 16)
        throw std::runtime_error("invalid point refinement budgets");
    PointRefinement report;
    const auto points = problem->points.size();
    std::vector<std::vector<std::size_t>> by_point(points);
    for (std::size_t i = 0; i < problem->observations.size(); ++i) {
        const auto& obs = problem->observations[i];
        if (obs.point < points && obs.state < problem->poses.size() &&
            obs.camera < problem->cameras.size())
            by_point[obs.point].push_back(i);
    }
    std::vector<char> keep_observation(problem->observations.size(), 0);
    std::vector<GlobalPoint> refined;
    refined.reserve(points);
    std::vector<double> before, after;
    std::vector<std::size_t> remap(points, std::numeric_limits<std::size_t>::max());
    for (std::size_t point = 0; point < points; ++point) {
        const auto& indices = by_point[point];
        if (indices.size() < static_cast<std::size_t>(minimum_observations))
            continue;
        std::vector<PointSighting> sightings;
        sightings.reserve(indices.size());
        for (const auto index : indices) {
            const auto& obs = problem->observations[index];
            sightings.push_back({obs.state, obs.camera, obs.pixel});
        }
        for (const auto& s : sightings)
            before.push_back(SightingResidualPx(*problem, s, problem->points[point].position));
        std::vector<char> active(sightings.size(), 1);
        Eigen::Vector3d position = problem->points[point].position;
        bool solved = false;
        const auto floor = static_cast<std::size_t>(minimum_observations);
        for (int round = 0; round < 24; ++round) {
            Eigen::Vector3d trial = position;
            if (!TriangulateLinear(*problem, sightings, active, &trial))
                break;
            RefinePoint(*problem, sightings, active, &trial);
            if (!trial.allFinite())
                break;
            position = trial;
            solved = true;
            std::vector<char> next(sightings.size(), 0);
            std::size_t kept = 0, worst = sightings.size();
            double worst_residual = -1;
            for (std::size_t i = 0; i < sightings.size(); ++i) {
                if (!active[i])
                    continue;
                const double residual = SightingResidualPx(*problem, sightings[i], position);
                if (residual <= max_residual_px) {
                    next[i] = 1;
                    ++kept;
                } else if (residual > worst_residual) {
                    worst = i;
                    worst_residual = residual;
                }
            }
            if (kept >= floor) {
                if (next == active)
                    break;
                active.swap(next);
                continue;
            }
            // Too few views agree at once, which happens when the seed was far enough
            // off that its own outliers pulled the first fit: drop the single worst
            // sighting and fit again rather than giving the point up.
            if (worst == sightings.size())
                break;
            active[worst] = 0;
            std::size_t remaining = 0;
            for (const auto flag : active)
                remaining += flag ? 1 : 0;
            if (remaining < floor)
                break;
        }
        if (!solved)
            continue;
        // The trimming above can drop a good sighting while a bad one is still holding
        // the fit off, so decide the surviving set once more against the final point.
        std::vector<double> residuals(sightings.size(), 0);
        std::size_t kept = 0;
        for (std::size_t i = 0; i < sightings.size(); ++i) {
            residuals[i] = SightingResidualPx(*problem, sightings[i], position);
            active[i] = residuals[i] <= max_residual_px ? 1 : 0;
            kept += active[i] ? 1 : 0;
        }
        if (kept < floor)
            continue;
        for (std::size_t i = 0; i < sightings.size(); ++i)
            if (active[i]) {
                after.push_back(residuals[i]);
                keep_observation[indices[i]] = 1;
            }
        remap[point] = refined.size();
        refined.push_back({problem->points[point].id, position});
    }
    if (refined.empty())
        return report;
    std::vector<WindowObservation> observations;
    observations.reserve(problem->observations.size());
    for (std::size_t i = 0; i < problem->observations.size(); ++i) {
        if (!keep_observation[i])
            continue;
        WindowObservation obs = problem->observations[i];
        obs.point = remap[obs.point];
        observations.push_back(obs);
    }
    report.points = static_cast<int>(refined.size());
    report.dropped_points = static_cast<int>(points - refined.size());
    report.observations = static_cast<int>(observations.size());
    report.dropped_observations =
        static_cast<int>(problem->observations.size() - observations.size());
    const auto median = [](std::vector<double> values) {
        if (values.empty())
            return 0.0;
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    const auto percentile = [](std::vector<double> values, double fraction) {
        if (values.empty())
            return 0.0;
        std::sort(values.begin(), values.end());
        const auto index = static_cast<std::size_t>(
            std::min<double>(values.size() - 1, fraction * (values.size() - 1)));
        return values[index];
    };
    report.initial_median_px = median(before);
    report.initial_p95_px = percentile(before, 0.95);
    report.final_median_px = median(after);
    report.final_p95_px = percentile(after, 0.95);
    problem->points = std::move(refined);
    problem->observations = std::move(observations);
    return report;
}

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
