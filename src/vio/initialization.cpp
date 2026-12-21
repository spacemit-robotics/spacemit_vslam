/**
 * @file initialization.cpp
 * @brief Estimate inertial biases, velocity and gravity from a stereo bootstrap window.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/initialization.h"

#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "vio/initialization_refinement.h"

namespace vio {
namespace {
struct AlignmentSystem {
    Eigen::MatrixXd matrix;
    Eigen::VectorXd rhs;
    double rotation_rms = 0;
};

Eigen::VectorXd Solve(const Eigen::MatrixXd& matrix, const Eigen::VectorXd& rhs,
    double minimum_ratio, double* ratio) {
    if (matrix.rows() < matrix.cols() || matrix.cols() == 0 || matrix.rows() != rhs.size() ||
        !matrix.allFinite() || !rhs.allFinite())
        throw std::runtime_error("VI initialization: invalid linear system");
    Eigen::VectorXd norms(matrix.cols());
    Eigen::MatrixXd scaled = matrix;
    for (int column = 0; column < matrix.cols(); ++column) {
        norms[column] = matrix.col(column).norm();
        if (!std::isfinite(norms[column]) || norms[column] < 1e-12)
            throw std::runtime_error("VI initialization: unobservable column");
        scaled.col(column) /= norms[column];
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(scaled);
    const auto& singular = svd.singularValues();
    *ratio = singular[singular.size() - 1] / singular[0];
    if (!std::isfinite(*ratio) || *ratio < minimum_ratio)
        throw std::runtime_error("VI initialization: insufficient excitation / rank deficient");
    const Eigen::MatrixXd normal = 1000. * (scaled.transpose() * scaled);
    Eigen::LDLT<Eigen::MatrixXd> factor(normal);
    if (factor.info() != Eigen::Success || !factor.isPositive())
        throw std::runtime_error("VI initialization: ill-conditioned normal equations");
    const Eigen::VectorXd solution =
        factor.solve(1000. * (scaled.transpose() * rhs)).cwiseQuotient(norms);
    if (!solution.allFinite())
        throw std::runtime_error("VI initialization: nonfinite solution");
    return solution;
}

bool TryStationary(const std::vector<PoseSample>& poses,
    const std::vector<std::vector<ImuSample>>& intervals, TimeNs max_gap_ns,
    const InitializationOptions& options, double translation_path, InitializationResult* result) {
    if (!options.allow_stationary || poses.size() < 10 ||
        translation_path > options.stationary_max_translation_path ||
        (poses.back().time_ns - poses.front().time_ns) * 1e-9 + 1e-9 <
            options.stationary_min_duration_s)
        return false;

    double rotation_path = 0;
    for (std::size_t i = 1; i < poses.size(); ++i) {
        const double dt = (poses[i].time_ns - poses[i - 1].time_ns) * 1e-9;
        if (!std::isfinite(dt) || dt <= 0 || dt > options.stationary_max_interval_s)
            return false;
        rotation_path += poses[i - 1].orientation.angularDistance(poses[i].orientation);
    }
    if (rotation_path > options.stationary_max_rotation_path)
        return false;

    Eigen::Vector3d gyro_integral = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_integral = Eigen::Vector3d::Zero();
    double gyro_second = 0, accel_second = 0, duration_total = 0;
    for (const auto& samples : intervals) {
        if (samples.size() < 2)
            return false;
        IntegrateImuNominal(samples, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), max_gap_ns);
        Eigen::Vector3d interval_gyro = Eigen::Vector3d::Zero();
        Eigen::Vector3d interval_accel = Eigen::Vector3d::Zero();
        const double interval_duration = (samples.back().time_ns - samples.front().time_ns) * 1e-9;
        if (!std::isfinite(interval_duration) || interval_duration <= 0)
            return false;
        for (std::size_t k = 1; k < samples.size(); ++k) {
            const auto& earlier = samples[k - 1];
            const auto& later = samples[k];
            const double dt = (later.time_ns - earlier.time_ns) * 1e-9;
            interval_gyro += .5 * dt * (earlier.angular_velocity + later.angular_velocity);
            interval_accel += .5 * dt * (earlier.acceleration + later.acceleration);
            if (!options.stationary_use_interval_averages) {
                gyro_second += .5 * dt *
                    (earlier.angular_velocity.squaredNorm() + later.angular_velocity.squaredNorm());
                accel_second += .5 * dt *
                    (earlier.acceleration.squaredNorm() + later.acceleration.squaredNorm());
            }
            duration_total += dt;
        }
        gyro_integral += interval_gyro;
        accel_integral += interval_accel;
        if (options.stationary_use_interval_averages) {
            gyro_second += interval_gyro.squaredNorm() / interval_duration;
            accel_second += interval_accel.squaredNorm() / interval_duration;
        }
    }
    if (!std::isfinite(duration_total) || duration_total <= 0 || !gyro_integral.allFinite() ||
        !accel_integral.allFinite() || !std::isfinite(gyro_second) || !std::isfinite(accel_second))
        throw std::runtime_error("VI initialization: nonfinite stationary moments");

    const Eigen::Vector3d mean_gyro = gyro_integral / duration_total;
    const Eigen::Vector3d mean_accel = accel_integral / duration_total;
    const double gyro_std =
        std::sqrt(std::max(0., gyro_second / duration_total - mean_gyro.squaredNorm()));
    const double accel_std =
        std::sqrt(std::max(0., accel_second / duration_total - mean_accel.squaredNorm()));
    if (mean_gyro.norm() > std::min(options.max_gyro_bias, options.stationary_max_gyro_mean) ||
        gyro_std > options.stationary_max_gyro_rms ||
        accel_std > options.stationary_max_accel_rms || mean_accel.norm() < 1e-8 ||
        std::abs(mean_accel.norm() - options.gravity_magnitude) >
            options.stationary_max_gravity_error)
        return false;

    InitializationResult candidate;
    candidate.stationary_assumption = true;
    candidate.accel_bias_observable = false;
    const Eigen::Vector3d specific_force = mean_accel.normalized() * options.gravity_magnitude;
    candidate.gravity = -(poses.front().orientation * specific_force);
    const Eigen::Vector3d assumed_bias = mean_accel - specific_force;
    for (const auto& pose : poses) {
        InertialState state;
        state.position = pose.position;
        state.world_from_body = pose.orientation;
        state.velocity.setZero();
        state.gyro_bias = mean_gyro;
        state.accel_bias = assumed_bias;
        candidate.states.push_back(state);
    }
    if (!candidate.gravity.allFinite())
        throw std::runtime_error("VI initialization: nonfinite stationary gravity");
    *result = std::move(candidate);
    return true;
}

Eigen::Vector3d EstimateGyroBias(const std::vector<PoseSample>& poses,
    const std::vector<std::vector<ImuSample>>& intervals, TimeNs max_gap_ns,
    const InitializationOptions& options) {
    const int count = static_cast<int>(poses.size());
    Eigen::Vector3d bias = Eigen::Vector3d::Zero();
    for (int iteration = 0; iteration < 8; ++iteration) {
        Eigen::MatrixXd matrix(3 * (count - 1), 3);
        Eigen::VectorXd rhs(3 * (count - 1));
        for (int i = 0; i + 1 < count; ++i) {
            const auto measurement =
                PreintegrateImu(intervals[i], bias, Eigen::Vector3d::Zero(), 0, 0, max_gap_ns);
            const Eigen::Quaterniond error_q = measurement.delta.rotation.conjugate() *
                poses[i].orientation.conjugate() * poses[i + 1].orientation;
            const Eigen::AngleAxisd error(error_q.normalized());
            matrix.block<3, 3>(3 * i, 0) = measurement.bias_jacobian.block<3, 3>(0, 0);
            rhs.segment<3>(3 * i) = error.angle() * error.axis();
        }
        double ratio = 0;
        const Eigen::Vector3d step = Solve(matrix, rhs, options.min_singular_ratio, &ratio);
        bias += step;
        if (!bias.allFinite() || bias.norm() > options.max_gyro_bias)
            throw std::runtime_error("VI initialization: excessive gyro bias");
        if (step.norm() < 1e-8)
            return bias;
    }
    throw std::runtime_error("VI initialization: gyro bias did not converge");
}

AlignmentSystem BuildAlignment(const std::vector<PoseSample>& poses,
    const std::vector<std::vector<ImuSample>>& intervals, TimeNs max_gap_ns,
    const Eigen::Vector3d& gyro_bias) {
    const int count = static_cast<int>(poses.size());
    AlignmentSystem system{Eigen::MatrixXd::Zero(6 * (count - 1), 3 * count + 6),
        Eigen::VectorXd::Zero(6 * (count - 1)), 0};
    double rotation_squared = 0;
    for (int i = 0; i + 1 < count; ++i) {
        const auto measurement =
            PreintegrateImu(intervals[i], gyro_bias, Eigen::Vector3d::Zero(), 0, 0, max_gap_ns);
        const double dt = measurement.delta.duration_s;
        const Eigen::Matrix3d rotation = poses[i].orientation.toRotationMatrix();
        const Eigen::Quaterniond error_q = measurement.delta.rotation.conjugate() *
            poses[i].orientation.conjugate() * poses[i + 1].orientation;
        const Eigen::AngleAxisd error(error_q.normalized());
        rotation_squared += error.angle() * error.angle();

        system.matrix.block<3, 3>(6 * i, 3 * i) = Eigen::Matrix3d::Identity() * dt;
        system.matrix.block<3, 3>(6 * i, 3 * count) = Eigen::Matrix3d::Identity() * (.5 * dt * dt);
        system.matrix.block<3, 3>(6 * i, 3 * count + 3) =
            rotation * measurement.bias_jacobian.block<3, 3>(6, 3);
        system.rhs.segment<3>(6 * i) =
            poses[i + 1].position - poses[i].position - rotation * measurement.delta.position;
        system.matrix.block<3, 3>(6 * i + 3, 3 * i) = -Eigen::Matrix3d::Identity();
        system.matrix.block<3, 3>(6 * i + 3, 3 * (i + 1)) = Eigen::Matrix3d::Identity();
        system.matrix.block<3, 3>(6 * i + 3, 3 * count) = -Eigen::Matrix3d::Identity() * dt;
        system.matrix.block<3, 3>(6 * i + 3, 3 * count + 3) =
            -rotation * measurement.bias_jacobian.block<3, 3>(3, 3);
        system.rhs.segment<3>(6 * i + 3) = rotation * measurement.delta.velocity;
    }
    system.rotation_rms = std::sqrt(rotation_squared / (count - 1));
    return system;
}

Eigen::Vector3d MeanAccelerationGravity(const std::vector<PoseSample>& poses,
    const std::vector<std::vector<ImuSample>>& intervals, TimeNs max_gap_ns, double magnitude,
    const Eigen::Vector3d& gyro_bias) {
    Eigen::Vector3d total_world_delta_v = Eigen::Vector3d::Zero();
    double total_dt = 0;
    for (std::size_t i = 0; i < intervals.size(); ++i) {
        const auto measurement =
            PreintegrateImu(intervals[i], gyro_bias, Eigen::Vector3d::Zero(), 0, 0, max_gap_ns);
        total_world_delta_v += poses[i].orientation * measurement.delta.velocity;
        total_dt += measurement.delta.duration_s;
    }
    if (!total_world_delta_v.allFinite() || !std::isfinite(total_dt) || total_dt <= 0 ||
        total_world_delta_v.norm() < 1e-8)
        throw std::runtime_error("VI initialization: average-acceleration gravity fallback failed");
    return -total_world_delta_v.normalized() * magnitude;
}

}  // namespace

InitializationResult InitializeMetricVi(const std::vector<PoseSample>& poses,
    const std::vector<std::vector<ImuSample>>& intervals, TimeNs max_gap_ns,
    const InitializationOptions& options) {
    ConfigureNumericalExecution();
    if (poses.size() < 8 || poses.size() > 200 || intervals.size() + 1 != poses.size() ||
        max_gap_ns <= 0)
        throw std::runtime_error("VI initialization requires 8..200 poses and matching intervals");
    for (double value :
        {options.gravity_magnitude, options.gravity_tolerance, options.max_gyro_bias,
            options.max_accel_bias, options.min_translation_path, options.min_singular_ratio,
            options.max_position_rms, options.max_velocity_rms, options.max_rotation_rms,
            options.max_linear_gravity_error, options.stationary_min_duration_s,
            options.stationary_max_interval_s, options.stationary_max_translation_path,
            options.stationary_max_rotation_path, options.stationary_max_gyro_mean,
            options.stationary_max_gyro_rms, options.stationary_max_accel_rms,
            options.stationary_max_gravity_error, options.position_sigma_m,
            options.velocity_sigma_m_s, options.accel_bias_prior_sigma_m_s2}) {
        if (!std::isfinite(value) || value <= 0)
            throw std::runtime_error("invalid initialization options");
    }
    if (options.min_singular_ratio >= 1)
        throw std::runtime_error("invalid singular ratio threshold");

    double path = 0;
    for (std::size_t i = 0; i < poses.size(); ++i) {
        const auto& pose = poses[i];
        if (pose.time_ns < 0 || !pose.position.allFinite() ||
            !pose.orientation.coeffs().allFinite() ||
            std::abs(pose.orientation.norm() - 1) > 1e-8 ||
            (i && pose.time_ns <= poses[i - 1].time_ns))
            throw std::runtime_error("invalid initialization poses");
        if (i) {
            const auto& samples = intervals[i - 1];
            if (samples.size() < 2 || samples.front().time_ns != poses[i - 1].time_ns ||
                samples.back().time_ns != pose.time_ns)
                throw std::runtime_error("VI initialization interval endpoint mismatch");
            path += (pose.position - poses[i - 1].position).norm();
        }
    }

    InitializationResult stationary;
    if (TryStationary(poses, intervals, max_gap_ns, options, path, &stationary))
        return stationary;
    if (!options.allow_dynamic)
        throw std::runtime_error("VI initialization: stationary attempt did not initialize");

    const Eigen::Vector3d gyro_bias = EstimateGyroBias(poses, intervals, max_gap_ns, options);
    AlignmentSystem system = BuildAlignment(poses, intervals, max_gap_ns, gyro_bias);
    if (!std::isfinite(system.rotation_rms) || system.rotation_rms > options.max_rotation_rms)
        throw std::runtime_error("VI initialization: inconsistent visual/inertial rotation");

    InitializationResult result;
    result.rotation_rms = system.rotation_rms;
    Eigen::VectorXd solution;
    bool linear_alignment_ok = false;
    try {
        if (path >= options.min_translation_path)
            solution = Solve(
                system.matrix, system.rhs, options.min_singular_ratio, &result.singular_ratio);
        else
            throw std::runtime_error("VI initialization: weak translation");
        const Eigen::Vector3d gravity = solution.segment<3>(3 * poses.size());
        linear_alignment_ok = gravity.allFinite() &&
            std::abs(gravity.norm() - options.gravity_magnitude) <=
                options.max_linear_gravity_error;
    } catch (const std::runtime_error&) {
        linear_alignment_ok = false;
    }

    Eigen::Vector3d initial_gravity;
    if (linear_alignment_ok) {
        initial_gravity = solution.segment<3>(3 * poses.size());
    } else {
        initial_gravity = MeanAccelerationGravity(
            poses, intervals, max_gap_ns, options.gravity_magnitude, gyro_bias);
        const int velocity_columns = 3 * static_cast<int>(poses.size());
        Eigen::MatrixXd velocity_matrix = system.matrix.leftCols(velocity_columns);
        const Eigen::VectorXd velocity_rhs =
            system.rhs - system.matrix.middleCols(velocity_columns, 3) * initial_gravity;
        double fallback_ratio = 0;
        const Eigen::VectorXd fallback_velocities =
            Solve(velocity_matrix, velocity_rhs, options.min_singular_ratio, &fallback_ratio);
        solution = Eigen::VectorXd::Zero(system.matrix.cols());
        solution.head(velocity_columns) = fallback_velocities;
        solution.segment<3>(velocity_columns) = initial_gravity;
    }

    const Eigen::Vector3d linear_accel_bias = solution.tail<3>();

    result.states.reserve(poses.size());
    for (int i = 0; i < static_cast<int>(poses.size()); ++i) {
        InertialState state;
        state.world_from_body = poses[i].orientation;
        state.position = poses[i].position;
        state.velocity = solution.segment<3>(3 * i);
        state.gyro_bias = gyro_bias;
        state.accel_bias = linear_accel_bias;
        result.states.push_back(state);
    }
    result.gravity = solution.segment<3>(3 * poses.size());
    result.accel_bias_observable = linear_alignment_ok && !options.gravity_bias_prior;

    return RefineAlignment(system.matrix, system.rhs, options, std::move(result));
}
}  // namespace vio
