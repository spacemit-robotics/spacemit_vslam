/**
 * @file preintegration.cpp
 * @brief Accumulate IMU motion, bias Jacobians and noise over a sample interval.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <stdexcept>

#include "vio/foundation.h"

namespace vio {
namespace {
Eigen::Matrix3d Skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d m;
    m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
    return m;
}

Eigen::Matrix3d RightJacobian(const Eigen::Vector3d& v) {
    const double t2 = v.squaredNorm();
    const double t = std::sqrt(t2);
    const double a = t < 1e-5 ? 0.5 - t2 / 24 + t2 * t2 / 720 : (1 - std::cos(t)) / t2;
    const double b = t < 1e-5 ? 1.0 / 6 - t2 / 120 + t2 * t2 / 5040 : (t - std::sin(t)) / (t2 * t);
    const auto s = Skew(v);
    return Eigen::Matrix3d::Identity() - a * s + b * s * s;
}

Eigen::Quaterniond Exp(const Eigen::Vector3d& angle) {
    const double norm = angle.norm();
    if (!std::isfinite(norm))
        throw std::runtime_error("nonfinite rotation increment");
    const double scale = norm < 1e-8 ? 0.5 - norm * norm / 48.0 : std::sin(norm / 2) / norm;
    const Eigen::Vector3d imaginary = scale * angle;
    return Eigen::Quaterniond(std::cos(norm / 2), imaginary.x(), imaginary.y(), imaginary.z())
        .normalized();
}

void ValidateNoiseDensities(double gyro_noise_density, double accel_noise_density,
    double gyro_bias_walk_density, double accel_bias_walk_density) {
    if (!std::isfinite(gyro_noise_density) || !std::isfinite(accel_noise_density) ||
        gyro_noise_density < 0 || accel_noise_density < 0 ||
        !std::isfinite(gyro_bias_walk_density) || gyro_bias_walk_density < 0 ||
        !std::isfinite(accel_bias_walk_density) || accel_bias_walk_density < 0)
        throw std::runtime_error("invalid IMU noise densities");
}

void FinalizePreintegration(ImuPreintegration& result) {
    result.covariance = (0.5 * (result.covariance + result.covariance.transpose())).eval();
    result.full_covariance =
        (0.5 * (result.full_covariance + result.full_covariance.transpose())).eval();
    if (!result.bias_jacobian.allFinite() || !result.covariance.allFinite() ||
        !result.full_covariance.allFinite())
        throw std::runtime_error("nonfinite preintegration uncertainty");
}

// Advances a preintegration state across one IMU sample pair. Both the nominal
// delta (midpoint discretization of IntegrateImuNominal) and the bias and noise
// propagation use the same recurrence as the original single-pass integral, so
// extending a state step by step matches integrating the full sample list.
void StepPreintegration(ImuPreintegrationState& state, const ImuSample& previous,
    const ImuSample& current, TimeNs max_gap_ns, double gyro_noise_density,
    double accel_noise_density, double gyro_bias_walk_density, double accel_bias_walk_density) {
    const auto gap = current.time_ns - previous.time_ns;
    if (gap > max_gap_ns)
        throw std::runtime_error("preintegration sampling gap exceeds limit");
    const double dt = static_cast<double>(gap) * 1e-9;
    ImuPreintegration& result = state.measurement;
    const Eigen::Vector3d omega = 0.5 * previous.angular_velocity + 0.5 * current.angular_velocity -
        result.linearized_gyro_bias;
    const Eigen::Vector3d force =
        0.5 * previous.acceleration + 0.5 * current.acceleration - result.linearized_accel_bias;
    const Eigen::Quaterniond midpoint = result.delta.rotation * Exp(omega * (dt * 0.5));
    const Eigen::Vector3d acceleration = midpoint * force;
    result.delta.position += result.delta.velocity * dt + acceleration * (0.5 * dt * dt);
    result.delta.velocity += acceleration * dt;
    result.delta.rotation = (result.delta.rotation * Exp(omega * dt)).normalized();
    if (!result.delta.velocity.allFinite() || !result.delta.position.allFinite())
        throw std::runtime_error("nonfinite preintegration state");
    const Eigen::Matrix3d r = state.rotation.toRotationMatrix();
    const Eigen::Matrix3d half = Exp(omega * (dt * 0.5)).toRotationMatrix();
    const Eigen::Matrix3d full = Exp(omega * dt).toRotationMatrix();
    const Eigen::Matrix3d a_theta = -r * Skew(half * force);
    const Eigen::Matrix3d a_gyro =
        r * half * Skew(force) * RightJacobian(omega * (dt * 0.5)) * (dt * 0.5);
    const Eigen::Matrix3d a_accel = -r * half;
    Eigen::Matrix<double, 9, 9> f = Eigen::Matrix<double, 9, 9>::Identity();
    f.block<3, 3>(0, 0) = full.transpose();
    f.block<3, 3>(3, 0) = a_theta * dt;
    f.block<3, 3>(6, 0) = a_theta * (0.5 * dt * dt);
    f.block<3, 3>(6, 3) = Eigen::Matrix3d::Identity() * dt;
    Eigen::Matrix<double, 9, 6> b = Eigen::Matrix<double, 9, 6>::Zero();
    b.block<3, 3>(0, 0) = -RightJacobian(omega * dt) * dt;
    b.block<3, 3>(3, 0) = a_gyro * dt;
    b.block<3, 3>(6, 0) = a_gyro * (0.5 * dt * dt);
    b.block<3, 3>(3, 3) = a_accel * dt;
    b.block<3, 3>(6, 3) = a_accel * (0.5 * dt * dt);
    Eigen::Matrix<double, 6, 1> noise;
    noise.head<3>().setConstant(gyro_noise_density * gyro_noise_density / dt);
    noise.tail<3>().setConstant(accel_noise_density * accel_noise_density / dt);
    result.bias_jacobian = (f * result.bias_jacobian + b).eval();
    result.covariance =
        (f * result.covariance * f.transpose() + b * noise.asDiagonal() * b.transpose()).eval();
    Eigen::Matrix<double, 15, 15> transition = Eigen::Matrix<double, 15, 15>::Identity();
    transition.topLeftCorner<9, 9>() = f;
    transition.topRightCorner<9, 6>() = b;
    result.full_covariance = (transition * result.full_covariance * transition.transpose()).eval();
    result.full_covariance.topLeftCorner<9, 9>() += b * noise.asDiagonal() * b.transpose();
    result.full_covariance.block<3, 3>(9, 9).diagonal().array() +=
        gyro_bias_walk_density * gyro_bias_walk_density * dt;
    result.full_covariance.block<3, 3>(12, 12).diagonal().array() +=
        accel_bias_walk_density * accel_bias_walk_density * dt;
    state.rotation = (state.rotation * Eigen::Quaterniond(full)).normalized();
    state.last_time_ns = current.time_ns;
}
}  // namespace

Eigen::Matrix<double, 15, 1> ImuFactorResidual(const InertialState& first,
    const InertialState& second, const ImuPreintegration& preintegration, const Eigen::Vector3d& bg,
    const Eigen::Vector3d& ba, const Eigen::Vector3d& gravity) {
    for (const auto* state : {&first, &second})
        if (!state->world_from_body.coeffs().allFinite() ||
            std::abs(state->world_from_body.norm() - 1) > 1e-8 || !state->position.allFinite() ||
            !state->velocity.allFinite() || !state->gyro_bias.allFinite() ||
            !state->accel_bias.allFinite())
            throw std::runtime_error("invalid inertial factor state");
    if (!bg.allFinite() || !ba.allFinite() || !gravity.allFinite() ||
        !std::isfinite(preintegration.delta.duration_s) || preintegration.delta.duration_s <= 0 ||
        !preintegration.delta.rotation.coeffs().allFinite() ||
        std::abs(preintegration.delta.rotation.norm() - 1) > 1e-8 ||
        !preintegration.delta.velocity.allFinite() || !preintegration.delta.position.allFinite() ||
        !preintegration.bias_jacobian.allFinite())
        throw std::runtime_error("invalid inertial factor measurement");
    Eigen::Matrix<double, 6, 1> bias;
    bias.head<3>() = first.gyro_bias - bg;
    bias.tail<3>() = first.accel_bias - ba;
    const Eigen::Matrix<double, 9, 1> correction = preintegration.bias_jacobian * bias;
    const auto corrected_rotation = preintegration.delta.rotation * Exp(correction.head<3>());
    const auto rotation_error =
        corrected_rotation.conjugate() * first.world_from_body.conjugate() * second.world_from_body;
    const Eigen::AngleAxisd log(rotation_error.normalized());
    Eigen::Matrix<double, 15, 1> residual;
    residual.head<3>() = log.angle() * log.axis();
    const double dt = preintegration.delta.duration_s;
    residual.segment<3>(3) =
        first.world_from_body.conjugate() * (second.velocity - first.velocity - gravity * dt) -
        preintegration.delta.velocity - correction.segment<3>(3);
    residual.segment<3>(6) = first.world_from_body.conjugate() *
            (second.position - first.position - first.velocity * dt - gravity * (0.5 * dt * dt)) -
        preintegration.delta.position - correction.tail<3>();
    residual.segment<3>(9) = second.gyro_bias - first.gyro_bias;
    residual.tail<3>() = second.accel_bias - first.accel_bias;
    if (!residual.allFinite())
        throw std::runtime_error("nonfinite IMU residual");
    return residual;
}

ImuDelta IntegrateImuNominal(const std::vector<ImuSample>& samples,
    const Eigen::Vector3d& gyro_bias, const Eigen::Vector3d& accel_bias, TimeNs max_gap_ns) {
    if (samples.size() < 2 || max_gap_ns <= 0 || !gyro_bias.allFinite() || !accel_bias.allFinite())
        throw std::runtime_error("invalid preintegration request");
    TimeNs previous = -1;
    for (const auto& sample : samples) {
        if (sample.time_ns <= previous || !sample.angular_velocity.allFinite() ||
            !sample.acceleration.allFinite())
            throw std::runtime_error("invalid preintegration samples");
        previous = sample.time_ns;
    }
    ImuDelta result;
    for (std::size_t i = 1; i < samples.size(); ++i) {
        const auto gap = samples[i].time_ns - samples[i - 1].time_ns;
        if (gap > max_gap_ns)
            throw std::runtime_error("preintegration sampling gap exceeds limit");
        const double dt = static_cast<double>(gap) * 1e-9;
        // Half-scaled sum avoids overflow when the endpoint sum itself would overflow.
        const Eigen::Vector3d omega =
            0.5 * samples[i - 1].angular_velocity + 0.5 * samples[i].angular_velocity - gyro_bias;
        const Eigen::Vector3d force =
            0.5 * samples[i - 1].acceleration + 0.5 * samples[i].acceleration - accel_bias;
        const Eigen::Quaterniond midpoint = result.rotation * Exp(omega * (dt * 0.5));
        const Eigen::Vector3d acceleration = midpoint * force;
        result.position += result.velocity * dt + acceleration * (0.5 * dt * dt);
        result.velocity += acceleration * dt;
        result.rotation = (result.rotation * Exp(omega * dt)).normalized();
        if (!result.velocity.allFinite() || !result.position.allFinite())
            throw std::runtime_error("nonfinite preintegration state");
    }
    result.duration_s =
        static_cast<double>(samples.back().time_ns - samples.front().time_ns) * 1e-9;
    return result;
}

ImuPreintegration PreintegrateImu(const std::vector<ImuSample>& samples,
    const Eigen::Vector3d& gyro_bias, const Eigen::Vector3d& accel_bias, double gyro_noise_density,
    double accel_noise_density, TimeNs max_gap_ns, double gyro_bias_walk_density,
    double accel_bias_walk_density) {
    return PreintegrateImuState(samples, gyro_bias, accel_bias, gyro_noise_density,
        accel_noise_density, max_gap_ns, gyro_bias_walk_density, accel_bias_walk_density)
        .measurement;
}

ImuPreintegrationState PreintegrateImuState(const std::vector<ImuSample>& samples,
    const Eigen::Vector3d& gyro_bias, const Eigen::Vector3d& accel_bias, double gyro_noise_density,
    double accel_noise_density, TimeNs max_gap_ns, double gyro_bias_walk_density,
    double accel_bias_walk_density) {
    ValidateNoiseDensities(
        gyro_noise_density, accel_noise_density, gyro_bias_walk_density, accel_bias_walk_density);
    if (samples.size() < 2 || max_gap_ns <= 0 || !gyro_bias.allFinite() || !accel_bias.allFinite())
        throw std::runtime_error("invalid preintegration request");
    TimeNs previous = -1;
    for (const auto& sample : samples) {
        if (sample.time_ns <= previous || !sample.angular_velocity.allFinite() ||
            !sample.acceleration.allFinite())
            throw std::runtime_error("invalid preintegration samples");
        previous = sample.time_ns;
    }
    ImuPreintegrationState state;
    state.measurement.linearized_gyro_bias = gyro_bias;
    state.measurement.linearized_accel_bias = accel_bias;
    state.first_time_ns = samples.front().time_ns;
    state.last_time_ns = samples.front().time_ns;
    for (std::size_t i = 1; i < samples.size(); ++i)
        StepPreintegration(state, samples[i - 1], samples[i], max_gap_ns, gyro_noise_density,
            accel_noise_density, gyro_bias_walk_density, accel_bias_walk_density);
    state.measurement.delta.duration_s =
        static_cast<double>(samples.back().time_ns - samples.front().time_ns) * 1e-9;
    FinalizePreintegration(state.measurement);
    return state;
}

void ExtendPreintegration(ImuPreintegrationState& state, const std::vector<ImuSample>& samples,
    std::size_t begin, double gyro_noise_density, double accel_noise_density, TimeNs max_gap_ns,
    double gyro_bias_walk_density, double accel_bias_walk_density) {
    ValidateNoiseDensities(
        gyro_noise_density, accel_noise_density, gyro_bias_walk_density, accel_bias_walk_density);
    if (samples.size() < 2 || begin == 0 || begin >= samples.size() || max_gap_ns <= 0)
        throw std::runtime_error("invalid preintegration request");
    TimeNs previous = state.last_time_ns;
    if (samples[begin - 1].time_ns != previous)
        throw std::runtime_error("invalid preintegration samples");
    for (std::size_t i = begin; i < samples.size(); ++i) {
        if (samples[i].time_ns <= previous || !samples[i].angular_velocity.allFinite() ||
            !samples[i].acceleration.allFinite())
            throw std::runtime_error("invalid preintegration samples");
        previous = samples[i].time_ns;
    }
    ImuPreintegrationState extended = state;
    for (std::size_t i = begin; i < samples.size(); ++i)
        StepPreintegration(extended, samples[i - 1], samples[i], max_gap_ns, gyro_noise_density,
            accel_noise_density, gyro_bias_walk_density, accel_bias_walk_density);
    extended.measurement.delta.duration_s =
        static_cast<double>(extended.last_time_ns - extended.first_time_ns) * 1e-9;
    FinalizePreintegration(extended.measurement);
    state = extended;
}
}  // namespace vio
