/**
 * @file periodic_gravity.cpp
 * @brief Re-estimate gravity from recent visually supported states.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/online.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace vio {
namespace {
constexpr TimeNs kGravityPeriodNs = 5'000'000'000'000LL;
constexpr std::size_t kHistorySize = 20;
constexpr std::size_t kMinVisualPoints = 12;

bool IsVisuallySupported(const WindowProblem& window, std::size_t index) {
    std::size_t inliers = 0;
    for (const auto& obs : window.observations) {
        if (obs.state != index || obs.camera != 0)
            continue;
        const auto& camera = window.cameras.front();
        const auto factor = Reproject(window.states[index], window.points[obs.point], obs.pixel,
            camera.intrinsics, camera.extrinsics, obs.sigma);
        if (factor.residual.norm() <= 3 && ++inliers >= kMinVisualPoints)
            return true;
    }
    return false;
}
}  // namespace

bool OnlineEstimator::FitPeriodicGravity(Eigen::Vector3d& gravity) const {
    if (gravity_keyframes_.size() != kHistorySize)
        return false;
    const auto span = gravity_keyframes_.back().time_ns - gravity_keyframes_.front().time_ns;
    if (span < 2'000'000'000LL || span > 25'000'000'000LL)
        return false;
    // Eliminate the shared middle velocity from successive position increments.
    // Each corrected secant equals the interval-start velocity plus g*dt/2.
    std::array<Eigen::Vector3d, kHistorySize - 2> estimates;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < estimates.size(); ++i) {
        const auto& a = gravity_keyframes_[i];
        const auto& b = gravity_keyframes_[i + 1];
        const auto& c = gravity_keyframes_[i + 2];
        const auto& ab = b.from_previous;
        const auto& bc = c.from_previous;
        const Eigen::Vector3d u =
            (b.state.position - a.state.position - a.state.world_from_body * ab.position) /
            ab.duration_s;
        const Eigen::Vector3d v =
            (c.state.position - b.state.position - b.state.world_from_body * bc.position) /
            bc.duration_s;
        estimates[i] =
            2 * (v - u - a.state.world_from_body * ab.velocity) / (ab.duration_s + bc.duration_s);
        mean += estimates[i];
    }
    mean /= estimates.size();
    const double magnitude = options_.initialization.gravity_magnitude;
    if (!mean.allFinite() || std::abs(mean.norm() - magnitude) > 0.5 || mean.norm() < 1e-8)
        return false;
    gravity = mean.normalized() * magnitude;
    double sum_squared = 0;
    for (const auto& estimate : estimates)
        sum_squared += (estimate - gravity).squaredNorm();
    const double change = (gravity - window_.gravity).norm();
    return std::sqrt(sum_squared / estimates.size()) <= 0.5 && change > 1e-5 && change <= 0.5;
}

bool OnlineEstimator::ReanchorWithGravity(const Eigen::Vector3d& gravity, OnlineResult& result) {
    // Historical eliminated IMU factors cannot be relinearized. Retire their prior
    // and fix the first retained pose in the same world frame. Require independent
    // visual support and re-solve using only the surviving measurement factors.
    WindowProblem trial = window_;
    trial.gravity = gravity;
    trial.prior = {};
    for (std::size_t i = 0; i < trial.states.size(); ++i)
        if (!IsVisuallySupported(trial, i))
            return false;
    auto solver = options_.solver;
    if (options_.full_window_max_iterations > 0)
        solver.max_iterations = options_.full_window_max_iterations;
    const auto fit = OptimizeWindow(&trial, solver);
    if (!fit.converged || !std::isfinite(fit.final_cost) || fit.final_cost > fit.initial_cost)
        return false;
    for (std::size_t i = 0; i < trial.states.size(); ++i) {
        const auto& state = trial.states[i];
        const auto& original = window_.states[i];
        if ((state.position - original.position).norm() > 0.05 ||
            state.world_from_body.angularDistance(original.world_from_body) > 0.03 ||
            (state.velocity - original.velocity).norm() > 0.2 ||
            state.accel_bias.norm() > options_.initialization.max_accel_bias ||
            state.gyro_bias.norm() > options_.initialization.max_gyro_bias ||
            !IsVisuallySupported(trial, i))
            return false;
    }
    // Check that the upcoming retirement can form a new prior at this gravity
    // before publishing. The normal retirement also updates landmark identities.
    if (trial.states.size() >= options_.window_states) {
        auto shifted = trial;
        MarginalizeOldest(&shifted, solver.huber);
    }
    window_ = std::move(trial);
    result.optimization = fit;
    return true;
}

void OnlineEstimator::UpdatePeriodicGravity(OnlineResult& result) {
    const auto now = times_.back();
    if (result.initialized_now || last_gravity_attempt_ns_ < 0) {
        last_gravity_attempt_ns_ = now;
        gravity_keyframes_.clear();
        return;
    }
    const bool due = now - last_gravity_attempt_ns_ >= kGravityPeriodNs;
    if (due)
        last_gravity_attempt_ns_ = now;
    try {
        const auto index = window_.states.size() - 1;
        if (!IsVisuallySupported(window_, index) || intervals_.empty() ||
            intervals_.back().empty()) {
            gravity_keyframes_.clear();
            return;
        }
        const auto& samples = intervals_.back();
        GravityKeyframe current{now, window_.states.back(), {}, samples.back()};
        if (!gravity_keyframes_.empty()) {
            const auto& previous = gravity_keyframes_.back();
            if (samples.size() > 20'000 || samples.front().time_ns != previous.time_ns ||
                samples.back().time_ns != now ||
                (samples.front().acceleration - previous.endpoint.acceleration).norm() > 1e-12 ||
                (samples.front().angular_velocity - previous.endpoint.angular_velocity).norm() >
                    1e-12) {
                gravity_keyframes_.clear();
            } else {
                current.from_previous = IntegrateImuNominal(samples, previous.state.gyro_bias,
                    previous.state.accel_bias, options_.max_imu_gap_ns);
                const auto predicted =
                    previous.state.world_from_body * current.from_previous.rotation;
                if (predicted.angularDistance(current.state.world_from_body) >
                    options_.initialization.max_rotation_rms)
                    gravity_keyframes_.clear();
            }
        }
        if (gravity_keyframes_.size() == kHistorySize)
            gravity_keyframes_.erase(gravity_keyframes_.begin());
        gravity_keyframes_.push_back(current);
        Eigen::Vector3d gravity;
        if (due && FitPeriodicGravity(gravity) && ReanchorWithGravity(gravity, result))
            gravity_keyframes_.clear();
    } catch (const std::runtime_error&) {
        // Optional refit failure must never invalidate an accepted visual update.
        gravity_keyframes_.clear();
    }
}
}  // namespace vio
