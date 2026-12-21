/**
 * @file initialization.h
 * @brief Estimate inertial biases, velocity and gravity from a stereo bootstrap window.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef INITIALIZATION_H
#define INITIALIZATION_H
#include "vio/foundation.h"

namespace vio {
struct InitializationOptions {
    double gravity_magnitude = 9.81;
    double gravity_tolerance = 0.5;
    double max_gyro_bias = 0.5;
    double max_accel_bias = 2.0;
    double min_translation_path = 0.1;
    double min_singular_ratio = 1e-4;
    double max_position_rms = 0.05;
    double max_velocity_rms = 0.2;
    double max_rotation_rms = 0.03;
    double max_linear_gravity_error = 1.0;
    // Optional fixed gravity norm with uncertain zero-mean accelerometer bias
    // prior. Does not bypass excitation gates or make bias observable.
    bool gravity_bias_prior = false;
    // Permit the dynamic gyro-bias/linear-alignment path after a stationary attempt.
    // Set false for early stationary-only probes from OnlineEstimator.
    bool allow_dynamic = true;
    double position_sigma_m = 0.005;
    double velocity_sigma_m_s = 0.05;
    double accel_bias_prior_sigma_m_s2 = 0.1;
    // The stationary estimate absorbs only the radial specific-force error.
    bool allow_stationary = false;
    bool stationary_use_interval_averages = false;
    double stationary_min_duration_s = 1.0;
    double stationary_max_interval_s = 0.15;
    double stationary_max_translation_path = 0.01;
    double stationary_max_rotation_path = 0.005;
    double stationary_max_gyro_mean = 0.1;
    double stationary_max_gyro_rms = 0.02;
    double stationary_max_accel_rms = 0.2;
    double stationary_max_gravity_error = 0.5;
};

struct InitializationResult {
    std::vector<InertialState> states;
    Eigen::Vector3d gravity = Eigen::Vector3d::Zero();
    double singular_ratio = 0.0;
    double position_rms = 0.0, velocity_rms = 0.0;
    double rotation_rms = 0.0;
    bool stationary_assumption = false;
    bool accel_bias_observable = true;
};

// Poses must be world-from-IMU in metres, with calibrated camera-to-IMU
// lever arm already applied. Does not estimate scale, extrinsics or time offset.
// Each interval must have exact endpoint timestamps of its two poses.
InitializationResult InitializeMetricVi(const std::vector<PoseSample>& poses,
    const std::vector<std::vector<ImuSample>>& intervals, TimeNs max_gap_ns,
    const InitializationOptions& options = {});
}  // namespace vio

#endif  // INITIALIZATION_H
