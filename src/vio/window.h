/**
 * @file window.h
 * @brief Optimize and marginalize a sliding window of poses, points and inertial states.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef WINDOW_H
#define WINDOW_H
#include "vio/factors.h"
#include "vio/line_factor.h"
#include "vio/marginalization.h"

namespace vio {
struct WindowCamera {
    StereoIntrinsics intrinsics;
    CameraExtrinsics extrinsics;
};

struct WindowObservation {
    std::size_t state = 0, point = 0, camera = 0;
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
    double sigma = 1.0;
};

struct WindowLineObservation {
    std::size_t state = 0, line = 0, camera = 0;
    Eigen::Vector2d first = Eigen::Vector2d::Zero(), second = Eigen::Vector2d::Zero();
    double sigma = 2.0;
};

struct WindowImuEdge {
    std::size_t first = 0, second = 0;
    ImuPreintegration measurement;
};

struct WindowPrior {
    std::vector<std::size_t> state_indices;
    std::vector<InertialState> anchors;
    QuadraticPrior quadratic;
};

struct PriorLinearization {
    Eigen::VectorXd residual;
    Eigen::MatrixXd jacobian;
    double constant = 0;
};

struct WindowProblem {
    std::vector<InertialState> states;
    std::vector<Eigen::Vector3d> points;
    std::vector<SpatialLine> lines;
    std::vector<WindowLineObservation> line_observations;
    std::vector<WindowCamera> cameras;
    std::vector<WindowObservation> observations;
    std::vector<WindowImuEdge> imu;
    WindowPrior prior;
    Eigen::Vector3d gravity = Eigen::Vector3d(0, 0, -9.81);
};

struct WindowOptions {
    int max_iterations = 15;
    double initial_damping = 1e-3;
    double huber = 2.5;
    // Infinity norm of gradient divided by the corresponding Jacobian column
    // norm, sqrt(H_ii). Avoid mixing raw orientation/position/bias units.
    double gradient_tolerance = 1e-7;
};
enum class WindowStop {
    kGradient,
    kStep,
    kStalled,
    kIterationLimit,
};
const char* WindowStopName(WindowStop stop);

struct WindowResult {
    double initial_cost = 0.0, final_cost = 0.0;
    int accepted_steps = 0, rejected_steps = 0;
    bool converged = false;
    int iterations = 0;
    double final_gradient_inf = 0;
    double final_scaled_gradient_inf = 0;
    WindowStop stop = WindowStop::kIterationLimit;
};

// Without a prior fix first orientation/position. With a prior retain its gauge.
WindowResult OptimizeWindow(WindowProblem* problem, const WindowOptions& options = {});
// Conditional solve: map and all earlier states remain fixed; only the final
// state and its newest IMU/visual constraints participate. Does not build a prior.
// `min_observations` lowers the 12-observation floor for the weak-support retry;
// the default keeps the published contract.
WindowResult OptimizeCurrentState(
    WindowProblem* problem, const WindowOptions& options = {}, std::size_t min_observations = 12);
PriorLinearization LinearizeWindowPrior(
    const WindowPrior& prior, const std::vector<InertialState>& states);

struct WindowShiftResult {
    std::size_t consumed_observations = 0, removed_points = 0, consumed_imu = 0;
    std::size_t removed_lines = 0, consumed_line_observations = 0;
};

// Require >=3 states. Consume prior + oldest IMU edge + ALL observations of
// points seen by oldest state; retain other factors exactly once. No LM damping.
WindowShiftResult MarginalizeOldest(WindowProblem* problem, double huber = 2.5);
}  // namespace vio

#endif  // WINDOW_H
