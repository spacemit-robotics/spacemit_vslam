/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file global_solver.h
 * @brief Bounded rig-map least squares with immutable relative measurements.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef GLOBAL_SOLVER_H
#define GLOBAL_SOLVER_H
#include <iosfwd>

#include "vio/window.h"

namespace vio {
struct GlobalEdge {
    std::size_t first = 0, second = 0;
    PoseSample first_from_second;
    double translation_sigma = 0.1, rotation_sigma = 0.05;
    bool loop = false;
};

struct GlobalPoint {
    std::uint64_t id = 0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
};

struct GlobalProblem {
    std::vector<PoseSample> poses;
    std::vector<GlobalPoint> points;
    std::vector<WindowObservation> observations;
    std::vector<WindowCamera> cameras;
    std::vector<GlobalEdge> edges;
    // Omit to fix the first pose. A nonempty mask fixes graph boundary poses.
    std::vector<bool> fixed_poses;
};

struct GlobalSolverOptions {
    int iterations = 8;
    double damping = 0.001, huber = 2.5;
    double loop_switch_scale = 30.0;
    bool switchable_loops = true;
    bool bundle_adjustment = false, graph_regularizer = true, float_reduction = false;
};

struct GlobalSolverResult {
    double initial_cost = 0, final_cost = 0, milliseconds = 0;
    int accepted_steps = 0, rejected_steps = 0;
    bool converged = false, float_fallback = false;
};

struct LoopRejection {
    GlobalEdge edge;
    double translation_m = 0, rotation_rad = 0, switch_weight = 1, vertical_m = 0;
};

struct LoopQualityResult {
    GlobalSolverResult solver;
    std::vector<LoopRejection> rejected;
};

struct GlobalSubgraph {
    GlobalProblem problem;
    std::vector<std::size_t> original_indices;
};

// Choose a connected optimization region around the head and latest loop.
// Boundary neighbors are included as fixed poses within the total node budget.
GlobalSubgraph SelectGlobalSubgraph(const GlobalProblem& problem, std::size_t maximum_nodes);
// Remove inconsistent loops and retry from the original poses with the same gravity axis.
// A positive-infinite vertical_gate disables just that rejection, not gravity-preserving PGO.
LoopQualityResult OptimizeVerifiedGlobalMap(GlobalProblem* problem,
    const GlobalSolverOptions& options = {}, double translation_gate = 0.75,
    double rotation_gate = 0.2, double minimum_switch = 0.1,
    const Eigen::Vector3d& gravity_world = Eigen::Vector3d::Zero(), double vertical_gate = 1.0);

/// Counts of retained and rejected data and reprojection errors in pixels.
struct PointRefinement {
    int points = 0, dropped_points = 0;
    int observations = 0, dropped_observations = 0;
    double initial_median_px = 0, initial_p95_px = 0;
    double final_median_px = 0, final_p95_px = 0;
};

/**
 * @brief Refit landmarks at fixed keyframe poses and remove inconsistent observations.
 * @param problem Non-null graph whose points and observations are updated in place.
 * @param max_residual_px Finite, positive reprojection error threshold in pixels.
 * @param minimum_observations Required inlier count per landmark, from 2 to 16.
 * @return Retention counts and residual statistics before and after refinement.
 * @throws std::runtime_error for a null graph or invalid thresholds.
 */
PointRefinement RetriangulateGlobalPoints(
    GlobalProblem* problem, double max_residual_px = 3.0, int minimum_observations = 2);

// Load a versioned persisted rig map with strict count, pose and topology checks.
GlobalProblem ReadGlobalMap(std::istream& input);
// Both inputs map local coordinates to the parent; result maps second into first.
PoseSample RelativeGlobalPose(const PoseSample& first, const PoseSample& second);
// Fixes the first rig pose. No intrinsics, extrinsics, IMU biases or local prior changes.
// QR eliminates each point then solves the reduced system without normal equations.
// float_reduction keeps geometry/cost FP64 and uses FP32 QR only (mixed precision).
// Invalid input throws; rejected steps leave the supplied map unchanged. Single caller.
// For PGO, supply measured gravity in the poses' world frame: free 3-D translation and
// rotation about that axis only. Omitted/near-zero gravity (norm <= 1e-6) keeps legacy
// 6-DoF PGO. BA pose updates always keep all six degrees of freedom.
GlobalSolverResult OptimizeGlobalMap(GlobalProblem* problem,
    const GlobalSolverOptions& options = {},
    const Eigen::Vector3d& gravity_world = Eigen::Vector3d::Zero());
}  // namespace vio
#endif  // GLOBAL_SOLVER_H
