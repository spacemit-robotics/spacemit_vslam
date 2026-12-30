/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file global_backend.h
 * @brief Bounded global mapping with synchronous or best-effort keyframe admission.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef GLOBAL_BACKEND_H
#define GLOBAL_BACKEND_H

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "vio/aliked_adapter.h"

namespace cv {
class Mat;
}  // namespace cv

namespace vio {
struct OnlineFrame;
struct PoseSample;
struct StereoCalibration;
struct StereoIntrinsics;
struct WindowCamera;

// Graph limits and optimization settings are independent of the VIO feature budget.
struct GlobalBackendOptions {
    // The online graph is bounded independently of the number of admitted exposures.
    static constexpr std::size_t kMaxKeyframeLimit = 1024;
    std::size_t queue_capacity = 8, max_keyframes = 256, max_features = 384;
    // Offline producers wait for each keyframe before releasing its stereo images.
    bool drain_after_submit = true;
    // Limit retained landmarks, observations and loop edges for each graph.
    std::size_t max_points = 8192, max_observations = 131072, max_loop_edges = 256;
    // Candidate separation is measured in sensor time and odometry path length.
    double keyframe_interval_s = 0.5, loop_minimum_s = 1;
    double loop_minimum_path_m = 0.5;
    // Bound corrections in the map frame and relative transforms of proposed edges.
    double maximum_correction_m = 5;
    double maximum_rotation_correction_rad = 0.6;
    double maximum_loop_edge_translation_m = 5.0;
    double maximum_loop_edge_rotation_rad = 0.6;
    double maximum_vertical_correction_m = 10.0;
    int confirmation_frames = 2;
    // Clear a pending loop chain after this many consecutive misses.
    std::size_t confirmation_miss_tolerance = 4;
    bool switchable_loops = true, post_solve_gate = true, vertical_gate = true;
    // Zero optimizes the whole graph, a positive budget selects a connected region.
    std::size_t loop_subgraph_nodes = 0;
    double max_landmarks_distance = 100.0;
    int candidates = 16, min_inliers = 12;
    int solver_iterations = 40;
    // Solve after every N verified loops and once more when draining the graph.
    int optimize_stride = 1;
    // Descriptor callbacks feed saved relocalization views only. Geometric loops use patches.
    bool retain_localization_snapshot = false;
    std::function<LearnedFeatureSet(const cv::Mat& left, const cv::Mat& right)> learned_features;
    std::function<std::vector<float>(const cv::Mat& left)> place_embedding;
    bool bundle_adjustment = false, graph_regularizer = true, float_reduction = false;
    // Relative uncertainties distribute closure corrections along the trajectory.
    double odom_edge_sigma_m = 0.05, odom_edge_sigma_rad = 0.02;
    double loop_edge_sigma_m = 0.15, loop_edge_sigma_rad = 0.04;
    // Positive gain scales loop translation uncertainty inversely with the inlier count.
    double loop_sigma_inlier_gain = 1.5;
    // Refine static landmarks and poses after the final graph solve, during export only.
    bool export_landmark_refinement = true;
    bool export_pose_refinement = true;
    // A larger scale limits the influence of reprojection errors on the graph solution.
    double export_visual_sigma_scale = 6.0;
    int export_pose_iterations = 2;
};

struct GlobalBackendStats {
    std::size_t admitted = 0, dropped = 0, integrated = 0, verified_loops = 0, optimizations = 0;
};

struct GlobalLocalizationView {
    std::int64_t timestamp_ns = 0;
    Eigen::Isometry3d map_from_camera = Eigen::Isometry3d::Identity();
    std::vector<Eigen::Vector3f> camera_points;
    std::vector<std::array<unsigned char, 32>> descriptors;
    // Learned relocalization landmarks, parallel to the hand-crafted ones above.
    // Empty when no provider was configured, which is how a saved map declares its
    // own descriptor family.
    std::string learned_profile;
    std::vector<Eigen::Vector3f> learned_points;
    // Row major, learned_profile sized descriptors per point.
    std::vector<float> learned_descriptors;
    // Optional global place embedding (unit length). Empty when the mapping run had
    // no place encoder, which keeps the search on the full-view scan.
    std::vector<float> embedding;
};
using GlobalLocalizationMap = std::vector<GlobalLocalizationView>;

// Unproject ALIKED detections with valid stereo depths in the rectified left frame.
// Both live and frozen-trajectory exports use the same depth and descriptor ordering.
void ProjectLearnedLandmarks(const LearnedFeatureSet& features, const StereoIntrinsics& camera,
    std::size_t limit, std::vector<Eigen::Vector3f>& points, std::vector<float>& descriptors);

// Optional backend owns its worker and bounded map. No CosPlace queries.
// An empty output directory keeps the map in memory.
// Call methods from one tracking sequence. Stop surfaces worker/IO errors.
class GlobalBackend {
public:
    GlobalBackend(const StereoCalibration& raw, const WindowCamera& left, const WindowCamera& right,
        const std::string& output_directory, const GlobalBackendOptions& options = {});
    ~GlobalBackend();
    GlobalBackend(const GlobalBackend&) = delete;
    GlobalBackend& operator=(const GlobalBackend&) = delete;
    // Feed one time-ordered tracking sequence. Default Submit waits for integration
    // only after real admission (filtered frames return false). Best-effort mode
    // may additionally return false on a full or contended queue. Worker errors throw.
    // gravity_world is the initialization gravity in the estimator world, not rig axes.
    // Zero means unavailable; once known, the backend retains it for this mapping run.
    // With snapshot retention enabled, a non-null raw_right is copied for stereo depth.
    // Supply a CV_8UC1 image of the same size as raw_left, or nullptr to skip it.
    bool Submit(const OnlineFrame& frame, const PoseSample& pose, const cv::Mat& raw_left,
        const Eigen::Vector3d& gravity_world = Eigen::Vector3d::Zero(),
        const cv::Mat* raw_right = nullptr);
    // Applies the most recently committed correction; never modifies local estimator state.
    PoseSample Correct(const PoseSample& pose);
    // Read the latest completed worker state without waiting for accepted work.
    GlobalBackendStats GetStats() const;
    /// Return the latest immutable localization map, or nullptr before its first publication.
    std::shared_ptr<const GlobalLocalizationMap> GetLocalizationSnapshot() const;
    std::vector<PoseSample> GetTrajectory(std::size_t maximum_poses = 0) const;
    // Wait for accepted work without final optimization. Propagates worker errors.
    void Drain();
    // Drain accepted work and join. Export the final map when an output directory was given.
    // Idempotent; throws on failure.
    void Stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace vio
#endif  // GLOBAL_BACKEND_H
