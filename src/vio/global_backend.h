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
#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "vio/aliked_adapter.h"

namespace cv {
class Mat;
}

namespace vio {
struct OnlineFrame;
struct PoseSample;
struct StereoCalibration;
struct StereoIntrinsics;
struct WindowCamera;

// One physical exposure contributes a CosPlace embedding and rectified ALIKED landmarks.
struct GlobalLocalizationView {
    std::int64_t timestamp_ns = 0;
    Eigen::Isometry3d map_from_camera = Eigen::Isometry3d::Identity();
    std::string learned_profile;
    std::vector<Eigen::Vector3f> learned_points;
    // Row major, learned_profile sized descriptors per point.
    std::vector<float> learned_descriptors;
    std::vector<float> embedding;
};

struct GlobalBackendOptions {
    // The retained map is what map relocalization later searches, so its density sets
    // the recall floor: a query only relocalizes against a view near its own pose.
    // 256 covers an office-scale run at roughly one view per 1.5 s; raise it toward
    // kMaxKeyframeLimit when the map must cover a longer trajectory.
    static constexpr std::size_t kMaxKeyframeLimit = 1024;
    std::size_t queue_capacity = 8, max_keyframes = 256, max_features = 384;
    // Wait for integration and publication of each admitted keyframe by default.
    // Set false for bounded, best-effort admission without waiting for the worker.
    bool drain_after_submit = true;
    std::size_t max_points = 1024, max_observations = 16384, max_loop_edges = 32;
    double keyframe_interval_s = 0.75, loop_minimum_s = 12;
    // A loop only carries information if the platform actually travelled between the two
    // keyframes. A stationary opening stretch produces identity edges that pass every
    // geometric test while correcting nothing, and they consume the loop budget and the
    // post-loop suppression window. Zero disables the check.
    double loop_minimum_path_m = 10;
    // Pre-solve plausibility gate on the correction itself. Measured: opening this to
    // 30 m admitted a loop edge asserting two keyframes 9.87 m apart, and the closure
    // degraded from 0.123 m to 0.235 m. The rejected candidates sat at 9-29 m with
    // rotations clustered at pi and pi/2 -- perpendicular-corridor aliasing.
    double maximum_correction_m = 5;
    double maximum_rotation_correction_rad = 0.6;
    // A loop edge asserts that two keyframes are the same place, so its own translation
    // must be near zero. Accepted closures measure 0.05-0.92 m and false ones 1.55-29 m,
    // which is a clean separation the correction bound alone does not express.
    double maximum_loop_edge_translation_m = 1.0;
    double maximum_loop_edge_rotation_rad = 0.6;
    // Measured vertical drift on the 542 s run is 6.51 m, so a 1 m bound rejects every
    // loop that would remove it -- including the ones a closure is supposed to prove.
    double maximum_vertical_correction_m = 10.0;
    int confirmation_frames = 2;
    // Tolerate missed candidates without relaxing the two-keyframe consistency check.
    // A value of one clears the pending chain on the first rejected frame.
    std::size_t confirmation_miss_tolerance = 2;
    // Independent switches support frozen-input ablations. Defaults retain quality checks.
    bool switchable_loops = true, post_solve_gate = true, vertical_gate = true;
    // Zero selects the full retained graph; otherwise includes fixed boundary nodes.
    std::size_t loop_subgraph_nodes = 0;
    // Euclidean range from the current left camera centre to each map landmark (metres).
    double max_landmarks_distance = 100.0;
    // Rank historical keyframes by their count of eligible, actually observed landmarks.
    int candidates = 16, min_inliers = 20;
    // Six Levenberg-Marquardt iterations cannot fold a multi-metre closure across 256
    // poses, and the post-solve gate then deletes the one edge that carried it. The
    // solver budget is cheap next to descriptor matching, so it is the binding limit.
    int solver_iterations = 40;
    // Only a mapping session with both models retains localization images and descriptors.
    std::function<GlobalLocalizationView(std::int64_t, const cv::Mat&, const cv::Mat&)> build_view;
    // Offline loop features use the rectified model camera, independent of VIO projection.
    std::shared_ptr<const WindowCamera> aliked_camera;
    bool bundle_adjustment = false, graph_regularizer = true, float_reduction = false;
};

struct GlobalBackendStats {
    std::size_t admitted = 0, dropped = 0, integrated = 0, verified_loops = 0, optimizations = 0;
    std::size_t aliked_views = 0, aliked_pairs = 0;
};

// Unproject ALIKED detections with valid stereo depths in the rectified left frame.
// Both live and frozen-trajectory exports use the same depth and descriptor ordering.
void ProjectLearnedLandmarks(const LearnedFeatureSet& features, const StereoIntrinsics& camera,
    std::size_t limit, std::vector<Eigen::Vector3f>& points, std::vector<float>& descriptors);

using GlobalLocalizationMap = std::vector<GlobalLocalizationView>;

// Optional backend owns its worker and bounded map.
// Each backend writes to a fresh subdirectory of the output root. Empty disables logging.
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
    bool Submit(const OnlineFrame& frame, const PoseSample& pose, const cv::Mat& raw_left,
        const Eigen::Vector3d& gravity_world = Eigen::Vector3d::Zero(),
        const cv::Mat* raw_right = nullptr, const cv::Mat* sensor_left = nullptr);
    // Applies the most recently committed correction; never modifies local estimator state.
    PoseSample Correct(const PoseSample& pose);
    // Read the latest completed worker state without waiting for accepted work.
    GlobalBackendStats GetStats() const;
    // Synchronous mapping exports the final graph. Live mapping returns the last
    // completed snapshot without waiting for the producer or the worker.
    std::shared_ptr<const GlobalLocalizationMap> GetLocalizationSnapshot();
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
