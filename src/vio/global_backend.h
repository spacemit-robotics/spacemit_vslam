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
struct WindowCamera;

// Learned landmark set for one keyframe. When a provider is configured the retained
// map records learned descriptors for relocalization, while loop closure keeps its
// own descriptor family: the two consumers need different matchers, not one format.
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
    // A 1.0 m bound first dropped flat_slow from 18 to 15 because a rejected candidate
    // cleared the pending confirmation chain (see confirmation_miss_tolerance below).
    // Once that chain is allowed to survive one missing frame the 1.0 m bound accepts
    // 18/11/9 loops with a 0.947 m worst edge and 21 inliers (2026-12-04 A/B), so it is
    // the default. VIO_LOOP_MAX_EDGE_M in (0,5] overrides it per process; 1.5 keeps the
    // single 1.248 m / 20 inlier edge that this bound rejects.
    double maximum_loop_edge_translation_m = 1.0;
    double maximum_loop_edge_rotation_rad = 0.6;
    // Measured vertical drift on the 542 s run is 6.51 m, so a 1 m bound rejects every
    // loop that would remove it -- including the ones a closure is supposed to prove.
    double maximum_vertical_correction_m = 10.0;
    int confirmation_frames = 2;
    // A frame with no accepted candidate is evidence about that frame's candidate, not about a
    // chain that is already pending: the usual cause is that this frame's own candidate tripped
    // the loop-edge span gate (or fell below min_inliers) while the chain's source frame is
    // still the same place. Historically any such frame cleared the chain, so a good candidate
    // followed by one weak frame could only restart the count at 1 and the chain died before
    // confirmation_frames was reached. This is how many consecutive such frames are tolerated
    // before the chain is cleared: 1 is the historical behaviour (clear on the first rejected
    // frame), 2..4 keep the chain across 1..3 of them. No value relaxes the chain's own
    // consistency test, and since that test bounds the gap to two keyframes, values above 2
    // cannot extend a chain any further today. Default 2 (2026-12-04 A/B): with a 1.0 m loop
    // edge bound it recovers flat_slow 15 -> 18 while keeping the rejected weak edge out, and
    // it leaves flat_fast (11) and live (9) unchanged. VIO_LOOP_CONFIRM_MISSES overrides it.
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
    bool retain_localization_snapshot = false;
    // Supplied by the caller because the adapter lives outside this library. Left
    // empty, the retained map keeps hand-crafted descriptors only.
    std::function<LearnedFeatureSet(const cv::Mat& left, const cv::Mat& right)> learned_features;
    // Optional global place descriptor provider: one unit-length embedding per view.
    std::function<std::vector<float>(const cv::Mat& left)> place_embedding;
    bool bundle_adjustment = false, graph_regularizer = true, float_reduction = false;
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

// Optional backend owns its worker and bounded map. No CosPlace queries.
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
        const cv::Mat* raw_right = nullptr);
    // Applies the most recently committed correction; never modifies local estimator state.
    PoseSample Correct(const PoseSample& pose);
    // Read the latest completed worker state without waiting for accepted work.
    GlobalBackendStats GetStats() const;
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
