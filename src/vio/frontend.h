/**
 * @file frontend.h
 * @brief Track and replenish stereo landmarks with optional intermediate left exposures.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef FRONTEND_H
#define FRONTEND_H
#include <functional>
#include <memory>
#include <optional>

#include "vio/keyframe.h"
#include "vio/online.h"
#include "vio/point_line.h"
#include "vio/stereo.h"
#include "vio/temporal_recovery.h"

namespace vio {
using LineDetector = std::function<std::vector<LineSegment>(const cv::Mat&)>;
using CandidateDetector = std::function<std::vector<cv::Point2f>(const cv::Mat&)>;
// Return a disparity image for this exact rectified stereo observation, or an empty Mat.
using StereoSeedProvider = std::function<cv::Mat(TimeNs, const cv::Mat&, const cv::Mat&)>;

struct StereoFrontendResult {
    int lk_window = 21, lk_levels = 3;
    bool predicted_lk = false;
    std::size_t prediction_retries = 0, prediction_recovered = 0;
    bool geometric_lk_retry_attempted = false, geometric_lk_retry_succeeded = false;
    bool relaxed_lk_retry_attempted = false, relaxed_lk_retry_succeeded = false;
    bool prediction_fallback_used = false;
    PoseSample raw_left_pose;
    bool keyframe = true;
    bool stereo_depth_refresh_attempted = false, stereo_depth_refresh_succeeded = false;
    std::size_t refreshed_depths = 0;
    // Stereo LK diagnostics: mean |dy| of the rectified right matches and how many of them the
    // vertical gate rejected. High values mean the patch sweep is redoing the LK work.
    std::size_t stereo_lk_matches = 0, stereo_vertical_rejects = 0;
    double stereo_median_abs_dy = 0;
    std::string keyframe_reason = "every_frame";
    std::size_t supported_lines = 0, matched_lines = 0, line_checked_points = 0,
                line_rejected_points = 0;
    double line_ms = 0;
    // Worker duration overlaps point tracking; wait is charged to line_ms.
    double line_detection_ms = 0, line_wait_ms = 0;
    bool line_detection_parallel = false;
    std::vector<StereoTrackMeasurement> tracks;
    // Real left pixels for accepted-map IDs that lack fresh stereo this frame.
    // Positive propagated depth is a tracking seed; these are never new map points.
    std::vector<StereoTrackMeasurement> retained_map_tracks;
    std::vector<LineTrackMeasurement> lines;
    std::vector<TrackPoint> pose_inputs;
    bool stereo_patch_recovery = false;
    std::size_t stereo_patch_matches = 0;
    std::size_t stereo_seed_matches = 0;
    bool stereo_seed_attempted = false;
    std::size_t motion_correspondences = 0, motion_inliers = 0;
    std::size_t stereo_candidate_pool = 0, stereo_candidate_initial_depths = 0;
    std::size_t stereo_candidate_depths_before_cap = 0;
    bool stereo_candidate_expansion_triggered = false;
    double motion_ms = 0;
    // Foreground wall-clock diagnostics; worker detection overlaps these stages.
    double rectify_ms = 0, pyramid_ms = 0, temporal_ms = 0, detection_ms = 0;
    double stereo_ms = 0, patch_ms = 0, triangulation_ms = 0;
    bool temporal_recovery_attempted = false;
    bool detector_invoked = false;
    std::size_t retained_tracks_before_detection = 0;
    bool learned_recovery_attempted = false, learned_recovery_accepted = false;
    std::size_t intermediate_bridge_frames = 0, intermediate_bridge_tracks = 0;
    bool intermediate_bridge_selected = false, intermediate_bridge_rejected = false;
};

struct FrontendIntermediateResult {
    bool accepted = false;
    std::size_t input_tracks = 0, tracked_tracks = 0;
};
struct FrontendFrameStart;
struct FrontendFrameCompletion;
class StereoFrontend;
struct StereoPreparationIdentity;

/** A single-use, exclusively owned stereo task for one captured frame.
 * Owns its images and private tracker state; Finish may execute on a worker.
 * No method on the same task may be called concurrently.
 */
class StereoKeyframePreparation {
public:
    ~StereoKeyframePreparation();
    StereoKeyframePreparation(StereoKeyframePreparation&&) noexcept;
    StereoKeyframePreparation& operator=(StereoKeyframePreparation&&) noexcept;
    StereoKeyframePreparation(const StereoKeyframePreparation&) = delete;
    StereoKeyframePreparation& operator=(const StereoKeyframePreparation&) = delete;
    // Consume the task, returning the full stereo result and its private state.
    // Throws on failure or reuse. Never mutates the originating live frontend.
    FrontendFrameCompletion Finish();

private:
    struct Impl;
    explicit StereoKeyframePreparation(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class StereoFrontend;
};

struct FrontendPreparationAdoption {
    bool accepted = false;
    std::string reason;
    std::size_t tracked_new_points = 0, rejected_new_points = 0;
    std::size_t projection_rejected_points = 0, lk_rejected_points = 0;
    std::size_t reprojection_rejected_points = 0;
    std::size_t adopted_new_points = 0, map_supported_points = 0;
    std::size_t refreshed_existing_points = 0, rejected_existing_depths = 0;
    // Actual latest left-image observations after a successful causal bridge.
    // Empty on rejection; propagated depth is a seed, never a right observation.
    PoseSample current_left_pose;
    std::vector<StereoTrackMeasurement> current_tracks;
};

class StereoFrontend {
public:
    /**
     * @brief Create a stateful stereo tracker with optional point-line filtering.
     * @param calibration Stereo calibration matching the raw input images; translations in metres.
     * @param motion PnP thresholds and robust estimation settings.
     * @param max_features Maximum retained point budget.
     * @param geometric_lk_retry Retry a failed lightweight PnP with full LK;
     * disabled by default and subject to the same geometric validation.
     * @param detection_threads One or two workers for built-in grid detector cells;
     * two workers preserve serial pixels/IDs and reject custom detectors.
     * @param stereo_candidate_budget Optional post-initialization keyframe-only
     * built-in detector pool, capped to this many candidates before stereo; retained mapping
     * observations remain bounded by the initialized feature budget.
     * @param parallel_lines Detect built-in LSD on a persistent worker while the
     * same image is point-tracked. Joins before point-line validation or failure.
     * @note Process frames in strictly increasing time order on one calling thread.
     * Optional callbacks must outlive their captures and use the same image coordinates.
     */
    explicit StereoFrontend(const StereoCalibration& calibration, const MotionOptions& motion = {},
        int max_features = 576, bool interleave_grid = false, CandidateDetector detector = {},
        int replenish_min_tracks = 0, TemporalRecovery recovery = {},
        PointLineOptions point_line = {}, KeyframeOptions keyframe = {},
        LineDetector line_detector = {}, bool line_factors = false,
        int initialized_max_features = 0, OpticalFlowOptions initialized_flow = {},
        OpticalFlowOptions initialization_flow = {}, bool geometric_lk_retry = false,
        int detection_threads = 1, int stereo_candidate_budget = 0,
        int stereo_candidate_min_depths = 0, bool parallel_lines = false);
    /**
     * @brief Track one synchronized stereo pair and update the local frontend state.
     * @param time Image timestamp in nanoseconds, after the configured time offset.
     * @param left Raw left image with the calibrated dimensions.
     * @param right Raw right image with the calibrated dimensions.
     * @param prediction Optional current-from-previous rectified camera motion.
     * Used only as LK initialization; failed tracks retry from original pixels.
     * @param force_keyframe Require actual stereo measurements for an estimator
     * handoff; propagated temporal depth must not masquerade as stereo.
     * @param defer_optional_keyframe Background mapping is occupied: postpone
     * optional stereo work, preserving forced handoff, required depth refresh,
     * and selected keyframes at or below the 12-point accepted-map support floor.
     * @param export_pose_inputs Export real tracked pixels used by the PnP input.
     * @return Tracks, optional supported lines and execution diagnostics.
     * @note Mutates frame history; not thread-safe. Invalid inputs throw an exception.
     */
    StereoFrontendResult Process(TimeNs time, const cv::Mat& left, const cv::Mat& right,
        const MotionEstimate* prediction = nullptr, bool force_keyframe = false,
        bool defer_optional_keyframe = false, bool export_pose_inputs = false,
        const cv::Mat& ready_disparity = {});

    TimeNs GetLastFrameTime() const {
        return last_time_;
    }

    /**
     * @brief Track actual intermediate left-image pixels without producing a pose.
     * Keeps the original stereo IDs, depths, pose and keyframe clock unchanged.
     * Requires an initialized keyframe frontend. At most three images within
     * 200 ms of its last complete stereo/temporal frame are retained.
     * Each hop uses full-window LK with the original photometric and
     * forward/backward gates.
     * The next Process validates the whole reverse chain and PnP; direct LK
     * remains the fallback. A bridge is considered only when direct depth
     * support is below the configured keyframe minimum track count.
     * @param time Increasing image timestamp in the same clock as Process.
     * @param left Raw calibrated left image; retained pixels are value-owned.
     * @return Acceptance and actual input/retained track counts; no pose.
     * @note Mutates bounded image history; not thread-safe. Rejected inputs
     * leave state unchanged. Invalid inputs throw an exception.
     */
    FrontendIntermediateResult TrackIntermediateImage(TimeNs time, const cv::Mat& left);
    /**
     * @brief Prepare a value-owned tracking state and optional deferred stereo task.
     * Does not modify this frontend. The returned tracking observations are real
     * current left-image measurements; deferred frames contain no right observations.
     * Initialized ordinary keyframes may defer standard detector/LSD stereo work.
     * Initialization, forced handoff and depth-refresh recovery remain synchronous.
     * Custom callbacks and line factors are rejected to avoid sharing mutable captures.
     * Caller must own each returned state exclusively; cross-frame adoption of a
     * completed task requires separate causal feature tracking and epoch validation.
     */
    FrontendFrameStart PrepareFrame(TimeNs time, const cv::Mat& left, const cv::Mat& right,
        const MotionEstimate* prediction = nullptr, bool force_keyframe = false) const;
    /**
     * @brief Merge a completed keyframe's accepted map points into current tracking.
     * Uses the exact pending snapshot identity and every intervening real image.
     * Only accepted_map_ids may be introduced; late or unrelated results are rejected.
     * Does not change the current pose, timestamp, image or produce output poses.
     * Returns explicit rejection without committing partial point changes.
     */
    FrontendPreparationAdoption AdoptPreparedKeyframe(const FrontendFrameCompletion& completed,
        const std::vector<std::uint64_t>& accepted_map_ids);
    // Invalidate an outstanding preparation and discard bounded bridge history.
    void CancelPreparation();
    /**
     * @brief Configure retention of accepted-map left tracks across stereo refresh.
     * Call before the first image on one thread; requires standard point keyframes.
     * Retained observations have no right measurement and share the existing budget.
     */
    void EnableAcceptedTrackRetention(bool enabled);
    void SetStereoSeedProvider(StereoSeedProvider provider, std::size_t minimum_depths);
    void SetEstimatorState(bool initialized, const std::vector<std::uint64_t>& map_ids);
    StereoRectifier rectifier_;

private:
    friend class StereoKeyframePreparation;
    // Drop the reference image, tracked features and landmarks of a broken chain
    // so the next Advance() re-acquires a fresh stereo keyframe instead of
    // tracking against an image the camera no longer sees.
    void DiscardVisualChain();
    StereoFrontendResult Advance(TimeNs time, const cv::Mat& left, const cv::Mat& right,
        const MotionEstimate* prediction, bool force_keyframe, bool defer_optional_keyframe,
        StereoKeyframePreparation::Impl* preparation = nullptr, bool export_pose_inputs = false,
        const cv::Mat& ready_disparity = {});
    StereoFrontendResult FinishStereoKeyframe(TimeNs time, const cv::Mat& gray,
        const cv::Mat& right, cv::Mat other, TrackingPyramid current_pyramid,
        std::vector<TrackingPyramid> right_storage, std::vector<LineSegment> current_segments,
        bool lines_detected, StereoFrontendResult result, const cv::Mat& ready_disparity = {});

    struct Landmark {
        std::uint64_t id;
        Eigen::Vector3d point;
    };

    std::size_t RefreshPreviousDepth();
    cv::Mat previous_, previous_right_raw_;
    StereoSeedProvider stereo_seed_provider_;
    std::size_t stereo_seed_minimum_depths_ = 0;
    std::vector<TrackingPyramid> previous_pyramid_;
    std::vector<TrackPoint> features_;

    struct IntermediateImage {
        TimeNs time;
        TrackingPyramid pyramid;
    };

    std::vector<IntermediateImage> intermediate_images_;
    std::vector<TrackPoint> intermediate_points_;
    TrackResult GetIntermediateTracks(TimeNs time, const TrackingPyramid& current) const;
    std::vector<Landmark> landmarks_;
    bool retain_accepted_tracks_ = false;
    std::uint64_t next_id_ = 1;
    Eigen::Matrix3d rotation_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d position_ = Eigen::Vector3d::Zero();
    TimeNs last_time_ = -1;
    MotionOptions motion_;
    int max_features_ = 576;
    bool interleave_grid_ = false;
    CandidateDetector detector_;
    int replenish_min_tracks_ = 0;
    int detection_threads_ = 1;
    bool parallel_lines_ = false;
    int stereo_candidate_budget_ = 0;
    int stereo_candidate_min_depths_ = 0;
    // Epipolar-constrained patch matching before the unconstrained stereo LK search.
    bool stereo_patch_first_ = false;
    // Accepted vertical offset between the rectified eyes. Field data: stereo LK leaves a
    // systematic ~1.5 px vertical residual on the rectified pair, so the 1.0 px gate rejects
    // nearly every LK depth and starves the estimator. 2.0 px keeps the full-sequence
    // accuracy baseline (0.203 m, 6 loops) and lifts the live pose rate by a quarter.

    double stereo_vertical_px_ = 2.0;
    int stereo_vertical_search_px_ = 2;
    int initialized_max_features_ = 0;
    OpticalFlowOptions initialized_flow_;
    OpticalFlowOptions initialization_flow_;
    bool geometric_lk_retry_ = false;
    TemporalRecovery recovery_;
    std::vector<LineSegment> DetectLines(const cv::Mat& gray) const;
    LineDetector line_detector_;
    bool line_factors_ = false;
    PointLineOptions point_line_;
    KeyframeOptions keyframe_;
    KeyframeLowMatchState keyframe_low_match_;
    bool estimator_initialized_ = false;
    // Consecutive Process() failures; bounds the retry chain in Advance().
    int consecutive_failures_ = 0;
    int frames_since_keyframe_ = 0;
    int keyframe_stride_phase_ = 0;
    TimeNs last_keyframe_time_ = -1;
    int keyframes_since_line_detection_ = 0;
    std::vector<TrackPoint> keyframe_anchors_;
    std::vector<std::uint64_t> estimator_map_ids_;
    std::vector<SupportedLine> previous_lines_;

    struct PreparationBridgeStep {
        TimeNs time = -1;
        MotionEstimate motion;
        OpticalFlowOptions flow;
        std::vector<TrackingPyramid> pyramid;
    };

    std::shared_ptr<const StereoPreparationIdentity> preparation_identity_;
    std::shared_ptr<const StereoPreparationIdentity> completed_preparation_identity_;
    std::vector<PreparationBridgeStep> preparation_steps_;
    std::vector<LineSegment> preparation_current_segments_;
    void AppendPreparationBridge(TimeNs time, const MotionEstimate& motion,
        const OpticalFlowOptions& flow, const TrackingPyramid& pyramid,
        const std::vector<LineSegment>& segments);
};

struct FrontendFrameCompletion {
    StereoFrontendResult result;
    std::unique_ptr<StereoFrontend> frontend;
};

struct FrontendFrameStart {
    StereoFrontendResult tracking;
    std::unique_ptr<StereoFrontend> frontend;
    std::unique_ptr<StereoKeyframePreparation> preparation;
    // Half-open ID range owned by preparation; both zero for synchronous work.
    std::uint64_t reserved_feature_id_begin = 0, reserved_feature_id_end = 0;
};

struct InertialCalibration {
    CameraExtrinsics raw_left;
    OnlineOptions options;
    // Line detection has no downstream consumer while the backend line factors are
    // retired, so the library default keeps it off; set point_line_enabled to re-enable.
    PointLineOptions point_line{false};
    KeyframeOptions keyframe;
    MotionOptions motion;
    int frontend_max_features = 576;
    // Zero preserves the initial budget throughout the run.
    int frontend_initialized_max_features = 0;
    // Optional keyframe-only stereo detection pool; zero retains current policy.
    int frontend_stereo_candidate_budget = 0;
    // Zero expands unconditionally when a candidate budget is enabled.
    int frontend_stereo_candidate_min_depths = 0;
    OpticalFlowOptions frontend_initialized_flow;
    OpticalFlowOptions frontend_initialization_flow;
    int opencv_threads = 1;
    int frontend_replenish_min_tracks = 0;
    int frontend_detection_threads = 1;
    bool frontend_parallel_lines = false;
    bool frontend_predicted_lk = true;
    bool frontend_geometric_lk_retry = false;
    bool frontend_interleave_grid = false;
    // "gftt" selects the built-in grid detector mode, which uses FAST-9 unless
    // SPACEMIT_VSLAM_DETECTOR=gftt asks for GFTT; other values select research models.
    std::string frontend_detector = "gftt";
    // Research runner pins the registered model next to the copied config.
    std::string superpoint_model;
    // Offline ALIKED points keyed by a 64-bit fingerprint of each input image.
    std::string aliked_cache_file;
    std::string plnet_stage0, plnet_stage1;
    std::string plnet_stage0_provider = "cpu";
    // t_IMU = t_camera + offset; not inferred from queue latency.
    TimeNs camera_to_imu_offset_ns = 0;
    // Explicit tolerance only; no asynchronous stereo motion compensation.
    TimeNs stereo_max_skew_ns = 0;
    // Optional loop-detection overrides; unset keeps GlobalBackendOptions defaults.
    // Exposed for frozen-input loop-parameter ablations only.
    std::optional<int> loop_candidates, loop_min_inliers, loop_confirmation_frames;
    std::optional<double> loop_minimum_s, loop_minimum_path_m, loop_maximum_correction_m,
        loop_maximum_rotation_correction_rad, loop_maximum_loop_edge_translation_m,
        loop_maximum_loop_edge_rotation_rad, loop_maximum_vertical_correction_m,
        loop_max_landmarks_distance, loop_patch_minimum_ncc, loop_patch_minimum_gap;
};

InertialCalibration ReadInertialCalibration(const std::string& filename);
}  // namespace vio

#endif  // FRONTEND_H
