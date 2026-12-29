/**
 * @file online.h
 * @brief Advance the visual-inertial estimator and manage its initialization window.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef ONLINE_H
#define ONLINE_H
#include <stdexcept>
#include <string>

#include "vio/initialization.h"
#include "vio/window.h"

namespace vio {
// Recoverable loss of visual support or bounded integration history.
// Invalid inputs/configuration remain fatal.
class EstimationFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// A fixed accepted map can temporarily lose visible support while a genuine
// stereo keyframe is being optimized. This does not license a VO-only output.
class MapSupportFailure : public EstimationFailure {
public:
    using EstimationFailure::EstimationFailure;
};

// Valid ordinary-frame history exceeds its duration ceiling. A real stereo
// closure in flight may supersede this unchanged state; no pose is available.
// Sample-count overflow and invalid IMU data must never use this category.
class PendingImuDurationFailure : public EstimationFailure {
public:
    using EstimationFailure::EstimationFailure;
};

struct StereoTrackMeasurement {
    std::uint64_t id = 0;
    Eigen::Vector2d left = Eigen::Vector2d::Zero(), right = Eigen::Vector2d::Zero();
    Eigen::Vector3d point_in_left = Eigen::Vector3d::Zero();
    bool has_stereo = true;
};

struct LineTrackMeasurement {
    std::vector<std::uint64_t> support_ids;
    Eigen::Vector2d left_first, left_second, right_first, right_second;
    SpatialLine line_in_left;
    bool has_stereo = true;
};

struct OnlineFrame {
    TimeNs time_ns = 0;
    bool keyframe = true;
    // Metric world-from-body VO seed, used ONLY during initialization.
    PoseSample visual_body_pose;
    std::vector<StereoTrackMeasurement> tracks;
    std::vector<LineTrackMeasurement> lines;
    // Empty for first frame; otherwise exact previous/current IMU timestamps.
    std::vector<ImuSample> imu_from_previous;
};

struct OnlineOptions {
    std::size_t initialization_frames = 20, window_states = 6, max_points = 400;
    // Longest inertial gap a single frame interval may span. The field bridge drops samples in
    // bursts (0.1% of gaps exceed 20 ms under load), and rejecting those frames restarts the
    // session, which costs far more than integrating across a short gap. Override with
    // VIO_SDK_MAX_IMU_GAP_MS.
    TimeNs max_imu_gap_ns = 60000000;
    // Duration ceiling for the ordinary-frame IMU history pending since the
    // last keyframe. Sized by the keyframe policy (period plus one frame), not
    // by the old fixed frame stride.
    TimeNs max_pending_keyframe_interval_ns = 2000000000LL;
    TimeNs initialization_min_span_ns = 2'000'000'000LL;
    double gyro_noise = 0.01, accel_noise = 0.1;
    double gyro_walk = 0.001, accel_walk = 0.01, pixel_sigma = 1;
    bool line_factors = false;
    bool keyframe_lines_only = false;
    bool prune_line_outliers = false;
    std::size_t max_lines = 32;
    double line_sigma = 3.0;
    InitializationOptions initialization;
    WindowOptions solver;
    // Zero inherits the regular solver budget for post-initialization windows.
    int full_window_max_iterations = 0;
    // Use the last accepted visual state only as the next nonlinear solve seed.
    bool reuse_visual_seed = false;
};

struct OnlineResult {
    bool initialized = false, initialized_now = false;
    bool initialization_prepared = false;
    bool initialization_capacity_balanced = false;
    bool stationary_bootstrap = false, accel_bias_observable_at_bootstrap = false;
    std::string diagnostic;
    // Path length and accumulated rotation observed over the initialization
    // collection window. The dynamic solve is only attempted once the
    // translation path reaches InitializationOptions::min_translation_path.
    double excitation_translation_m = 0, excitation_rotation_rad = 0;
    // Bootstrap estimates are delayed and explicitly marked initialized_now.
    // Afterwards exactly one estimate per input visual frame, never IMU-only.
    std::vector<PoseSample> estimates;
    WindowResult optimization;
    std::size_t window_states = 0, window_points = 0;
    std::size_t capacity_shifts = 0, window_lines = 0, line_constraints = 0;
    std::size_t line_factors_dropped_on_retry = 0;
    std::size_t line_landmarks_pruned = 0;
    double optimization_ms = 0, marginalization_ms = 0;
    bool full_window_optimization = false;
    InertialState full_window_seed;
    bool reused_visual_seed = false;
    // Finite landmarks outside the current positive-depth projection domain.
    std::size_t rejected_projection_observations = 0;
    std::size_t monocular_constraints = 0;
    TimeNs integrated_interval_ns = 0;
    // A tracked frame below the 12-observation floor was solved with the
    // weak-support guards instead of being rejected.
    bool weak_support_update = false;
    // The weak-support retry ran and its guards rejected the solve.
    bool weak_support_rejected = false;
};

class OnlineEstimator {
public:
    OnlineEstimator(
        const WindowCamera& left, const WindowCamera& right, const OnlineOptions& options = {});
    // Strong exception guarantee: rejected input/solve leaves estimator unchanged.
    OnlineResult Process(const OnlineFrame& frame);
    // Consume the same startup frames as Process, deferring only the successful
    // joint solve and window retirement. Prepared state emits no poses and
    // rejects further frames until FinishInitialization succeeds or is reset.
    OnlineResult PrepareInitialization(const OnlineFrame& frame);
    // Run on an exclusively owned estimator snapshot. Strong exception
    // guarantee; result and metric trajectory match synchronous initialization.
    OnlineResult FinishInitialization();
    void ResetInitializationTimeline();
    enum class InitializationState {
        kUninitialized,
        kInitializing,
        kOk,
    };

    InitializationState GetInitializationState() const {
        if (initialized_)
            return InitializationState::kOk;
        return initialization_started_ ? InitializationState::kInitializing
                                        : InitializationState::kUninitialized;
    }

    // Read-only IMU prediction from the latest accepted visual state. Inputs
    // must bracket [last visual time, time] exactly in the IMU clock domain.
    // False before initialization; invalid intervals throw without mutation.
    bool PredictBodyMotion(TimeNs time, const std::vector<ImuSample>& interval,
        Eigen::Matrix3d* current_from_previous, Eigen::Vector3d* previous_origin_in_current) const;
    // Read-only gyro prediction for actual adjacent frontend images while this
    // estimator may lag. begin must not precede its accepted state, and samples
    // must exactly bracket [begin, end]. Uses accepted bias, never stale velocity.
    // False before initialization; invalid intervals/null output throw.
    bool PredictBodyRotation(TimeNs begin, TimeNs end, const std::vector<ImuSample>& interval,
        Eigen::Matrix3d* current_from_previous) const;

    TimeNs GetLastFrameTime() const {
        return last_time_;
    }

    // Duration of the IMU interval accumulated since the last accepted keyframe.
    // Zero until the estimator has accepted an initialized frame.
    TimeNs PendingKeyframeIntervalNs() const {
        return imu_since_keyframe_.empty()
            ? 0
            : imu_since_keyframe_.back().time_ns - imu_since_keyframe_.front().time_ns;
    }

    const std::vector<std::uint64_t>& GetMapTrackIds() const {
        return point_ids_;
    }

    Eigen::Vector3d GetGravity() const {
        return window_.gravity;
    }

    // Valid after Process returns an accepted visual estimate.
    const InertialState& GetLatestVisualState() const {
        return latest_visual_state_;
    }

private:
    OnlineResult Advance(const OnlineFrame& frame, const std::vector<ImuSample>& incremental_imu);
    OnlineResult FinishWindow(OnlineResult result);
    std::size_t AddObservations(const OnlineFrame& frame, std::size_t state,
        const std::vector<std::uint64_t>* initialization_ids = nullptr);
    void AddLineObservations(const OnlineFrame& frame, std::size_t state);
    std::size_t FindLine(const std::vector<std::uint64_t>& support) const;
    std::size_t PruneLineOutliers();
    void Reintegrate();
    void ShiftOldest();

    // Every frame extends the same IMU interval from the last keyframe anchor,
    // so its preintegration is kept and only the new samples are integrated.
    struct PreintegrationCache {
        bool valid = false;
        std::size_t sample_count = 0;
        TimeNs first_time_ns = 0, last_time_ns = 0;
        Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
        Eigen::Vector3d accel_bias = Eigen::Vector3d::Zero();
        ImuPreintegrationState state;
    };

    const ImuPreintegration& PreintegrateInterval(const std::vector<ImuSample>& samples,
        const Eigen::Vector3d& gyro_bias, const Eigen::Vector3d& accel_bias);
    PreintegrationCache preintegration_cache_;
    std::size_t preintegration_last_samples_ = 0;
    OnlineOptions options_;
    WindowProblem window_;
    std::vector<OnlineFrame> pending_;
    std::vector<OnlineFrame> initialization_history_;
    std::vector<TimeNs> times_;
    std::vector<std::uint64_t> point_ids_;
    std::vector<std::vector<std::uint64_t>> line_supports_;
    std::vector<std::vector<ImuSample>> intervals_;
    std::vector<ImuSample> imu_since_keyframe_;
    bool initialized_ = false, have_frame_ = false, initialization_started_ = false;
    bool defer_initialization_ = false, initialization_prepared_ = false;
    OnlineResult prepared_result_;
    TimeNs last_time_ = 0;
    InertialState latest_visual_state_;
    bool have_visual_state_ = false;

    struct GravityKeyframe {
        TimeNs time_ns;
        InertialState state;
        ImuDelta from_previous;
        ImuSample endpoint;
    };

    void UpdatePeriodicGravity(OnlineResult& result);
    bool FitPeriodicGravity(Eigen::Vector3d& gravity) const;
    bool ReanchorWithGravity(const Eigen::Vector3d& gravity, OnlineResult& result);
    std::vector<GravityKeyframe> gravity_keyframes_;
    TimeNs last_gravity_attempt_ns_ = -1;
    friend struct PeriodicGravityTest;
};
}  // namespace vio

#endif  // ONLINE_H
