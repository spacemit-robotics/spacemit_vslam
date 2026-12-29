/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file tracking_health.h
 * @brief Bounded inertial bridging and recovery policy for VIO tracking loss.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef TRACKING_HEALTH_H
#define TRACKING_HEALTH_H
#include <stdexcept>
#include <string_view>
#include "vio/foundation.h"

namespace vio {
// The bridge holds the last valid fused state on inertial propagation for a
// bounded time while visual support is lost. It never retires keyframes,
// landmarks or IMU intervals: the estimator keeps its last accepted state.
struct TrackingHealthOptions {
    // Hard deadline from the last valid image pose to the end of bridging.
    TimeNs bridge_ns = 1'000'000'000;
    // Consecutive accepted visual frames required before VIO is declared
    // healthy again. Frames still carry a pose; only the mode lags.
    int recovery_frames = 2;
};

struct TrackingHealthState {
    TimeNs last_pose_ns = 0;
    bool have_pose = false;
    bool bridging = false;
    int recovery_streak = 0;
};
enum class TrackingStage {
    kNoPose,
    kBridging,
    kTracking,
};

struct TrackingHealthUpdate {
    TrackingStage stage = TrackingStage::kNoPose;
    // This frame has a visual pose but must remain IMU-propagated in mode.
    bool inertial_only = false;
    // The bridge deadline passed; no pose may be published for this frame.
    bool expired = false;
    // Bridging just became healthy again; the caller should force one
    // stereo keyframe so the estimator does not resume on stale geometry.
    bool force_keyframe = false;
    // The bridging state just started or ended.
    bool entered_bridge = false, left_bridge = false;
};

inline TrackingHealthUpdate ObserveTrackingHealth(TrackingHealthState& state,
    const TrackingHealthOptions& options, TimeNs stamp, bool visual_ok, bool imu_covered) {
    if (options.bridge_ns <= 0 || options.recovery_frames < 1 || options.recovery_frames > 10)
        throw std::runtime_error("invalid tracking health policy");
    if (stamp < 0)
        throw std::runtime_error("negative tracking timestamp");
    TrackingHealthUpdate update;
    if (visual_ok) {
        state.have_pose = true;
        state.last_pose_ns = stamp;
        if (state.bridging) {
            if (++state.recovery_streak >= options.recovery_frames) {
                state.bridging = false;
                state.recovery_streak = 0;
                update.left_bridge = true;
                update.force_keyframe = true;
            }
        } else {
            state.recovery_streak = 0;
        }
        update.stage = TrackingStage::kTracking;
        return update;
    }
    const bool within_bridge =
        state.have_pose && imu_covered && stamp - state.last_pose_ns <= options.bridge_ns;
    if (!within_bridge) {
        state.have_pose = false;
        update.entered_bridge = state.bridging;
        state.bridging = false;
        state.recovery_streak = 0;
        update.stage = TrackingStage::kNoPose;
        update.expired = true;
        return update;
    }
    update.entered_bridge = !state.bridging;
    state.bridging = true;
    state.recovery_streak = 0;
    update.stage = TrackingStage::kBridging;
    update.inertial_only = true;
    return update;
}

// A VO fallback keeps a pose stream alive while the estimator rejects frames,
// but it must not be the end state: the estimator only advances on accepted
// updates, so an unbroken run grows the pending IMU interval until even
// keyframes exceed the bounded budgets and every later frame fails the same
// way. A rejected budget never heals on its own; any other rejection that
// lasts a whole rebuild window is equally stuck.
constexpr TimeNs kMaximumVoFallbackNs = 3'000'000'000;

inline bool RebuildAfterEstimatorRejection(
    std::string_view reason, TimeNs fallback_start_ns, TimeNs timestamp_ns) {
    if (timestamp_ns < fallback_start_ns)
        throw std::runtime_error("fallback start ahead of the rejected frame");
    return reason.find("exceeds bounded budget") != std::string_view::npos ||
        timestamp_ns - fallback_start_ns > kMaximumVoFallbackNs;
}

// The estimator closes its pending IMU interval only on an accepted keyframe,
// and the frontend schedule only guarantees one every 3 s against a 5 s hard
// budget: a single dropped asynchronous candidate is enough to expire the
// epoch. Summaries say "overdue" once the span leaves this margin to spare.
constexpr TimeNs kPendingKeyframeGuardMarginNs = 1'000'000'000;

inline bool KeyframeIntervalOverdue(TimeNs pending_span_ns, TimeNs budget_ns) {
    if (pending_span_ns < 0 || budget_ns <= 0)
        throw std::runtime_error("invalid pending keyframe interval");
    return pending_span_ns > budget_ns - kPendingKeyframeGuardMarginNs;
}

// The VO fallback is a second pose source with its own frame chain. Align it
// with the estimator's world frame using the transform captured at the last
// accepted fused estimate, so a VIO <-> VO mode switch does not jump.
inline Eigen::Isometry3d PoseIsometry(const PoseSample& pose) {
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.linear() = pose.orientation.toRotationMatrix();
    transform.translation() = pose.position;
    return transform;
}

inline Eigen::Isometry3d VisualToWorldAlignment(const PoseSample& fused, const PoseSample& visual) {
    return PoseIsometry(fused) * PoseIsometry(visual).inverse();
}

inline PoseSample AlignVisualFallbackPose(
    const PoseSample& visual, const Eigen::Isometry3d& visual_to_world) {
    const Eigen::Isometry3d aligned = visual_to_world * PoseIsometry(visual);
    PoseSample result = visual;
    result.position = aligned.translation();
    result.orientation = Eigen::Quaterniond(aligned.linear()).normalized();
    return result;
}

// Once the frontend fails several frames in a row, its copy-on-success retry
// chain (equalized re-track, relaxed LK, geometric LK retry, stereo depth
// refresh) only repeats a 41-100 ms search against the same stale reference
// image and cannot recover the lost frame. Allow the full chain on the first
// two consecutive failures, then only every kFrontendRetryStride-th frame so a
// failing run still retries while its frames stay cheap.
constexpr int kFrontendRetryStride = 6;

inline bool FrontendRetryAllowed(int consecutive_failures) {
    if (consecutive_failures < 0)
        throw std::runtime_error("negative frontend failure count");
    return consecutive_failures < 2 || consecutive_failures % kFrontendRetryStride == 0;
}
}  // namespace vio
#endif  // TRACKING_HEALTH_H
