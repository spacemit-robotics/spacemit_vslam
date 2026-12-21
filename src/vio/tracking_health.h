/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file tracking_health.h
 * @brief Bounded inertial bridging and recovery policy for VIO tracking loss.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef TRACKING_HEALTH_H
#define TRACKING_HEALTH_H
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
}  // namespace vio
#endif  // TRACKING_HEALTH_H
