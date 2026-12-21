/**
 * @file keyframe.h
 * @brief Decide when to refresh the stereo reference based on time and tracking support.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef KEYFRAME_H
#define KEYFRAME_H
#include "vio/foundation.h"

namespace vio {
struct KeyframeOptions {
    // Track/solve every frame; only selected keyframes add points and enter the window.
    bool enabled = true;
    // Reference track count for the low-match trigger. It is deliberately not a
    // keyframe gate: the decision below uses the survivor ratio and the interval.
    int max_interval = 5, min_tracks = 40;
    // Sensor-time ceiling; zero preserves the frame-count-only policy.
    int max_interval_ms = 0;
    double min_shared_ratio = 0.65, max_displacement_px = 20;
    double min_motion_inlier_ratio = 0.85;
    bool allow_prediction_only_refresh = true;
    bool absolute_stride = false;
    // Request a keyframe after two consecutive regular frames with too few matches.
    // Wait for tracking to recover before issuing another low-match request.
    bool low_match_trigger = true;
};

// A keyframe clears the count but keeps a completed request latched.
// A regular frame with at least 120% of minimum_matches clears both fields.
// A zero reference disables the trigger and clears its state.
struct KeyframeLowMatchState {
    int consecutive_low = 0;
    bool requested = false;
};

void ObserveKeyframeLowMatch(KeyframeLowMatchState& state, bool keyframe, std::uint32_t matches,
    std::uint32_t minimum_matches);

struct KeyframeDecision {
    bool selected = true;
    const char* reason = "every_frame";
    std::size_t shared = 0;
    double mean_displacement_px = 0;
};

void ValidateKeyframeOptions(const KeyframeOptions& options);
KeyframeDecision SelectKeyframe(const std::vector<TrackPoint>& anchor,
    const std::vector<TrackPoint>& current, int elapsed, bool initialized,
    const KeyframeOptions& options, int stride_phase = 0,
    const KeyframeLowMatchState& low_match = {});
}  // namespace vio

#endif  // KEYFRAME_H
