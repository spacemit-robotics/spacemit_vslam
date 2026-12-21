/**
 * @file keyframe.cpp
 * @brief Decide when to refresh the stereo reference based on time and tracking support.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/keyframe.h"

#include <cmath>
#include <map>
#include <stdexcept>

namespace vio {
void ValidateKeyframeOptions(const KeyframeOptions& options) {
    if (options.max_interval < 1 || options.max_interval > 600 || options.max_interval_ms < 0 ||
        options.max_interval_ms > 6000 || options.min_tracks < 12 || options.min_tracks > 576 ||
        !std::isfinite(options.min_shared_ratio) || options.min_shared_ratio <= 0 ||
        options.min_shared_ratio > 1 || !std::isfinite(options.min_motion_inlier_ratio) ||
        options.min_motion_inlier_ratio <= 0.5 || options.min_motion_inlier_ratio > 1 ||
        !std::isfinite(options.max_displacement_px) || options.max_displacement_px <= 0 ||
        options.max_displacement_px > 1000)
        throw std::runtime_error("invalid keyframe scheduling options");
}

void ObserveKeyframeLowMatch(KeyframeLowMatchState& state, bool keyframe, std::uint32_t matches,
    std::uint32_t minimum_matches) {
    if (minimum_matches == 0) {
        state = {};
    } else if (keyframe) {
        // A keyframe made in response to two low-match frames keeps the request
        // armed until the supply actually recovers, so it is not re-armed one
        // frame later while the keyframe's own tracks are still short.
        state.requested = state.requested || state.consecutive_low >= 2;
        state.consecutive_low = 0;
    } else if (5ULL * matches >= 6ULL * minimum_matches) {
        state = {};
    } else if (!state.requested && state.consecutive_low < 2) {
        ++state.consecutive_low;
    }
}

KeyframeDecision SelectKeyframe(const std::vector<TrackPoint>& anchor,
    const std::vector<TrackPoint>& current, int elapsed, bool initialized,
    const KeyframeOptions& options, int stride_phase, const KeyframeLowMatchState& low_match) {
    ValidateKeyframeOptions(options);
    if (elapsed < 0)
        throw std::runtime_error("negative keyframe interval");
    KeyframeDecision decision;
    if (!options.enabled)
        return decision;
    if (!initialized || anchor.empty()) {
        decision.reason = "initialization";
        return decision;
    }
    if (options.absolute_stride) {
        // Stride mode selects on the frame phase alone; the track supply must never
        // suppress a keyframe (see the ratio/time policy below).
        if (stride_phase == 0)
            decision.reason = "stride";
        else
            return {false, "tracked"};
        return decision;
    }
    std::map<std::uint64_t, cv::Point2f> lookup;
    for (const auto& track : anchor)
        if (!track.id || !std::isfinite(track.point.x) || !std::isfinite(track.point.y) ||
            !lookup.emplace(track.id, track.point).second)
            throw std::runtime_error("invalid keyframe anchors");
    std::map<std::uint64_t, bool> seen;
    for (const auto& track : current) {
        if (!track.id || !std::isfinite(track.point.x) || !std::isfinite(track.point.y) ||
            !seen.emplace(track.id, true).second)
            throw std::runtime_error("invalid keyframe tracks");
        const auto it = lookup.find(track.id);
        if (it != lookup.end()) {
            ++decision.shared;
            decision.mean_displacement_px += cv::norm(track.point - it->second);
        }
    }
    if (decision.shared)
        decision.mean_displacement_px /= decision.shared;
    // The counter describes the two preceding regular frames. Evaluate it
    // before observing the current frame so a temporary increase in matches
    // cannot cancel a pending request.
    //
    // Keep the shared-track, displacement and interval checks independent
    // of the absolute track count. Waiting for more tracks before accepting
    // a keyframe can prevent the map from growing when tracking weakens.
    // The shared-track check also covers the loss of all anchor tracks.
    if (options.low_match_trigger && low_match.consecutive_low >= 2)
        decision.reason = "low_matches";
    else if (decision.shared < options.min_shared_ratio * anchor.size())
        decision.reason = "low_shared";
    else if (decision.mean_displacement_px >= options.max_displacement_px)
        decision.reason = "displacement";
    else if (elapsed >= options.max_interval)
        decision.reason = "interval";
    else {
        decision.selected = false;
        decision.reason = "tracked";
    }
    return decision;
}
}  // namespace vio
