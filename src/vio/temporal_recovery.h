/**
 * @file temporal_recovery.h
 * @brief Validate recovered temporal tracks against the current image and active IDs.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef TEMPORAL_RECOVERY_H
#define TEMPORAL_RECOVERY_H
#include <functional>

#include "vio/learned_recovery.h"
#include "vio/stereo.h"

namespace vio {
struct RecoveryAnchor {
    std::uint64_t id = 0;
    cv::Point2f pixel;
    Eigen::Vector3d point = Eigen::Vector3d::Zero();
};

struct RecoveryRequest {
    TimeNs source_time_ns = 0, target_time_ns = 0;
    cv::Mat source_gray, target_gray;
    std::vector<RecoveryAnchor> anchors;
};

struct RecoveryMatch {
    std::uint64_t source_id = 0;
    cv::Point2f target_pixel;
    float probability = 0;
};

struct RecoveryResponse {
    TimeNs source_time_ns = 0, target_time_ns = 0;
    std::vector<RecoveryMatch> matches;
};

using TemporalRecovery = std::function<RecoveryResponse(const RecoveryRequest&)>;

struct ValidatedRecovery {
    MotionEstimate motion;
    LearnedSupport support;
    std::vector<TrackPoint> tracks;
    std::size_t candidates = 0;
};

// Reject before model execution if the source is stale or structurally invalid.
void ValidateRecoveryRequest(const RecoveryRequest& request);
// Strict support, refined-pose reprojection and bounded motion; no state mutation.
ValidatedRecovery ValidateTemporalRecovery(const RecoveryRequest& request,
    const RecoveryResponse& response, const StereoIntrinsics& camera,
    const MotionOptions& options = {});
}  // namespace vio

#endif  // TEMPORAL_RECOVERY_H
