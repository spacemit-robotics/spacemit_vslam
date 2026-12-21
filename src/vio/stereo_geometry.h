/**
 * @file stereo_geometry.h
 * @brief Report stereo correspondence geometry for tracking diagnostics.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef STEREO_GEOMETRY_H
#define STEREO_GEOMETRY_H
#include "vio/foundation.h"

namespace vio {
// Independent candidate: retain valid-depth tracks in reference order. When
// fewer than 12 survive, return the full reference result for patch recovery.
TrackResult TrackStereoGeometry(const TrackingPyramid& left, const TrackingPyramid& right,
    const std::vector<TrackPoint>& features, const StereoIntrinsics& camera,
    const OpticalFlowOptions& options = {});
}  // namespace vio

#endif  // STEREO_GEOMETRY_H
