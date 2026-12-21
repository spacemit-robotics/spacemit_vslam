/**
 * @file robot_frame.h
 * @brief Convert fused rig poses into a fixed gravity-aligned base frame.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef ROBOT_FRAME_H
#define ROBOT_FRAME_H

#include "spacemit_vslam.h"
#include "vio/navigation_frame.h"

namespace spacemit_vslam::localization {

// Session-private adapter; never exposes backend objects through the SDK.
class RobotFrame {
public:
    explicit RobotFrame(const RobotFrameConfig& config);
    void Reset();
    void ClearCurrent();
    void Observe(const TrackingResult& result);

    RobotFrameAvailability GetAvailability() const {
        return availability_;
    }

    const std::optional<RobotPose>& GetPose() const {
        return pose_;
    }

    const std::optional<RobotPose>& GetReference() const {
        return reference_;
    }

private:
    Eigen::Isometry3d rig_from_base_;
    vio::NavigationFrame frame_;
    RobotFrameAvailability availability_ = RobotFrameAvailability::kAwaitingInertialAlignment;
    std::optional<RobotPose> pose_, reference_;
};
}  // namespace spacemit_vslam::localization
#endif  // ROBOT_FRAME_H
