/**
 * @file point_line.h
 * @brief Associate point tracks with line segments and filter inconsistent motion.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef POINT_LINE_H
#define POINT_LINE_H
#include "vio/stereo.h"

namespace vio {
struct LineSegment {
    Eigen::Vector2d first, second;
};

struct PointLineSample {
    std::uint64_t id;
    Eigen::Vector2d pixel;
    Eigen::Vector3d point;
};

struct SupportedLine {
    LineSegment segment;
    std::vector<std::uint64_t> ids;
};

struct PointLineOptions {
    bool enabled = false;
    int max_lines = 80, min_support = 3;
    double min_length_px = 30, association_px = 3, match_fraction = 0.6;
    double projection_threshold_px = 4;
    // LSD input scale only; all returned geometry remains in original pixels.
    double detection_scale = 1.0;
    // Execute line detection every N keyframes (1 = every keyframe, 2 = every other, etc.)
    // Non-keyframes always skip detection; this further reduces detection among keyframes.
    int line_detection_interval = 1;
};

struct PointLineMatch {
    std::size_t source, target, shared;
};

struct PointLineFilterResult {
    std::vector<std::uint64_t> rejected_ids;
    std::size_t matches = 0, checked_points = 0;
};

void ValidatePointLineOptions(const PointLineOptions& options);
std::vector<LineSegment> DetectLineSegments(const cv::Mat& gray, const PointLineOptions& options);
std::vector<SupportedLine> AssociatePointLines(const std::vector<LineSegment>& segments,
    const std::vector<PointLineSample>& points, const PointLineOptions& options);
std::vector<PointLineMatch> MatchSupportedLines(const std::vector<SupportedLine>& source,
    const std::vector<SupportedLine>& target, const PointLineOptions& options);
// Geometric veto only: no duplicate residuals from the same support points.
PointLineFilterResult FilterPointLineMotion(const std::vector<SupportedLine>& source,
    const std::vector<SupportedLine>& target, const std::vector<PointLineSample>& source_points,
    const MotionEstimate& motion, const StereoIntrinsics& camera, const PointLineOptions& options);
}  // namespace vio

#endif  // POINT_LINE_H
