/**
 * @file point_line.cpp
 * @brief Associate point tracks with line segments and filter inconsistent motion.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/point_line.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <opencv2/imgproc.hpp>
#include <set>
#include <stdexcept>

namespace vio {
namespace {
Eigen::Vector3d Equation(const LineSegment& line) {
    if (!line.first.allFinite() || !line.second.allFinite())
        throw std::runtime_error("nonfinite line");
    const Eigen::Vector2d d = line.second - line.first;
    const double length = d.norm();
    if (length < 1e-6)
        throw std::runtime_error("degenerate line");
    const Eigen::Vector2d normal(-d.y() / length, d.x() / length);
    return {normal.x(), normal.y(), -normal.dot(line.first)};
}

void ValidateSupported(const std::vector<SupportedLine>& lines) {
    if (lines.size() > 256)
        throw std::runtime_error("line budget exceeded");
    for (const auto& line : lines) {
        Equation(line.segment);
        if (!std::is_sorted(line.ids.begin(), line.ids.end()) ||
            std::adjacent_find(line.ids.begin(), line.ids.end()) != line.ids.end() ||
            (!line.ids.empty() && !line.ids.front()))
            throw std::runtime_error("line IDs must be sorted, positive and unique");
    }
}

std::size_t Shared(const SupportedLine& lhs, const SupportedLine& rhs) {
    std::size_t count = 0, i = 0, j = 0;
    while (i < lhs.ids.size() && j < rhs.ids.size()) {
        if (lhs.ids[i] == rhs.ids[j]) {
            ++count;
            ++i;
            ++j;
        } else if (lhs.ids[i] < rhs.ids[j])
            ++i;
        else
            ++j;
    }
    return count;
}
}  // namespace

void ValidatePointLineOptions(const PointLineOptions& options) {
    if (options.max_lines < 1 || options.max_lines > 256 || options.min_support < 3 ||
        options.min_support > 1000 || !std::isfinite(options.min_length_px) ||
        options.min_length_px < 5 || !std::isfinite(options.association_px) ||
        options.association_px <= 0 || options.association_px > 10 ||
        !std::isfinite(options.match_fraction) || options.match_fraction <= 0.5 ||
        options.match_fraction > 1 || !std::isfinite(options.projection_threshold_px) ||
        options.projection_threshold_px <= options.association_px ||
        options.projection_threshold_px > 100 || !std::isfinite(options.detection_scale) ||
        options.detection_scale < 0.25 || options.detection_scale > 1)
        throw std::runtime_error("invalid point-line options");
}

std::vector<LineSegment> DetectLineSegments(const cv::Mat& gray, const PointLineOptions& options) {
    ValidatePointLineOptions(options);
    if (gray.empty() || gray.type() != CV_8UC1)
        throw std::runtime_error("line detector requires gray8");
    std::vector<cv::Vec4f> detected;
    cv::Mat input = gray;
    if (options.detection_scale != 1) {
        const cv::Size size(
            std::max(2, static_cast<int>(std::lround(gray.cols * options.detection_scale))),
            std::max(2, static_cast<int>(std::lround(gray.rows * options.detection_scale))));
        cv::resize(gray, input, size, 0, 0, cv::INTER_AREA);
    }
    // LSD retains image-sized workspaces. Each calling thread owns its detector;
    // concurrent frontends never share OpenCV's mutable detection state.
    thread_local auto detector = cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
    detector->detect(input, detected);
    const double sx = static_cast<double>(gray.cols) / input.cols;
    const double sy = static_cast<double>(gray.rows) / input.rows;
    std::vector<LineSegment> result;
    for (const auto& v : detected) {
        LineSegment line{{v[0], v[1]}, {v[2], v[3]}};
        if (options.detection_scale != 1) {
            line.first = {(v[0] + 0.5) * sx - 0.5, (v[1] + 0.5) * sy - 0.5};
            line.second = {(v[2] + 0.5) * sx - 0.5, (v[3] + 0.5) * sy - 0.5};
        }
        if ((line.second - line.first).norm() >= options.min_length_px)
            result.push_back(line);
    }
    std::stable_sort(result.begin(), result.end(), [](const auto& lhs, const auto& rhs) {
        return (lhs.second - lhs.first).squaredNorm() > (rhs.second - rhs.first).squaredNorm();
    });
    if (result.size() > static_cast<std::size_t>(options.max_lines))
        result.resize(options.max_lines);
    return result;
}

std::vector<SupportedLine> AssociatePointLines(const std::vector<LineSegment>& segments,
    const std::vector<PointLineSample>& points, const PointLineOptions& options) {
    ValidatePointLineOptions(options);
    if (segments.size() > static_cast<std::size_t>(options.max_lines) || points.size() > 1000)
        throw std::runtime_error("point-line budget exceeded");
    std::set<std::uint64_t> seen;
    for (const auto& sample : points)
        if (!sample.id || !sample.pixel.allFinite() || !sample.point.allFinite() ||
            sample.point.z() <= 0 || !seen.insert(sample.id).second)
            throw std::runtime_error("invalid point-line sample");
    std::vector<SupportedLine> result;
    for (const auto& line : segments) {
        const auto equation = Equation(line);
        const Eigen::Vector2d direction = line.second - line.first;
        const double length2 = direction.squaredNorm();
        SupportedLine supported{line, {}};
        for (const auto& sample : points) {
            const double along = (sample.pixel - line.first).dot(direction);
            if (along >= 0 && along <= length2 &&
                std::abs(equation.head<2>().dot(sample.pixel) + equation.z()) <=
                    options.association_px)
                supported.ids.push_back(sample.id);
        }
        std::sort(supported.ids.begin(), supported.ids.end());
        if (supported.ids.size() >= static_cast<std::size_t>(options.min_support))
            result.push_back(std::move(supported));
    }
    return result;
}

std::vector<PointLineMatch> MatchSupportedLines(const std::vector<SupportedLine>& source_lines,
    const std::vector<SupportedLine>& target_lines, const PointLineOptions& options) {
    ValidatePointLineOptions(options);
    ValidateSupported(source_lines);
    ValidateSupported(target_lines);
    std::vector<PointLineMatch> candidates;
    for (std::size_t i = 0; i < source_lines.size(); ++i)
        for (std::size_t j = 0; j < target_lines.size(); ++j) {
            const auto count = Shared(source_lines[i], target_lines[j]);
            if (count >= static_cast<std::size_t>(options.min_support) &&
                static_cast<double>(count) >= options.match_fraction *
                        std::min(source_lines[i].ids.size(), target_lines[j].ids.size()))
                candidates.push_back({i, j, count});
        }
    std::vector<PointLineMatch> result;
    for (const auto& candidate : candidates) {
        bool unique = true;
        for (const auto& other : candidates)
            if ((candidate.source != other.source || candidate.target != other.target) &&
                (candidate.source == other.source || candidate.target == other.target) &&
                other.shared >= candidate.shared)
                unique = false;
        if (unique)
            result.push_back(candidate);
    }
    return result;
}

PointLineFilterResult FilterPointLineMotion(const std::vector<SupportedLine>& source_lines,
    const std::vector<SupportedLine>& target_lines, const std::vector<PointLineSample>& points,
    const MotionEstimate& motion, const StereoIntrinsics& intrinsics,
    const PointLineOptions& options) {
    const auto matches = MatchSupportedLines(source_lines, target_lines, options);
    if (!motion.rotation.allFinite() || !motion.translation.allFinite() ||
        (motion.rotation.transpose() * motion.rotation - Eigen::Matrix3d::Identity()).norm() >
            1e-6 ||
        std::abs(motion.rotation.determinant() - 1) > 1e-6 || !std::isfinite(intrinsics.fx) ||
        !std::isfinite(intrinsics.fy) || !std::isfinite(intrinsics.cx) ||
        !std::isfinite(intrinsics.cy) || intrinsics.fx <= 0 || intrinsics.fy <= 0)
        throw std::runtime_error("invalid point-line projection");
    std::map<std::uint64_t, Eigen::Vector3d> lookup;
    for (const auto& sample : points)
        if (!sample.id || !sample.point.allFinite() || sample.point.z() <= 0 ||
            !lookup.emplace(sample.id, sample.point).second)
            throw std::runtime_error("invalid source line depth");
    PointLineFilterResult result;
    result.matches = matches.size();
    std::set<std::uint64_t> checked, rejected;
    for (const auto& match : matches) {
        const auto equation = Equation(target_lines[match.target].segment);
        for (auto id : source_lines[match.source].ids) {
            if (!std::binary_search(target_lines[match.target].ids.begin(),
                    target_lines[match.target].ids.end(), id))
                continue;
            const auto it = lookup.find(id);
            if (it == lookup.end())
                throw std::runtime_error("line support has no depth");
            checked.insert(id);
            const Eigen::Vector3d p = motion.rotation * it->second + motion.translation;
            if (p.z() <= 1e-6) {
                rejected.insert(id);
                continue;
            }
            const Eigen::Vector2d pixel(intrinsics.fx * p.x() / p.z() + intrinsics.cx,
                intrinsics.fy * p.y() / p.z() + intrinsics.cy);
            if (std::abs(equation.head<2>().dot(pixel) + equation.z()) >
                options.projection_threshold_px)
                rejected.insert(id);
        }
    }
    result.checked_points = checked.size();
    result.rejected_ids.assign(rejected.begin(), rejected.end());
    return result;
}
}  // namespace vio
