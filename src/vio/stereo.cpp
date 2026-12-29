/**
 * @file stereo.cpp
 * @brief Rectify image pairs and recover metric motion from stereo correspondences.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/stereo.h"

#include <thread>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include "vio/lk_pyramid.h"
#include <stdexcept>

namespace vio {
namespace {
bool IsValidMatrix(const cv::Mat& matrix, int rows, int cols) {
    return matrix.type() == CV_64FC1 && matrix.rows == rows && matrix.cols == cols &&
        cv::checkRange(matrix);
}

void ValidateStereoCalibration(const StereoCalibration& calibration) {
    if (calibration.width < 16 || calibration.height < 16 ||
        !IsValidMatrix(calibration.left_k, 3, 3) || !IsValidMatrix(calibration.right_k, 3, 3) ||
        !IsValidMatrix(calibration.right_from_left_rotation, 3, 3) ||
        !IsValidMatrix(calibration.right_from_left_translation, 3, 1))
        throw std::runtime_error("invalid calibration dimensions or matrices");
    for (const auto& camera_matrix : {calibration.left_k, calibration.right_k})
        if (camera_matrix.at<double>(0, 0) <= 0 || camera_matrix.at<double>(1, 1) <= 0 ||
            std::abs(camera_matrix.at<double>(0, 1)) > 1e-12 ||
            std::abs(camera_matrix.at<double>(1, 0)) > 1e-12 ||
            std::abs(camera_matrix.at<double>(2, 0)) > 1e-12 ||
            std::abs(camera_matrix.at<double>(2, 1)) > 1e-12 ||
            std::abs(camera_matrix.at<double>(2, 2) - 1) > 1e-12)
            throw std::runtime_error("invalid pinhole intrinsics");
    for (const auto& distortion : {calibration.left_d, calibration.right_d})
        if (distortion.type() != CV_64FC1 || (distortion.rows != 1 && distortion.cols != 1) ||
            (distortion.total() != 4 && distortion.total() != 5 && distortion.total() != 8) ||
            !cv::checkRange(distortion))
            throw std::runtime_error("only radtan distortion with 4/5/8 coefficients supported");
    const auto& rotation_matrix = calibration.right_from_left_rotation;
    if (cv::norm(rotation_matrix.t() * rotation_matrix - cv::Mat::eye(3, 3, CV_64F)) > 1e-6 ||
        std::abs(cv::determinant(rotation_matrix) - 1.0) > 1e-6 ||
        cv::norm(calibration.right_from_left_translation) < 1e-6)
        throw std::runtime_error("invalid stereo rotation or baseline");
}
}  // namespace

StereoCalibration ReadStereoCalibration(const std::string& filename) {
    cv::FileStorage input(filename, cv::FileStorage::READ);
    if (!input.isOpened())
        throw std::runtime_error("cannot open stereo calibration");
    StereoCalibration calibration;
    std::string model;
    input["model"] >> model;
    if (model != "pinhole-radtan")
        throw std::runtime_error("expected model: pinhole-radtan");
    input["width"] >> calibration.width;
    input["height"] >> calibration.height;
    input["left_k"] >> calibration.left_k;
    input["right_k"] >> calibration.right_k;
    input["left_d"] >> calibration.left_d;
    input["right_d"] >> calibration.right_d;
    input["right_from_left_rotation"] >> calibration.right_from_left_rotation;
    input["right_from_left_translation"] >> calibration.right_from_left_translation;
    ValidateStereoCalibration(calibration);
    return calibration;
}

TrackResult RefineStereoSeeds(const cv::Mat& left, const cv::Mat& right,
    const std::vector<TrackPoint>& features, const cv::Mat& disparity,
    const StereoIntrinsics& camera) {
    if (left.empty() || left.type() != CV_8UC1 || right.type() != CV_8UC1 ||
        left.size() != right.size() || disparity.type() != CV_32FC1 || disparity.cols < 3 ||
        disparity.rows < 3)
        throw std::runtime_error("invalid stereo seed disparity");
    const float scale_x = static_cast<float>(disparity.cols) / left.cols;
    const float scale_y = static_cast<float>(disparity.rows) / left.rows;
    std::vector<std::size_t> indices;
    std::vector<cv::Point2f> source, seeds;
    for (std::size_t i = 0; i < features.size(); ++i) {
        const auto pixel = features[i].point;
        if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y) || pixel.x < 5 || pixel.y < 5 ||
            pixel.x >= left.cols - 5 || pixel.y >= left.rows - 5)
            continue;
        const int x = cvRound((pixel.x + 0.5F) * scale_x - 0.5F);
        const int y = cvRound((pixel.y + 0.5F) * scale_y - 0.5F);
        if (x < 1 || x >= disparity.cols - 1 || y < 1 || y >= disparity.rows - 1)
            continue;
        std::array<float, 9> samples;
        for (int row = 0; row < 3; ++row)
            std::copy_n(disparity.ptr<float>(y + row - 1) + x - 1, 3, samples.begin() + row * 3);
        if (std::any_of(samples.begin(), samples.end(),
                [](float value) { return !std::isfinite(value) || value <= 0.25F; }))
            continue;
        std::sort(samples.begin(), samples.end());
        const float median = samples[4];
        if (samples.back() - samples.front() > std::max(0.5F, 0.1F * median))
            continue;
        const cv::Point2f target(pixel.x - median / scale_x, pixel.y);
        if (target.x < 5 || target.x >= right.cols - 5)
            continue;
        indices.push_back(i);
        source.push_back(pixel);
        seeds.push_back(target);
    }
    TrackResult result;
    if (source.empty()) {
        result.rejected = features.size();
        return result;
    }
    const cv::Size window(15, 15);
    // One derivative pyramid per image, shared by both directions; the seeds are
    // refined at level zero only, exactly as the previous single-level call.
    std::vector<cv::Mat> left_pyramid, right_pyramid;
    cv::buildOpticalFlowPyramid(
        left, left_pyramid, window, 0, true, cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);
    cv::buildOpticalFlowPyramid(
        right, right_pyramid, window, 0, true, cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);
    std::vector<unsigned char> forward_ok, reverse_ok;
    std::vector<float> forward_error, reverse_error;
    auto target = seeds;
    LkTrackPyramid(left_pyramid, right_pyramid, source, target, forward_ok, forward_error,
        window.width, 0, cv::OPTFLOW_USE_INITIAL_FLOW);
    for (std::size_t i = 0; i < target.size(); ++i)
        if (!forward_ok[i] || !std::isfinite(target[i].x) || !std::isfinite(target[i].y)) {
            forward_ok[i] = 0;
            target[i] = seeds[i];
        }
    auto reverse = source;
    LkTrackPyramid(right_pyramid, left_pyramid, target, reverse, reverse_ok, reverse_error,
        window.width, 0, cv::OPTFLOW_USE_INITIAL_FLOW);
    for (std::size_t i = 0; i < target.size(); ++i) {
        const auto inside = [&](cv::Point2f point) {
            return point.x >= 5 && point.x < left.cols - 5 && point.y >= 5 &&
                point.y < left.rows - 5;
        };
        const double dx = source[i].x - target[i].x;
        const double depth = camera.fx * camera.baseline_m / dx;
        if (!forward_ok[i] || !reverse_ok[i] || !(forward_error[i] < 15) ||
            !(cv::norm(reverse[i] - source[i]) < 0.5) || cv::norm(target[i] - seeds[i]) > 2 ||
            std::abs(source[i].y - target[i].y) >= 0.75 || !inside(target[i]) ||
            !(dx > 0.75 && depth >= 0.15 && depth <= 7.0))
            continue;
        cv::Mat first, second, score;
        cv::getRectSubPix(left, {9, 9}, source[i], first, CV_32F);
        cv::getRectSubPix(right, {9, 9}, target[i], second, CV_32F);
        cv::Scalar first_mean, first_std, second_mean, second_std;
        cv::meanStdDev(first, first_mean, first_std);
        cv::meanStdDev(second, second_mean, second_std);
        if (first_std[0] < 5 || second_std[0] < 5)
            continue;
        cv::matchTemplate(second, first, score, cv::TM_CCOEFF_NORMED);
        if (score.at<float>(0, 0) >= 0.9F)
            result.points.push_back({features[indices[i]].id, target[i], forward_error[i]});
    }
    result.rejected = features.size() - result.points.size();
    return result;
}

namespace {
TrackResult MatchStereoPatchesRange(const cv::Mat& left, const cv::Mat& right,
    const std::vector<TrackPoint>& features, int max_disparity, int vertical_px,
    std::size_t max_matches, int row_offset) {
    if (left.empty() || left.type() != CV_8UC1 || right.type() != CV_8UC1 ||
        left.size() != right.size() || max_disparity < 2 || max_disparity > 512 ||
        vertical_px < 1 || vertical_px > 3)
        throw std::runtime_error("invalid stereo patch input");

    struct Match {
        bool valid = false;
        cv::Point2f pixel;
        double score = 0;
    };

    auto search = [&](const cv::Mat& source, const cv::Mat& target, cv::Point2f pixel,
                    bool forward) {
        Match match;
        if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y) || pixel.x < 4 || pixel.y < 5 ||
            pixel.x >= source.cols - 4 || pixel.y >= source.rows - 5)
            return match;
        const int x = cvRound(pixel.x), y = cvRound(pixel.y);
        constexpr int kPatchRadius = 4;
        if (x < kPatchRadius || y < kPatchRadius + 1 || x >= source.cols - kPatchRadius ||
            y >= source.rows - kPatchRadius - 1)
            return match;
        int source_sum = 0, source_square = 0;
        for (int row = -kPatchRadius; row <= kPatchRadius; ++row) {
            const auto* values = source.ptr<unsigned char>(y + row);
            for (int col = -kPatchRadius; col <= kPatchRadius; ++col) {
                const int value = values[x + col];
                source_sum += value;
                source_square += value * value;
            }
        }
        constexpr int kPatchWidth = 2 * kPatchRadius + 1;
        constexpr int kPatchPixelCount = kPatchWidth * kPatchWidth;
        const double source_variance = kPatchPixelCount * source_square - source_sum * source_sum;
        if (source_variance < 25 * kPatchPixelCount * kPatchPixelCount)
            return match;
        const int lo = std::max(kPatchRadius, forward ? x - max_disparity : x + 1);
        const int hi =
            std::min(target.cols - kPatchRadius - 1, forward ? x - 1 : x + max_disparity);
        if (lo > hi)
            return match;
        const int rows = 2 * vertical_px + 1;
        cv::Mat scores(rows, hi - lo + 1, CV_32FC1);
        double best = -1;
        cv::Point location;
        // Integer moments are exact for 81 unsigned bytes. This avoids the
        // width-dependent template-correlation discrepancy observed on K3.
        for (int dy = -vertical_px; dy <= vertical_px; ++dy)
            for (int tx = lo; tx <= hi; ++tx) {
                int target_sum = 0, target_square = 0, cross = 0;
                for (int row = -kPatchRadius; row <= kPatchRadius; ++row) {
                    const auto* source_row = source.ptr<unsigned char>(y + row);
                    const auto* target_row = target.ptr<unsigned char>(y + dy + row_offset + row);
                    for (int col = -kPatchRadius; col <= kPatchRadius; ++col) {
                        const int u = source_row[x + col], v = target_row[tx + col];
                        target_sum += v;
                        target_square += v * v;
                        cross += u * v;
                    }
                }
                const double variance = kPatchPixelCount * target_square - target_sum * target_sum;
                const float score = variance > 0
                    ? static_cast<float>(
                        std::clamp((kPatchPixelCount * cross - source_sum * target_sum) /
                                std::sqrt(source_variance * variance),
                            -1.0, 1.0))
                    : 0.0F;
                scores.at<float>(dy + vertical_px, tx - lo) = score;
                if (score > best) {
                    best = score;
                    location = cv::Point(tx - lo, dy + vertical_px);
                }
            }
        if (!std::isfinite(best) || best < 0.85)
            return match;
        double second = -1;
        for (int row = 0; row < scores.rows; ++row)
            for (int col = 0; col < scores.cols; ++col)
                if (std::abs(col - location.x) > 2)
                    second = std::max(second, static_cast<double>(scores.at<float>(row, col)));
        if (best - second < 0.05)
            return match;
        double fraction = 0;
        if (location.x > 0 && location.x + 1 < scores.cols) {
            const double left_score = scores.at<float>(location.y, location.x - 1),
                        right_score = scores.at<float>(location.y, location.x + 1);
            const double curvature = left_score - 2 * best + right_score;
            if (curvature < -1e-9)
                fraction = std::clamp(0.5 * (left_score - right_score) / curvature, -0.5, 0.5);
        }
        match.valid = true;
        match.score = best;
        match.pixel = cv::Point2f(static_cast<float>(lo + location.x + fraction),
            static_cast<float>(y + row_offset - vertical_px + location.y));
        return match;
    };
    TrackResult result;
    for (const auto& feature : features) {
        const auto forward = search(left, right, feature.point, true);
        if (!forward.valid) {
            ++result.rejected;
            continue;
        }
        const auto backward = search(right, left, forward.pixel, false);
        if (!backward.valid || cv::norm(backward.pixel - feature.point) > 1 ||
            feature.point.x - forward.pixel.x < 0.75 ||
            std::abs(feature.point.y - forward.pixel.y) > vertical_px) {
            ++result.rejected;
            continue;
        }
        result.points.push_back({feature.id, forward.pixel, static_cast<float>(1 - forward.score)});
        if (max_matches > 0 && result.points.size() >= max_matches)
            break;
    }
    return result;
}
}  // namespace

TrackResult MatchStereoPatches(const cv::Mat& left, const cv::Mat& right,
    const std::vector<TrackPoint>& features, int max_disparity, int vertical_px,
    std::size_t max_matches, int row_offset) {
    // The sweep is independent per feature and dominates the depth stage on replenish frames,
    // so the second half runs on a second core. Results are merged in input order to keep the
    // measurement sequence (and therefore the map) identical to the single-threaded path.
    constexpr std::size_t kSplitMinimum = 48;
    if (features.size() < kSplitMinimum)
        return MatchStereoPatchesRange(
            left, right, features, max_disparity, vertical_px, max_matches, row_offset);
    const auto middle = features.begin() + static_cast<std::ptrdiff_t>(features.size() / 2);
    const std::vector<TrackPoint> head(features.begin(), middle);
    const std::vector<TrackPoint> tail(middle, features.end());
    TrackResult tail_result;
    std::exception_ptr tail_error;
    std::thread worker([&] {
        try {
            tail_result = MatchStereoPatchesRange(
                left, right, tail, max_disparity, vertical_px, max_matches, row_offset);
        } catch (...) {
            tail_error = std::current_exception();
        }
    });
    TrackResult head_result;
    std::exception_ptr head_error;
    try {
        head_result = MatchStereoPatchesRange(
            left, right, head, max_disparity, vertical_px, max_matches, row_offset);
    } catch (...) {
        head_error = std::current_exception();
    }
    worker.join();
    if (head_error)
        std::rethrow_exception(head_error);
    if (tail_error)
        std::rethrow_exception(tail_error);
    TrackResult merged;
    merged.rejected = head_result.rejected + tail_result.rejected;
    merged.points = std::move(head_result.points);
    merged.points.insert(merged.points.end(), tail_result.points.begin(), tail_result.points.end());
    if (max_matches > 0 && merged.points.size() > max_matches)
        merged.points.resize(max_matches);
    return merged;
}

StereoRectifier::StereoRectifier(const StereoCalibration& calibration, bool localization)
    : size_(calibration.width, calibration.height) {
    ValidateStereoCalibration(calibration);
    cv::Mat r0, r1, p0, p1, q;
    sparse_fisheye_ = calibration.sparse_fisheye;
    if (localization && sparse_fisheye_) {
        cv::fisheye::stereoRectify(calibration.left_k, calibration.left_d, calibration.right_k,
            calibration.right_d, size_, calibration.right_from_left_rotation,
            calibration.right_from_left_translation, r0, r1, p0, p1, q,
            cv::CALIB_ZERO_DISPARITY, size_, 0.0, 1.0);
    } else {
        const cv::Mat zero = cv::Mat::zeros(1, 4, CV_64F);
        cv::stereoRectify(calibration.left_k, sparse_fisheye_ ? zero : calibration.left_d,
            calibration.right_k, sparse_fisheye_ ? zero : calibration.right_d, size_,
            calibration.right_from_left_rotation, calibration.right_from_left_translation, r0, r1,
            p0, p1, q, cv::CALIB_ZERO_DISPARITY, 0.0, size_);
    }
    if (std::abs(p1.at<double>(1, 3)) > 1e-8 || p1.at<double>(0, 3) >= -1e-8)
        throw std::runtime_error("only horizontal positive-disparity stereo rigs supported");
    camera_ = {p0.at<double>(0, 0), p0.at<double>(1, 1), p0.at<double>(0, 2), p0.at<double>(1, 2),
        -p1.at<double>(0, 3) / p1.at<double>(0, 0)};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            rectified_from_left_(row, col) = r0.at<double>(row, col);
    if (sparse_fisheye_) {
        auto setup = [&](FisheyeLens& lens, const cv::Mat& camera_matrix, const cv::Mat& distortion,
                        const cv::Mat& rotation_matrix, const cv::Mat& projection, cv::Mat& x,
                        cv::Mat& y) {
            if (distortion.total() != 4)
                throw std::invalid_argument("equidistant lenses require four coefficients");
            lens.intrinsics = {camera_matrix.at<double>(0, 0), camera_matrix.at<double>(1, 1),
                camera_matrix.at<double>(0, 2), camera_matrix.at<double>(1, 2)};
            for (int i = 0; i < 4; ++i)
                lens.distortion[i] = distortion.at<double>(i);
            lens.rotation = rotation_matrix;
            // Only mapping, rectified patch recovery and prediction lookups
            // need the inverse maps. Normal LK never resamples either image.
            cv::fisheye::initUndistortRectifyMap(
                camera_matrix, distortion, rotation_matrix, projection, size_, CV_32FC1, x, y);
        };
        setup(lenses_[0], calibration.left_k, calibration.left_d, r0, p0, left_x_, left_y_);
        setup(lenses_[1], calibration.right_k, calibration.right_d, r1, p1, right_x_, right_y_);
        return;
    }
    // Keep the original float-map path: packed maps failed the independent
    // pixel-equivalence gate with the vendor OpenCV build on K3.
    cv::initUndistortRectifyMap(
        calibration.left_k, calibration.left_d, r0, p0, size_, CV_32FC1, left_x_, left_y_);
    cv::initUndistortRectifyMap(
        calibration.right_k, calibration.right_d, r1, p1, size_, CV_32FC1, right_x_, right_y_);
}

bool StereoRectifier::IsUsingSensorPixels() const {
    return sparse_fisheye_;
}

bool StereoRectifier::RectifyPoint(cv::Point2f pixel, bool right, cv::Point2f& rectified) const {
    return RectifyPointWide(pixel, right, rectified, 0.0);
}

bool StereoRectifier::RectifyPointWide(
    cv::Point2f pixel, bool right, cv::Point2f& rectified, double tan_limit) const {
    if (!sparse_fisheye_) {
        rectified = pixel;
        return true;
    }
    const auto& lens = lenses_[right ? 1 : 0];
    const auto& lens_intrinsics = lens.intrinsics;
    const auto& distortion = lens.distortion;
    const double x = (pixel.x - lens_intrinsics[2]) / lens_intrinsics[0],
                y = (pixel.y - lens_intrinsics[3]) / lens_intrinsics[1];
    const double radius = std::sqrt(x * x + y * y);
    if (!std::isfinite(radius))
        return false;
    double scale = 1.0;
    if (radius > 1e-10) {
        // Kalibr equidistant projection. Bound the angle, not the distorted
        // radius, which can exceed pi/2 at valid USB camera corners.
        double theta = std::min(radius, 1.4);
        bool converged = false;
        for (int step = 0; step < 12; ++step) {
            const double t = theta * theta;
            const double residual = theta *
                    (1 +
                        t *
                            (distortion[0] +
                                t * (distortion[1] + t * (distortion[2] + t * distortion[3])))) -
                radius;
            const double slope = 1 +
                t *
                    (3 * distortion[0] +
                        t * (5 * distortion[1] + t * (7 * distortion[2] + t * 9 * distortion[3])));
            if (!(slope > 1e-9))
                return false;
            if (std::abs(residual) < 1e-9) {
                converged = true;
                break;
            }
            theta -= residual / slope;
            if (!(theta > 0 && theta < CV_PI / 2))
                return false;
        }
        if (!converged)
            return false;
        scale = std::tan(theta) / radius;
    }
    const cv::Vec3d ray = lens.rotation * cv::Vec3d(x * scale, y * scale, 1.0);
    if (!(ray[2] > 1e-9))
        return false;
    rectified = {static_cast<float>(camera_.fx * ray[0] / ray[2] + camera_.cx),
        static_cast<float>(camera_.fy * ray[1] / ray[2] + camera_.cy)};
    if (tan_limit > 0.0)
        return std::abs(ray[0] / ray[2]) <= tan_limit && std::abs(ray[1] / ray[2]) <= tan_limit;
    return rectified.x >= 0 && rectified.x < size_.width && rectified.y >= 0 &&
        rectified.y < size_.height;
}

cv::Point2f StereoRectifier::GetTrackingPixel(cv::Point2f rectified) const {
    if (!sparse_fisheye_)
        return rectified;
    // Out-of-view predictions are rejected by LK and retried from the original point.
    if (!(rectified.x >= 0 && rectified.x < size_.width - 1 && rectified.y >= 0 &&
            rectified.y < size_.height - 1))
        return {-1, -1};
    const int x = static_cast<int>(rectified.x), y = static_cast<int>(rectified.y);
    const float dx = rectified.x - x, dy = rectified.y - y;
    auto sample = [&](const cv::Mat& map) {
        const auto* top = map.ptr<float>(y) + x;
        const auto* bottom = map.ptr<float>(y + 1) + x;
        return (1 - dy) * ((1 - dx) * top[0] + dx * top[1]) +
            dy * ((1 - dx) * bottom[0] + dx * bottom[1]);
    };
    return {sample(left_x_), sample(left_y_)};
}

void StereoRectifier::Rectify(
    const cv::Mat& left, const cv::Mat& right, cv::Mat* out_left, cv::Mat* out_right) const {
    if (!out_left || !out_right || out_left == out_right || left.size() != size_ ||
        right.size() != size_ || left.type() != CV_8UC1 || right.type() != CV_8UC1)
        throw std::runtime_error("invalid stereo images");
    cv::remap(left, *out_left, left_x_, left_y_, cv::INTER_LINEAR);
    cv::remap(right, *out_right, right_x_, right_y_, cv::INTER_LINEAR);
}

void StereoRectifier::RectifyLeft(const cv::Mat& image, cv::Mat* output) const {
    if (!output || image.size() != size_ || image.type() != CV_8UC1)
        throw std::runtime_error("invalid left image");
    cv::remap(image, *output, left_x_, left_y_, cv::INTER_LINEAR);
}

void StereoRectifier::RectifyRight(const cv::Mat& image, cv::Mat* output) const {
    if (!output || image.size() != size_ || image.type() != CV_8UC1)
        throw std::runtime_error("invalid right image");
    cv::remap(image, *output, right_x_, right_y_, cv::INTER_LINEAR);
}

const char* MotionConsensusName(MotionConsensus method) {
    switch (method) {
        case MotionConsensus::kClassicRansac:
            return "classic_ransac";
        case MotionConsensus::kUsacMagsac:
            return "usac_magsac";
        case MotionConsensus::kUsacGraphCut:
            return "usac_graph_cut";
    }
    throw std::runtime_error("invalid PnP consensus method");
}

MotionConsensus ParseMotionConsensus(const std::string& name) {
    for (auto method : {MotionConsensus::kClassicRansac, MotionConsensus::kUsacMagsac,
            MotionConsensus::kUsacGraphCut})
        if (name == MotionConsensusName(method))
            return method;
    throw std::runtime_error("unsupported PnP consensus method: " + name);
}

void ValidateMotionOptions(const MotionOptions& options) {
    MotionConsensusName(options.method);
    if (options.max_iterations < 1 || options.max_iterations > 1000000 ||
        !std::isfinite(options.threshold_px) || options.threshold_px <= 0 ||
        options.threshold_px > 1000 || !std::isfinite(options.confidence) ||
        options.confidence <= 0 || options.confidence >= 1 || options.seed < 0)
        throw std::runtime_error("invalid PnP consensus options");
}

MotionEstimate EstimateCameraMotion(const std::vector<Eigen::Vector3d>& points,
    const std::vector<cv::Point2f>& pixels, const StereoIntrinsics& intrinsics,
    const MotionOptions& options) {
    ValidateMotionOptions(options);
    if (points.size() != pixels.size() || !std::isfinite(intrinsics.fx) ||
        !std::isfinite(intrinsics.fy) || !std::isfinite(intrinsics.cx) ||
        !std::isfinite(intrinsics.cy) || intrinsics.fx <= 0 || intrinsics.fy <= 0)
        throw std::runtime_error("insufficient or invalid PnP input");
    if (points.size() < 6)
        throw TrackingFailure("insufficient PnP correspondences: " + std::to_string(points.size()));
    std::vector<cv::Point3d> object;
    std::vector<cv::Point2d> image;
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (!points[i].allFinite() || points[i].z() <= 0 || !std::isfinite(pixels[i].x) ||
            !std::isfinite(pixels[i].y))
            throw std::runtime_error("invalid PnP correspondence");
        object.emplace_back(points[i].x(), points[i].y(), points[i].z());
        image.emplace_back(pixels[i].x, pixels[i].y);
    }
    cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << intrinsics.fx, 0, intrinsics.cx, 0,
        intrinsics.fy, intrinsics.cy, 0, 0, 1);
    cv::Mat rotation_vector, translation, inliers;
    bool solved = false;
    if (options.method == MotionConsensus::kClassicRansac) {
        // OpenCV's classic RANSAC draws from the global RNG; seed it per call so
        // the serial path is reproducible run to run.
        cv::theRNG().state = static_cast<uint64_t>(options.seed);
        static const bool kEnableAp3P = [] {
            const char* vio_sdk_ap3p_setting = std::getenv("VIO_SDK_AP3P");
            return !vio_sdk_ap3p_setting ||
                (vio_sdk_ap3p_setting[0] == '1' && !vio_sdk_ap3p_setting[1]);
        }();
        const auto solver =
            kEnableAp3P && object.size() >= 12 ? cv::SOLVEPNP_AP3P : cv::SOLVEPNP_EPNP;
        solved = cv::solvePnPRansac(object, image, camera_matrix, cv::noArray(), rotation_vector,
            translation, false, options.max_iterations, static_cast<float>(options.threshold_px),
            options.confidence, inliers, solver);
    } else {
        cv::UsacParams params;
        params.maxIterations = options.max_iterations;
        params.threshold = options.threshold_px;
        params.confidence = options.confidence;
        params.randomGeneratorState = options.seed;
        params.isParallel = false;
        params.sampler = cv::SAMPLING_UNIFORM;
        params.score = options.method == MotionConsensus::kUsacMagsac ? cv::SCORE_METHOD_MAGSAC
                                                                    : cv::SCORE_METHOD_MSAC;
        params.loMethod = options.method == MotionConsensus::kUsacGraphCut ? cv::LOCAL_OPTIM_GC
                                                                            : cv::LOCAL_OPTIM_SIGMA;
        solved = cv::solvePnPRansac(object, image, camera_matrix, cv::noArray(), rotation_vector,
            translation, inliers, params);
    }
    const std::size_t required_inliers = std::max<std::size_t>(6, points.size() / 2);
    if (!solved || inliers.total() < required_inliers) {
        throw TrackingFailure("PnP consensus insufficient: candidates=" +
            std::to_string(points.size()) + " inliers=" + std::to_string(inliers.total()) +
            " required=" + std::to_string(required_inliers));
    }
    if (inliers.type() != CV_32SC1 || inliers.cols != 1)
        throw std::runtime_error("invalid PnP consensus layout");
    std::vector<cv::Point3d> good_object;
    std::vector<cv::Point2d> good_image;
    std::vector<bool> seen(points.size(), false);
    for (int i = 0; i < inliers.rows; ++i) {
        const auto index = inliers.at<int>(i);
        if (index < 0 || static_cast<std::size_t>(index) >= points.size() || seen[index])
            throw std::runtime_error("invalid or duplicate PnP consensus index");
        seen[index] = true;
        good_object.push_back(object[index]);
        good_image.push_back(image[index]);
    }
    cv::solvePnPRefineLM(
        good_object, good_image, camera_matrix, cv::noArray(), rotation_vector, translation);
    cv::Mat rotation;
    cv::Rodrigues(rotation_vector, rotation);
    MotionEstimate result;
    result.inliers = inliers.total();
    for (int i = 0; i < inliers.rows; ++i) {
        const int index = inliers.at<int>(i);
        result.inlier_indices.push_back(static_cast<std::size_t>(index));
    }
    for (int row = 0; row < 3; ++row) {
        result.translation[row] = translation.at<double>(row);
        for (int col = 0; col < 3; ++col)
            result.rotation(row, col) = rotation.at<double>(row, col);
    }
    if (!result.rotation.allFinite() || !result.translation.allFinite())
        throw std::runtime_error("invalid PnP result");
    for (const auto& object_point : good_object)
        if ((result.rotation * Eigen::Vector3d(object_point.x, object_point.y, object_point.z) +
                result.translation)
                .z() <= 0)
            throw TrackingFailure("PnP negative depth");
    return result;
}
}  // namespace vio
