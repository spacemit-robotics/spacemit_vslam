/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file frontend_detector_test.cpp
 * @brief Built-in grid detector selection: FAST-9 by default, GFTT opt-in.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

#include "vio/foundation.h"
#include "vio/frontend.h"
#include "vio/stereo.h"

namespace {
void Check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

vio::StereoCalibration Calibration() {
    vio::StereoCalibration calibration;
    calibration.width = 320;
    calibration.height = 240;
    calibration.left_k = (cv::Mat_<double>(3, 3) << 220, 0, 160, 0, 220, 120, 0, 0, 1);
    calibration.right_k = calibration.left_k.clone();
    calibration.left_d = cv::Mat::zeros(1, 4, CV_64F);
    calibration.right_d = calibration.left_d.clone();
    calibration.right_from_left_rotation = cv::Mat::eye(3, 3, CV_64F);
    calibration.right_from_left_translation = (cv::Mat_<double>(3, 1) << -.15, 0, 0);
    return calibration;
}

vio::StereoFrontend Frontend() {
    vio::KeyframeOptions policy;
    policy.enabled = true;
    policy.max_interval = 1;
    policy.min_tracks = 12;
    return vio::StereoFrontend(Calibration(), {}, 256, false, {}, 0, {}, vio::PointLineOptions{},
        policy, {}, false, 0, {}, {}, false, 1, 0, 0, false);
}

cv::Mat Shift(const cv::Mat& source, int pixels) {
    cv::Mat result(source.size(), source.type(), cv::Scalar(0));
    source(cv::Rect(pixels, 0, source.cols - pixels, source.rows))
        .copyTo(result(cv::Rect(0, 0, source.cols - pixels, source.rows)));
    return result;
}

cv::Mat Scene(unsigned seed) {
    cv::Mat image(240, 320, CV_8UC1);
    cv::RNG random(seed);
    random.fill(image, cv::RNG::UNIFORM, 20, 230);
    return image;
}

// The frontend restarts its feature IDs at 1 for the first frame and detects on
// the rectified left image, so the reference detectors use the same contract.
std::vector<vio::TrackPoint> FastDetected(const cv::Mat& gray) {
    std::uint64_t next = 1;
    return vio::DetectGridFeaturesFast(gray, 8, 6, 12, 20, 7.0F, &next, 1);
}

std::vector<vio::TrackPoint> GfttDetected(const cv::Mat& gray) {
    std::uint64_t next = 1;
    return vio::DetectGridFeatures(gray, 8, 6, 12, &next, 1);
}

const vio::TrackPoint* Find(const std::vector<vio::TrackPoint>& points, std::uint64_t id) {
    const auto it =
        std::find_if(points.begin(), points.end(), [&](const auto& p) { return p.id == id; });
    return it == points.end() ? nullptr : &*it;
}

// One first keyframe must publish tracks taken from the selected built-in
// detector, and not from the other one. Tracks are a stereo-matched subset of
// the detected points, so only the published IDs are compared.
void CheckDetector(const cv::Mat& image, const std::vector<vio::TrackPoint>& selected,
    const std::vector<vio::TrackPoint>& other, const char* message) {
    auto frontend = Frontend();
    const auto result = frontend.Process(1000000000, image, Shift(image, 8));
    Check(result.detector_invoked, "first keyframe did not invoke the detector");
    Check(result.retained_tracks_before_detection == 0, "first keyframe retained tracks");
    Check(result.tracks.size() >= 12, "first keyframe lacks stereo tracks");
    std::size_t distinct = 0;
    for (const auto& track : result.tracks) {
        const auto chosen = Find(selected, track.id);
        Check(chosen != nullptr, message);
        Check(track.left.x() == chosen->point.x && track.left.y() == chosen->point.y, message);
        const auto alternate = Find(other, track.id);
        if (alternate == nullptr || alternate->point.x != track.left.x() ||
            alternate->point.y != track.left.y())
            ++distinct;
    }
    Check(distinct >= 12, message);
}
}  // namespace

int main() {
    try {
        vio::ConfigureNumericalExecution();
        cv::setNumThreads(1);
        cv::setRNGSeed(17);
        // The FAST tuning statics read these once per process; the reference
        // detector below expects the documented defaults.
        ::unsetenv("SPACEMIT_VSLAM_DETECTOR");
        ::unsetenv("SPACEMIT_VSLAM_FAST_THRESHOLD");
        ::unsetenv("SPACEMIT_VSLAM_FAST_MIN_DISTANCE");
        const auto image = Scene(81);
        cv::Mat gray;
        vio::StereoRectifier(Calibration()).RectifyLeft(image, &gray);
        const auto fast = FastDetected(gray);
        const auto gftt = GfttDetected(gray);
        Check(fast.size() >= 12 && gftt.size() >= 12, "fixture image lacks detector output");
        // Unset SPACEMIT_VSLAM_DETECTOR keeps the repository default FAST-9.
        CheckDetector(image, fast, gftt, "default detector is not FAST-9");
        // The explicit value "fast" stays FAST-9.
        ::setenv("SPACEMIT_VSLAM_DETECTOR", "fast", 1);
        CheckDetector(image, fast, gftt, "SPACEMIT_VSLAM_DETECTOR=fast is not FAST-9");
        // GFTT is the opt-in detector.
        ::setenv("SPACEMIT_VSLAM_DETECTOR", "gftt", 1);
        CheckDetector(image, gftt, fast, "SPACEMIT_VSLAM_DETECTOR=gftt is not GFTT");
        ::unsetenv("SPACEMIT_VSLAM_DETECTOR");
        std::cout << "built-in detector defaults to FAST-9 with GFTT opt-in PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
