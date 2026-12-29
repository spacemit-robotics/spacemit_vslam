/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file frontend_recapture_test.cpp
 * @brief Forced-keyframe recapture of a visually lost stereo chain.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

#include "vio/frontend.h"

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

std::vector<std::uint64_t> Ids(const vio::StereoFrontendResult& result) {
    std::vector<std::uint64_t> ids;
    for (const auto& track : result.tracks)
        ids.push_back(track.id);
    return ids;
}

std::vector<std::uint64_t> Initialize(vio::StereoFrontend& frontend, const cv::Mat& image) {
    auto result = frontend.Process(1000000000, image, Shift(image, 8));
    Check(result.keyframe && result.tracks.size() >= 12, "fixture did not initialize a stereo map");
    frontend.SetEstimatorState(true, Ids(result));
    return Ids(result);
}

template <class Operation>
bool FailsTracking(Operation operation) {
    try {
        operation();
    } catch (const vio::TrackingFailure&) {
        return true;
    }
    return false;
}

// A forced estimator keyframe after a visual loss must not keep failing against
// the reference image of the lost chain: recapture is on by default, so the
// current pair re-acquires a fresh stereo keyframe instead of dropping the
// frame, and the new chain keeps tracking afterwards.
void RecaptureAfterLoss(const cv::Mat& initial, const cv::Mat& fresh) {
    ::unsetenv("VIO_RECAPTURE_KEYFRAME");
    auto frontend = Frontend();
    const auto lost = Initialize(frontend, initial);
    const cv::Mat blank(240, 320, CV_8UC1, cv::Scalar(0));
    Check(FailsTracking([&] { frontend.Process(1050000000, blank, blank, nullptr, true); }),
        "recapture accepted a pair without stereo support");
    const auto recovered = frontend.Process(1160000000, fresh, Shift(fresh, 8), nullptr, true);
    Check(recovered.keyframe && recovered.keyframe_reason == "estimator_handoff",
        "recapture did not report the forced estimator handoff");
    Check(recovered.tracks.size() >= 12, "recaptured keyframe lacks stereo support");
    for (const auto& track : recovered.tracks) {
        Check(track.has_stereo && track.point_in_left.z() > 0,
            "recaptured keyframe lacks a real stereo depth");
        Check(std::none_of(lost.begin(), lost.end(), [&](auto id) { return id == track.id; }),
            "recapture reused a feature ID from the discarded chain");
    }
    const auto moved = Shift(fresh, 3);
    const auto next = frontend.Process(1210000000, moved, Shift(moved, 8));
    Check(next.tracks.size() >= 12, "frame after recapture stopped tracking");
    std::size_t continued = 0;
    for (const auto& track : next.tracks)
        continued +=
            std::find_if(recovered.tracks.begin(), recovered.tracks.end(),
                [&](const auto& point) { return point.id == track.id; }) != recovered.tracks.end();
    Check(continued >= 12, "frame after recapture lost the fresh landmark set");
}

// VIO_RECAPTURE_KEYFRAME=0 restores the old behavior: the lost chain keeps
// failing against its stale reference image.
void RecaptureCanBeDisabled(const cv::Mat& initial, const cv::Mat& fresh) {
    ::setenv("VIO_RECAPTURE_KEYFRAME", "0", 1);
    auto frontend = Frontend();
    const auto lost = Initialize(frontend, initial);
    const cv::Mat blank(240, 320, CV_8UC1, cv::Scalar(0));
    Check(FailsTracking([&] { frontend.Process(1050000000, blank, blank, nullptr, true); }),
        "blank pair did not fail the forced keyframe");
    Check(
        FailsTracking([&] { frontend.Process(1080000000, fresh, Shift(fresh, 8), nullptr, true); }),
        "VIO_RECAPTURE_KEYFRAME=0 recovered a visually lost chain");
    ::unsetenv("VIO_RECAPTURE_KEYFRAME");
}

// The recapture belongs to the forced handoff only: an ordinary frame keeps its
// failure, and a forced keyframe whose chain still tracks keeps its tracked IDs.
void RecaptureRequiresForce(const cv::Mat& initial, const cv::Mat& fresh) {
    ::unsetenv("VIO_RECAPTURE_KEYFRAME");
    auto frontend = Frontend();
    Initialize(frontend, initial);
    const cv::Mat blank(240, 320, CV_8UC1, cv::Scalar(0));
    Check(FailsTracking([&] { frontend.Process(1050000000, blank, blank); }),
        "blank pair did not fail the ordinary frame");
    Check(FailsTracking([&] { frontend.Process(1100000000, fresh, Shift(fresh, 8)); }),
        "ordinary frame recaptured a visually lost chain");
}

void HealthyForcedKeyframeKeepsChain(const cv::Mat& initial) {
    ::unsetenv("VIO_RECAPTURE_KEYFRAME");
    auto frontend = Frontend();
    const auto tracked_ids = Initialize(frontend, initial);
    const auto moved = Shift(initial, 3);
    const auto forced = frontend.Process(1050000000, moved, Shift(moved, 8), nullptr, true);
    Check(forced.keyframe && forced.keyframe_reason == "estimator_handoff",
        "healthy forced keyframe did not run");
    std::size_t kept = 0;
    for (const auto& track : forced.tracks)
        kept += std::find(tracked_ids.begin(), tracked_ids.end(), track.id) != tracked_ids.end();
    Check(kept >= 12, "forced keyframe that tracked normally discarded its chain");
}
}  // namespace

int main() {
    try {
        vio::ConfigureNumericalExecution();
        cv::setNumThreads(1);
        cv::setRNGSeed(17);
        const auto initial = Scene(81);
        const auto fresh = Scene(97);
        RecaptureAfterLoss(initial, fresh);
        RecaptureCanBeDisabled(initial, fresh);
        RecaptureRequiresForce(initial, fresh);
        HealthyForcedKeyframeKeepsChain(initial);
        std::cout << "forced keyframe recapture, disable switch and healthy chain PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
