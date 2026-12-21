/**
 * @file aliked_adapter.h
 * @brief Exchange learned keypoints and stereo depths with the ALIKED helper.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef ALIKED_ADAPTER_H
#define ALIKED_ADAPTER_H

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace vio {

// One learned landmark in the rectified left camera frame. The adapter reports the
// pixel and the descriptor; depth comes from the LAS2 disparity of the same frame, so
// a landmark is metric without a separate triangulation step.
struct LearnedFeature {
    std::array<float, 2> pixel{};
    std::array<float, 128> descriptor{};
    float depth_m = 0.0F;
};

// Profile identity travels with the features: a map is only searchable by a client
// that produces the same profile, so a mismatch is rejected instead of mismatched.
struct LearnedFeatureSet {
    std::string profile;
    std::vector<LearnedFeature> features;
};

// Client for the ALIKED/LAS2 stereo adapter. The adapter is a separate process that
// keeps both networks loaded, so one instance serves many frames; spawning per frame
// would pay the model load every time.
class AlikedAdapter {
public:
    // Declared by every artifact this client can consume.
    static const char* GetProfile();
    // Resolves the adapter, ALIKED and LAS2 paths from a model manifest.
    static std::unique_ptr<AlikedAdapter> FromManifest(const std::string& manifest);

    AlikedAdapter(
        const std::string& executable, const std::string& aliked, const std::string& las2);
    // Internal callers can supply shorter budgets for a known deployment or test helper.
    // Both durations must be positive. One request budget covers every input and output.
    AlikedAdapter(const std::string& executable, const std::string& aliked, const std::string& las2,
        std::chrono::milliseconds startup_timeout, std::chrono::milliseconds request_timeout);
    ~AlikedAdapter();
    AlikedAdapter(const AlikedAdapter&) = delete;
    AlikedAdapter& operator=(const AlikedAdapter&) = delete;

    // Both images must already be rectified, equal-intrinsic and single channel.
    // require_depth=false tells the adapter the caller only needs pixel+descriptor, so it
    // may skip the stereo pass and the disparity gate that exists to keep depth valid.
    // Transport failures throw and retire the helper. A partial frame cannot be resumed.
    LearnedFeatureSet Extract(std::int64_t stamp_ns, const cv::Mat& left, const cv::Mat& right,
        const cv::Mat& camera_k, double baseline_m, bool require_depth = true);

private:
    struct Pipe;
    std::unique_ptr<Pipe> pipe_;
};

}  // namespace vio
#endif
