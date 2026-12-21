/**
 * @file learned_features.h
 * @brief Define learned feature tensors and spatially distributed point candidates.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LEARNED_FEATURES_H
#define LEARNED_FEATURES_H
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace vio {
struct LearnedFeatures {
    std::vector<cv::Point2f> pixels;
    std::vector<float> scores;
    cv::Mat descriptors;  // N x 256, CV_32FC1, one unit descriptor per row.
};

std::vector<cv::Point2f> GridLearnedCandidates(
    const LearnedFeatures& features, cv::Size image_size);

// Optional CPU-only research backend. The caller separately verifies model
// identity/license; tensor validation is not a provenance certification.
class SuperPointModel {
public:
    explicit SuperPointModel(const std::string& model_file);
    ~SuperPointModel();
    SuperPointModel(const SuperPointModel&) = delete;
    SuperPointModel& operator=(const SuperPointModel&) = delete;
    LearnedFeatures Extract(const cv::Mat& gray) const;
    const char* GetRuntimeVersion() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace vio

#endif  // LEARNED_FEATURES_H
