/**
 * @file plnet.h
 * @brief Define the two-stage PLNet graph interface and candidate index tensors.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef PLNET_H
#define PLNET_H
#include "vio/learned_features.h"
#include "vio/point_line.h"

namespace vio {
struct PlNetFeatures {
    LearnedFeatures points;
    std::vector<LineSegment> lines;
    std::vector<float> line_scores;
    std::size_t raw_candidates = 0, unique_candidates = 0;
    double stage0_ms = 0, stage1_ms = 0;
};

// Optional research adapter. Published two-stage graph contract, self-written
// index bridge and tensor checks. Model provenance is audited independently.
// Explicitly resizes to 448x320, rescales all output coordinates to input image.
class PlNetModel {
public:
    PlNetModel(const std::string& stage0, const std::string& stage1, bool stage0_ep_conv = false,
        const std::string& profile_prefix = "");
    ~PlNetModel();
    PlNetModel(const PlNetModel&) = delete;
    PlNetModel& operator=(const PlNetModel&) = delete;
    PlNetFeatures Extract(const cv::Mat& gray, int max_lines = 80, double min_length = 30) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct PlNetIndexBridge {
    std::vector<float> pairs, inverse, keep;
};

// Float index tensors follow the published ONNX contract. Require exact integer
// values, positive mask, valid junction IDs; lexicographic pair deduplication.
PlNetIndexBridge BuildPlNetIndexBridge(const std::vector<float>& mask,
    const std::vector<float>& first, const std::vector<float>& second, std::size_t junctions);
}  // namespace vio

#endif  // PLNET_H
