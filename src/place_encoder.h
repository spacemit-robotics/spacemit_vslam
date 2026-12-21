/**
 * @file place_encoder.h
 * @brief Optional CosPlace descriptors for coarse map retrieval.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef PLACE_ENCODER_H
#define PLACE_ENCODER_H

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace cv {
class Mat;
}

namespace spacemit_vslam::localization {
/// Mapping and localization workers can share the same model and reusable input buffer.
class PlaceEncoder {
public:
    /// Load the CosPlace YAML and explicit ONNX model. Return nullptr if disabled or invalid.
    static std::unique_ptr<PlaceEncoder> Create(
        const std::string& config, const std::string& model);
    ~PlaceEncoder();
    PlaceEncoder(const PlaceEncoder&) = delete;
    PlaceEncoder& operator=(const PlaceEncoder&) = delete;

    /// Encode one rectified 8-bit left image (gray, BGR or BGRA). On failure return an
    /// empty vector so the caller can search the full map. Calls are serialized internally.
    /// If supplied, error receives this call's failure details or an empty string on success.
    std::vector<float> Encode(const cv::Mat& left, std::string* error = nullptr);

    /// Number of floats stored per place descriptor in a localization map.
    static constexpr std::size_t GetDimension() {
        return 512;
    }

private:
    struct Impl;
    PlaceEncoder() = default;
    std::unique_ptr<Impl> impl_;
};
}  // namespace spacemit_vslam::localization

#endif  // PLACE_ENCODER_H
