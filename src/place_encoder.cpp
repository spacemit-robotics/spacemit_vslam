/**
 * @file place_encoder.cpp
 * @brief Compute CosPlace descriptors with the stereo SDK's ONNX Runtime.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "place_encoder.h"

#if defined(SPACEMIT_VSLAM_ENABLE_COSPLACE) && SPACEMIT_VSLAM_ENABLE_COSPLACE
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>
#ifdef SPACEMIT_VSLAM_USE_SPACEMIT_EP
#include <spacemit_ort_env.h>
#endif
#include <yaml-cpp/yaml.h>

namespace spacemit_vslam::localization {
namespace {
constexpr int kMaxImageWidth = 4096;
constexpr int kMaxImageHeight = 2160;
constexpr std::array<float, 3> kMean = {0.485f, 0.456f, 0.406f};
constexpr std::array<float, 3> kStdDev = {0.229f, 0.224f, 0.225f};

/// The caller supplies the model explicitly, overriding the YAML's optional model_path.
Ort::SessionOptions ReadSessionOptions(const std::string& config) {
    const auto root = YAML::LoadFile(config);
    const auto class_path = root["class"].as<std::string>();
    const auto name = class_path.substr(class_path.find_last_of('.') + 1);
    const auto params = root["default_params"];
    if ((name != "CosPlaceRecognizer" && name != "CosPlaceEncoder") || !params.IsMap())
        throw std::invalid_argument("Expected CosPlace class and default_params");

    const int threads = params["num_threads"] ? params["num_threads"].as<int>() : 4;
    if (threads <= 0)
        throw std::invalid_argument("CosPlace num_threads must be positive");

    const auto providers = params["providers"];
    if (providers && (!providers.IsSequence() || providers.size() != 1))
        throw std::invalid_argument("CosPlace requires one execution provider");
    const auto provider = providers ? providers[0].as<std::string>() : "SpaceMITExecutionProvider";

    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (provider == "SpaceMITExecutionProvider") {
#ifdef SPACEMIT_VSLAM_USE_SPACEMIT_EP
        const auto status = Ort::SessionOptionsSpaceMITEnvInit(options);
        if (!status.IsOK())
            throw std::runtime_error(
                "SpaceMIT EP initialization failed: " + status.GetErrorMessage());
#else
        throw std::invalid_argument("CosPlace SpaceMITExecutionProvider requires a K3 build");
#endif
    } else if (provider != "CPUExecutionProvider") {
        throw std::invalid_argument("Unsupported CosPlace execution provider");
    }
    return options;
}

/// Reject a mismatched tensor before interpreting its memory as float32.
std::vector<std::int64_t> FloatShape(const Ort::TypeInfo& type) {
    if (type.GetONNXType() != ONNX_TYPE_TENSOR)
        throw std::invalid_argument("CosPlace expects tensor input and output");
    const auto tensor = type.GetTensorTypeAndShapeInfo();
    if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::invalid_argument("CosPlace expects float32 input and output");
    return tensor.GetShape();
}
}  // namespace

struct PlaceEncoder::Impl {
    std::mutex inference_mutex_;
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "cosplace"};
    Ort::Session session_;
    Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::string input_name_;
    std::string output_name_;
    std::vector<std::int64_t> shape_;
    std::vector<float> pixels_;
    cv::Mat resized_;

    Impl(const std::string& config, const std::string& model)
        : session_(env_, model.c_str(), ReadSessionOptions(config)) {
        if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
            throw std::invalid_argument("CosPlace expects one image and one descriptor");
        shape_ = FloatShape(session_.GetInputTypeInfo(0));
        if (shape_.size() != 4 || (shape_[0] != 1 && shape_[0] != -1) || shape_[1] != 3 ||
            shape_[2] <= 0 || shape_[2] > kMaxImageHeight || shape_[3] <= 0 ||
            shape_[3] > kMaxImageWidth)
            throw std::invalid_argument("Expected a static CosPlace NCHW image");
        shape_[0] = 1;
        const auto output = FloatShape(session_.GetOutputTypeInfo(0));
        if ((output.size() != 1 && output.size() != 2) ||
            (output.size() == 2 && output[0] != 1 && output[0] != -1) ||
            output.back() != static_cast<std::int64_t>(GetDimension()))
            throw std::invalid_argument("Expected a 512-dimensional CosPlace descriptor");

        Ort::AllocatorWithDefaultOptions allocator;
        input_name_ = session_.GetInputNameAllocated(0, allocator).get();
        output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
        pixels_.resize(shape_[1] * shape_[2] * shape_[3]);
    }

    /// Match the gray left images used to build existing maps. Each RGB plane uses
    /// its own ImageNet statistics, even though all three start from the same gray value.
    void PrepareImage(const cv::Mat& left) {
        if (left.empty() || left.dims != 2 || left.cols > kMaxImageWidth ||
            left.rows > kMaxImageHeight ||
            (left.type() != CV_8UC1 && left.type() != CV_8UC3 && left.type() != CV_8UC4))
            throw std::invalid_argument("Invalid CosPlace left image");

        cv::Mat gray;
        if (left.channels() == 1)
            gray = left;
        else
            cv::cvtColor(left, gray, cv::COLOR_BGR2GRAY);
        cv::resize(gray, resized_, cv::Size(shape_[3], shape_[2]), 0.0, 0.0, cv::INTER_LINEAR);

        const std::size_t plane = resized_.total();
        for (std::size_t channel = 0; channel < kMean.size(); ++channel) {
            const float mean = kMean[channel] * 255.0f;
            const float scale = 1.0f / (kStdDev[channel] * 255.0f);
            float* output = pixels_.data() + channel * plane;
            for (int y = 0; y < resized_.rows; ++y) {
                const auto* row = resized_.ptr<unsigned char>(y);
                for (int x = 0; x < resized_.cols; ++x)
                    *output++ = (row[x] - mean) * scale;
            }
        }
    }

    /// Keep the unit-length descriptor contract used by cosine similarity search.
    std::vector<float> RunInference(const cv::Mat& left) {
        PrepareImage(left);
        auto input = Ort::Value::CreateTensor<float>(
            memory_, pixels_.data(), pixels_.size(), shape_.data(), shape_.size());
        const char* input_key = input_name_.c_str();
        const char* output_key = output_name_.c_str();
        auto result = session_.Run(Ort::RunOptions{}, &input_key, &input, 1, &output_key, 1);
        const auto& tensor = result.at(0);
        if (tensor.GetTensorTypeAndShapeInfo().GetElementCount() != GetDimension())
            throw std::runtime_error("Invalid CosPlace descriptor size");

        const auto* descriptor_values = tensor.GetTensorData<float>();
        std::vector<float> descriptor(descriptor_values, descriptor_values + GetDimension());
        double squared_norm = 0.0;
        for (const double value : descriptor)
            squared_norm += value * value;
        const double norm = std::sqrt(squared_norm);
        if (!std::isfinite(norm) || norm <= 1e-9)
            throw std::runtime_error("Degenerate CosPlace descriptor");
        for (auto& value : descriptor)
            value = static_cast<float>(value / norm);
        return descriptor;
    }
};

std::unique_ptr<PlaceEncoder> PlaceEncoder::Create(
    const std::string& config, const std::string& model) {
    if (config.empty() || model.empty())
        return nullptr;
    try {
        std::unique_ptr<PlaceEncoder> encoder(new PlaceEncoder());
        encoder->impl_ = std::make_unique<Impl>(config, model);
        return encoder;
    } catch (const std::exception& error) {
        std::clog << "CosPlace initialization failed: " << error.what() << '\n';
        return nullptr;
    }
}

PlaceEncoder::~PlaceEncoder() = default;

std::vector<float> PlaceEncoder::Encode(const cv::Mat& left, std::string* error) {
    if (error)
        error->clear();
    try {
        // The runtime input tensor borrows pixels until Run finishes reading the image.
        std::lock_guard<std::mutex> lock(impl_->inference_mutex_);
        return impl_->RunInference(left);
    } catch (const std::exception& failure) {
        if (error)
            *error = failure.what();
        return {};
    }
}
}  // namespace spacemit_vslam::localization

#else

namespace spacemit_vslam::localization {
struct PlaceEncoder::Impl {};

std::unique_ptr<PlaceEncoder> PlaceEncoder::Create(const std::string&, const std::string&) {
    return nullptr;
}

PlaceEncoder::~PlaceEncoder() = default;

std::vector<float> PlaceEncoder::Encode(const cv::Mat&, std::string* error) {
    if (error)
        *error = "built without SPACEMIT_VSLAM_ENABLE_COSPLACE";
    return {};
}
}  // namespace spacemit_vslam::localization

#endif
