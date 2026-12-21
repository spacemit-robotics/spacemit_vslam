/**
 * @file vio_aliked_las2.cpp
 * @brief Serve VLF2 feature queries and optional stereo depth requests over a binary pipe.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <opencv2/imgproc.hpp>
#include <onnxruntime_cxx_api.h>
#include <spacemit_ort_env.h>
#include <stereo_matching.h>
#include <unistd.h>

namespace {
constexpr int kA100CoreCount = 8;
constexpr int kStereoWidth = 384;
constexpr int kStereoHeight = 288;
constexpr int kStereoTimeoutMs = 5000;
constexpr std::size_t kDisparityCount = kStereoWidth * kStereoHeight;
constexpr uint32_t kSkipStereo = 1U;

// Keep the ORT host pool consistent with the SpaceMIT EP worker count. An unset
// option retains the original full-core ALIKED configuration for offline mapping.
int GetAlikedThreads() {
    const char* setting = std::getenv("SPACEMIT_EP_INTRA_THREAD_NUM");
    if (!setting || !*setting)
        return kA100CoreCount;
    const std::string_view text(setting);
    const char* end = text.data() + text.size();
    int threads = 0;
    const auto parsed = std::from_chars(text.data(), end, threads);
    if (parsed.ec != std::errc{} || parsed.ptr != end || threads < 1 || threads > kA100CoreCount)
        throw std::invalid_argument("SPACEMIT_EP_INTRA_THREAD_NUM must be in [1,8]");
    return threads;
}

void ReadRequest(void* dst, std::size_t bytes) {
    if (!std::cin.read(static_cast<char*>(dst), bytes))
        throw std::runtime_error("truncated stereo input");
}

void WriteResponse(FILE* out, const void* src, std::size_t bytes) {
    if (fwrite(src, 1, bytes, out) != bytes)
        throw std::runtime_error("failed writing inference output");
}

std::vector<float> Tensor(const cv::Mat& image, cv::Size size, bool normalized, bool planar) {
    cv::Mat resized, single;
    image.convertTo(single, CV_32F, normalized ? 1.0 / 255 : 1.0);
    cv::resize(single, resized, size, 0, 0, normalized ? cv::INTER_LINEAR : cv::INTER_AREA);
    const auto count = resized.total();
    const float* image_values = resized.ptr<float>();
    std::vector<float> result(3 * count);
    if (planar) {
        for (int channel = 0; channel < 3; ++channel)
            std::copy_n(image_values, count, result.begin() + channel * count);
    } else {
        for (size_t i = 0; i < count; ++i)
            std::fill_n(result.begin() + 3 * i, 3, image_values[i]);
    }
    return result;
}

// The standalone navigation LAS2 owns its own EP workers. Do not reserve stereo
// cores in a query-only child. The first depth request initializes the reusable
// matcher and checks the fixed VLF2 reply geometry before writing any disparity.
void InferDepth(spacemit::stereo::StereoMatcher& matcher, const char* model_path,
    const cv::Mat& left, const cv::Mat& right, std::vector<float>& disparity) {
    if (!matcher.initialized()) {
        spacemit::stereo::Config config;
        config.model_path = model_path;
        config.a100_core_count = 4;
        config.instance_count = 1;
        config.clear_tcm = false;
        if (!matcher.initialize(config))
            throw std::runtime_error(matcher.last_error());
        const auto info = matcher.model_info();
        if (info.input_width != kStereoWidth || info.input_height != kStereoHeight ||
            info.output_width != kStereoWidth || info.output_height != kStereoHeight ||
            info.output_elements != kDisparityCount || info.input_elements != 3 * kDisparityCount)
            throw std::runtime_error("LAS2 model geometry mismatch");
    }
    const bool planar = matcher.model_info().input_layout == spacemit::stereo::TensorLayout::nchw;
    const cv::Size size(kStereoWidth, kStereoHeight);
    const auto left_tensor = Tensor(left, size, false, planar);
    const auto right_tensor = Tensor(right, size, false, planar);
    if (!matcher.infer(left_tensor.data(), left_tensor.size(), right_tensor.data(),
            right_tensor.size(), disparity.data(), disparity.size(), kStereoTimeoutMs))
        throw std::runtime_error(matcher.last_error());
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::runtime_error("expected ALIKED and LAS2 model paths");
        // SDK diagnostics may write stdout. Reserve the original pipe for binary replies.
        FILE* reply = fdopen(dup(STDOUT_FILENO), "wb");
        if (!reply || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
            throw std::runtime_error("cannot separate inference diagnostics");
        cv::setNumThreads(1);
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "vio_local_features");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(GetAlikedThreads());
        options.SetInterOpNumThreads(1);
        const auto status = Ort::SessionOptionsSpaceMITEnvInit(options);
        if (!status.IsOK())
            throw std::runtime_error(
                "SpaceMIT EP initialization failed: " + status.GetErrorMessage());
        Ort::Session session(env, argv[1], options);
        Ort::AllocatorWithDefaultOptions allocator;
        auto name = session.GetInputNameAllocated(0, allocator);
        const char* input_name = name.get();
        const char* outputs[] = {"keypoints", "descriptors", "scores"};
        const std::array<int64_t, 4> shape{1, 3, 512, 512};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        spacemit::stereo::StereoMatcher matcher;
        // VLF2 adds a per-request flag word: bit0 asks to skip the stereo pass because
        // the caller only needs pixel + descriptor (a localization query).
        WriteResponse(reply, "VLF2", 4);
        fflush(reply);
        while (std::cin.peek() != EOF) {
            int64_t stamp;
            uint32_t size[2];
            ReadRequest(&stamp, sizeof(stamp));
            ReadRequest(size, sizeof(size));
            uint32_t request_flags = 0;
            ReadRequest(&request_flags, sizeof(request_flags));
            if (!size[0] || !size[1] || size[0] > 4096 || size[1] > 4096)
                throw std::runtime_error("invalid input size");
            cv::Mat left(size[1], size[0], CV_8U), right(left.size(), CV_8U);
            ReadRequest(left.data, left.total());
            ReadRequest(right.data, right.total());
            auto rgb = Tensor(left, {512, 512}, true, true);
            auto input =
                Ort::Value::CreateTensor<float>(memory, rgb.data(), rgb.size(), shape.data(), 4);
            auto features = session.Run(Ort::RunOptions{}, &input_name, &input, 1, outputs, 3);
            const std::array<std::vector<int64_t>, 3> expected{{{500, 2}, {500, 128}, {500}}};
            for (size_t i = 0; i < 3; ++i) {
                auto type = features[i].GetTensorTypeAndShapeInfo();
                if (type.GetShape() != expected[i] ||
                    type.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                    throw std::runtime_error("ALIKED model output mismatch");
            }
            // Keep the fixed-size disparity field even when no depth was requested.
            std::vector<float> disparity(kDisparityCount, 0.0F);
            if ((request_flags & kSkipStereo) == 0)
                InferDepth(matcher, argv[2], left, right, disparity);
            WriteResponse(reply, &stamp, sizeof(stamp));
            for (auto& feature : features)
                WriteResponse(reply, feature.GetTensorData<float>(),
                    feature.GetTensorTypeAndShapeInfo().GetElementCount() * sizeof(float));
            WriteResponse(reply, disparity.data(), disparity.size() * sizeof(float));
            fflush(reply);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
