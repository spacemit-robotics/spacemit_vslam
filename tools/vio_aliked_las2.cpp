/**
 * @file vio_aliked_las2.cpp
 * @brief Serve ALIKED queries and map-only LAS2 disparity requests over the VLF2 pipe.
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
#include <unistd.h>

namespace {
constexpr int kA100CoreCount = 8;
constexpr int kStereoWidth = 384;
constexpr int kStereoHeight = 288;
constexpr int kDisparityCount = kStereoWidth * kStereoHeight;
constexpr uint32_t kFeaturesOnly = 1U;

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

std::vector<float> AlikedTensor(const cv::Mat& image) {
    cv::Mat resized, single;
    image.convertTo(single, CV_32F);
    cv::resize(single, resized, {512, 512}, 0, 0, cv::INTER_LINEAR);
    resized /= 255.0F;
    const auto count = resized.total();
    std::vector<float> result(3 * count);
    for (int channel = 0; channel < 3; ++channel)
        std::copy_n(resized.ptr<float>(), count, result.begin() + channel * count);
    return result;
}

// The deployed LAS2 graph uses normalized RGB, channel-first FP16 inputs and
// horizontal disparity in model pixels. Keep query-only sessions free of LAS2 workers.
void InferDisparity(Ort::Session& matcher, Ort::Env& env, const Ort::SessionOptions& options,
    const char* model, const cv::Mat& left, const cv::Mat& right, std::vector<float>& disparity) {
    if (!matcher)
        matcher = Ort::Session(env, model, options);
    constexpr std::array<float, 3> kMean{0.485F, 0.456F, 0.406F};
    constexpr std::array<float, 3> kStdDev{0.229F, 0.224F, 0.225F};
    constexpr std::array<int64_t, 4> kShape{1, 3, kStereoHeight, kStereoWidth};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<std::vector<Ort::Float16_t>, 2> buffers;
    std::array<Ort::Value, 2> inputs{Ort::Value{nullptr}, Ort::Value{nullptr}};
    for (std::size_t eye = 0; eye < inputs.size(); ++eye) {
        cv::Mat single, resized;
        (eye == 0 ? left : right).convertTo(single, CV_32F);
        cv::resize(single, resized, {kStereoWidth, kStereoHeight}, 0, 0, cv::INTER_AREA);
        const auto* values = resized.ptr<float>();
        auto& buffer = buffers[eye];
        buffer.reserve(kMean.size() * kDisparityCount);
        for (std::size_t c = 0; c < kMean.size(); ++c)
            for (int i = 0; i < kDisparityCount; ++i)
                buffer.emplace_back((values[i] / 255.0F - kMean[c]) / kStdDev[c]);
        inputs[eye] = Ort::Value::CreateTensor<Ort::Float16_t>(
            memory, buffer.data(), buffer.size(), kShape.data(), kShape.size());
    }
    const char* names[] = {"left", "right"};
    const char* outputs[] = {"disp"};
    auto result = matcher.Run(Ort::RunOptions{}, names, inputs.data(), inputs.size(), outputs, 1);
    const auto info = result.front().GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
        info.GetShape() != std::vector<int64_t>{1, 1, kStereoHeight, kStereoWidth})
        throw std::runtime_error("LAS2 disparity type or geometry mismatch");
    const auto* depth = result.front().GetTensorData<Ort::Float16_t>();
    std::transform(depth, depth + kDisparityCount, disparity.begin(),
        [](Ort::Float16_t value) { return value.ToFloat(); });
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
        Ort::Session matcher{nullptr};
        std::vector<float> disparity(kDisparityCount);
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
            auto rgb = AlikedTensor(left);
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
            if ((request_flags & kFeaturesOnly) == 0)
                InferDisparity(matcher, env, options, argv[2], left, right, disparity);
            else
                std::fill(disparity.begin(), disparity.end(), 0.0F);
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
