/**
 * @file aliked_adapter.cpp
 * @brief Extract rectified ALIKED features and triangulate stereo map landmarks.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/aliked_adapter.h"
#include "vio/foundation.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>  // NOLINT(build/c++17): This target requires C++17.
#include <fstream>
#include <stdexcept>
#include <thread>

#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace vio {
namespace {

constexpr std::size_t kFeatureCount = 500;
constexpr std::size_t kDescriptorDimension = 128;
constexpr float kAlikedGrid = 512.0F;
constexpr int kDisparityWidth = 384;
constexpr int kDisparityHeight = 288;
constexpr std::size_t kFeatureFloats = kFeatureCount * (2 + kDescriptorDimension + 1);
constexpr std::size_t kResponseFloats = kFeatureFloats + kDisparityWidth * kDisparityHeight;
constexpr int kBorderPx = 6;
constexpr float kMinDisparityPx = 1.5F;
constexpr float kMinDepthM = 0.15F;
constexpr float kMaxVerticalErrorPx = 0.75F;

bool InsideStereoImage(cv::Point2f pixel, cv::Size size) {
    return pixel.x >= kBorderPx && pixel.y >= kBorderPx && pixel.x < size.width - kBorderPx &&
        pixel.y < size.height - kBorderPx;
}

// A bidirectional match still needs texture and local photometric agreement.
bool PatchesAgree(const cv::Mat& left, const cv::Mat& right, cv::Point2f a, cv::Point2f b) {
    constexpr int kPatchSize = 9;
    constexpr double kMinCorrelation = 0.90;
    cv::Mat first, second;
    cv::getRectSubPix(left, {kPatchSize, kPatchSize}, a, first);
    cv::getRectSubPix(right, {kPatchSize, kPatchSize}, b, second);
    first.convertTo(first, CV_32F);
    second.convertTo(second, CV_32F);
    first -= cv::mean(first);
    second -= cv::mean(second);
    const double norm = cv::norm(first) * cv::norm(second);
    return norm > 1.0 && first.dot(second) >= kMinCorrelation * norm;
}

// Use the measured left-right tracks first. LAS2 supplies disparity only for the remaining
// ALIKED detections. A single detection can never contribute two landmarks.
void TriangulateLandmarks(const cv::Mat& left, const cv::Mat& right, double focal_baseline,
    const float* las2, std::vector<LearnedFeature>& features) {
    if (features.empty())
        return;
    if (!(focal_baseline > 0) || !std::isfinite(focal_baseline))
        throw std::invalid_argument("Invalid focal length or stereo baseline");
    std::vector<TrackPoint> seeds;
    seeds.reserve(features.size());
    for (const auto& feature : features)
        seeds.push_back({seeds.size(), {feature.pixel[0], feature.pixel[1]}, 0});

    std::vector<LearnedFeature> accepted;
    accepted.reserve(seeds.size());
    const auto valid = [focal_baseline](float disparity) {
        return disparity > kMinDisparityPx && disparity < focal_baseline / kMinDepthM;
    };
    const auto append = [&](std::size_t index, float disparity) {
        auto& feature = features[index];
        feature.depth_m = static_cast<float>(focal_baseline / disparity);
        accepted.push_back(feature);
    };
    const auto tracks = TrackGridFeatures(left, right, seeds, 15.0, std::nextafter(0.5, 0.0));
    for (const auto& match : tracks.points) {
        const auto a = seeds[match.id].point;
        const auto b = match.point;
        const float disparity = a.x - b.x;
        if (match.error < 15.0F && valid(disparity) &&
            std::abs(a.y - b.y) < kMaxVerticalErrorPx && InsideStereoImage(a, left.size()) &&
            InsideStereoImage(b, right.size()) && PatchesAgree(left, right, a, b))
            append(match.id, disparity);
    }
    // Pixel centres and horizontal disparities both scale between the two image grids.
    const float sx = static_cast<float>(kDisparityWidth) / left.cols;
    const float sy = static_cast<float>(kDisparityHeight) / left.rows;
    for (const auto& seed : seeds) {
        if (features[seed.id].depth_m > 0.0F || !InsideStereoImage(seed.point, left.size()))
            continue;
        const int col = std::clamp(static_cast<int>((seed.point.x + 0.5F) * sx),
            0, kDisparityWidth - 1);
        const int row = std::clamp(static_cast<int>((seed.point.y + 0.5F) * sy),
            0, kDisparityHeight - 1);
        const float disparity = las2[row * kDisparityWidth + col] / sx;
        const cv::Point2f other(seed.point.x - disparity, seed.point.y);
        if (valid(disparity) && InsideStereoImage(other, right.size()) &&
            PatchesAgree(left, right, seed.point, other))
            append(seed.id, disparity);
    }
    features.swap(accepted);
}

using Clock = std::chrono::steady_clock;
constexpr auto kStartupTimeout = std::chrono::seconds(60);
constexpr auto kRequestTimeout = std::chrono::seconds(30);
constexpr auto kTerminateGrace = std::chrono::milliseconds(250);
constexpr auto kKillGrace = std::chrono::seconds(1);

// Partial progress and interrupted syscalls must never extend the deadline. The helper may
// close immediately after a valid response, so consume buffered data even on POLLHUP.
void WaitReady(int descriptor, short events, Clock::time_point deadline, const char* what) {
    pollfd stream{descriptor, events, 0};
#ifdef POLLRDHUP
    stream.events |= POLLRDHUP;
#endif
    while (true) {
        const auto remaining =
            std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
        if (remaining.count() <= 0)
            throw std::runtime_error(std::string("ALIKED adapter timed out during ") + what);
        const auto ready = ::poll(&stream, 1, static_cast<int>(remaining.count()));
        if (ready < 0 && errno == EINTR)
            continue;
        if (ready == 0 || Clock::now() >= deadline)
            throw std::runtime_error(std::string("ALIKED adapter timed out during ") + what);
        if (ready < 0)
            throw std::runtime_error(std::string("ALIKED adapter poll failed during ") + what);
        if (events == POLLIN && (stream.revents & POLLIN))
            return;
        if (stream.revents != events)
            throw std::runtime_error(std::string("ALIKED adapter closed during ") + what);
        return;
    }
}

void ReadExactly(
    int descriptor, void* buffer, std::size_t size, Clock::time_point deadline, const char* what) {
    auto* cursor = static_cast<char*>(buffer);
    std::size_t done = 0;
    while (done < size) {
        WaitReady(descriptor, POLLIN, deadline, what);
        const auto got = ::recv(descriptor, cursor + done, size - done, MSG_DONTWAIT);
        if (got < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
            continue;
        if (got <= 0)
            throw std::runtime_error(std::string("ALIKED adapter closed during ") + what);
        done += static_cast<std::size_t>(got);
    }
}

void WriteExactly(int descriptor, const void* buffer, std::size_t size, Clock::time_point deadline,
    const char* what) {
    const auto* cursor = static_cast<const char*>(buffer);
    std::size_t done = 0;
    while (done < size) {
        WaitReady(descriptor, POLLOUT, deadline, what);
        // POLLOUT only guarantees space for some bytes. Never block on the rest of a frame.
        const auto put =
            ::send(descriptor, cursor + done, size - done, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (put < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
            continue;
        if (put <= 0)
            throw std::runtime_error(std::string("ALIKED adapter closed during ") + what);
        done += static_cast<std::size_t>(put);
    }
}

// A host may already have reaped the child. In that case never signal the former PID.
bool ReapUntil(pid_t child, Clock::time_point deadline) {
    while (true) {
        const auto result = ::waitpid(child, nullptr, WNOHANG);
        if (result == child || (result < 0 && errno != EINTR))
            return true;
        if (Clock::now() >= deadline)
            return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

std::string ReadManifestValue(const std::string& text, const std::string& key) {
    const auto at = text.find("\"" + key + "\"");
    if (at == std::string::npos)
        throw std::runtime_error("model manifest is missing " + key);
    const auto open = text.find('"', text.find(':', at));
    const auto close = open == std::string::npos ? std::string::npos : text.find('"', open + 1);
    if (open == std::string::npos || close == std::string::npos)
        throw std::runtime_error("malformed model manifest entry " + key);
    return text.substr(open + 1, close - open - 1);
}

}  // namespace

struct AlikedAdapter::Pipe {
    ~Pipe();
    pid_t child = -1;
    int channel = -1;
    bool has_request_flags = false;
    std::chrono::milliseconds request_timeout = kRequestTimeout;
};

const char* AlikedAdapter::GetProfile() {
    return "aliked500_las2_rectified_v1";
}

std::unique_ptr<AlikedAdapter> AlikedAdapter::FromManifest(const std::string& manifest) {
    std::ifstream stream(manifest);
    if (!stream)
        throw std::runtime_error("cannot read model manifest " + manifest);
    const std::string text{
        std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    const auto root = std::filesystem::path(manifest).parent_path();
    const auto resolve = [&](const char* key) {
        const auto declared = std::filesystem::path(ReadManifestValue(text, key));
        const auto full = declared.is_absolute() ? declared : root / declared;
        if (!std::filesystem::exists(full))
            throw std::runtime_error("model manifest path does not exist: " + full.string());
        return full.string();
    };
    return std::make_unique<AlikedAdapter>(
        resolve("executable"), resolve("aliked"), resolve("las2"));
}

AlikedAdapter::AlikedAdapter(
    const std::string& executable, const std::string& aliked, const std::string& las2)
    : AlikedAdapter(executable, aliked, las2, kStartupTimeout, kRequestTimeout) {}

AlikedAdapter::AlikedAdapter(const std::string& executable, const std::string& aliked,
    const std::string& las2, std::chrono::milliseconds startup_timeout,
    std::chrono::milliseconds request_timeout)
    : pipe_(std::make_unique<Pipe>()) {
    // poll takes a signed millisecond count. Avoid negative values (infinite waits).
    if (startup_timeout.count() <= 0 || startup_timeout.count() > INT_MAX ||
        request_timeout.count() <= 0 || request_timeout.count() > INT_MAX)
        throw std::invalid_argument("invalid ALIKED adapter timeout");
    const auto deadline = Clock::now() + startup_timeout;
    pipe_->request_timeout = request_timeout;
    // The helper still reads stdin and writes stdout. The parent needs a socket to
    // suppress SIGPIPE per send, and close-on-exec prevents overlap across resets.
    int sockets[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) != 0)
        throw std::runtime_error("cannot create ALIKED adapter socket");
    pipe_->channel = sockets[0];
    pipe_->child = ::fork();
    if (pipe_->child == 0) {
        ::close(sockets[0]);
        if (::dup2(sockets[1], STDIN_FILENO) < 0 || ::dup2(STDIN_FILENO, STDOUT_FILENO) < 0)
            ::_exit(127);
        if (sockets[1] > STDOUT_FILENO)
            ::close(sockets[1]);
        ::execl(executable.c_str(), executable.c_str(), aliked.c_str(), las2.c_str(),
            static_cast<char*>(nullptr));
        ::_exit(127);
    }
    ::close(sockets[1]);
    if (pipe_->child < 0)
        throw std::runtime_error("cannot fork the ALIKED adapter");
    char magic[4] = {};
    ReadExactly(pipe_->channel, magic, sizeof(magic), deadline, "initialization");
    // VLF2 adapters accept a per-request flag word; VLF1 predates it and always computes
    // stereo. Both remain readable so an older adapter keeps working.
    if (std::memcmp(magic, "VLF2", sizeof(magic)) == 0)
        pipe_->has_request_flags = true;
    else if (std::memcmp(magic, "VLF1", sizeof(magic)) != 0)
        throw std::runtime_error("ALIKED/LAS2 initialization failed");
}

AlikedAdapter::~AlikedAdapter() = default;

// Also close and reap the helper when its constructor handshake throws.
AlikedAdapter::Pipe::~Pipe() {
    if (channel >= 0) {
        ::shutdown(channel, SHUT_RDWR);
        ::close(channel);
    }
    if (child <= 0 || ReapUntil(child, Clock::now()))
        return;
    ::kill(child, SIGTERM);
    if (!ReapUntil(child, Clock::now() + kTerminateGrace)) {
        ::kill(child, SIGKILL);
        ReapUntil(child, Clock::now() + kKillGrace);
    }
}

LearnedFeatureSet AlikedAdapter::Extract(std::int64_t stamp_ns, const cv::Mat& left,
    const cv::Mat& right, const cv::Mat& camera_k, double baseline_m, bool require_depth) {
    if (left.type() != CV_8U || right.type() != CV_8U || left.size() != right.size())
        throw std::runtime_error("expected same-size rectified grayscale stereo");
    if (camera_k.type() != CV_64F || camera_k.rows != 3 || camera_k.cols != 3)
        throw std::runtime_error("expected a 3x3 camera matrix");
    if (!pipe_)
        throw std::runtime_error("ALIKED adapter unavailable after transport failure");
    const auto deadline = Clock::now() + pipe_->request_timeout;

    struct {
        std::int64_t stamp;
        std::uint32_t width;
        std::uint32_t height;
    } header{
        stamp_ns, static_cast<std::uint32_t>(left.cols), static_cast<std::uint32_t>(left.rows)};

    std::vector<float> payload(kResponseFloats);
    try {
        const int channel = pipe_->channel;
        WriteExactly(channel, &header, sizeof(header), deadline, "stereo header");
        if (pipe_->has_request_flags) {
            const std::uint32_t flags = require_depth ? 0U : 1U;
            WriteExactly(channel, &flags, sizeof(flags), deadline, "request flags");
        }
        const auto bytes = static_cast<std::size_t>(left.total());
        WriteExactly(channel, left.data, bytes, deadline, "left image");
        WriteExactly(channel, right.data, bytes, deadline, "right image");
        std::int64_t returned = 0;
        ReadExactly(channel, &returned, sizeof(returned), deadline, "stamp echo");
        if (returned != stamp_ns)
            throw std::runtime_error("ALIKED adapter returned a mismatched timestamp");
        ReadExactly(
            channel, payload.data(), payload.size() * sizeof(float), deadline, "inference payload");
    } catch (...) {
        // After a short transfer or timeout, unread bytes cannot belong to a new frame.
        pipe_.reset();
        throw;
    }
    const float* scores = &payload[kFeatureCount * (2 + kDescriptorDimension)];
    const auto pixel = [](float coordinate, int size) {
        const float grid = (coordinate + 1.0F) * ((kAlikedGrid - 1.0F) / 2.0F);
        return std::clamp((grid + 0.5F) * size / kAlikedGrid - 0.5F, 0.0F, float(size - 1));
    };
    LearnedFeatureSet set;
    set.profile = GetProfile();
    set.features.reserve(kFeatureCount);
    for (std::size_t index = 0; index < kFeatureCount; ++index) {
        const float* raw = &payload[index * 2];
        const float* descriptor = &payload[kFeatureCount * 2 + index * kDescriptorDimension];
        if (!(scores[index] > 0.0F) || !std::isfinite(scores[index]) ||
            !std::isfinite(raw[0]) || !std::isfinite(raw[1]))
            continue;
        double squared_norm = 0;
        for (std::size_t i = 0; i < kDescriptorDimension; ++i)
            squared_norm += static_cast<double>(descriptor[i]) * descriptor[i];
        const float norm = static_cast<float>(std::sqrt(squared_norm));
        if (!std::isfinite(norm) || norm <= 1e-6F)
            continue;
        LearnedFeature feature;
        feature.pixel = {pixel(raw[0], left.cols), pixel(raw[1], left.rows)};
        for (std::size_t i = 0; i < kDescriptorDimension; ++i)
            feature.descriptor[i] = descriptor[i] / norm;
        set.features.push_back(feature);
    }
    if (require_depth)
        TriangulateLandmarks(left, right, camera_k.at<double>(0, 0) * baseline_m,
            payload.data() + kFeatureFloats, set.features);
    return set;
}

}  // namespace vio
