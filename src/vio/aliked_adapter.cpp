/**
 * @file aliked_adapter.cpp
 * @brief Keep ALIKED and stereo inference in a persistent helper process.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/aliked_adapter.h"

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
constexpr std::size_t kDisparityWidth = 384;
constexpr std::size_t kDisparityHeight = 288;
// Pixel grid the ALIKED head scores on, and the grid the LAS2 head reports on.
constexpr float kAlikedGrid = 512.0F;
constexpr std::size_t kResponseFloats =
    kFeatureCount * (2 + kDescriptorDimension + 1) + kDisparityWidth * kDisparityHeight;
// Depth gates mirror the declared profile: nearer than this the disparity is
// saturated, farther the depth error stops being useful for verification.
constexpr float kMinimumDisparity = 1.5F;
constexpr float kMaximumInverseDepth = 0.15F;
constexpr float kBorderPixels = 5.0F;

using Clock = std::chrono::steady_clock;
// Allow for the board's initial model load and lazy LAS2 startup on the first depth request.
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
    if (camera_k.rows != 3 || camera_k.cols != 3)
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
    const bool skip_depth = !require_depth;

    const float width = static_cast<float>(left.cols);
    const float height = static_cast<float>(left.rows);
    const float focal = static_cast<float>(camera_k.at<double>(0, 0));
    const float baseline = static_cast<float>(baseline_m);
    const float* scores = &payload[kFeatureCount * (2 + kDescriptorDimension)];
    const float* disparity = &payload[kFeatureCount * (2 + kDescriptorDimension + 1)];
    LearnedFeatureSet set;
    set.profile = GetProfile();
    set.features.reserve(kFeatureCount);
    for (std::size_t index = 0; index < kFeatureCount; ++index) {
        const float* raw = &payload[index * 2];
        const float* descriptor = &payload[kFeatureCount * 2 + index * kDescriptorDimension];
        if (!(scores[index] > 0.0F))
            continue;
        // The head reports normalized coordinates on its own grid; map them back to
        // the rectified image the caller passed in.
        const float x =
            ((raw[0] + 1.0F) * (kAlikedGrid / 2.0F) + 0.5F) * (width / kAlikedGrid) - 0.5F;
        const float y =
            ((raw[1] + 1.0F) * (kAlikedGrid / 2.0F) + 0.5F) * (height / kAlikedGrid) - 0.5F;
        if (!std::isfinite(x) || !std::isfinite(y) || x < 0.0F || y < 0.0F || x >= width ||
            y >= height)
            continue;
        bool finite = true;
        float norm = 0.0F;
        for (std::size_t element = 0; element < kDescriptorDimension; ++element) {
            finite = finite && std::isfinite(descriptor[element]);
            norm += descriptor[element] * descriptor[element];
        }
        if (!finite || !(norm > 1e-6F))
            continue;
        // LAS2 reports on a coarser grid, so sample the disparity at the pixel this
        // landmark sits on rather than interpolating a depth that was never measured.
        const int column = std::clamp(
            static_cast<int>(
                std::lround((x + 0.5F) * (static_cast<float>(kDisparityWidth) / width) - 0.5F)),
            0, static_cast<int>(kDisparityWidth) - 1);
        const int row = std::clamp(
            static_cast<int>(
                std::lround((y + 0.5F) * (static_cast<float>(kDisparityHeight) / height) - 0.5F)),
            0, static_cast<int>(kDisparityHeight) - 1);
        const float sampled = disparity[row * kDisparityWidth + column] *
            (width / static_cast<float>(kDisparityWidth));
        // A localization query only needs pixel + descriptor; the disparity gate exists so
        // the map keeps usable depth. Callers that pass require_depth=false drop that gate
        // and the adapter stereo pass with it, at the cost of keeping points the right
        // image may not see.
        if (skip_depth) {
            if (x < kBorderPixels || x >= width - kBorderPixels || y < kBorderPixels ||
                y >= height - kBorderPixels)
                continue;
        } else {
            if (!std::isfinite(sampled) || !(sampled > kMinimumDisparity) ||
                !(sampled < focal * baseline / kMaximumInverseDepth))
                continue;
            // The right image must actually see the point, otherwise the disparity is
            // a border artifact rather than a measurement.
            if (x - sampled < kBorderPixels || x - sampled >= width - kBorderPixels ||
                y < kBorderPixels || y >= height - kBorderPixels)
                continue;
        }
        LearnedFeature feature;
        feature.pixel = {x, y};
        std::copy_n(descriptor, kDescriptorDimension, feature.descriptor.begin());
        feature.depth_m = skip_depth ? 0.0F : focal * baseline / sampled;
        set.features.push_back(feature);
    }
    return set;
}

}  // namespace vio
