/**
 * @file aliked_adapter_test.cpp
 * @brief Exercise ALIKED traffic, helper failures and deadlines without model files.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/aliked_adapter.h"
#include "vio/global_backend.h"
#include "vio/online.h"
#include "vio/stereo.h"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
constexpr int kWidth = 640;
constexpr int kHeight = 400;
constexpr std::int64_t kStamp = 81234567;
constexpr auto kRequestTimeout = std::chrono::milliseconds(500);

// Serve one frame and exit. The input and output are larger than the socket buffers.
int ServeFrame(const char* version) {
    const bool mapping = std::string_view(version) == "stereo";
    std::cout.write(mapping ? "VLF2" : version, 4).flush();
    std::int64_t stamp = 0;
    std::uint32_t size[2] = {};
    std::cin.read(reinterpret_cast<char*>(&stamp), sizeof(stamp));
    std::cin.read(reinterpret_cast<char*>(size), sizeof(size));
    if (stamp != kStamp || size[0] != kWidth || size[1] != kHeight)
        return 1;
    if (mapping || std::string_view(version) == "VLF2") {
        std::uint32_t flags = 0;
        std::cin.read(reinterpret_cast<char*>(&flags), sizeof(flags));
        if (flags != (mapping ? 0U : 1U))
            return 1;
    }
    std::vector<char> images(2 * kWidth * kHeight);
    if (!std::cin.read(images.data(), images.size()) ||
        (!mapping && (images.front() != 5 || images.back() != 7)))
        return 1;
    constexpr int kScores = 500 * (2 + 128);
    constexpr int kDisparity = kScores + 500;
    std::vector<float> payload(kDisparity + 384 * 288);
    if (mapping) {
        const int xs[] = {160, 400, 510};
        for (int i = 0; i < 3; ++i) {
            payload[2 * i] = ((xs[i] + 0.5F) * 512 / kWidth - 0.5F) * 2 / 511 - 1;
            payload[2 * i + 1] = (160.5F * 512 / kHeight - 0.5F) * 2 / 511 - 1;
            payload[1000 + i * 128 + i] = 2;
            payload[kScores + i] = 1;
        }
        // LAS2 disagrees with LK on the first point and has no valid third measurement.
        payload[kDisparity + 115 * 384 + 96] = 60.0F;
        payload[kDisparity + 115 * 384 + 240] = 3.0F;
        payload[kDisparity + 115 * 384 + 306] = -1.0F;
    }
    std::cout.write(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
    std::cout.write(reinterpret_cast<const char*>(payload.data()), payload.size() * sizeof(float));
    return std::cout.flush() ? 0 : 1;
}

// The right half has an exposure offset larger than the LK residual limit. Corresponding
// patches retain their normalized correlation, so a valid LAS2 disparity can still supply Z.
void CheckStereoLandmarks(const char* executable) {
    vio::AlikedAdapter adapter(executable, "--helper", "stereo");
    cv::Mat left(kHeight, kWidth, CV_8UC1);
    cv::RNG(407).fill(left, cv::RNG::UNIFORM, 16, 96);
    cv::Mat right = cv::Mat::zeros(left.size(), left.type());
    left.colRange(5, kWidth).copyTo(right.colRange(0, kWidth - 5));
    right.colRange(kWidth / 2, kWidth) += 120;
    // The competing 100-pixel disparity also passes the patch check.
    left(cv::Rect(154, 154, 13, 13)).copyTo(right(cv::Rect(54, 154, 13, 13)));
    const cv::Mat k = (cv::Mat_<double>(3, 3) << 200, 0, 320, 0, 200, 200, 0, 0, 1);
    const auto landmarks = adapter.Extract(kStamp, left, right, k, 0.1);
    if (landmarks.features.size() != 2)
        throw std::runtime_error("Expected one LK and one LAS2 landmark");
    for (std::size_t i = 0; i < 2; ++i) {
        const auto& feature = landmarks.features[i];
        if (feature.descriptor[i] != 1.0F || std::abs(feature.depth_m - 4.0F) > 0.1F)
            throw std::runtime_error("Incorrect stereo depth or descriptor association");
    }
}

void CheckHelperExit(const char* executable, const char* version) {
    vio::AlikedAdapter adapter(executable, "--helper", version);
    const cv::Mat left(kHeight, kWidth, CV_8U, cv::Scalar(5));
    const cv::Mat right(kHeight, kWidth, CV_8U, cv::Scalar(7));
    const cv::Mat camera = cv::Mat::eye(3, 3, CV_64F);
    const auto result = adapter.Extract(kStamp, left, right, camera, 0.1, false);
    if (result.profile != vio::AlikedAdapter::GetProfile() || !result.features.empty())
        throw std::runtime_error("invalid helper reply");

    // Wait without reaping so the adapter still owns the child. No sleep or race with exit.
    siginfo_t status{};
    if (::waitid(P_ALL, 0, &status, WEXITED | WNOWAIT) != 0 || status.si_code != CLD_EXITED ||
        status.si_status != 0)
        throw std::runtime_error("helper did not finish its first request");
    try {
        adapter.Extract(kStamp + 1, left, right, camera, 0.1);
    } catch (const std::runtime_error&) {
        struct sigaction action{};
        if (::sigaction(SIGPIPE, nullptr, &action) != 0 || action.sa_handler != SIG_DFL)
            throw std::runtime_error("adapter changed the host SIGPIPE policy");
        return;
    }
    throw std::runtime_error("request to a closed helper succeeded");
}

// Stay alive past the deadline even after SIGTERM. A broken shutdown implementation
// should fail the elapsed-time check without leaving a permanently orphaned helper.
int StallHelper(std::string_view mode) {
    if (std::signal(SIGTERM, SIG_IGN) == SIG_ERR)
        return 1;
    if (mode == "startup")
        std::cout.write("VL", 2).flush();
    else {
        std::cout.write("VLF2", 4).flush();
        if (mode != "write") {
            std::int64_t stamp = 0;
            std::cin.read(reinterpret_cast<char*>(&stamp), sizeof(stamp));
            std::vector<char> request(3 * sizeof(std::uint32_t) + 2 * kWidth * kHeight);
            std::cin.read(request.data(), request.size());
            if (!std::cin || stamp != kStamp)
                return 1;
            std::cout.write(reinterpret_cast<const char*>(&stamp), sizeof(stamp)).flush();
            if (mode == "half-close") {
                if (::shutdown(STDOUT_FILENO, SHUT_WR) != 0)
                    return 1;
            } else {
                // Each fragment arrives faster than the timeout. Only an overall request
                // deadline bounds this stream, as opposed to a separate timeout per read.
                for (int i = 0; i < 20; ++i) {
                    std::cout.put('x').flush();
                    std::this_thread::sleep_for(std::chrono::milliseconds(150));
                }
            }
        }
    }
    std::this_thread::sleep_for(std::chrono::seconds(6));
    return 0;
}

template <class Function>
void ExpectFailure(Function operation, std::string_view reason) {
    try {
        operation();
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find(reason) == std::string_view::npos)
            throw;
        return;
    }
    throw std::runtime_error("stalled helper operation unexpectedly succeeded");
}

void CheckReaped(std::chrono::steady_clock::time_point start) {
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(2))
        throw std::runtime_error("helper cleanup exceeded its budget");
    if (::waitpid(-1, nullptr, WNOHANG) != -1 || errno != ECHILD)
        throw std::runtime_error("helper was not reaped");
}

// Only the first and last frames overlap. Crossing the live map limit must
// preserve both endpoints, and the verified loop must reduce odometry drift.
void CheckOfflineLoop() {
    vio::StereoCalibration raw;
    raw.width = kWidth;
    raw.height = kHeight;
    raw.left_k = (cv::Mat_<double>(3, 3) << 320, 0, 320, 0, 320, 200, 0, 0, 1);
    raw.right_k = raw.left_k.clone();
    raw.left_d = cv::Mat::zeros(1, 4, CV_64F);
    raw.right_d = raw.left_d.clone();
    raw.right_from_left_rotation = cv::Mat::eye(3, 3, CV_64F);
    raw.right_from_left_translation = (cv::Mat_<double>(3, 1) << -0.15, 0, 0);
    vio::WindowCamera camera;
    camera.intrinsics = {320, 320, 320, 200, 0.15};
    vio::GlobalBackendOptions options;
    options.aliked_camera = std::make_shared<vio::WindowCamera>(camera);
    constexpr std::int64_t kSecond = 1000000000;
    constexpr int kLast = 256;
    options.build_view = [](std::int64_t stamp, const cv::Mat&, const cv::Mat&) {
        vio::GlobalLocalizationView view;
        if (stamp != 0 && stamp != kLast * kSecond)
            return view;
        view.embedding = {1.0F, 0.0F};
        view.learned_descriptors.resize(64 * 128);
        for (int i = 0; i < 64; ++i) {
            view.learned_points.emplace_back((i % 8 - 3.5F) * 0.4F,
                (i / 8 - 3.5F) * 0.3F, 2.2F + (i % 3) * 0.2F);
            view.learned_descriptors[i * 128 + i] = 1;
        }
        return view;
    };
    vio::GlobalBackend backend(raw, camera, camera, "", options);
    const cv::Mat image = cv::Mat::zeros(kHeight, kWidth, CV_8UC1);
    for (int i = 0; i <= kLast; ++i) {
        vio::OnlineFrame frame;
        vio::PoseSample pose;
        frame.time_ns = pose.time_ns = i * kSecond;
        pose.position.x() = 0.1 * i / kLast;
        if (!backend.Submit(frame, pose, image, Eigen::Vector3d::UnitZ(), &image))
            throw std::runtime_error("Lost offline keyframe");
    }
    backend.Stop();
    const auto stats = backend.GetStats();
    const auto poses = backend.GetTrajectory();
    if (poses.size() != kLast + 1 || stats.aliked_pairs != 1 || stats.aliked_views != 2 ||
        stats.verified_loops != 1 || stats.optimizations != 1 ||
        std::abs(poses.back().position.x()) > 0.05)
        throw std::runtime_error("ALIKED loop failed to correct the full pose graph");
}

void CheckTimeouts(const char* executable) {
    const auto startup = std::chrono::steady_clock::now();
    ExpectFailure(
        [&] {
            vio::AlikedAdapter adapter(
                executable, "--stall", "startup", kRequestTimeout, kRequestTimeout);
        },
        "timed out during initialization");
    CheckReaped(startup);

    const cv::Mat camera = cv::Mat::eye(3, 3, CV_64F);
    for (const std::string_view mode : {"write", "trickle", "half-close"}) {
        const bool half_close = mode == "half-close";
        // A peer that closes its write half should report EOF without waiting for timeout.
        const auto budget = half_close ? std::chrono::milliseconds(5000) : kRequestTimeout;
        vio::AlikedAdapter adapter(
            executable, "--stall", std::string(mode), std::chrono::seconds(5), budget);
        const cv::Mat image = cv::Mat::zeros(
            mode == "write" ? 2160 : kHeight, mode == "write" ? 3840 : kWidth, CV_8U);
        const auto request = [&] { adapter.Extract(kStamp, image, image, camera, 0.1); };
        const auto start = std::chrono::steady_clock::now();
        ExpectFailure(request, half_close ? "closed" : "timed out");
        CheckReaped(start);
        ExpectFailure(request, "unavailable");
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--helper")
        return ServeFrame(argv[2]);
    if (argc == 3 && std::string_view(argv[1]) == "--stall")
        return StallHelper(argv[2]);
    try {
        // A test runner may have inherited SIG_IGN. Exercise a normal host's default policy.
        if (std::signal(SIGPIPE, SIG_DFL) == SIG_ERR)
            throw std::runtime_error("cannot configure test process");
        CheckHelperExit(argv[0], "VLF1");
        CheckHelperExit(argv[0], "VLF2");
        CheckStereoLandmarks(argv[0]);
        CheckOfflineLoop();
        CheckTimeouts(argv[0]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
