/**
 * @file aliked_adapter_test.cpp
 * @brief Exercise ALIKED traffic, helper failures and deadlines without model files.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/aliked_adapter.h"

#include <cerrno>
#include <chrono>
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
    std::cout.write(version, 4).flush();
    std::int64_t stamp = 0;
    std::uint32_t size[2] = {};
    std::cin.read(reinterpret_cast<char*>(&stamp), sizeof(stamp));
    std::cin.read(reinterpret_cast<char*>(size), sizeof(size));
    if (stamp != kStamp || size[0] != kWidth || size[1] != kHeight)
        return 1;
    if (std::string_view(version) == "VLF2") {
        std::uint32_t flags = 0;
        std::cin.read(reinterpret_cast<char*>(&flags), sizeof(flags));
        if (flags != 1)
            return 1;
    }
    std::vector<char> images(2 * kWidth * kHeight);
    if (!std::cin.read(images.data(), images.size()) || images.front() != 5 || images.back() != 7)
        return 1;
    // 500 empty keypoints with 128-float descriptors, scores and the LAS2 disparity grid.
    const std::vector<float> payload(500 * (2 + 128 + 1) + 384 * 288);
    std::cout.write(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
    std::cout.write(reinterpret_cast<const char*>(payload.data()), payload.size() * sizeof(float));
    return std::cout.flush() ? 0 : 1;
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
        CheckTimeouts(argv[0]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
