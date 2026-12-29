/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file lk_pyramid_test.cpp
 * @brief VIO pyramidal LK tests implementation.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>
#include <vector>

#include "vio/lk_pyramid.h"

namespace {
using vio::LkWindowAccumulateScalar;
using vio::LkWindowErrorScalar;
using vio::LkWindowPrepareScalar;
#ifdef VIO_TEST_LK_RVV
using vio::LkWindowAccumulateRvv;
using vio::LkWindowErrorRvv;
using vio::LkWindowPrepareRvv;
#endif

int Descale(int value, int bits) {
    return (value + (1 << (bits - 1))) >> bits;
}

// Independent scalar reference for the three window kernels, written with the
// fixed-point weights of cv::calcOpticalFlowPyrLK.
void ReferenceWindow(const unsigned char* image, int image_step, const short* derivative,
    int derivative_step, int px, int py, int win, int iw00, int iw01, int iw10, int iw11,
    std::vector<short>& window, std::vector<short>& grad, float& a11, float& a12, float& a22) {
    std::int64_t iA11 = 0, iA12 = 0, iA22 = 0;
    for (int y = 0; y < win; ++y)
        for (int x = 0; x < win; ++x) {
            const int i = (py + y) * image_step + px + x;
            const int d = ((py + y) * derivative_step + (px + x) * 2);
            const int ival = Descale(image[i] * iw00 + image[i + 1] * iw01 +
                    image[i + image_step] * iw10 + image[i + image_step + 1] * iw11,
                9);
            const int ix = Descale(derivative[d] * iw00 + derivative[d + 2] * iw01 +
                    derivative[d + derivative_step] * iw10 +
                    derivative[d + derivative_step + 2] * iw11,
                14);
            const int iy = Descale(derivative[d + 1] * iw00 + derivative[d + 3] * iw01 +
                    derivative[d + 1 + derivative_step] * iw10 +
                    derivative[d + 3 + derivative_step] * iw11,
                14);
            window[y * win + x] = static_cast<short>(ival);
            grad[(y * win + x) * 2] = static_cast<short>(ix);
            grad[(y * win + x) * 2 + 1] = static_cast<short>(iy);
            iA11 += static_cast<std::int64_t>(ix) * ix;
            iA12 += static_cast<std::int64_t>(ix) * iy;
            iA22 += static_cast<std::int64_t>(iy) * iy;
        }
    a11 = static_cast<float>(iA11);
    a12 = static_cast<float>(iA12);
    a22 = static_cast<float>(iA22);
}
}  // namespace

int main() {
    try {
        cv::setNumThreads(1);
        cv::RNG rng(1907);
        std::size_t kernel_cases = 0;
        for (int win : {7, 15, 21}) {
            for (int trial = 0; trial < 4; ++trial) {
                // Padded buffers so the window may start before the visible image.
                const int width = 96, height = 80, pad = 32;
                cv::Mat image(height + 2 * pad, width + 2 * pad, CV_8UC1);
                rng.fill(image, cv::RNG::UNIFORM, 0, 256);
                cv::Mat deriv(height + 2 * pad, width + 2 * pad, CV_16SC2);
                rng.fill(deriv, cv::RNG::UNIFORM, -4080, 4081);
                const int image_step = static_cast<int>(image.step);
                const int derivative_step = static_cast<int>(deriv.step / deriv.elemSize1());
                const unsigned char* image_data = image.ptr<unsigned char>();
                const short* derivative_data = deriv.ptr<short>();
                const int px = pad - 5 + trial, py = pad - 5 + trial;
                const int iw00 = 1000 + 37 * trial, iw01 = 2000 + 53 * trial;
                const int iw10 = 3000 + 71 * trial, iw11 = (1 << 14) - iw00 - iw01 - iw10;

                std::vector<short> expected_window(std::size_t(win) * win);
                std::vector<short> expected_grad(std::size_t(win) * win * 2);
                float expected_a11 = 0, expected_a12 = 0, expected_a22 = 0;
                ReferenceWindow(image_data, image_step, derivative_data, derivative_step, px, py,
                    win, iw00, iw01, iw10, iw11, expected_window, expected_grad, expected_a11,
                    expected_a12, expected_a22);

                std::vector<short> window(std::size_t(win) * win);
                std::vector<short> grad(std::size_t(win) * win * 2);
                float a11 = 0, a12 = 0, a22 = 0;
                LkWindowPrepareScalar(image_data, image_step, derivative_data, derivative_step, px,
                    py, win, iw00, iw01, iw10, iw11, window.data(), grad.data(), &a11, &a12, &a22);
                if (window != expected_window || grad != expected_grad || a11 != expected_a11 ||
                    a12 != expected_a12 || a22 != expected_a22)
                    throw std::runtime_error("scalar window kernel differs from reference");

                // Same window read from the next image with another sub-pixel offset.
                float b1 = 0, b2 = 0;
                int expected_b1 = 0, expected_b2 = 0;
                const int nx = px + 3, ny = py + 2;
                const int nw00 = 4000, nw01 = 5000, nw10 = 6000,
                        nw11 = (1 << 14) - nw00 - nw01 - nw10;
                for (int y = 0; y < win; ++y)
                    for (int x = 0; x < win; ++x) {
                        const int i = (ny + y) * image_step + nx + x;
                        const int diff = Descale(image_data[i] * nw00 + image_data[i + 1] * nw01 +
                                                image_data[i + image_step] * nw10 +
                                                image_data[i + image_step + 1] * nw11,
                                            9) -
                            expected_window[y * win + x];
                        expected_b1 += diff * expected_grad[(y * win + x) * 2];
                        expected_b2 += diff * expected_grad[(y * win + x) * 2 + 1];
                    }
                LkWindowAccumulateScalar(image_data, image_step, nx, ny, win, nw00, nw01, nw10,
                    nw11, window.data(), grad.data(), &b1, &b2);
                if (b1 != static_cast<float>(expected_b1) || b2 != static_cast<float>(expected_b2))
                    throw std::runtime_error("scalar accumulate kernel differs from reference");
                float error = 0;
                LkWindowErrorScalar(image_data, image_step, nx, ny, win, nw00, nw01, nw10, nw11,
                    window.data(), &error);
#ifdef VIO_TEST_LK_RVV
                std::vector<short> rvv_window(std::size_t(win) * win);
                std::vector<short> rvv_grad(std::size_t(win) * win * 2);
                float ra11 = 0, ra12 = 0, ra22 = 0;
                LkWindowPrepareRvv(image_data, image_step, derivative_data, derivative_step, px, py,
                    win, iw00, iw01, iw10, iw11, rvv_window.data(), rvv_grad.data(), &ra11, &ra12,
                    &ra22);
                if (rvv_window != window || rvv_grad != grad || ra11 != a11 || ra12 != a12 ||
                    ra22 != a22)
                    throw std::runtime_error("rvv prepare kernel differs from scalar");
                float rb1 = 0, rb2 = 0;
                LkWindowAccumulateRvv(image_data, image_step, nx, ny, win, nw00, nw01, nw10, nw11,
                    rvv_window.data(), rvv_grad.data(), &rb1, &rb2);
                if (rb1 != b1 || rb2 != b2)
                    throw std::runtime_error("rvv accumulate kernel differs from scalar");
                float rerror = 0;
                LkWindowErrorRvv(image_data, image_step, nx, ny, win, nw00, nw01, nw10, nw11,
                    rvv_window.data(), &rerror);
                if (rerror != error)
                    throw std::runtime_error("rvv error kernel differs from scalar");
#endif
                ++kernel_cases;
            }
        }

        // Whole-pyramid agreement with cv::calcOpticalFlowPyrLK on synthetic scenes.
        std::size_t track_cases = 0, accepted = 0;
        for (int scene = 0; scene < 4; ++scene) {
            cv::Mat a(240, 320, CV_8UC1);
            rng.fill(a, cv::RNG::UNIFORM, 0, 256);
            cv::GaussianBlur(a, a, cv::Size(5, 5), 1.2);
            if (scene == 2)
                cv::rectangle(a, cv::Rect(70, 40, 160, 150), cv::Scalar(30), cv::FILLED);
            if (scene == 3)
                a.setTo(90);
            cv::Mat b, affine = (cv::Mat_<double>(2, 3) << 1, 0, 3.4, 0, 1, -1.7);
            cv::warpAffine(a, b, affine, a.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
            std::vector<cv::Mat> pa, pb;
            cv::buildOpticalFlowPyramid(a, pa, cv::Size(21, 21), 3, true, cv::BORDER_REFLECT_101,
                cv::BORDER_CONSTANT, false);
            cv::buildOpticalFlowPyramid(b, pb, cv::Size(21, 21), 3, true, cv::BORDER_REFLECT_101,
                cv::BORDER_CONSTANT, false);
            std::vector<cv::Point2f> points;
            for (int y = 24; y < a.rows - 24; y += 17)
                for (int x = 24; x < a.cols - 24; x += 17)
                    points.emplace_back(static_cast<float>(x), static_cast<float>(y));
            vio::LkPyramidOptions options;
            options.window = 21;
            options.max_level = 3;
            options.max_iterations = 30;
            options.epsilon = 0.01;
            std::vector<cv::Point2f> expected, actual;
            std::vector<unsigned char> expected_status, actual_status;
            std::vector<float> expected_error, actual_error;
            cv::calcOpticalFlowPyrLK(pa, pb, points, expected, expected_status, expected_error,
                cv::Size(21, 21), 3,
                cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01));
            vio::LkPyramidTrack(pa, pb, points, actual, actual_status, actual_error, options, true);
            if (actual.size() != points.size() || actual_status.size() != points.size())
                throw std::runtime_error("LK output size mismatch");
            for (std::size_t i = 0; i < points.size(); ++i) {
                if (actual_status[i] != expected_status[i])
                    throw std::runtime_error("LK status differs from OpenCV");
                if (!actual_status[i])
                    continue;
                if (cv::norm(actual[i] - expected[i]) > 0.01)
                    throw std::runtime_error("LK position differs from OpenCV");
                if (std::fabs(actual_error[i] - expected_error[i]) > 0.05f)
                    throw std::runtime_error("LK error differs from OpenCV");
                ++accepted;
            }
            ++track_cases;
        }
        if (!accepted)
            throw std::runtime_error("no LK point accepted");
        std::cout << "kernel_cases=" << kernel_cases << " track_cases=" << track_cases
                << " accepted=" << accepted << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
