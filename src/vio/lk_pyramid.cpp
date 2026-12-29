/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file lk_pyramid.cpp
 * @brief VIO pyramidal LK driver and scalar window kernels.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Mirrors the fixed-point pyramidal LK of cv::calcOpticalFlowPyrLK so the RVV
 * kernels can replace its scalar window loops without changing the algorithm:
 * Scharr derivatives come from the pyramid, the interpolation weights are
 * fixed point (1 << 14), the gradients are quantized to short and the 2x2
 * normal equations are accumulated as floats scaled by 1/2^20.
 */
#include "vio/lk_pyramid.h"

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>

namespace vio {
namespace {
constexpr int kWBits = 14;
constexpr int kWBits1 = 14;
constexpr float kFltScale = 1.f / (1 << 20);

inline int Descale(int value, int bits) {
    return (value + (1 << (bits - 1))) >> bits;
}
}  // namespace

void LkWindowPrepareScalar(const std::uint8_t* image, int image_step, const short* derivative,
    int derivative_step, int px, int py, int win, int iw00, int iw01, int iw10, int iw11,
    short* window, short* window_derivative, float* a11, float* a12, float* a22) {
    std::int64_t iA11 = 0, iA12 = 0, iA22 = 0;
    for (int y = 0; y < win; ++y) {
        const std::uint8_t* src = image + static_cast<std::ptrdiff_t>(py + y) * image_step + px;
        const short* dsrc =
            derivative + static_cast<std::ptrdiff_t>(py + y) * derivative_step + px * 2;
        short* irow = window + y * win;
        short* drow = window_derivative + y * win * 2;
        for (int x = 0; x < win; ++x) {
            const int ival = Descale(src[x] * iw00 + src[x + 1] * iw01 +
                    src[x + image_step] * iw10 + src[x + image_step + 1] * iw11,
                kWBits1 - 5);
            const int ixval = Descale(dsrc[2 * x] * iw00 + dsrc[2 * x + 2] * iw01 +
                    dsrc[2 * x + derivative_step] * iw10 + dsrc[2 * x + 2 + derivative_step] * iw11,
                kWBits1);
            const int iyval = Descale(dsrc[2 * x + 1] * iw00 + dsrc[2 * x + 3] * iw01 +
                    dsrc[2 * x + 1 + derivative_step] * iw10 +
                    dsrc[2 * x + 3 + derivative_step] * iw11,
                kWBits1);
            irow[x] = static_cast<short>(ival);
            drow[2 * x] = static_cast<short>(ixval);
            drow[2 * x + 1] = static_cast<short>(iyval);
            iA11 += static_cast<std::int64_t>(ixval) * ixval;
            iA12 += static_cast<std::int64_t>(ixval) * iyval;
            iA22 += static_cast<std::int64_t>(iyval) * iyval;
        }
    }
    *a11 = static_cast<float>(iA11);
    *a12 = static_cast<float>(iA12);
    *a22 = static_cast<float>(iA22);
}

void LkWindowAccumulateScalar(const std::uint8_t* image, int image_step, int px, int py, int win,
    int iw00, int iw01, int iw10, int iw11, const short* window, const short* window_derivative,
    float* b1, float* b2) {
    std::int64_t ib1 = 0, ib2 = 0;
    for (int y = 0; y < win; ++y) {
        const std::uint8_t* src = image + static_cast<std::ptrdiff_t>(py + y) * image_step + px;
        const short* irow = window + y * win;
        const short* drow = window_derivative + y * win * 2;
        for (int x = 0; x < win; ++x) {
            const int diff = Descale(src[x] * iw00 + src[x + 1] * iw01 +
                                    src[x + image_step] * iw10 + src[x + image_step + 1] * iw11,
                                kWBits1 - 5) -
                irow[x];
            ib1 += static_cast<std::int64_t>(diff) * drow[2 * x];
            ib2 += static_cast<std::int64_t>(diff) * drow[2 * x + 1];
        }
    }
    *b1 = static_cast<float>(ib1);
    *b2 = static_cast<float>(ib2);
}

void LkWindowErrorScalar(const std::uint8_t* image, int image_step, int px, int py, int win,
    int iw00, int iw01, int iw10, int iw11, const short* window, float* error) {
    float errval = 0.f;
    for (int y = 0; y < win; ++y) {
        const std::uint8_t* src = image + static_cast<std::ptrdiff_t>(py + y) * image_step + px;
        const short* irow = window + y * win;
        for (int x = 0; x < win; ++x) {
            const int diff = Descale(src[x] * iw00 + src[x + 1] * iw01 +
                                    src[x + image_step] * iw10 + src[x + image_step + 1] * iw11,
                                kWBits1 - 5) -
                irow[x];
            errval += std::abs(static_cast<float>(diff));
        }
    }
    *error = errval;
}

void LkPyramidTrack(const std::vector<cv::Mat>& previous, const std::vector<cv::Mat>& next,
    const std::vector<cv::Point2f>& previous_points, std::vector<cv::Point2f>& next_points,
    std::vector<unsigned char>& status, std::vector<float>& error, const LkPyramidOptions& options,
    bool use_rvv) {
    const std::size_t count = previous_points.size();
    status.assign(count, 1);
    error.assign(count, 0.f);
    if (!options.use_initial_flow || next_points.size() != count)
        next_points = previous_points;
    if (count == 0)
        return;
    if (previous.size() < 2 || next.size() < 2)
        throw std::runtime_error("invalid LK pyramid");

    int lvl_step1 = 1, levels1 = static_cast<int>(previous.size()) - 1;
    if (levels1 % 2 == 1 && previous[0].channels() * 2 == previous[1].channels() &&
        previous[1].depth() == CV_16S) {
        lvl_step1 = 2;
        levels1 /= 2;
    }
    int lvl_step2 = 1, levels2 = static_cast<int>(next.size()) - 1;
    if (levels2 % 2 == 1 && next[0].channels() * 2 == next[1].channels() &&
        next[1].depth() == CV_16S) {
        lvl_step2 = 2;
        levels2 /= 2;
    }
    if (lvl_step1 != 2 || lvl_step2 != 2)
        throw std::runtime_error("LK requires derivative-carrying pyramids");
    int max_level = options.max_level;
    if (levels1 < max_level)
        max_level = levels1;
    if (levels2 < max_level)
        max_level = levels2;
    if (options.window < 3 || options.window % 2 == 0 || max_level < 0)
        throw std::runtime_error("invalid LK options");
    const int win = options.window;
    const cv::Point2f half_win((win - 1) * 0.5f, (win - 1) * 0.5f);
    const float epsilon = static_cast<float>(options.epsilon * options.epsilon);
    const int max_iterations = options.max_iterations;

    const std::size_t window_pixels = static_cast<std::size_t>(win) * win;

    for (int level = max_level; level >= 0; --level) {
        const cv::Mat& I = previous[level * lvl_step1];
        const cv::Mat& derivI = previous[level * lvl_step1 + 1];
        const cv::Mat& J = next[level * lvl_step2];
        const int image_step = static_cast<int>(I.step);
        const int derivative_step = static_cast<int>(derivI.step / derivI.elemSize1());
        const int next_step = static_cast<int>(J.step);
        const std::uint8_t* image = I.ptr<std::uint8_t>();
        const short* derivative = derivI.ptr<short>();
        const std::uint8_t* next_image = J.ptr<std::uint8_t>();
        // Points are independent, so the level is fanned over the OpenCV thread
        // pool exactly like cv::calcOpticalFlowPyrLK does; the caller's lane split
        // is unaffected and the results do not depend on the split.
        cv::parallel_for_(cv::Range(0, static_cast<int>(count)), [&](const cv::Range& range) {
            thread_local std::vector<short> window;
            thread_local std::vector<short> window_derivative;
            if (window.size() < window_pixels)
                window.resize(window_pixels);
            if (window_derivative.size() < window_pixels * 2)
                window_derivative.resize(window_pixels * 2);
            for (int i = range.start; i < range.end; ++i) {
                const float scale = 1.f / static_cast<float>(1 << level);
                cv::Point2f prev_pt = previous_points[i] * scale;
                cv::Point2f next_pt;
                if (level == max_level)
                    next_pt = options.use_initial_flow ? next_points[i] * scale : prev_pt;
                else
                    next_pt = next_points[i] * 2.f;
                next_points[i] = next_pt;

                prev_pt -= half_win;
                const cv::Point2i prev_int(cvFloor(prev_pt.x), cvFloor(prev_pt.y));
                if (prev_int.x < -win || prev_int.x >= derivI.cols || prev_int.y < -win ||
                    prev_int.y >= derivI.rows) {
                    if (level == 0) {
                        status[i] = 0;
                        error[i] = 0.f;
                    }
                    continue;
                }
                const float a = prev_pt.x - prev_int.x, b = prev_pt.y - prev_int.y;
                int iw00 = cvRound((1.f - a) * (1.f - b) * (1 << kWBits));
                int iw01 = cvRound(a * (1.f - b) * (1 << kWBits));
                int iw10 = cvRound((1.f - a) * b * (1 << kWBits));
                int iw11 = (1 << kWBits) - iw00 - iw01 - iw10;

                float iA11 = 0.f, iA12 = 0.f, iA22 = 0.f;
#ifdef VIO_LK_RVV_KERNEL
                if (use_rvv) {
                    LkWindowPrepareRvv(image, image_step, derivative, derivative_step, prev_int.x,
                        prev_int.y, win, iw00, iw01, iw10, iw11, window.data(),
                        window_derivative.data(), &iA11, &iA12, &iA22);
                } else
#endif
                {
                    (void)use_rvv;
                    LkWindowPrepareScalar(image, image_step, derivative, derivative_step,
                        prev_int.x, prev_int.y, win, iw00, iw01, iw10, iw11, window.data(),
                        window_derivative.data(), &iA11, &iA12, &iA22);
                }
                const float A11 = iA11 * kFltScale, A12 = iA12 * kFltScale, A22 = iA22 * kFltScale;
                float D = A11 * A22 - A12 * A12;
                const float min_eig =
                    (A22 + A11 - std::sqrt((A11 - A22) * (A11 - A22) + 4.f * A12 * A12)) /
                    (2 * win * win);
                if (min_eig < static_cast<float>(options.min_eig_threshold) || D < FLT_EPSILON) {
                    if (level == 0)
                        status[i] = 0;
                    continue;
                }
                D = 1.f / D;

                next_pt = next_points[i] - half_win;
                cv::Point2f prev_delta;
                for (int j = 0; j < max_iterations; ++j) {
                    const cv::Point2i next_int(cvFloor(next_pt.x), cvFloor(next_pt.y));
                    if (next_int.x < -win || next_int.x >= J.cols || next_int.y < -win ||
                        next_int.y >= J.rows) {
                        if (level == 0)
                            status[i] = 0;
                        break;
                    }
                    const float na = next_pt.x - next_int.x, nb = next_pt.y - next_int.y;
                    iw00 = cvRound((1.f - na) * (1.f - nb) * (1 << kWBits));
                    iw01 = cvRound(na * (1.f - nb) * (1 << kWBits));
                    iw10 = cvRound((1.f - na) * nb * (1 << kWBits));
                    iw11 = (1 << kWBits) - iw00 - iw01 - iw10;
                    float ib1 = 0.f, ib2 = 0.f;
#ifdef VIO_LK_RVV_KERNEL
                    if (use_rvv) {
                        LkWindowAccumulateRvv(next_image, next_step, next_int.x, next_int.y, win,
                            iw00, iw01, iw10, iw11, window.data(), window_derivative.data(), &ib1,
                            &ib2);
                    } else
#endif
                    {
                        LkWindowAccumulateScalar(next_image, next_step, next_int.x, next_int.y, win,
                            iw00, iw01, iw10, iw11, window.data(), window_derivative.data(), &ib1,
                            &ib2);
                    }
                    const float b1 = ib1 * kFltScale, b2 = ib2 * kFltScale;
                    const cv::Point2f delta((A12 * b2 - A22 * b1) * D, (A12 * b1 - A11 * b2) * D);
                    next_pt += delta;
                    next_points[i] = next_pt + half_win;
                    if (delta.dot(delta) <= epsilon)
                        break;
                    if (j > 0 && std::abs(delta.x + prev_delta.x) < 0.01f &&
                        std::abs(delta.y + prev_delta.y) < 0.01f) {
                        next_points[i] -= delta * 0.5f;
                        break;
                    }
                    prev_delta = delta;
                }
                if (status[i] && level == 0) {
                    const cv::Point2f next_point = next_points[i] - half_win;
                    const cv::Point2i next_int(cvFloor(next_point.x), cvFloor(next_point.y));
                    if (next_int.x < -win || next_int.x >= J.cols || next_int.y < -win ||
                        next_int.y >= J.rows) {
                        status[i] = 0;
                        continue;
                    }
                    const float ea = next_point.x - next_int.x, eb = next_point.y - next_int.y;
                    iw00 = cvRound((1.f - ea) * (1.f - eb) * (1 << kWBits));
                    iw01 = cvRound(ea * (1.f - eb) * (1 << kWBits));
                    iw10 = cvRound((1.f - ea) * eb * (1 << kWBits));
                    iw11 = (1 << kWBits) - iw00 - iw01 - iw10;
                    float errval = 0.f;
#ifdef VIO_LK_RVV_KERNEL
                    if (use_rvv) {
                        LkWindowErrorRvv(next_image, next_step, next_int.x, next_int.y, win, iw00,
                            iw01, iw10, iw11, window.data(), &errval);
                    } else
#endif
                    {
                        LkWindowErrorScalar(next_image, next_step, next_int.x, next_int.y, win,
                            iw00, iw01, iw10, iw11, window.data(), &errval);
                    }
                    error[i] = errval * 1.f / (32 * win * win);
                }
            }
        });
    }
}

cv::TermCriteria LkIterationCriteria() {
    static const cv::TermCriteria criteria = [] {
        const char* text = std::getenv("SPACEMIT_VSLAM_LK_ITERATIONS");
        int iterations = 30;
        if (text && *text) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 1 && parsed <= 30)
                iterations = static_cast<int>(parsed);
        }
        return cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, iterations, .01);
    }();
    return criteria;
}

namespace {
#ifdef VIO_LK_RVV_KERNEL
// The RVV window kernels replace OpenCV's scalar window loops in every
// pyramidal LK call of the frontend (temporal tracking, the stereo sweep and
// the stereo depth passes). They need the interleaved Scharr derivative levels
// that TrackingPyramid already builds; anything else keeps using OpenCV.
// VIO_LK_RVV=0 turns the dispatch off.
bool LkRvvEnabled() {
    static const bool enabled = [] {
        const char* flag = std::getenv("VIO_LK_RVV");
        return !(flag && flag[0] == '0' && flag[1] == '\0');
    }();
    return enabled;
}

bool LkDerivativeInput(cv::InputArray input, std::vector<cv::Mat>* levels_out) {
    if (input.kind() != cv::_InputArray::STD_VECTOR_MAT || input.total() < 2 ||
        input.total() % 2 != 0)
        return false;
    std::vector<cv::Mat> levels;
    input.getMatVector(levels);
    for (std::size_t i = 0; i < levels.size(); i += 2)
        if (levels[i].channels() != 1 || levels[i].depth() != CV_8U ||
            levels[i + 1].channels() != 2 || levels[i + 1].depth() != CV_16S)
            return false;
    *levels_out = std::move(levels);
    return true;
}
#endif
}  // namespace

void LkTrackPyramid(cv::InputArray previous, cv::InputArray current,
    const std::vector<cv::Point2f>& from, std::vector<cv::Point2f>& to,
    std::vector<unsigned char>& status, std::vector<float>& error, int window_size, int max_level,
    int flags) {
#ifdef VIO_LK_RVV_KERNEL
    if (LkRvvEnabled()) {
        std::vector<cv::Mat> previous_levels, current_levels;
        if (LkDerivativeInput(previous, &previous_levels) &&
            LkDerivativeInput(current, &current_levels)) {
            LkPyramidOptions lk;
            lk.window = window_size;
            lk.max_level = max_level;
            const auto criteria = LkIterationCriteria();
            lk.max_iterations = criteria.maxCount;
            lk.epsilon = criteria.epsilon;
            lk.use_initial_flow = (flags & cv::OPTFLOW_USE_INITIAL_FLOW) != 0;
            LkPyramidTrack(previous_levels, current_levels, from, to, status, error, lk, true);
            return;
        }
    }
#else
    (void)window_size;
    (void)max_level;
#endif
    cv::calcOpticalFlowPyrLK(previous, current, from, to, status, error,
        cv::Size(window_size, window_size), max_level, LkIterationCriteria(), flags);
}
}  // namespace vio
