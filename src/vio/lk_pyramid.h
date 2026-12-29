/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file lk_pyramid.h
 * @brief VIO pyramidal LK kernels and driver.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef LK_PYRAMID_H
#define LK_PYRAMID_H

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>

namespace vio {
struct LkPyramidOptions {
    int window = 21;
    int max_level = 3;
    int max_iterations = 30;
    double epsilon = 0.01;
    bool use_initial_flow = false;
    double min_eig_threshold = 1e-4;
};

// Window kernels. A window is `win x win` pixels with its top-left corner at
// (px, py) of the image (negative coordinates read the pyramid border). The
// four fixed-point weights interpolate the fractional part of the position.
// The scalar and RVV versions must produce identical output.
void LkWindowPrepareScalar(const std::uint8_t* image, int image_step, const short* derivative,
    int derivative_step, int px, int py, int win, int iw00, int iw01, int iw10, int iw11,
    short* window, short* window_derivative, float* a11, float* a12, float* a22);
void LkWindowAccumulateScalar(const std::uint8_t* image, int image_step, int px, int py, int win,
    int iw00, int iw01, int iw10, int iw11, const short* window, const short* window_derivative,
    float* b1, float* b2);
void LkWindowErrorScalar(const std::uint8_t* image, int image_step, int px, int py, int win,
    int iw00, int iw01, int iw10, int iw11, const short* window, float* error);

#ifdef VIO_LK_RVV_KERNEL
void LkWindowPrepareRvv(const std::uint8_t* image, int image_step, const short* derivative,
    int derivative_step, int px, int py, int win, int iw00, int iw01, int iw10, int iw11,
    short* window, short* window_derivative, float* a11, float* a12, float* a22);
void LkWindowAccumulateRvv(const std::uint8_t* image, int image_step, int px, int py, int win,
    int iw00, int iw01, int iw10, int iw11, const short* window, const short* window_derivative,
    float* b1, float* b2);
void LkWindowErrorRvv(const std::uint8_t* image, int image_step, int px, int py, int win, int iw00,
    int iw01, int iw10, int iw11, const short* window, float* error);
#endif

// Mirrors cv::calcOpticalFlowPyrLK for pyramids that carry the interleaved
// Scharr derivative levels (cv::buildOpticalFlowPyramid with derivatives).
// `use_rvv` selects the RVV kernels when they are compiled in; the driver is
// otherwise identical, so the two paths can be compared directly.
void LkPyramidTrack(const std::vector<cv::Mat>& previous, const std::vector<cv::Mat>& next,
    const std::vector<cv::Point2f>& previous_points, std::vector<cv::Point2f>& next_points,
    std::vector<unsigned char>& status, std::vector<float>& error, const LkPyramidOptions& options,
    bool use_rvv);

// Iteration cap shared by every feature track. A static scene converges in a
// few iterations, while a fast hand-held rotation can keep the window stepping
// until the cap and the cost triples (live profile: temporal LK 5.5 -> 15.4 ms
// per frame). The cap stays at OpenCV's 30 unless SPACEMIT_VSLAM_LK_ITERATIONS
// (1..30) lowers it.
cv::TermCriteria LkIterationCriteria();

// The single pyramidal LK entry of the frontend. Inputs may be derivative
// pyramids (already built, as every TrackingPyramid is) or plain images; the
// RVV kernels run when they are compiled in, the dispatch is enabled and both
// inputs are derivative pyramids, everything else uses cv::calcOpticalFlowPyrLK.
// `flags` accepts cv::OPTFLOW_USE_INITIAL_FLOW.
void LkTrackPyramid(cv::InputArray previous, cv::InputArray current,
    const std::vector<cv::Point2f>& from, std::vector<cv::Point2f>& to,
    std::vector<unsigned char>& status, std::vector<float>& error, int window_size, int max_level,
    int flags);
}  // namespace vio

#endif  // LK_PYRAMID_H
