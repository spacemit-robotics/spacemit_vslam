/**
 * @file stereo.h
 * @brief Rectify image pairs and recover metric motion from stereo correspondences.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef STEREO_H
#define STEREO_H
#include <stdexcept>

#include "vio/foundation.h"

namespace vio {
// Recoverable geometric support loss, distinct from invalid input/configuration.
class TrackingFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct StereoCalibration {
    int width = 0, height = 0;
    cv::Mat left_k, right_k, left_d, right_d;
    // p_right = right_from_left_rotation * p_left + translation (metres).
    cv::Mat right_from_left_rotation, right_from_left_translation;
    // Both inputs use the Kalibr equidistant model. Track sensor pixels and
    // convert only matched points to the virtual pinhole stereo rig.
    bool sparse_fisheye = false;
};

StereoCalibration ReadStereoCalibration(const std::string& filename);
// Recovery only: normalized patch correlation, positive horizontal disparity,
// separated-peak uniqueness and symmetric matching; no threshold relaxation.
// max_matches > 0 stops once that many features carry a depth; the feature order is
// spatially interleaved (round-robin grid), so the kept subset stays spread over the frame.
// row_offset centers the vertical scan when the rectified pair carries a known residual;
// it is applied to both directions so the forward-backward check stays symmetric.
TrackResult MatchStereoPatches(const cv::Mat& left, const cv::Mat& right,
    const std::vector<TrackPoint>& features, int max_disparity = 128, int vertical_px = 1,
    std::size_t max_matches = 0, int row_offset = 0);
// Use model disparity to seed a narrow search; return measured right pixels.
TrackResult RefineStereoSeeds(const cv::Mat& left, const cv::Mat& right,
    const std::vector<TrackPoint>& features, const cv::Mat& disparity,
    const StereoIntrinsics& camera);

class StereoRectifier {
public:
    // Localization matches a dense, zero-disparity fisheye pair. Tracking keeps its LK grid.
    explicit StereoRectifier(const StereoCalibration& calibration, bool localization = false);
    void Rectify(const cv::Mat& left, const cv::Mat& right, cv::Mat* output_left,
        cv::Mat* output_right) const;
    void RectifyLeft(const cv::Mat& image, cv::Mat* output) const;
    void RectifyRight(const cv::Mat& image, cv::Mat* output) const;
    /** True when LK works directly on the two equidistant input images. */
    bool IsUsingSensorPixels() const;
    /**
     * Convert a left or right LK measurement to the common stereo projection.
     * Return false for rays outside the calibrated rectified image.
     */
    bool RectifyPoint(cv::Point2f pixel, bool right, cv::Point2f& rectified) const;
    /**
     * Same projection with an explicit field-of-view bound instead of the
     * rectified-image bounds test. The virtual pinhole sees only the central
     * part of an equidistant rig, and the texture of a scene often sits at the
     * sensor border: depth only needs the virtual camera coordinates, so the
     * in-view test rejects good matches. `tan_limit` bounds the ray angle
     * (0 keeps the in-view test). Rays the lens model cannot invert or that
     * fall behind the virtual camera still return false.
     */
    bool RectifyPointWide(
        cv::Point2f pixel, bool right, cv::Point2f& rectified, double tan_limit) const;
    /** Convert a predicted left stereo pixel to the LK image for optical flow. */
    cv::Point2f GetTrackingPixel(cv::Point2f rectified) const;
    StereoIntrinsics camera_;
    Eigen::Matrix3d rectified_from_left_ = Eigen::Matrix3d::Identity();

private:
    cv::Size size_;
    // Original float x/y maps retained after vendor pixel-equivalence failure.
    cv::Mat left_x_, left_y_, right_x_, right_y_;

    struct FisheyeLens {
        cv::Vec4d intrinsics;
        cv::Vec4d distortion;
        cv::Matx33d rotation;
    };

    FisheyeLens lenses_[2];
    bool sparse_fisheye_ = false;
};

struct MotionEstimate {
    // current camera from previous camera, with translation in metres.
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    std::size_t inliers = 0;
    // Consensus indices before the shared LM refinement, in input order space.
    std::vector<std::size_t> inlier_indices;
};
enum class MotionConsensus {
    kClassicRansac,
    kUsacMagsac,
    kUsacGraphCut,
};

struct MotionOptions {
    MotionConsensus method = MotionConsensus::kClassicRansac;
    int max_iterations = 150;
    double threshold_px = 2.0, confidence = 0.999;
    int seed = 17;
};

const char* MotionConsensusName(MotionConsensus method);
MotionConsensus ParseMotionConsensus(const std::string& name);
void ValidateMotionOptions(const MotionOptions& options);
MotionEstimate EstimateCameraMotion(const std::vector<Eigen::Vector3d>& previous_points,
    const std::vector<cv::Point2f>& current_pixels, const StereoIntrinsics& camera,
    const MotionOptions& options = {});
}  // namespace vio

#endif  // STEREO_H
