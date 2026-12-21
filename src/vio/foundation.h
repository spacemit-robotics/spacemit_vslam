/**
 * @file foundation.h
 * @brief Define shared camera, inertial and trajectory types for visual odometry.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef FOUNDATION_H
#define FOUNDATION_H

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <istream>
#include <opencv2/core.hpp>
#include <ostream>
#include <string>
#include <vector>

namespace vio {
struct NumericalExecutionProfile {
    int l1_bytes = 32768, l2_bytes = 262144, l3_bytes = 2097152;
};

// Process-wide Eigen blocking hints, fixed before numerical work so a hybrid
// CPU's cache detection cannot change reduction order between executions.
// Initialize before starting worker threads; these are not hardware readings.
NumericalExecutionProfile ConfigureNumericalExecution();
using TimeNs = std::int64_t;

struct PoseSample {
    TimeNs time_ns = 0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
};

struct ImuSample {
    TimeNs time_ns = 0;
    Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
};

struct CameraSample {
    TimeNs time_ns = 0;
    std::string filename;
};

struct StereoPair {
    CameraSample left, right;
    TimeNs skew_ns = 0;
};

struct TrackPoint {
    std::uint64_t id = 0;
    cv::Point2f point;
    float error = 0.0F;
};

struct TrackResult {
    std::vector<TrackPoint> points;
    std::size_t rejected = 0;
    std::size_t prediction_retries = 0, prediction_recovered = 0;
};

struct StereoIntrinsics {
    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0, baseline_m = 0.0;
};

struct StereoPoint {
    cv::Point2f left, right;
    Eigen::Vector3d point = Eigen::Vector3d::Zero();
};

struct ImuDelta {
    double duration_s = 0.0;
    Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
};

// Already-bracketed interval; angular velocity rad/s, specific force m/s^2.
// Deltas expressed in initial IMU frame, without gravity. No covariance yet.
ImuDelta IntegrateImuNominal(const std::vector<ImuSample>& samples,
    const Eigen::Vector3d& gyro_bias, const Eigen::Vector3d& accel_bias, TimeNs max_gap_ns);

struct ImuPreintegration {
    ImuDelta delta;
    Eigen::Vector3d linearized_gyro_bias = Eigen::Vector3d::Zero();
    Eigen::Vector3d linearized_accel_bias = Eigen::Vector3d::Zero();
    // Errors: [right rotation perturbation, velocity, position].
    Eigen::Matrix<double, 9, 9> covariance = Eigen::Matrix<double, 9, 9>::Zero();
    // Columns: gyro bias xyz, accel bias xyz. Biases constant in the interval.
    Eigen::Matrix<double, 9, 6> bias_jacobian = Eigen::Matrix<double, 9, 6>::Zero();
    // [theta, velocity, position, gyro bias, accel bias]. Bias walk injected
    // at each subinterval end; preceding motion uses subinterval-start bias.
    Eigen::Matrix<double, 15, 15> full_covariance = Eigen::Matrix<double, 15, 15>::Zero();
};

// Noise densities: rad/s/sqrt(Hz), m/s^2/sqrt(Hz). Interval-independent
// averaged noise variance = density^2 / dt. Optional bias random walk densities
// have units bias/sqrt(second). covariance remains the fixed-bias 9x9 result;
// full_covariance additionally propagates bias walk and cross-covariances.
ImuPreintegration PreintegrateImu(const std::vector<ImuSample>& samples,
    const Eigen::Vector3d& gyro_bias, const Eigen::Vector3d& accel_bias, double gyro_noise_density,
    double accel_noise_density, TimeNs max_gap_ns, double gyro_bias_walk_density = 0.0,
    double accel_bias_walk_density = 0.0);

// Stateful form of PreintegrateImu for callers that extend the same IMU interval
// over successive frames. `rotation` carries the bias-Jacobian propagation
// between calls; `measurement` matches PreintegrateImu over the same samples.
struct ImuPreintegrationState {
    ImuPreintegration measurement;
    Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
    TimeNs first_time_ns = 0;
    TimeNs last_time_ns = 0;
};

ImuPreintegrationState PreintegrateImuState(const std::vector<ImuSample>& samples,
    const Eigen::Vector3d& gyro_bias, const Eigen::Vector3d& accel_bias, double gyro_noise_density,
    double accel_noise_density, TimeNs max_gap_ns, double gyro_bias_walk_density = 0.0,
    double accel_bias_walk_density = 0.0);
// Continue `state` with samples[begin, end) using the biases already linearized
// in state.measurement. samples[begin - 1] must be the last integrated sample.
void ExtendPreintegration(ImuPreintegrationState& state, const std::vector<ImuSample>& samples,
    std::size_t begin, double gyro_noise_density, double accel_noise_density, TimeNs max_gap_ns,
    double gyro_bias_walk_density = 0.0, double accel_bias_walk_density = 0.0);

struct InertialState {
    Eigen::Quaterniond world_from_body = Eigen::Quaterniond::Identity();
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_bias = Eigen::Vector3d::Zero();
};

// Unwhitened residual: rotation, velocity, position, gyro bias, accel bias.
// Linearization biases are those used to compute the supplied preintegration.
Eigen::Matrix<double, 15, 1> ImuFactorResidual(const InertialState& first,
    const InertialState& second, const ImuPreintegration& measurement,
    const Eigen::Vector3d& linearized_gyro_bias, const Eigen::Vector3d& linearized_accel_bias,
    const Eigen::Vector3d& gravity);

struct PosePair {
    PoseSample reference, estimate;
};

struct Alignment {
    double scale = 1.0;
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
};

struct Evaluation {
    Alignment alignment;
    std::size_t reference_count = 0, estimate_count = 0, matched_count = 0;
    double ate_rmse_m = 0.0;
    double adjacent_rpe_translation_rmse_m = 0.0;
    double adjacent_rpe_rotation_rmse_rad = 0.0;
    double reference_path_m = 0.0;
};

// Decimal seconds, no exponent notation; precision beyond nanoseconds is rejected.
TimeNs ParseSeconds(const std::string& value);
std::string FormatSeconds(TimeNs time);
std::vector<PoseSample> ReadTum(std::istream& input);
void WriteTum(std::ostream& output, const std::vector<PoseSample>& poses);
std::vector<ImuSample> ReadEurocImu(std::istream& input);
std::vector<CameraSample> ReadEurocCamera(std::istream& input);
std::vector<StereoPair> PairStereo(const std::vector<CameraSample>& left,
    const std::vector<CameraSample>& right, TimeNs tolerance_ns);
cv::Mat ReadGrayImage(const std::string& filename);
// worker_count=2 uses the caller and one joined thread on disjoint grid cells.
// Pixels and ID assignment retain serial cell order; image storage stays read-only.
std::vector<TrackPoint> DetectGridFeatures(const cv::Mat& gray, int grid_x, int grid_y,
    int per_cell, std::uint64_t* next_id, int worker_count = 1);
// FAST-9 candidate detector for the same detector grid. OpenCV's non-max
// suppression only removes adjacent pixels, so each cell additionally keeps the
// strongest per_cell corners that are at least min_distance apart, response
// descending. Callers interleave the cells round-robin, so that response order
// is what the feature budget truncates.
std::vector<TrackPoint> DetectGridFeaturesFast(const cv::Mat& gray, int grid_x, int grid_y,
    int per_cell, int threshold, float min_distance, std::uint64_t* next_id, int worker_count = 1);
// Stable within each detector grid cell; visit one point per cell per round.
std::vector<TrackPoint> InterleaveGridFeatures(
    const std::vector<TrackPoint>& features, cv::Size image_size, int grid_x, int grid_y);

struct OpticalFlowOptions {
    int window_size = 21, max_level = 3;
};

void ValidateOpticalFlowOptions(const OpticalFlowOptions& options);
TrackResult TrackGridFeatures(const cv::Mat& previous, const cv::Mat& current,
    const std::vector<TrackPoint>& features, double max_error, double max_distance,
    const OpticalFlowOptions& options = {});

class TrackingPyramid {
public:
    explicit TrackingPyramid(const cv::Mat& gray);

    const std::vector<cv::Mat>& GetLevels() const {
        return levels_;
    }

    cv::Size GetSize() const {
        return levels_.front().size();
    }

private:
    std::vector<cv::Mat> levels_;
};

TrackResult TrackGridFeatures(const TrackingPyramid& previous, const TrackingPyramid& current,
    const std::vector<TrackPoint>& features, double max_error, double max_distance,
    const OpticalFlowOptions& options = {});
// Initial pixels match features by index. Failed FB-checked predictions retry
// from the original pixel; both passes use identical acceptance gates.
TrackResult TrackGridFeaturesPredicted(const TrackingPyramid& previous,
    const TrackingPyramid& current, const std::vector<TrackPoint>& features,
    const std::vector<cv::Point2f>& initial, double max_error, double max_distance,
    const OpticalFlowOptions& options = {});
std::vector<StereoPoint> TriangulateStereo(const std::vector<cv::Point2f>& left,
    const std::vector<cv::Point2f>& right, const StereoIntrinsics& camera, double min_disparity,
    double max_depth_m, double max_vertical_error_px = 1.0);

// Chronological greedy nearest-reference association; unique, non-crossing pairs.
// Ties choose the earlier reference. This is not a global assignment optimizer.
std::vector<PosePair> Associate(const std::vector<PoseSample>& reference,
    const std::vector<PoseSample>& estimate, TimeNs tolerance_ns);
Alignment Align(const std::vector<PosePair>& pairs, bool estimate_scale);
Evaluation Evaluate(const std::vector<PoseSample>& reference,
    const std::vector<PoseSample>& estimate, TimeNs tolerance_ns, bool estimate_scale);

// Inclusive [begin,end]; interpolate both boundaries, include interior samples.
// Input must bracket the interval; no extrapolation, no silent gaps > max_gap_ns.
std::vector<ImuSample> ExtractImuInterval(
    const std::vector<ImuSample>& samples, TimeNs begin, TimeNs end, TimeNs max_gap_ns);
}  // namespace vio

#endif  // FOUNDATION_H
