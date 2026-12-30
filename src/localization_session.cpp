/**
 * @file localization_session.cpp
 * @brief Coordinate stereo tracking, inertial updates and asynchronous map operations.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "spacemit_vslam.h"

#include <filesystem>  // NOLINT(build/c++17): This target requires C++17.

#include "robot_frame.h"
#include "map_storage.h"
#include "place_encoder.h"

#include "vio/async_initialization.h"
#include "vio/backend_affinity.h"
#include "vio/frontend.h"
#include "vio/global_backend.h"
#include "vio/tracking_health.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string_view>
#include <iterator>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace spacemit_vslam::localization {
namespace {
constexpr std::int64_t kStereoToleranceNs = 1'000'000;
constexpr std::size_t kMaximumImuSamples = 200'000;
constexpr std::int64_t kMaximumInertialOnlyNs = 1'000'000'000;

// Before rebuilding the world frame on a tracking timeout, try to
// restore map support with forced keyframes. Enabled by default;
// VIO_RECOVER_BEFORE_RESET=0 restores the immediate reset.
bool RecoverBeforeResetEnabled() {
    static const bool value = [] {
        const char* text = std::getenv("VIO_RECOVER_BEFORE_RESET");
        return !(text && text[0] == '0' && text[1] == '\0');
    }();
    return value;
}

// Bounded recovery: attempts are spaced by the bridge window (a forced keyframe
// needs the frames that follow it to show any restored support) and the whole
// recovery shares one deadline.
constexpr int kMaximumRecoveryAttempts = 3;
constexpr std::int64_t kMaximumRecoveryNs = 10'000'000'000;

// A visual outage that the frontend can still ride out: the session holds the
// pose on IMU integration and keeps the world frame instead of rebuilding it.
// The default keeps the historical 1 s deadline; the switch is the A/B knob for
// the recovery window (VIO_MAX_INERTIAL_ONLY_MS, 1000..10000).
std::int64_t MaximumInertialOnlyNs() {
    static const std::int64_t value = [] {
        const char* text = std::getenv("VIO_MAX_INERTIAL_ONLY_MS");
        if (!text || !*text)
            return kMaximumInertialOnlyNs;
        char* end = nullptr;
        const long parsed = std::strtol(text, &end, 10);
        if (!end || *end || parsed < 1000 || parsed > 10000)
            return kMaximumInertialOnlyNs;
        return static_cast<std::int64_t>(parsed) * 1'000'000;
    }();
    return value;
}

const char* TrackingReasonName(LocalTrackingReason reason) {
    switch (reason) {
        case LocalTrackingReason::kAwaitingObservation:
            return "awaiting_observation";
        case LocalTrackingReason::kNone:
            return "none";
        case LocalTrackingReason::kMissingInertialCoverage:
            return "missing_inertial_coverage";
        case LocalTrackingReason::kVisualTrackingFailed:
            return "visual_tracking_failed";
        case LocalTrackingReason::kInertialEstimationFailed:
            return "inertial_estimation_failed";
        case LocalTrackingReason::kProcessingFailed:
            return "processing_failed";
        case LocalTrackingReason::kTrackingTimeout:
            return "tracking_timeout";
    }
    return "unknown";
}

std::uint64_t AllocateSessionId() {
    static std::atomic<std::uint64_t> next_id{1};
    auto id = next_id.load(std::memory_order_relaxed);
    do {
        if (id == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Session identity space exhausted");
    } while (!next_id.compare_exchange_weak(id, id + 1, std::memory_order_relaxed));
    return id;
}

template <class Values>
bool IsFinite(const Values& values) {
    return std::all_of(
        values.begin(), values.end(), [](float value) { return std::isfinite(value); });
}

template <class Vector>
std::array<float, 3> ExportVector(const Vector& value) {
    return {static_cast<float>(value.x()), static_cast<float>(value.y()),
        static_cast<float>(value.z())};
}

Eigen::Vector3d ToVector(const std::array<float, 3>& value) {
    return {value[0], value[1], value[2]};
}

Eigen::Isometry3d ToTransform(const Pose& pose) {
    const auto& orientation = pose.orientation_xyzw;
    const Eigen::Quaterniond rotation(
        orientation[3], orientation[0], orientation[1], orientation[2]);
    if (!IsFinite(orientation) || !IsFinite(pose.translation_m) || rotation.norm() < 1e-6)
        throw std::invalid_argument("Calibration requires a finite pose and a nonzero quaternion");
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    result.linear() = rotation.normalized().toRotationMatrix();
    result.translation() = ToVector(pose.translation_m);
    return result;
}

vio::CameraExtrinsics GetCameraExtrinsics(const Eigen::Isometry3d& body_from_camera) {
    return {Eigen::Quaterniond(body_from_camera.rotation()), body_from_camera.translation()};
}

Pose ExportPose(const vio::PoseSample& pose, const Eigen::Isometry3d& native_body_from_rig) {
    const Eigen::Quaterniond rotation =
        (pose.orientation * Eigen::Quaterniond(native_body_from_rig.rotation())).normalized();
    const Eigen::Vector3d translation =
        pose.position + pose.orientation * native_body_from_rig.translation();
    return {ExportVector(translation),
        {static_cast<float>(rotation.x()), static_cast<float>(rotation.y()),
            static_cast<float>(rotation.z()), static_cast<float>(rotation.w())}};
}

// Only the legacy image path needs an intermediate pinhole image. In sparse
// mode the stereo rectifier receives both original lens models and raw pixels.
struct Camera {
    Camera(const CameraCalibration& camera, bool sparse)
        : rig_from_camera(ToTransform(camera.body_from_camera)) {
        const auto& intrinsics = camera.intrinsics;
        const auto& focal = intrinsics.focal_length_px;
        const auto& center = intrinsics.principal_point_px;
        const auto& values = camera.distortion.coefficients;
        size = {intrinsics.image.width_px, intrinsics.image.height_px};
        if (size.width < 16 || size.height < 16 || !IsFinite(focal) || !IsFinite(center) ||
            focal[0] <= 0 || focal[1] <= 0 || !IsFinite(values))
            throw std::invalid_argument("Invalid camera calibration");

        intrinsic =
            (cv::Mat_<double>(3, 3) << focal[0], 0, center[0], 0, focal[1], center[1], 0, 0, 1);
        std::size_t coefficient_count = 0;
        switch (camera.distortion.model) {
            case LensDistortion::Model::kPinhole:
                break;
            case LensDistortion::Model::kEquidistant:
                fisheye = true;
                coefficient_count = 4;
                break;
            case LensDistortion::Model::kRadtan:
                coefficient_count = values.size() == 4 ? 4 : 5;
                break;
            case LensDistortion::Model::kRational:
                coefficient_count = 8;
                break;
            default:
                throw std::invalid_argument("Invalid lens distortion model");
        }
        if (values.size() != coefficient_count)
            throw std::invalid_argument("Camera lens model and distortion coefficients differ");

        distortion = cv::Mat::zeros(
            1, static_cast<int>(std::max<std::size_t>(4, coefficient_count)), CV_64F);
        for (std::size_t i = 0; i < values.size(); ++i)
            distortion.at<double>(0, static_cast<int>(i)) = values[i];
        if (fisheye && !sparse)
            cv::fisheye::initUndistortRectifyMap(intrinsic, distortion, cv::Mat::eye(3, 3, CV_64F),
                intrinsic, size, CV_32FC1, fisheye_x, fisheye_y);
    }

    cv::Mat GetNativeDistortion() const {
        return fisheye_x.empty() ? distortion : cv::Mat(cv::Mat::zeros(1, 4, CV_64F));
    }

    cv::Mat PrepareImage(cv::Mat mono) const {
        if (fisheye_x.empty())
            return mono;
        cv::Mat pinhole;
        cv::remap(mono, pinhole, fisheye_x, fisheye_y, cv::INTER_LINEAR);
        return pinhole;
    }

    Eigen::Isometry3d rig_from_camera;
    cv::Size size;
    bool fisheye = false;
    cv::Mat intrinsic, distortion, fisheye_x, fisheye_y;
};

vio::StereoCalibration GetStereoCalibration(const std::array<Camera, 2>& cameras) {
    const auto& left = cameras[0];
    const auto& right = cameras[1];
    if (left.size != right.size)
        throw std::invalid_argument("Stereo camera resolutions differ");
    const auto right_from_left = right.rig_from_camera.inverse() * left.rig_from_camera;
    vio::StereoCalibration result;
    result.width = left.size.width;
    result.height = left.size.height;
    result.left_k = left.intrinsic;
    result.right_k = right.intrinsic;
    result.left_d = left.GetNativeDistortion();
    result.right_d = right.GetNativeDistortion();
    result.sparse_fisheye = left.fisheye && left.fisheye_x.empty();
    result.right_from_left_rotation.create(3, 3, CV_64F);
    result.right_from_left_translation.create(3, 1, CV_64F);
    for (int row = 0; row < 3; ++row) {
        result.right_from_left_translation.at<double>(row) = right_from_left.translation()[row];
        for (int col = 0; col < 3; ++col)
            result.right_from_left_rotation.at<double>(row, col) =
                right_from_left.linear()(row, col);
    }
    return result;
}

// The query worker can outlive a tracking reset. Keep immutable geometry with the
// same calibration and image preparation as the tracking frontend.
struct LocalizationGeometry {
    explicit LocalizationGeometry(const std::array<Camera, 2>& source)
        : cameras(source), rectifier(GetStereoCalibration(cameras)) {
        calibration = {cameras[0].size, rectifier.camera_, cameras[0].rig_from_camera};
        calibration.rig_from_camera.linear() *= rectifier.rectified_from_left_.transpose();
        const auto& k = calibration.intrinsics;
        camera_k = (cv::Mat_<double>(3, 3) << k.fx, 0, k.cx, 0, k.fy, k.cy, 0, 0, 1);
    }

    cv::Mat RectifyLeft(const cv::Mat& raw) const {
        cv::Mat image;
        rectifier.RectifyLeft(cameras[0].PrepareImage(raw), &image);
        return image;
    }

    std::array<Camera, 2> cameras;
    vio::StereoRectifier rectifier;
    MapCalibration calibration;
    cv::Mat camera_k;
};

// These thread pools are process-wide. Another session or an old backend may already
// be processing frames when a session is created or reset.
void ConfigureThreadPools() {
    static std::once_flag configured;
    std::call_once(configured, [] {
        const auto read_limit = [](const char* key, int maximum, int fallback) {
            const char* text = std::getenv(key);
            if (!text || !*text)
                return fallback;
            char* end = nullptr;
            const long value = std::strtol(text, &end, 10);
            if (!end || *end || value < 1 || value > maximum)
                return fallback;
            return static_cast<int>(value);
        };
        // A small worker pool avoids oversubscribing detection and LK on VGA images.
        const int threads = read_limit("SPACEMIT_VSLAM_OPENCV_THREADS", 8, 2);
        cv::setNumThreads(read_limit("SPACEMIT_VSLAM_CV_THREADS", 16, threads));
        setenv("OPENBLAS_NUM_THREADS", "1", 0);
    });
}

std::array<Camera, 2> LoadCameras(const RigCalibration& rig, const Options& options) {
    if (options.input_mode != InputMode::kStereo &&
        options.input_mode != InputMode::kStereoInertial)
        throw std::invalid_argument(
            "This library supports stereo and stereo-inertial localization");
    if (rig.cameras.size() != 2 || rig.inertial_sensors.size() > 1 ||
        (options.input_mode == InputMode::kStereoInertial && rig.inertial_sensors.empty()))
        throw std::invalid_argument(
            "Stereo localization requires two cameras and one calibrated sensor for inertial "
            "fusion");
    if (options.mapping.planar_motion || !options.mapping.cache_directory.empty())
        throw std::invalid_argument(
            "Planar SLAM and map storage overrides are unsupported by this library");
    if (options.rectified_input || options.minimum_depth_m != 0.0 || options.verbosity != 0)
        throw std::invalid_argument(
            "Rectified-input, minimum depth and verbosity overrides are unsupported by this "
            "library");
    ConfigureThreadPools();
    // LSD and mixed-lens rigs still need a common rectified image grid.
    bool sparse = !options.enable_line_detection &&
        rig.cameras[0].distortion.model == LensDistortion::Model::kEquidistant &&
        rig.cameras[1].distortion.model == LensDistortion::Model::kEquidistant;
    if (const char* setting = std::getenv("SPACEMIT_VSLAM_SPARSE_FISHEYE")) {
        const std::string_view value(setting);
        if (value != "0" && value != "1")
            throw std::invalid_argument("SPACEMIT_VSLAM_SPARSE_FISHEYE must be 0 or 1");
        sparse = sparse && value == "1";
    }
    return {Camera(rig.cameras[0], sparse), Camera(rig.cameras[1], sparse)};
}

struct ImageView {
    const InputImage* image = nullptr;
    std::size_t stride = 0;
};

ImageView ValidateImage(const Camera& camera, const InputImage& image) {
    const auto size = camera.size;
    const std::size_t channels = image.format == InputImage::PixelFormat::kMono8 ? 1U
        : image.format == InputImage::PixelFormat::kRgb8                         ? 3U
                                                                                : 0U;
    if (!image.pixels || image.width != size.width || image.height != size.height ||
        image.pitch < 0 || channels == 0)
        throw std::invalid_argument(
            "Invalid image pixels, format or geometry for the calibrated camera");

    const auto row_bytes = static_cast<std::size_t>(image.width) * channels;
    const auto stride = image.pitch ? static_cast<std::size_t>(image.pitch) : row_bytes;
    if (stride < row_bytes ||
        static_cast<std::size_t>(image.height) >
            static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / stride)
        throw std::invalid_argument("Invalid image row stride or storage size");
    return {&image, stride};
}

std::array<ImageView, 2> GetStereoImages(
    const std::array<Camera, 2>& cameras, const std::vector<InputImage>& images) {
    if (images.size() != 2)
        throw std::invalid_argument("Expected two images for the calibrated stereo pair");
    const auto low = std::min(images[0].timestamp_ns, images[1].timestamp_ns);
    const auto high = std::max(images[0].timestamp_ns, images[1].timestamp_ns);
    if (low < 0 || high - low >= kStereoToleranceNs)
        throw std::invalid_argument(
            "Expected nonnegative stereo timestamps within one millisecond");

    std::array<ImageView, 2> views{};
    for (const auto& image : images) {
        if (image.camera_index >= views.size() || views[image.camera_index].image)
            throw std::invalid_argument("Invalid or repeated stereo camera index");
        views[image.camera_index] = ValidateImage(cameras[image.camera_index], image);
    }
    return views;
}

cv::Mat BorrowImage(const ImageView& view) {
    const auto& image = *view.image;
    const bool rgb = image.format == InputImage::PixelFormat::kRgb8;
    return cv::Mat(image.height, image.width, rgb ? CV_8UC3 : CV_8UC1,
        const_cast<void*>(image.pixels), view.stride);
}

cv::Mat ToMonoImage(const ImageView& view) {
    const auto borrowed = BorrowImage(view);
    if (borrowed.type() == CV_8UC1)
        return borrowed;
    cv::Mat mono;
    cv::cvtColor(borrowed, mono, cv::COLOR_RGB2GRAY);
    return mono;
}

std::vector<FeatureObservation> ProjectFeatures(const std::vector<vio::TrackPoint>& tracks,
    const vio::StereoRectifier& rectifier, const Camera& camera) {
    std::vector<cv::Point3d> rays;
    std::vector<std::uint64_t> ids;
    rays.reserve(tracks.size());
    ids.reserve(tracks.size());
    for (const auto& track : tracks) {
        const auto& intrinsics = rectifier.camera_;
        const Eigen::Vector3d ray = rectifier.rectified_from_left_.transpose() *
            Eigen::Vector3d((track.point.x - intrinsics.cx) / intrinsics.fx,
                (track.point.y - intrinsics.cy) / intrinsics.fy, 1.0);
        if (ray.allFinite() && ray.z() > 0) {
            rays.emplace_back(ray.x(), ray.y(), ray.z());
            ids.push_back(track.id);
        }
    }
    if (rays.empty())
        return {};
    const cv::Vec3d zero(0, 0, 0);
    std::vector<cv::Point2d> pixels;
    if (camera.fisheye)
        cv::fisheye::projectPoints(rays, pixels, zero, zero, camera.intrinsic, camera.distortion);
    else
        cv::projectPoints(rays, zero, zero, camera.intrinsic, camera.distortion, pixels);

    std::vector<FeatureObservation> result;
    result.reserve(pixels.size());
    for (std::size_t i = 0; i < pixels.size(); ++i)
        if (std::isfinite(pixels[i].x) && std::isfinite(pixels[i].y))
            result.push_back(
                {ids[i], 0, {static_cast<float>(pixels[i].x), static_cast<float>(pixels[i].y)}});
    return result;
}

double GetElapsedMs(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

// Opt-in CPU-time attribution (SPACEMIT_VSLAM_PROFILE=cpu). CLOCK_PROCESS_CPUTIME_ID sums
// every thread's CPU, so a stage delta includes the OpenCV pool and async workers that ran
// during that wall interval; a wall timer alone cannot show how many cores a stage needs.
bool IsCpuProfileEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("SPACEMIT_VSLAM_PROFILE");
        return value != nullptr && std::string_view(value) == "cpu";
    }();
    return enabled;
}

std::int64_t GetProcessCpuNs() {
    struct timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0)
        return 0;
    return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000LL +
        static_cast<std::int64_t>(ts.tv_nsec);
}
}  // namespace

bool PlaceOptions::IsEnabled() const {
    return top_k > 0 && !config.empty() && !model.empty();
}

struct ObservationSnapshot::Impl {
    std::int64_t timestamp_ns = 0;
    cv::Mat left;
    cv::Mat right;
    std::uint64_t session_id = 0;
    std::uint64_t reset_id = 0;
    std::chrono::steady_clock::time_point capture_time;
    std::optional<Pose> tracking_from_rig;
};

ObservationSnapshot::ObservationSnapshot() noexcept = default;
ObservationSnapshot::~ObservationSnapshot() = default;
ObservationSnapshot::ObservationSnapshot(const ObservationSnapshot&) noexcept = default;
ObservationSnapshot& ObservationSnapshot::operator=(const ObservationSnapshot&) noexcept = default;
ObservationSnapshot::ObservationSnapshot(ObservationSnapshot&&) noexcept = default;
ObservationSnapshot& ObservationSnapshot::operator=(ObservationSnapshot&&) noexcept = default;

ObservationSnapshot::ObservationSnapshot(std::shared_ptr<const Impl> impl) noexcept
    : impl_(std::move(impl)) {}

bool ObservationSnapshot::IsEmpty() const noexcept {
    return !impl_;
}

std::int64_t ObservationSnapshot::GetTimestampNs() const noexcept {
    return impl_ ? impl_->timestamp_ns : 0;
}

struct Session::Impl {
    Impl(const RigCalibration& rig, const Options& settings, MapOutput output)
        : options_(settings),
        map_output_(output),
        cameras_(LoadCameras(rig, settings)),
        calibration_(GetStereoCalibration(cameras_)) {
        if (!rig.inertial_sensors.empty()) {
            const auto& imu_calibration = rig.inertial_sensors.front();
            const std::array noise{imu_calibration.angular_noise.white_noise_density,
                imu_calibration.angular_noise.bias_random_walk,
                imu_calibration.linear_noise.white_noise_density,
                imu_calibration.linear_noise.bias_random_walk};
            if (!std::isfinite(imu_calibration.sample_rate_hz) ||
                imu_calibration.sample_rate_hz <= 0 || !IsFinite(noise) ||
                std::any_of(noise.begin(), noise.end(), [](float value) { return value < 0; }))
                throw std::invalid_argument("Invalid inertial sensor rate or noise parameters");
            if (IsImuEnabled()) {
                if (std::any_of(noise.begin(), noise.end(), [](float value) { return value == 0; }))
                    throw std::invalid_argument(
                        "VIO requires positive inertial noise densities and random walks");
                native_body_from_rig_ = ToTransform(imu_calibration.body_from_sensor).inverse();
                // Match the native time window for sensors that deliver IMU batches.
                imu_tail_limit_ns_ = std::clamp(
                    1.5e9 / imu_calibration.sample_rate_hz, 12'000'000.0, 50'000'000.0);
                if (const char* tail_ms = std::getenv("VIO_SDK_IMU_TAIL_LIMIT_MS")) {
                    const std::string text(tail_ms);
                    std::size_t used = 0;
                    const double parsed = std::stod(text, &used);
                    if (used != text.size() || !std::isfinite(parsed) || parsed < 0.5 ||
                        parsed > 100)
                        throw std::invalid_argument(
                            "VIO_SDK_IMU_TAIL_LIMIT_MS must be in 0.5..100");
                    imu_tail_limit_ns_ = parsed * 1e6;
                }
                online_.gyro_noise = noise[0];
                online_.gyro_walk = noise[1];
                online_.accel_noise = noise[2];
                online_.accel_walk = noise[3];
                // Kalibr densities describe a bench-calibrated IMU. The deployed rig carries
                // vibration and an unmodelled accelerometer bias (measured ~0.9 m/s^2 on a level
                // mount), and a filter that trusts the raw density follows that bias into a
                // runaway scale: the recorded field session scored 34% valid poses with a 2.6 km
                // position span. A floor keeps vision in the solve (98% valid, 1.9 m span on the
                // same session); explicit environment values still override it.
                online_.gyro_noise = std::max(online_.gyro_noise, 0.002);
                online_.gyro_walk = std::max(online_.gyro_walk, 0.0005);
                online_.accel_noise = std::max(online_.accel_noise, 0.02);
                online_.accel_walk = std::max(online_.accel_walk, 0.002);
                // Kalibr reports continuous-time densities, while the window costs the
                // per-sample residual directly. A consumer IMU that is trusted at the raw
                // density makes the optimizer follow accel bias into an unbounded drift,
                // so every channel stays overridable from the deployment environment.
                auto noise_override = [](const char* name, double current) {
                    const char* text = std::getenv(name);
                    if (!text || !*text)
                        return current;
                    char* end = nullptr;
                    const double parsed = std::strtod(text, &end);
                    if (!end || *end || !std::isfinite(parsed) || parsed <= 0)
                        throw std::invalid_argument(
                            std::string(name) + " must be a positive number");
                    return parsed;
                };
                online_.gyro_noise = noise_override("VIO_SDK_GYRO_NOISE", online_.gyro_noise);
                online_.gyro_walk = noise_override("VIO_SDK_GYRO_WALK", online_.gyro_walk);
                online_.accel_noise = noise_override("VIO_SDK_ACCEL_NOISE", online_.accel_noise);
                online_.accel_walk = noise_override("VIO_SDK_ACCEL_WALK", online_.accel_walk);
                // The window solve stalls when every Levenberg-Marquardt trial step raises the
                // cost, which the field reports as inertial_estimation_failed. A stiffer initial
                // damping and a larger iteration budget turn that stall into a usable descent on
                // the same measurements, so both stay tunable per deployment.
                online_.solver.initial_damping =
                    noise_override("VIO_SDK_SOLVER_DAMPING", online_.solver.initial_damping);
                online_.solver.max_iterations = static_cast<int>(
                    noise_override("VIO_SDK_SOLVER_ITERATIONS", online_.solver.max_iterations));
                online_.initialization.accel_bias_prior_sigma_m_s2 = noise_override(
                    "VIO_SDK_ACCEL_BIAS_SIGMA", online_.initialization.accel_bias_prior_sigma_m_s2);
                online_.initialization.max_accel_bias =
                    noise_override("VIO_SDK_MAX_ACCEL_BIAS", online_.initialization.max_accel_bias);
                online_.initialization.gravity_tolerance = noise_override(
                    "VIO_SDK_GRAVITY_TOLERANCE", online_.initialization.gravity_tolerance);
                online_.initialization.allow_stationary = options_.allow_stationary_initialization;
                const char* interval_averages = std::getenv("VIO_SDK_STATIONARY_INTERVAL_AVERAGES");
                online_.initialization.stationary_use_interval_averages =
                    interval_averages && std::string_view(interval_averages) == "1";
                // Field IMU streams drop samples in bursts; the 60 ms default tolerates a
                // batch-level gap instead of restarting the session. Allow an explicit
                // override for transports with a different delivery pattern.
                if (const char* gap_ms = std::getenv("VIO_SDK_MAX_IMU_GAP_MS")) {
                    const std::string text(gap_ms);
                    std::size_t used = 0;
                    const double parsed = std::stod(text, &used);
                    if (used != text.size() || !std::isfinite(parsed) || parsed <= 0 ||
                        parsed > 200)
                        throw std::invalid_argument("VIO_SDK_MAX_IMU_GAP_MS must be in 0..200");
                    online_.max_imu_gap_ns = static_cast<vio::TimeNs>(parsed * 1e6);
                }
            }
        }
        status_.session_id = AllocateSessionId();
        online_.full_window_max_iterations = SPACEMIT_VSLAM_FULL_WINDOW_MAX_ITERATIONS;
#ifdef SPACEMIT_VSLAM_KEYFRAME_SCHEDULING
        const char* keyframes = std::getenv("VIO_ASYNC_KEYFRAMES");
        if (keyframes && std::string_view(keyframes) != "0" && std::string_view(keyframes) != "1")
            throw std::invalid_argument("VIO_ASYNC_KEYFRAMES must be unset, 0 or 1");
        async_keyframes_ = IsImuEnabled() && options_.keyframe_scheduling &&
            options_.asynchronous_processing && options_.asynchronous_keyframes;
        if (keyframes)
            async_keyframes_ = async_keyframes_ && std::string_view(keyframes) == "1";
#endif
        if (map_output_ == MapOutput::kSnapshot)
            ResolveModels();
        RebuildTrackingState();
        const char* async = std::getenv("VIO_SDK_ASYNC_INITIALIZATION");
        async_bootstrap_ = IsImuEnabled() && options_.asynchronous_processing &&
            async && std::string_view(async) == "1";
        if (async_bootstrap_ || async_keyframes_)
            initialization_worker_ = std::make_unique<vio::AsyncInitialization>();
    }

    bool IsImuEnabled() const {
        return options_.input_mode == InputMode::kStereoInertial;
    }

    static Impl& RequireSession(const std::unique_ptr<Impl>& impl) {
        if (!impl)
            throw std::logic_error("The localization session has been moved from");
        return *impl;
    }

    // Model artifacts are part of the deployment, not the call site: an explicit
    // Options value wins, then the documented environment variable, then the model
    // directory. Tracking and pose-graph optimization require neither model.
    void ResolveModels() {
        const auto environment = [](const char* name) {
            const char* value = std::getenv(name);
            return value ? std::string(value) : std::string();
        };
        const std::string configured = environment("SPACEMIT_VSLAM_MODEL_DIR");
        const std::filesystem::path directory = configured.empty()
            ? std::filesystem::path("/opt/spacemit-vslam/models")
            : std::filesystem::path(configured);
        resolved_place_ = options_.place;
        if (resolved_place_.config.empty()) {
            const std::string value = environment("SPACEMIT_COSPLACE_CONFIG");
            resolved_place_.config = value.empty() ? (directory / "cosplace.yaml").string() : value;
        }
        if (resolved_place_.model.empty()) {
            const std::string value = environment("SPACEMIT_COSPLACE_MODEL");
            resolved_place_.model = value.empty() ? (directory / "cosplace.onnx").string() : value;
        }
        if (resolved_place_.top_k == 0)
            resolved_place_.top_k = 32;
        if (!std::filesystem::exists(resolved_place_.config) ||
            !std::filesystem::exists(resolved_place_.model))
            resolved_place_ = PlaceOptions{};
        learned_manifest_ = options_.mapping.learned_feature_manifest;
        if (learned_manifest_.empty()) {
            const std::string value = environment("SPACEMIT_LEARNED_MANIFEST");
            const std::string manifest =
                value.empty() ? (directory / "aliked_manifest.json").string() : value;
            if (std::filesystem::exists(manifest))
                learned_manifest_ = manifest;
        }
    }

    vio::AlikedAdapter* EnsureQueryLearned() {
        std::lock_guard<std::mutex> lock(query_learned_mutex_);
        if (learned_manifest_.empty() || query_learned_disabled_)
            return nullptr;
        if (!query_learned_) {
            try {
                query_learned_ = vio::AlikedAdapter::FromManifest(learned_manifest_);
            } catch (const std::exception& error) {
                std::cerr << "learned_query_features disabled error=\"" << error.what() << "\"\n";
                // A concurrent reset still needs the mapping adapter's manifest.
                query_learned_disabled_ = true;
                return nullptr;
            }
        }
        return query_learned_.get();
    }

    std::shared_ptr<PlaceEncoder> EnsurePlace() {
        if (!resolved_place_.IsEnabled())
            return nullptr;
        std::call_once(place_init_, [this] {
            auto encoder = PlaceEncoder::Create(resolved_place_.config, resolved_place_.model);
            if (!encoder)
                throw std::runtime_error(
                    "place encoder unavailable; build with SPACEMIT_VSLAM_WITH_COSPLACE and a "
                    "valid "
                    "config/model");
            place_ = std::move(encoder);
        });
        return place_;
    }

    std::shared_ptr<const LocalizationGeometry> GetMapGeometry() {
        std::call_once(geometry_init_, [this] {
            geometry_ = std::make_shared<LocalizationGeometry>(cameras_);
        });
        return geometry_;
    }

    // Only the online map snapshot needs descriptor callbacks. The pose-only pass
    // always uses the native geometric loop detector, even when models are installed.
    void ConfigureSnapshot(vio::GlobalBackendOptions& settings) {
        settings.retain_localization_snapshot = true;
        if (!learned_manifest_.empty()) {
            std::shared_ptr<vio::AlikedAdapter> adapter =
                vio::AlikedAdapter::FromManifest(learned_manifest_);
            const auto geometry = GetMapGeometry();
            settings.learned_features = [adapter, geometry](
                const cv::Mat& left, const cv::Mat& right) {
                return adapter->Extract(0, left, right, geometry->camera_k,
                    geometry->calibration.intrinsics.baseline_m);
            };
        }
        if (auto encoder = EnsurePlace()) {
            settings.place_embedding = [encoder](const cv::Mat& left) {
                std::string error;
                return encoder->Encode(left, &error);
            };
        }
    }

    void RebuildTrackingState() {
        // Use the native point-line frontend configuration, including its
        // transactional updates on geometric tracking failures.
#ifdef SPACEMIT_VSLAM_PARALLEL_LSD
        const bool parallel_lines = options_.asynchronous_processing;
#else
        const bool parallel_lines = false;
#endif
        vio::KeyframeOptions keyframes;
        // The SDK session schedules keyframes only through its own build switch.
        keyframes.enabled = false;
#if defined(SPACEMIT_VSLAM_PREDICTED_LK) && !defined(SPACEMIT_VSLAM_PREDICTION_REFRESH)
        // Only seed the optical flow. A published visual update still requires image geometry.
        keyframes.allow_prediction_only_refresh = false;
#endif
#ifdef SPACEMIT_VSLAM_KEYFRAME_SCHEDULING
        keyframes.enabled = options_.keyframe_scheduling && IsImuEnabled();
        // Use sensor time to keep the refresh period stable as the frame rate varies.
        // Keep a frame-count limit in case sensor timestamps stop advancing.
        constexpr int kMaxKeyframeIntervalFrames = 600;
        constexpr int kMaxKeyframeIntervalMs = 3000;
        keyframes.max_interval = kMaxKeyframeIntervalFrames;
        keyframes.max_interval_ms = kMaxKeyframeIntervalMs;
        // Two consecutive regular frames with too few matches request a keyframe.
        // The track count below sets the reference for this trigger. The recovery
        // threshold is higher so that small fluctuations do not repeat the request.
        //
        // Requiring a minimum track count for every keyframe would prevent the
        // map from growing when too few tracks survive from the previous anchor.
        // SPACEMIT_VSLAM_KEYFRAME_MIN_TRACKS overrides it (12..576).
        static const int kKeyframeMinTracks = [] {
            const char* text = std::getenv("SPACEMIT_VSLAM_KEYFRAME_MIN_TRACKS");
            if (!text || !*text)
                return 60;
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (!end || *end || parsed < 12 || parsed > 576)
                return 60;
            return static_cast<int>(parsed);
        }();
        keyframes.min_tracks = kKeyframeMinTracks;
        keyframes.low_match_trigger = true;
        // Keyframe displacement threshold (px, 5..200, default 20). During a fast
        // hand-held rotation the mean anchor displacement reaches 20 px every ~3
        // frames, so a third of the frames run detection plus the stereo sweep and
        // the 2-core budget saturates (live profile: kf 35%, frontend 22 ms median).
        // Raising it spreads keyframes over more frames; the trajectory stays gated
        // by the survivor-ratio and sensor-time ceilings.
        static const double keyframe_max_displacement_px = [] {
            const char* text = std::getenv("SPACEMIT_VSLAM_KEYFRAME_DISPLACEMENT_PX");
            if (!text || !*text)
                return 20.0;
            char* end = nullptr;
            const double parsed = std::strtod(text, &end);
            if (!end || *end || !(parsed >= 5.0) || parsed > 200.0)
                return 20.0;
            return parsed;
        }();
        keyframes.max_displacement_px = keyframe_max_displacement_px;
        // The pending ordinary-frame IMU history now legitimately spans one
        // keyframe period; leave slack for a keyframe deferred by a busy map.
        constexpr std::int64_t kMaxPendingKeyframeIntervalNs = 5'000'000'000LL;
        online_.max_pending_keyframe_interval_ns = kMaxPendingKeyframeIntervalNs;
#endif
        vio::PointLineOptions point_lines{options_.enable_line_detection};
#ifdef SPACEMIT_VSLAM_HALF_SCALE_LSD
        point_lines.detection_scale = 0.5;
#endif
        vio::OpticalFlowOptions initialized_flow;
        bool geometric_lk_retry = false;
        // Post-initialization LK window. 17 is what the offline accuracy baseline ran
        // (frontend_initialized_lk_window); the historical 21 costs about a fifth more
        // LK work per tracked point for the same trajectory envelope.
        // SPACEMIT_VSLAM_LK_WINDOW overrides it (odd, 9..31).
        static const int kLkWindow = [] {
            const char* text = std::getenv("SPACEMIT_VSLAM_LK_WINDOW");
            if (!text || !*text)
                return 17;
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (!end || *end || parsed < 9 || parsed > 31 || parsed % 2 == 0)
                return 17;
            return static_cast<int>(parsed);
        }();
        initialized_flow.window_size = kLkWindow;
        // Allow a deeper LK pyramid for fast handheld motion. At coarser levels
        // the same displacement spans fewer pixels and fits the search window.
        // The image and window sizes limit how many levels are usable.
        // Apply the same limit during initialization and subsequent tracking.
        // SPACEMIT_VSLAM_LK_LEVELS overrides it (1..5).
        static const int kLkLevels = [] {
            const char* text = std::getenv("SPACEMIT_VSLAM_LK_LEVELS");
            if (!text || !*text)
                return 5;
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (!end || *end || parsed < 1 || parsed > 5)
                return 5;
            return static_cast<int>(parsed);
        }();
        initialized_flow.max_level = kLkLevels;
        vio::OpticalFlowOptions initialization_flow;
        initialization_flow.window_size = kLkWindow;
        initialization_flow.max_level = kLkLevels;
#ifdef SPACEMIT_VSLAM_COMPACT_LK
        geometric_lk_retry = true;
#endif
        // Cap detection and LK work per frame. Increase the feature budget for
        // denser tracking only when the camera frame period allows it.
        static const int kMaxFeatures = [] {
            constexpr int kDefaultMaxFeatures = 192;
            const char* text = std::getenv("SPACEMIT_VSLAM_MAX_FEATURES");
            if (!text || !*text)
                return kDefaultMaxFeatures;
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (!end || *end || parsed < 128 || parsed > 1024)
                return kDefaultMaxFeatures;
            return static_cast<int>(parsed);
        }();
        // GFTT can split the grid over two threads. FAST processes the full
        // image before distributing its candidates across the same grid.
        static const int kDetectionThreads = [] {
            const char* text = std::getenv("SPACEMIT_VSLAM_DETECTION_THREADS");
            return (text && *text == '1') ? 1 : 2;
        }();
        static const int kStereoBudget = [] {
            const char* text = std::getenv("SPACEMIT_VSLAM_STEREO_BUDGET");
            if (!text || !*text)
                return 0;
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (!end || *end || parsed < 0 || parsed > 4000)
                return 0;
            return static_cast<int>(parsed);
        }();
        auto next_frontend = std::make_unique<vio::StereoFrontend>(calibration_,
            vio::MotionOptions{}, kMaxFeatures, false, vio::CandidateDetector{}, 0,
            vio::TemporalRecovery{}, point_lines, keyframes, vio::LineDetector{}, false,
            SPACEMIT_VSLAM_INITIALIZED_MAX_FEATURES, initialized_flow, initialization_flow,
            geometric_lk_retry, kDetectionThreads, kStereoBudget, 0, parallel_lines);
        next_frontend->EnableAcceptedTrackRetention(async_keyframes_);
        const auto& rectifier = next_frontend->rectifier_;
        const Eigen::Isometry3d native_body_from_left =
            native_body_from_rig_ * cameras_[0].rig_from_camera;
        raw_left_ = GetCameraExtrinsics(native_body_from_left);
        vio::WindowCamera left{rectifier.camera_, raw_left_};
        left.extrinsics.body_from_camera *=
            Eigen::Quaterniond(rectifier.rectified_from_left_.transpose());
        auto right = left;
        right.extrinsics.camera_origin_in_body +=
            left.extrinsics.body_from_camera * Eigen::Vector3d(left.intrinsics.baseline_m, 0, 0);
        auto next_estimator =
            IsImuEnabled() ? std::make_unique<vio::OnlineEstimator>(left, right, online_) : nullptr;
        std::unique_ptr<vio::GlobalBackend> next_mapper;
        if (options_.mapping.enabled) {
            vio::GlobalBackendOptions settings;
            // A synchronous submit drains the worker inside Submit(), which puts the whole
            // keyframe job (candidate search, patch matching, PnP and any PGO) on the
            // tracking thread. Offline replays keep that on purpose; a live session that
            // asked for asynchronous mapping must not.
            settings.drain_after_submit = !options_.mapping.asynchronous;
            if (options_.mapping.retained_keyframes)
                settings.max_keyframes =
                    std::min<std::size_t>(vio::GlobalBackendOptions::kMaxKeyframeLimit,
                        options_.mapping.retained_keyframes);
            if (map_output_ == MapOutput::kSnapshot)
                ConfigureSnapshot(settings);
            if (options_.mapping.pending_update_limit)
                settings.queue_capacity =
                    std::min<std::size_t>(8, options_.mapping.pending_update_limit);
            std::filesystem::path directory(options_.mapping.telemetry_directory);
            if (!directory.empty()) {
                if (map_output_ == MapOutput::kSnapshot) {
                    // A reset can overlap the previous worker's final export.
                    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
                    directory /= "run_" + std::to_string(status_.session_id) + "_" +
                        std::to_string(stamp);
                }
                // The native backend owns exclusive creation of the final directory.
                if (directory.has_parent_path())
                    std::filesystem::create_directories(directory.parent_path());
            }
            next_mapper = std::make_unique<vio::GlobalBackend>(
                calibration_, left, right, directory.string(), settings);
            telemetry_directory_ = std::move(directory);
        }
        frontend_ = std::move(next_frontend);
        estimator_ = std::move(next_estimator);
        mapper_ = std::move(next_mapper);
        imu_.clear();
        previous_endpoint_.reset();
        loss_anchor_.reset();
        camera_stamps_ = {};
        tracking_health_ = {};
        force_keyframe_pending_ = false;
        recovery_attempts_ = 0;
        recovery_start_.reset();
        recovery_deadline_.reset();
        last_track_stamp_ = 0;
        latest_tracking_from_rig_.reset();
        last_output_pose_.reset();
        observations_.clear();
        pose_input_observations_.clear();
        initialization_complete_ = false;
        handoff_map_ready_ = false;
        bootstrap_backup_.reset();
        bootstrap_endpoint_.reset();
        pending_keyframe_.reset();
        visual_to_world_.reset();
        vo_fallback_since_.reset();
    }

    // ROS supplies real IMU samples causally through the image timestamp.
    // When the right bracket is absent, hold the last reading for at most
    // the SDK's short endpoint budget. Keep the accepted endpoint identical
    // at the shared boundary of consecutive integrations.
    bool PrepareImuInterval(const std::optional<vio::ImuSample>& start, std::int64_t timestamp,
        vio::ImuSample& endpoint, std::vector<vio::ImuSample>& interval) const {
        if (imu_.empty() || imu_.front().time_ns > timestamp)
            return false;
        const auto next = std::lower_bound(imu_.begin(), imu_.end(), timestamp,
            [](const auto& sample, auto stamp) { return sample.time_ns < stamp; });
        if (next != imu_.end() && next->time_ns == timestamp)
            endpoint = *next;
        else {
            const auto& lower = *std::prev(next);
            endpoint = lower;
            const auto lag = timestamp - lower.time_ns;
            if (next == imu_.end()) {
                if (lag > imu_tail_limit_ns_)
                    return false;
            } else {
                const auto gap = next->time_ns - lower.time_ns;
                if (gap > online_.max_imu_gap_ns)
                    return false;
                const double fraction = static_cast<double>(lag) / static_cast<double>(gap);
                endpoint.angular_velocity =
                    (1.0 - fraction) * lower.angular_velocity + fraction * next->angular_velocity;
                endpoint.acceleration =
                    (1.0 - fraction) * lower.acceleration + fraction * next->acceleration;
            }
            endpoint.time_ns = timestamp;
        }
        if (!start)
            return true;
        if (start->time_ns >= timestamp)
            return false;
        const auto first = std::upper_bound(imu_.begin(), next, start->time_ns,
            [](auto stamp, const auto& sample) { return stamp < sample.time_ns; });
        interval.push_back(*start);
        interval.insert(interval.end(), first, next);
        interval.push_back(endpoint);
        return interval.size() >= 3 &&
            std::adjacent_find(
                interval.begin(), interval.end(), [this](const auto& earlier, const auto& later) {
                    return later.time_ns - earlier.time_ns > online_.max_imu_gap_ns;
                }) == interval.end();
    }

    // Body rotation from `from` to `to` integrated from the raw IMU buffer with
    // zero bias. Used only by the held-pose fallback when no visual update is
    // available (estimator not initialized); false when the buffer cannot cover
    // the interval.
    bool ComputeGyroRotation(
        std::int64_t from, std::int64_t to, Eigen::Quaterniond& rotation) const {
        if (from >= to || imu_.empty())
            return false;
        const auto next = std::lower_bound(imu_.begin(), imu_.end(), from,
            [](const auto& sample, auto stamp) { return sample.time_ns < stamp; });
        if (next == imu_.begin())
            return false;
        vio::ImuSample start = *std::prev(next);
        start.time_ns = from;
        vio::ImuSample endpoint;
        std::vector<vio::ImuSample> interval;
        if (!PrepareImuInterval(std::optional<vio::ImuSample>(start), to, endpoint, interval))
            return false;
        try {
            const auto delta = vio::IntegrateImuNominal(
                interval, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), online_.max_imu_gap_ns);
            rotation = delta.rotation;
            return true;
        } catch (const std::runtime_error&) {
            return false;
        }
    }

    void TrimImu(vio::ImuSample endpoint) {
        previous_endpoint_ = std::move(endpoint);
        const auto retain_from = pending_keyframe_
            ? std::min(previous_endpoint_->time_ns, pending_keyframe_->endpoint.time_ns)
            : previous_endpoint_->time_ns;
        auto first = std::upper_bound(imu_.begin(), imu_.end(), retain_from,
            [](auto stamp, const auto& sample) { return stamp < sample.time_ns; });
        if (first != imu_.begin())
            --first;
        imu_.erase(imu_.begin(), first);
    }

    vio::OnlineResult ProcessAsyncKeyframe(vio::OnlineFrame& frame,
        const vio::StereoFrontendResult& visual, const vio::ImuSample& endpoint,
        const cv::Mat& left, const cv::Mat& right, TrackingResult& output, bool& submitted,
        bool& adopted, std::unique_ptr<vio::StereoKeyframePreparation>& preparation) {
        // Before dispatch, check whether even the union of the stereo and
        // foreground tracks can support a solve against the live map. Never
        // race a pending snapshot or bypass the mapper's submission path.
        static const bool kSerialWeakMap = [] {
            const char* value = std::getenv("VIO_SERIAL_WEAK_MAP");
            return value && std::string_view(value) == "1";
        }();
        if (kSerialWeakMap && !mapper_ && !pending_keyframe_ && frame.keyframe) {
            const auto& ids = estimator_->GetMapTrackIds();
            int matches = 0;
            const auto count_support = [&](const auto& tracks) {
                for (const auto& track : tracks) {
                    if (matches >= 12)
                        break;
                    if (std::find(ids.begin(), ids.end(), track.id) != ids.end())
                        ++matches;
                }
            };
            count_support(frame.tracks);
            count_support(visual.retained_map_tracks);
            if (matches < 12) {
                std::fprintf(stderr, "VIO_SERIAL_WEAK_MAP input=%lld matched=%d\n",
                    static_cast<long long>(frame.time_ns), matches);
                return estimator_->Process(frame);
            }
        }
        // Preserve the stereo observations before adding foreground-only tracks.
        const bool retry_after_candidate =
            kSerialWeakMap && !mapper_ && pending_keyframe_.has_value() && frame.keyframe;
        const auto stereo_count = frame.tracks.size();
        // A detached stereo task means the keyframe was decided on the previous
        // frontend call without running its stereo stage there; Finish() is the
        // expensive half and belongs on the worker with the estimator snapshot.
        if (preparation && !pending_keyframe_) {
            PendingKeyframe pending;
            pending.endpoint = endpoint;
            pending.prepared_stereo = true;
            if (mapper_) {
                pending.mapping_frame = frame;
                pending.left = left.clone();
                pending.right = right.clone();
            }
            auto snapshot = std::make_shared<vio::OnlineEstimator>(*estimator_);
            auto task = std::shared_ptr<vio::StereoKeyframePreparation>(std::move(preparation));
            initialization_worker_->Submit(worker_epoch_, [snapshot, task, frame] {
                vio::InitializationCompletion completion;
                completion.timestamp_ns = frame.time_ns;
                completion.prepared_stereo = true;
                try {
                    completion.frontend =
                        std::make_unique<vio::FrontendFrameCompletion>(task->Finish());
                    auto stereo_frame = frame;
                    stereo_frame.keyframe = true;
                    stereo_frame.tracks = completion.frontend->result.tracks;
                    stereo_frame.lines = completion.frontend->result.lines;
                    completion.result =
                        std::make_unique<vio::OnlineResult>(snapshot->Process(stereo_frame));
                    completion.estimator =
                        std::make_unique<vio::OnlineEstimator>(std::move(*snapshot));
                } catch (...) {
                    completion.error = std::current_exception();
                }
                return completion;
            });
            pending_keyframe_.emplace(std::move(pending));
            ++async_keyframe_counters_.submitted;
            ++async_keyframe_counters_.prepared;
            submitted = true;
        } else if (preparation) {
            // A detached task that could not be submitted must not keep the
            // frontend's preparation slot occupied: PrepareFrame refuses to run
            // while a task is pending.
            frontend_->CancelPreparation();
            preparation.reset();
        }
        if (!pending_keyframe_ && frame.keyframe) {
            PendingKeyframe pending;
            pending.endpoint = endpoint;
            if (mapper_) {
                pending.mapping_frame = frame;
                pending.left = left.clone();
                pending.right = right.clone();
            }
            auto snapshot = std::make_shared<vio::OnlineEstimator>(*estimator_);
            initialization_worker_->Submit(worker_epoch_, [snapshot, frame] {
                vio::InitializationCompletion completion;
                completion.timestamp_ns = frame.time_ns;
                completion.result = std::make_unique<vio::OnlineResult>(snapshot->Process(frame));
                completion.estimator = std::make_unique<vio::OnlineEstimator>(std::move(*snapshot));
                return completion;
            });
            pending_keyframe_.emplace(std::move(pending));
            ++async_keyframe_counters_.submitted;
            submitted = true;
        }
        frame.keyframe = false;
        frame.tracks.insert(frame.tracks.end(), visual.retained_map_tracks.begin(),
            visual.retained_map_tracks.end());
        if (auto finished =
                pending_keyframe_ && !submitted ? initialization_worker_->Take() : nullptr) {
            auto pending = std::move(*pending_keyframe_);
            pending_keyframe_.reset();
            const auto stamp = pending.endpoint.time_ns;
            ++async_keyframe_counters_.completed;
            const bool candidate_usable = !finished->error && finished->epoch == worker_epoch_ &&
                finished->timestamp_ns == stamp && stamp < frame.time_ns && finished->estimator &&
                finished->estimator->GetLastFrameTime() == stamp && finished->result &&
                finished->result->initialized && finished->result->estimates.size() == 1 &&
                finished->result->estimates.front().time_ns == stamp;
            if (!candidate_usable) {
                if (finished->error)
                    ++async_keyframe_counters_.reject_error;
                else if (finished->epoch != worker_epoch_)
                    ++async_keyframe_counters_.reject_epoch;
                else if (finished->timestamp_ns != stamp || !(stamp < frame.time_ns))
                    ++async_keyframe_counters_.reject_stamp;
                else if (!finished->estimator || finished->estimator->GetLastFrameTime() != stamp)
                    ++async_keyframe_counters_.reject_last_frame;
                else
                    ++async_keyframe_counters_.reject_result;
            }
            if (candidate_usable) {
                auto candidate_frame = frame;
                candidate_frame.imu_from_previous.clear();
                // The stereo task was finished on the worker, so the new depth and
                // its feature IDs have to be replayed onto the live frontend at the
                // current timestamp before the trial solve can use them.
                std::unique_ptr<vio::StereoFrontend> bridged_frontend;
                bool bridged = true;
                if (finished->prepared_stereo) {
                    bridged = false;
                    if (finished->frontend) {
                        bridged_frontend = std::make_unique<vio::StereoFrontend>(*frontend_);
                        // Only the completed estimator knows which new stereo IDs survived
                        // the solve. The live estimator still describes the previous map.
                        const auto bridge = bridged_frontend->AdoptPreparedKeyframe(
                            *finished->frontend, finished->estimator->GetMapTrackIds());
                        if (bridge.accepted &&
                            bridge.current_left_pose.time_ns == candidate_frame.time_ns &&
                            !bridge.current_tracks.empty()) {
                            candidate_frame.keyframe = false;
                            candidate_frame.tracks = bridge.current_tracks;
                            candidate_frame.visual_body_pose =
                                vio::CameraPoseToBody(bridge.current_left_pose, raw_left_);
                            bridged = true;
                        } else if (!bridge.accepted) {
                            std::fprintf(stderr,
                                "VIO_PREPARED_REJECT ts=%lld reason=%s queue_ms=%.1f task_ms=%.1f "
                                "wait_ms=%.1f\n",
                                static_cast<long long>(stamp), bridge.reason.c_str(),
                                (finished->started_monotonic_ns - finished->queued_monotonic_ns) *
                                    1e-6,
                                (finished->completed_monotonic_ns -
                                    finished->started_monotonic_ns) *
                                    1e-6,
                                (finished->completed_monotonic_ns - finished->queued_monotonic_ns) *
                                    1e-6);
                        }
                    }
                    if (!bridged) {
                        frontend_->CancelPreparation();
                        ++async_keyframe_counters_.reject_bridge;
                        // The deferred keyframe never reached the map. Let the next
                        // frame run one real synchronous stereo keyframe.
                        force_keyframe_pending_ = true;
                    }
                }
                vio::ImuSample end;
                if (bridged &&
                    PrepareImuInterval(
                        pending.endpoint, frame.time_ns, end, candidate_frame.imu_from_previous)) {
                    vio::OnlineResult trial;
                    bool threw = false;
                    try {
                        trial = finished->estimator->Process(candidate_frame);
                    } catch (const vio::EstimationFailure&) {
                        // Unsupported map or rejected IMU interval: try the unchanged live map.
                        threw = true;
                        ++async_keyframe_counters_.reject_trial_threw;
                    }
                    if (trial.initialized && !trial.full_window_optimization &&
                        trial.integrated_interval_ns == frame.time_ns - stamp &&
                        trial.estimates.size() == 1 &&
                        trial.estimates.front().time_ns == frame.time_ns) {
                        estimator_ = std::move(finished->estimator);
                        if (bridged_frontend)
                            frontend_ = std::move(bridged_frontend);
                        adopted = true;
                        ++async_keyframe_counters_.adopted;
                        if (mapper_) {
                            try {
                                // The foreground frame was deliberately marked non-keyframe
                                // while depth was pending. Submit the accepted worker's stereo
                                // observations with the original images and timestamp.
                                if (finished->prepared_stereo) {
                                    auto& stereo = finished->frontend->result;
                                    pending.mapping_frame.keyframe = stereo.keyframe;
                                    pending.mapping_frame.tracks = std::move(stereo.tracks);
                                    pending.mapping_frame.lines = std::move(stereo.lines);
                                }
                                mapper_->Submit(pending.mapping_frame,
                                    finished->result->estimates.front(),
                                    pending.left, estimator_->GetGravity(), &pending.right);
                            } catch (const std::exception& error) {
                                output.map_error = error.what();
                            }
                        }
                        return trial;
                    } else if (!threw) {
                        ++async_keyframe_counters_.reject_trial;
                    }
                } else {
                    ++async_keyframe_counters_.reject_prepare;
                }
            }
            if (pending.prepared_stereo && !adopted) {
                // The candidate was dropped (worker error, epoch reset, failed
                // trial or rejected bridge). Release the frontend's preparation
                // slot: otherwise every later PrepareFrame throws
                // "stereo preparation already pending" and the stereo callback
                // fails for the rest of the session.
                frontend_->CancelPreparation();
                force_keyframe_pending_ = true;
            }
        }
        // A completed but unusable candidate has now released its slot. If
        // the live map cannot support the foreground solve, use the original
        // stereo keyframe once, without the foreground-only observations.
        if (retry_after_candidate && !pending_keyframe_) {
            const auto& ids = estimator_->GetMapTrackIds();
            int support = 0;
            for (const auto& track : frame.tracks) {
                if (std::find(ids.begin(), ids.end(), track.id) != ids.end() && ++support >= 12)
                    break;
            }
            if (support < 12) {
                frame.tracks.erase(frame.tracks.begin() + stereo_count, frame.tracks.end());
                frame.keyframe = true;
                std::fprintf(stderr, "VIO_SERIAL_AFTER_CANDIDATE input=%lld matched=%d\n",
                    static_cast<long long>(frame.time_ns), support);
                return estimator_->Process(frame);
            }
        }
        try {
            return estimator_->Process(frame);
        } catch (const vio::MapSupportFailure&) {
            // Report the live-map failure only. A rejected candidate can still
            // fall back to a successful foreground solve of this same image.
            const auto& ids = estimator_->GetMapTrackIds();
            const auto matched =
                std::count_if(frame.tracks.begin(), frame.tracks.end(), [&ids](const auto& track) {
                    return std::find(ids.begin(), ids.end(), track.id) != ids.end();
                });
            std::fprintf(stderr,
                "VIO_MAP_FAILURE input=%lld previous=%lld submitted=%d pending=%lld "
                "tracks=%zu retained=%zu live_ids=%zu matched=%lld\n",
                static_cast<long long>(frame.time_ns),
                static_cast<long long>(estimator_->GetLastFrameTime()), static_cast<int>(submitted),
                pending_keyframe_ ? static_cast<long long>(pending_keyframe_->endpoint.time_ns)
                                : -1LL,
                frame.tracks.size(), visual.retained_map_tracks.size(), ids.size(),
                static_cast<long long>(matched));
            throw;
        }
    }

    void CollectFeatures(const vio::StereoFrontendResult& visual, TrackingResult& result) {
        const auto& rectifier = frontend_->rectifier_;
        if (options_.export_features) {
            std::vector<vio::TrackPoint> tracks;
            tracks.reserve(visual.tracks.size());
            for (const auto& track : visual.tracks)
                tracks.push_back({track.id,
                    {static_cast<float>(track.left.x()), static_cast<float>(track.left.y())}, 0});
            observations_ = ProjectFeatures(tracks, rectifier, cameras_[0]);
        }
        if (options_.export_pose_inputs || options_.export_quality)
            pose_input_observations_ = ProjectFeatures(visual.pose_inputs, rectifier, cameras_[0]);
        if (options_.export_quality) {
            result.diagnostics.available = true;
            result.diagnostics.pose_inputs = pose_input_observations_;
            result.diagnostics.metrics = {
                {"tracking.feature_count", static_cast<double>(visual.tracks.size())},
                {"tracking.frontend.stereo_seed_attempted",
                    visual.stereo_seed_attempted ? 1.0 : 0.0},
                {"tracking.frontend.stereo_seed_matches",
                    static_cast<double>(visual.stereo_seed_matches)},
                {"tracking.pose_input_count", static_cast<double>(visual.pose_inputs.size())}};
        }
    }

    PlaceOptions resolved_place_;
    std::string learned_manifest_;
    std::unique_ptr<vio::AlikedAdapter> query_learned_;
    std::mutex query_learned_mutex_;
    bool query_learned_disabled_ = false;
    std::once_flag place_init_;
    std::shared_ptr<PlaceEncoder> place_;
    // Keep one parsed map between queries. The key covers path, revision, size and mtime.
    std::mutex map_archive_mutex_;
    std::string map_archive_key_;
    std::shared_ptr<const MapArchive> map_archive_;

    std::once_flag geometry_init_;
    std::shared_ptr<const LocalizationGeometry> geometry_;

    template <class Function>
    TaskId SubmitTask(Function work) {
        if (map_task_.valid() &&
            map_task_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            throw std::runtime_error("A map task is already outstanding");
        if (next_task_ == std::numeric_limits<TaskId>::max())
            throw std::overflow_error("Map task identity space exhausted");
        const auto id = next_task_;
        map_task_ = std::async(std::launch::async, [id, work = std::move(work)]() mutable {
            vio::ConfigureBackendAffinity("vio_map");
            work(id);
        });
        ++next_task_;
        return id;
    }

    SessionStatus status_;
    std::unique_ptr<RobotFrame> robot_frame_;
    const Options options_;
    const MapOutput map_output_;
    std::filesystem::path telemetry_directory_;
    const std::array<Camera, 2> cameras_;
    const vio::StereoCalibration calibration_;
    Eigen::Isometry3d native_body_from_rig_ = Eigen::Isometry3d::Identity();
    vio::CameraExtrinsics raw_left_;
    vio::OnlineOptions online_;
    double imu_tail_limit_ns_ = 0;
    std::unique_ptr<vio::StereoFrontend> frontend_;
    std::unique_ptr<vio::OnlineEstimator> estimator_;
    std::unique_ptr<vio::OnlineEstimator> bootstrap_backup_;
    std::optional<vio::ImuSample> bootstrap_endpoint_;

    struct PendingKeyframe {
        vio::ImuSample endpoint;
        vio::OnlineFrame mapping_frame;
        cv::Mat left, right;
        // True when the stereo stage ran on the worker from a detached
        // StereoKeyframePreparation instead of on the tracking thread.
        bool prepared_stereo = false;
    };

    std::optional<PendingKeyframe> pending_keyframe_;
    std::uint64_t worker_epoch_ = 0;
    bool async_bootstrap_ = false, async_keyframes_ = false;
    bool handoff_map_ready_ = false;
    bool initialization_complete_ = false;
    std::unique_ptr<vio::AsyncInitialization> initialization_worker_;
    std::unique_ptr<vio::GlobalBackend> mapper_;
    std::vector<vio::ImuSample> imu_;
    std::optional<vio::ImuSample> previous_endpoint_;
    std::optional<std::int64_t> loss_anchor_;
    // Bounded inertial bridge and recovery gate for the latest visual loss.
    vio::TrackingHealthState tracking_health_;
    vio::TrackingHealthOptions tracking_health_options_;

    // Bounded counters for the asynchronous keyframe hand-off. A candidate that is
    // never adopted leaves the live estimator's pending IMU interval growing until
    // the next keyframe, so the reason a candidate was dropped has to be visible.
    struct AsyncKeyframeCounters {
        std::uint64_t submitted = 0, completed = 0, adopted = 0;
        std::uint64_t reject_error = 0, reject_epoch = 0, reject_stamp = 0, reject_last_frame = 0,
                    reject_result = 0, reject_prepare = 0, reject_trial_threw = 0,
                    reject_trial = 0, reject_bridge = 0;
        // Keyframe stereo stages that ran on the worker from a detached preparation.
        std::uint64_t prepared = 0;
    } async_keyframe_counters_;

    // Frames solved as forced synchronous keyframes because the pending IMU
    // interval had spent its margin to the estimator's hard budget.
    std::uint64_t overdue_keyframe_recoveries_ = 0;
    // One forced stereo keyframe after the bridge recovers.
    bool force_keyframe_pending_ = false;
    // How many forced-keyframe attempts the current
    // tracking loss has already spent, and when the loss started.
    int recovery_attempts_ = 0;
    std::optional<std::int64_t> recovery_start_;
    std::optional<std::int64_t> recovery_deadline_;
    // Increments when a metric world frame is (re)established.
    std::uint32_t world_epoch_ = 0;
    std::array<std::optional<std::int64_t>, 2> camera_stamps_{};
    std::vector<float> pending_disparity_pixels_;
    ReadyStereoDisparity pending_disparity_;
    std::int64_t last_track_stamp_ = 0;
    // Telemetry follows the caller sequence of this session, including across resets.
    std::uint64_t frontend_frame_ = 0;
    std::uint64_t keyframe_count_ = 0;
    std::uint64_t last_keyframe_at_ = 0;
    std::vector<FeatureObservation> observations_, pose_input_observations_;
    std::optional<Pose> latest_tracking_from_rig_;
    // Gyro fallback is valid only in the reference that produced this pose.
    std::optional<vio::PoseSample> last_output_pose_;
    // Transform from the frontend's visual-only pose into the estimator's world
    // frame, refreshed at every accepted fused estimate. During a VO fallback
    // the visual pose is mapped through it so the output does not jump between
    // the two source frame chains. Cleared whenever the frontend restarts.
    std::optional<Eigen::Isometry3d> visual_to_world_;
    // First timestamp of the current unbroken VO fallback run. It bounds how
    // long a rejected frame may keep the session in VO before the epoch is
    // rebuilt; cleared as soon as the estimator accepts a frame again.
    std::optional<std::int64_t> vo_fallback_since_;
    std::atomic<std::uint64_t> map_reset_generation_{0};
    std::atomic<std::int64_t> current_image_ns_{-1};
    TaskId next_task_ = 1;
    // Its destructor joins before state read by the worker is destroyed.
    std::future<void> map_task_;
};

Session::Session(const RigCalibration& rig, const Options& options)
    : Session(rig, options, MapOutput::kSnapshot) {}

Session::Session(const RigCalibration& rig, const Options& options, MapOutput output)
    : impl_(std::make_unique<Impl>(rig, options, output)) {}

Session::~Session() = default;
Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;

std::uint64_t Session::GetCapabilities() noexcept {
    return static_cast<std::uint64_t>(Capability::kStereo) |
        static_cast<std::uint64_t>(Capability::kInertial) |
        static_cast<std::uint64_t>(Capability::kMapping) |
        static_cast<std::uint64_t>(Capability::kMapPersistence) |
        static_cast<std::uint64_t>(Capability::kRelocalization) |
        static_cast<std::uint64_t>(Capability::kFeatures) |
        static_cast<std::uint64_t>(Capability::kQuality) |
        static_cast<std::uint64_t>(Capability::kPoseInputs);
}

void Session::Reset() {
    auto& state = Impl::RequireSession(impl_);
    if (state.status_.local_reset_id == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("Local reset identity space exhausted");
    state.RebuildTrackingState();
    state.pending_disparity_ = {};
    state.pending_disparity_pixels_.clear();
    if (state.robot_frame_)
        state.robot_frame_->Reset();
    SessionStatus fresh;
    fresh.session_id = state.status_.session_id;
    fresh.local_reset_id = state.status_.local_reset_id + 1;
    if (state.initialization_worker_)
        state.initialization_worker_->Reset(++state.worker_epoch_);
    state.status_ = fresh;
    state.map_reset_generation_.store(fresh.local_reset_id);
    state.current_image_ns_.store(-1);
}

SessionStatus Session::GetStatus() const {
    return Impl::RequireSession(impl_).status_;
}

void Session::ConfigureRobotFrame(const RobotFrameConfig& config) {
    auto& state = Impl::RequireSession(impl_);
    if (!state.IsImuEnabled())
        throw std::logic_error("Gravity-aligned robot output requires stereo-inertial input");
    if (state.status_.latest_image_timestamp_ns)
        throw std::logic_error("Configure robot frame before accepted images in this reset");
    state.robot_frame_ = std::make_unique<RobotFrame>(config);
}

RobotState Session::GetRobotState() const {
    const auto& state = Impl::RequireSession(impl_);
    RobotState result;
    result.session_id = state.status_.session_id;
    result.local_reset_id = state.status_.local_reset_id;
    result.latest_image_timestamp_ns = state.status_.latest_image_timestamp_ns;
    result.last_fused_pose_timestamp_ns = state.status_.last_fused_pose_timestamp_ns;
    if (state.robot_frame_) {
        result.availability = state.robot_frame_->GetAvailability();
        result.odom_from_base = state.robot_frame_->GetPose();
        result.odom_from_tracking = state.robot_frame_->GetReference();
    }
    return result;
}

void Session::SubmitImu(const InertialSample& sample) {
    auto& state = Impl::RequireSession(impl_);
    if (!state.IsImuEnabled())
        throw std::logic_error("This session does not use an inertial sensor");
    if (sample.timestamp_ns < 0 || !IsFinite(sample.acceleration_m_s2) ||
        !IsFinite(sample.angular_velocity_rad_s) ||
        (!state.imu_.empty() && sample.timestamp_ns <= state.imu_.back().time_ns))
        throw std::invalid_argument("Expected a finite, strictly monotonic inertial sample");
    if (state.imu_.size() >= kMaximumImuSamples)
        throw std::runtime_error("Inertial sample buffer is full");
    state.imu_.push_back({sample.timestamp_ns, ToVector(sample.angular_velocity_rad_s),
        ToVector(sample.acceleration_m_s2)});
    state.status_.last_imu_sample_timestamp_ns = sample.timestamp_ns;
}

bool Session::SubmitIntermediateImage(const InputImage& image) {
    auto& state = Impl::RequireSession(impl_);
    auto& left_stamp = state.camera_stamps_[0];
    if (image.camera_index != 0 || image.timestamp_ns < 0 ||
        (left_stamp && image.timestamp_ns <= *left_stamp))
        throw std::invalid_argument("Expected a new left camera exposure");
    const auto& camera = state.cameras_[0];
    const auto view = ValidateImage(camera, image);
    const auto anchor = state.frontend_->GetLastFrameTime();
    if (!state.estimator_ || anchor < 0 || image.timestamp_ns - anchor > 200'000'000)
        return false;
    const auto result = state.frontend_->TrackIntermediateImage(
        image.timestamp_ns, camera.PrepareImage(ToMonoImage(view)));
    if (result.accepted)
        left_stamp = image.timestamp_ns;
    return result.accepted;
}

std::vector<float> ProjectDepthDisparity(const float* depth, std::size_t float_count,
    std::size_t stride_floats, const CameraIntrinsics& source, const Pose& left_from_depth,
    const StereoProjection& target) {
    const auto valid_camera = [](const CameraIntrinsics& camera) {
        return camera.image.width_px >= 3 && camera.image.height_px >= 3 &&
            IsFinite(camera.focal_length_px) && IsFinite(camera.principal_point_px) &&
            camera.focal_length_px[0] > 0 && camera.focal_length_px[1] > 0;
    };
    if (!depth || !valid_camera(source) || !valid_camera(target.left) ||
        !std::isfinite(target.baseline_m) || target.baseline_m <= 0)
        throw std::invalid_argument("Invalid depth projection calibration");
    const int width = source.image.width_px, height = source.image.height_px;
    if (stride_floats < static_cast<std::size_t>(width) ||
        float_count < static_cast<std::size_t>(width) ||
        stride_floats > (float_count - width) / (height - 1))
        throw std::invalid_argument("Invalid metric depth buffer");
    const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> rotation(
        target.rectified_from_left.data());
    if (!rotation.allFinite() || !rotation.isUnitary(1e-5) ||
        std::abs(rotation.determinant() - 1) > 1e-5)
        throw std::invalid_argument("Invalid rectified camera rotation");
    const auto extrinsic = ToTransform(left_from_depth);
    const Eigen::Matrix3d r = rotation * extrinsic.linear();
    const Eigen::Vector3d t = rotation * extrinsic.translation();
    const double sx = double(width) / target.left.image.width_px;
    const double sy = double(height) / target.left.image.height_px;
    const double fx = target.left.focal_length_px[0] * sx, fy = target.left.focal_length_px[1] * sy;
    const double cx = (target.left.principal_point_px[0] + 0.5) * sx - 0.5;
    const double cy = (target.left.principal_point_px[1] + 0.5) * sy - 0.5;
    std::vector<float> result(static_cast<std::size_t>(width) * height, 0);
    for (int y = 0; y < height; ++y) {
        const double ry = (double(y) - source.principal_point_px[1]) / source.focal_length_px[1];
        for (int x = 0; x < width; ++x) {
            const float z = depth[y * stride_floats + x];
            if (!std::isfinite(z) || z <= 0)
                continue;
            const double rx =
                (double(x) - source.principal_point_px[0]) / source.focal_length_px[0];
            const Eigen::Vector3d point = r * Eigen::Vector3d(rx * z, ry * z, z) + t;
            if (point.z() <= 0)
                continue;
            const double u = fx * point.x() / point.z() + cx, v = fy * point.y() / point.z() + cy;
            if (!(u >= -0.5 && u < width - 0.5 && v >= -0.5 && v < height - 0.5))
                continue;
            const float disparity_px = static_cast<float>(fx * target.baseline_m / point.z());
            auto& pixel = result[static_cast<std::size_t>(std::floor(v + 0.5)) * width +
                int(std::floor(u + 0.5))];
            if (std::isfinite(disparity_px))
                pixel = std::max(pixel, disparity_px);
        }
    }
    return result;
}

StereoProjection Session::GetStereoProjection() const {
    const auto& state = Impl::RequireSession(impl_);
    const auto& rectifier = state.frontend_->rectifier_;
    const auto& camera = rectifier.camera_;
    StereoProjection projection;
    projection.left.image = {state.cameras_[0].size.width, state.cameras_[0].size.height};
    projection.left.focal_length_px = {
        static_cast<float>(camera.fx), static_cast<float>(camera.fy)};
    projection.left.principal_point_px = {
        static_cast<float>(camera.cx), static_cast<float>(camera.cy)};
    projection.baseline_m = camera.baseline_m;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            projection.rectified_from_left[3 * row + col] =
                rectifier.rectified_from_left_(row, col);
    return projection;
}

void Session::SubmitDisparity(const ReadyStereoDisparity& disparity) {
    auto& state = Impl::RequireSession(impl_);
    if (!disparity.pixels) {
        state.pending_disparity_ = {};
        state.pending_disparity_pixels_.clear();
        return;
    }
    const auto left = disparity.left_timestamp_ns, right = disparity.right_timestamp_ns;
    if (left < 0 || right < 0)
        throw std::invalid_argument("Invalid disparity timestamps");
    if ((state.camera_stamps_[0] && left <= *state.camera_stamps_[0]) ||
        (state.camera_stamps_[1] && right <= *state.camera_stamps_[1]) ||
        (state.pending_disparity_.pixels &&
            (left < state.pending_disparity_.left_timestamp_ns ||
                right < state.pending_disparity_.right_timestamp_ns)))
        return;
    const auto width = disparity.extent.width_px, height = disparity.extent.height_px;
    if (width < 3 || height < 3 ||
        static_cast<std::uint64_t>(width) * height != disparity.pixel_count)
        throw std::invalid_argument("Invalid packed disparity extent");
    state.pending_disparity_pixels_.assign(
        disparity.pixels, disparity.pixels + disparity.pixel_count);
    state.pending_disparity_ = disparity;
    state.pending_disparity_.pixels = state.pending_disparity_pixels_.data();
}

TrackingResult Session::Process(
    const std::vector<InputImage>& images, const std::vector<InputImage>& masks) {
    return Process(images, masks, Impl::RequireSession(impl_).pending_disparity_);
}

TrackingResult Session::Process(const std::vector<InputImage>& images,
    const std::vector<InputImage>& masks, const ReadyStereoDisparity& disparity) {
    auto& state = Impl::RequireSession(impl_);
    if (!masks.empty())
        throw std::invalid_argument("Input masks are unsupported by this library");
    const auto pair = GetStereoImages(state.cameras_, images);
    const auto timestamp = pair[0].image->timestamp_ns;
    cv::Mat ready_disparity;
    if (disparity.pixels && disparity.left_timestamp_ns == timestamp &&
        disparity.right_timestamp_ns == pair[1].image->timestamp_ns) {
        const int width = disparity.extent.width_px, height = disparity.extent.height_px;
        if (width < 3 || height < 3 ||
            static_cast<std::uint64_t>(width) * height != disparity.pixel_count)
            throw std::invalid_argument("Invalid packed disparity extent");
        ready_disparity = cv::Mat(height, width, CV_32FC1, const_cast<float*>(disparity.pixels));
    }
    for (std::size_t i = 0; i < pair.size(); ++i)
        if (state.camera_stamps_[i] && pair[i].image->timestamp_ns <= *state.camera_stamps_[i])
            throw std::invalid_argument("Non-monotonic camera timestamp");
    for (std::size_t i = 0; i < pair.size(); ++i)
        state.camera_stamps_[i] = pair[i].image->timestamp_ns;
    // The backing storage remains valid through this call, including exceptions.
    if (state.pending_disparity_.pixels &&
        (timestamp >= state.pending_disparity_.left_timestamp_ns ||
            pair[1].image->timestamp_ns >= state.pending_disparity_.right_timestamp_ns))
        state.pending_disparity_ = {};

    // Clear current validity before any accepted-frame work can fail or throw.
    // Invalid input above leaves the previous accepted observation unchanged.
    // Only consecutive coverage failures immediately following a coverage
    // reset can reuse the empty session. A valid interval ends this streak.
    const bool coverage_reset_pending = state.loss_anchor_ && !state.previous_endpoint_ &&
        !state.initialization_complete_ && !state.status_.last_visual_pose_timestamp_ns &&
        state.status_.local_reason == LocalTrackingReason::kMissingInertialCoverage;
    state.status_.latest_image_timestamp_ns = timestamp;
    state.current_image_ns_.store(timestamp);
    state.latest_tracking_from_rig_.reset();
    state.status_.local_tracking = LocalTrackingStatus::kUnavailable;
    state.status_.local_reason = LocalTrackingReason::kProcessingFailed;
    if (state.robot_frame_)
        state.robot_frame_->ClearCurrent();
    TrackingResult output;
    output.image_pose.timestamp_ns = timestamp;
    state.observations_.clear();
    state.pose_input_observations_.clear();
    vio::OnlineFrame frame;
    frame.time_ns = timestamp;
    if (state.bootstrap_backup_) {
        if (auto finished = state.initialization_worker_->Take()) {
            if (finished->error) {
                state.estimator_ = std::move(state.bootstrap_backup_);
                state.previous_endpoint_ = std::move(state.bootstrap_endpoint_);
                try {
                    std::rethrow_exception(finished->error);
                } catch (const vio::EstimationFailure&) {
                    // Retry with the retained healthy history and this image's own event.
                }
            } else {
                state.estimator_ = std::move(finished->estimator);
                state.bootstrap_backup_.reset();
                state.bootstrap_endpoint_.reset();
                state.initialization_complete_ = true;
                ++state.world_epoch_;
                state.status_.world_epoch = state.world_epoch_;
                state.frontend_->SetEstimatorState(true, state.estimator_->GetMapTrackIds());
            }
        }
    }
    const bool initialization_pending = state.bootstrap_backup_ != nullptr;
    vio::ImuSample endpoint;
    // Hold the last exported pose (rotated by the gyro) while no visual update
    // exists. Used where the session would otherwise return an empty pose
    // (LOST): the estimator is not initialized, so there is no inertial state
    // to bridge from, but the pose stream can still continue.
    auto emit_fallback_pose = [&]() -> bool {
        if (!state.last_output_pose_)
            return false;
        auto predicted = *state.last_output_pose_;
        Eigen::Quaterniond rotation;
        if (state.ComputeGyroRotation(predicted.time_ns, timestamp, rotation))
            predicted.orientation = (predicted.orientation * rotation).normalized();
        predicted.time_ns = timestamp;
        output.image_pose.tracking_from_body = ExportPose(predicted, state.native_body_from_rig_);
        output.visual_only_fallback = true;
        state.status_.local_tracking = LocalTrackingStatus::kVisualOnly;
        // The held pose does not renew the loss timer: the timeout reset is
        // what rebuilds a frontend that stopped tracking, so the fallback is
        // bounded to the bridge window and then lets the normal reset happen.
        state.last_output_pose_ = predicted;
        return true;
    };
    auto fail_frame = [&](LocalTrackingReason reason) {
        state.status_.local_reason = reason;
        // Record the loss in the bounded bridge: a visual frame restarts the
        // recovery streak, an uncovered or expired frame ends all bridging.
        vio::ObserveTrackingHealth(state.tracking_health_, state.tracking_health_options_,
            timestamp, false, !frame.imu_from_previous.empty());
        if (!state.IsImuEnabled())
            return;
        if (!state.loss_anchor_)
            state.loss_anchor_ = state.status_.last_visual_pose_timestamp_ns.value_or(timestamp);
        // An IMU gap invalidates the integration interval. With continuous IMU
        // coverage, try forced stereo keyframes before discarding the world frame.
        const bool deadline_passed = timestamp - *state.loss_anchor_ > MaximumInertialOnlyNs();
        if (reason != LocalTrackingReason::kMissingInertialCoverage &&
            RecoverBeforeResetEnabled() && (deadline_passed || state.recovery_deadline_)) {
            if (!state.recovery_start_)
                state.recovery_start_ = *state.loss_anchor_;
            const bool within_budget = timestamp - *state.recovery_start_ < kMaximumRecoveryNs;
            const bool attempts_left = state.recovery_attempts_ < kMaximumRecoveryAttempts;
            if (within_budget && attempts_left) {
                // One forced keyframe per elapsed bridge window: the keyframe it
                // schedules needs the following frames to actually run, and the
                // support it restores is only visible on them.
                if (!state.recovery_deadline_ || timestamp >= *state.recovery_deadline_) {
                    ++state.recovery_attempts_;
                    state.recovery_deadline_ = timestamp + MaximumInertialOnlyNs();
                    state.force_keyframe_pending_ = true;
                    static std::atomic<int> recovery_reports{80};
                    if (recovery_reports.fetch_sub(1, std::memory_order_relaxed) > 0)
                        std::fprintf(stderr,
                            "VIO_SDK_RECOVER ts=%lld reason=%s attempt=%d epoch=%u "
                            "since_loss_ms=%.1f\n",
                            static_cast<long long>(timestamp), TrackingReasonName(reason),
                            state.recovery_attempts_, state.world_epoch_,
                            static_cast<double>(timestamp - *state.loss_anchor_) / 1e6);
                }
                emit_fallback_pose();
                state.status_.local_reason = reason;
                return;
            }
        }
        if (reason == LocalTrackingReason::kMissingInertialCoverage || deadline_passed) {
            // Export a held pose while the current IMU interval is still available.
            // Reset clears the old world frame, including its prediction history.
            const bool hold_pose = reason != LocalTrackingReason::kMissingInertialCoverage;
            if (hold_pose)
                emit_fallback_pose();
            // The world frame is re-anchored at the origin by the rebuild, so every
            // such reset is a discontinuity in the published trajectory. Say why.
            static std::atomic<int> reset_reports{80};
            if (reset_reports.fetch_sub(1, std::memory_order_relaxed) > 0)
                std::fprintf(stderr,
                    "VIO_SDK_RESET ts=%lld source=tracking_health reason=%s epoch=%u "
                    "since_loss_ms=%.1f\n",
                    static_cast<long long>(timestamp), TrackingReasonName(reason),
                    state.world_epoch_,
                    state.loss_anchor_ ? static_cast<double>(timestamp - *state.loss_anchor_) / 1e6
                                        : -1.0);
            // Keep already queued real samples for exposures after the reset.
            auto queued = std::move(state.imu_);
            const auto stamps = state.camera_stamps_;
            Reset();
            const auto next = std::lower_bound(queued.begin(), queued.end(), timestamp,
                [](const auto& sample, auto time) { return sample.time_ns < time; });
            state.imu_.assign(next == queued.begin() ? next : std::prev(next), queued.end());
            if (!state.imu_.empty())
                state.status_.last_imu_sample_timestamp_ns = state.imu_.back().time_ns;
            state.camera_stamps_ = stamps;
            state.status_.latest_image_timestamp_ns = timestamp;
            state.current_image_ns_.store(timestamp);
            state.status_.local_tracking =
                hold_pose ? LocalTrackingStatus::kVisualOnly : LocalTrackingStatus::kUnavailable;
            state.status_.local_reason = reason;
            return;
        }
        if (!state.initialization_complete_) {
            if (state.bootstrap_backup_) {
                state.initialization_worker_->Reset(++state.worker_epoch_);
                state.estimator_ = std::move(state.bootstrap_backup_);
                state.bootstrap_endpoint_.reset();
            }
            state.estimator_->ResetInitializationTimeline();
            state.previous_endpoint_.reset();
            // VO - IMU INIT normally publishes the frontend's visual pose; a
            // failed frame keeps the last one alive instead of reporting LOST.
            emit_fallback_pose();
            return;
        }
        if (reason != LocalTrackingReason::kVisualTrackingFailed &&
            reason != LocalTrackingReason::kInertialEstimationFailed)
            return;
        const auto& anchor = state.estimator_->GetLatestVisualState();
        const auto& samples = frame.imu_from_previous;
        // The bridge timer already bounds the time since the last visual pose
        // (VO fallbacks restart it). The estimator's last accepted state may be
        // older than that because a VO fallback never updates it, so allow one
        // extra bridge window of inertial propagation from that state instead
        // of dropping the frame (LOST) the moment the two clocks disagree.
        if (samples.empty() || samples.front().time_ns != state.estimator_->GetLastFrameTime() ||
            timestamp - samples.front().time_ns > 2 * MaximumInertialOnlyNs()) {
            emit_fallback_pose();
            return;
        }
        const auto delta = vio::IntegrateImuNominal(
            samples, anchor.gyro_bias, anchor.accel_bias, state.online_.max_imu_gap_ns);
        const double dt = delta.duration_s;
        const auto gravity = state.estimator_->GetGravity();
        vio::PoseSample predicted{timestamp,
            anchor.position + anchor.velocity * dt + 0.5 * gravity * dt * dt +
                anchor.world_from_body * delta.position,
            (anchor.world_from_body * delta.rotation).normalized()};
        output.image_pose.tracking_from_body = ExportPose(predicted, state.native_body_from_rig_);
        output.imu = InertialState{
            ExportVector(anchor.velocity + gravity * dt + anchor.world_from_body * delta.velocity),
            {ExportVector(anchor.gyro_bias), ExportVector(anchor.accel_bias)}};
        const Eigen::Quaterniond world_from_rig =
            predicted.orientation * Eigen::Quaterniond(state.native_body_from_rig_.rotation());
        output.gravity = ExportVector(world_from_rig.conjugate() * gravity);
        state.status_.local_tracking = LocalTrackingStatus::kInertialOnly;
        state.last_output_pose_ = predicted;
    };
    if (coverage_reset_pending) {
        // This anchor only marks a reset with no subsequent observation. It
        // must not enter the inertial-only timeout path on the next image.
        state.loss_anchor_.reset();
    }
    if (state.loss_anchor_ && timestamp - *state.loss_anchor_ > MaximumInertialOnlyNs() &&
        !(state.force_keyframe_pending_ && RecoverBeforeResetEnabled())) {
        // Pending recovery keyframes must reach the frontend even after the deadline.
        fail_frame(LocalTrackingReason::kTrackingTimeout);
        return output;
    }
    if (state.IsImuEnabled() &&
        !state.PrepareImuInterval(
            state.previous_endpoint_, timestamp, endpoint, frame.imu_from_previous)) {
        if (coverage_reset_pending) {
            // Match reset's queue pruning without rebuilding the empty session.
            const auto next = std::lower_bound(state.imu_.begin(), state.imu_.end(), timestamp,
                [](const auto& sample, auto time) { return sample.time_ns < time; });
            if (next != state.imu_.begin())
                state.imu_.erase(state.imu_.begin(), std::prev(next));
            state.status_.local_reason = LocalTrackingReason::kMissingInertialCoverage;
            state.loss_anchor_ = timestamp;
            return output;
        }
        // A single late tail need not discard a healthy visual anchor. Do not
        // advance either timeline or emit a pose. The next image must pass
        // PrepareImuInterval from the original endpoint, including every gap check.
        static const bool kDeferTail = [] {
            const char* value = std::getenv("VIO_DEFER_IMU_TAIL");
            return value && value[0] == '1' && value[1] == '\0';
        }();
        if (kDeferTail && state.initialization_complete_ && !initialization_pending &&
            !state.loss_anchor_ && state.previous_endpoint_ && !state.imu_.empty() &&
            state.status_.last_fused_pose_timestamp_ns == state.previous_endpoint_->time_ns &&
            state.estimator_->GetLastFrameTime() == state.previous_endpoint_->time_ns &&
            state.imu_.back().time_ns > state.previous_endpoint_->time_ns &&
            timestamp - state.previous_endpoint_->time_ns <= state.online_.max_imu_gap_ns &&
            timestamp - state.imu_.back().time_ns > state.imu_tail_limit_ns_) {
            state.loss_anchor_ = state.previous_endpoint_->time_ns;
            state.status_.local_reason = LocalTrackingReason::kMissingInertialCoverage;
            vio::ObserveTrackingHealth(
                state.tracking_health_, state.tracking_health_options_, timestamp, false, false);
            return output;
        }
        if (kDeferTail) {
            const auto reset_id = state.status_.local_reset_id;
            fail_frame(LocalTrackingReason::kMissingInertialCoverage);
            if (state.status_.local_reset_id != reset_id)
                state.loss_anchor_ = timestamp;
        } else {
            fail_frame(LocalTrackingReason::kMissingInertialCoverage);
        }
        return output;
    }

    const auto started = std::chrono::steady_clock::now();
    const bool cpu_profile = IsCpuProfileEnabled();
    const std::int64_t cpu_started = cpu_profile ? GetProcessCpuNs() : 0;
    const auto raw_left = ToMonoImage(pair[0]);
    const auto raw_right = ToMonoImage(pair[1]);
    const auto left = state.cameras_[0].PrepareImage(raw_left);
    const auto right = state.cameras_[1].PrepareImage(raw_right);
    const auto frontend_started = std::chrono::steady_clock::now();
    const std::int64_t cpu_frontend_start = cpu_profile ? GetProcessCpuNs() : 0;
    vio::StereoFrontendResult visual;
    // Detached stereo stage for a keyframe decided on this frame, finished on
    // the worker so the tracking thread does not pay detection + stereo here.
    std::unique_ptr<vio::StereoKeyframePreparation> preparation;
    const vio::MotionEstimate* seed = nullptr;
#ifdef SPACEMIT_VSLAM_PREDICTED_LK
    vio::MotionEstimate prediction;
    bool rotation_only_prediction = false;
    const auto& interval = frame.imu_from_previous;
    const auto frontend_time = state.frontend_->GetLastFrameTime();
    const auto estimator_time = state.estimator_ ? state.estimator_->GetLastFrameTime() : -1;
    Eigen::Matrix3d rotation;
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    // Use adjacent-image gyro motion if the estimator is behind, and full IMU
    // motion only when both frontend and estimator share the same start time.
    if (state.estimator_ && !initialization_pending && frontend_time >= estimator_time &&
        frontend_time >= 0 && timestamp > frontend_time && !interval.empty() &&
        interval.back().time_ns == timestamp) {
        try {
            const auto prediction_interval = interval.front().time_ns == frontend_time
                ? interval
                : vio::ExtractImuInterval(
                    interval, frontend_time, timestamp, state.online_.max_imu_gap_ns);
            bool available = false;
            if (frontend_time == estimator_time)
                available = state.estimator_->PredictBodyMotion(
                    timestamp, prediction_interval, &rotation, &translation);
            else {
                available = state.estimator_->PredictBodyRotation(
                    frontend_time, timestamp, prediction_interval, &rotation);
                rotation_only_prediction = available;
            }
            if (available) {
                const Eigen::Matrix3d body_from_rectified =
                    state.raw_left_.body_from_camera.toRotationMatrix() *
                    state.frontend_->rectifier_.rectified_from_left_.transpose();
                const auto& lever = state.raw_left_.camera_origin_in_body;
                prediction.rotation =
                    body_from_rectified.transpose() * rotation * body_from_rectified;
                prediction.translation =
                    body_from_rectified.transpose() * (rotation * lever + translation - lever);
                seed = &prediction;
            }
        } catch (const std::runtime_error&) {
            // Missing or discontinuous IMU coverage preserves the no-seed path.
        }
    }
#endif
    // An accepted keyframe is the only thing that closes the estimator's pending
    // IMU interval, and the frontend schedule only guarantees one every
    // max_interval_ms (3 s) against a 5 s hard budget. One dropped asynchronous
    // candidate would otherwise let the span run past the budget and expire the
    // whole epoch, so ask the frontend for a keyframe once the margin is spent
    // and hand it to the estimator synchronously.
    const bool keyframe_overdue = state.estimator_ && state.initialization_complete_ &&
        vio::KeyframeIntervalOverdue(state.estimator_->PendingKeyframeIntervalNs(),
            state.online_.max_pending_keyframe_interval_ns);
    // The recovery keyframe closes the whole bridge gap in one IMU
    // interval and brings a fresh landmark set. It must reach the estimator
    // synchronously: the detached candidate path would defer it to a worker
    // snapshot and solve this frame as an ordinary transient update instead.
    bool recovery_keyframe = false;
    try {
        // A detached stereo task that no pending candidate owns any more must
        // not keep the frontend's preparation slot: PrepareFrame refuses to run
        // while one is pending. Idempotent and cheap.
        if (!state.pending_keyframe_ && !preparation)
            state.frontend_->CancelPreparation();
        const bool bootstrap_handoff =
            state.async_keyframes_ && state.initialization_complete_ && !state.handoff_map_ready_;
        // A bridge that just recovered sees stale geometry; force one real
        // stereo keyframe before the estimator resumes on it.
        const bool forced_pending = std::exchange(state.force_keyframe_pending_, false);
        const bool force_keyframe = bootstrap_handoff || forced_pending || keyframe_overdue;
        recovery_keyframe =
            forced_pending && RecoverBeforeResetEnabled() && state.loss_anchor_.has_value();
        const bool export_inputs =
            state.options_.export_pose_inputs || state.options_.export_quality;
        // Only the plain keyframe point frontend can detach its stereo stage, and
        // only while no other candidate or preparation owns the slot. The fast
        // path keeps the streaming inputs (pose inputs and LAS2 depth) on the
        // synchronous frontend, which is the one that supports them.
        const bool prepare_stereo = state.async_keyframes_ && state.initialization_complete_ &&
            state.handoff_map_ready_ && !state.pending_keyframe_ && !export_inputs &&
            ready_disparity.empty() && !force_keyframe;
        if (prepare_stereo) {
            auto started = state.frontend_->PrepareFrame(timestamp, left, right, seed, false);
            visual = std::move(started.tracking);
            state.frontend_ = std::move(started.frontend);
            preparation = std::move(started.preparation);
        } else
            visual = state.frontend_->Process(timestamp, left, right, seed, force_keyframe,
                state.pending_keyframe_.has_value(), export_inputs, ready_disparity);
    } catch (const vio::TrackingFailure& error) {
        const char* profile = std::getenv("SPACEMIT_VSLAM_PROFILE");
        if (profile && std::string_view(profile) == "1")
            std::fprintf(stderr,
                "VIO_FRONTEND_FAIL ts=%lld kind=exception frontend_ms=%.3f seed=%d what=%s\n",
                static_cast<long long>(timestamp), GetElapsedMs(frontend_started),
                static_cast<int>(seed != nullptr), error.what());
        fail_frame(LocalTrackingReason::kVisualTrackingFailed);
        return output;
    }
    if (visual.prediction_fallback_used && state.IsImuEnabled()) {
        const char* profile = std::getenv("SPACEMIT_VSLAM_PROFILE");
        if (profile && std::string_view(profile) == "1")
            std::fprintf(stderr,
                "VIO_FRONTEND_FAIL ts=%lld kind=prediction_fallback frontend_ms=%.3f "
                "temporal_ms=%.3f motion_ms=%.3f stereo_ms=%.3f tracks=%zu inliers=%zu\n",
                static_cast<long long>(timestamp), GetElapsedMs(frontend_started),
                visual.temporal_ms, visual.motion_ms, visual.stereo_ms, visual.tracks.size(),
                visual.motion_inliers);
        fail_frame(LocalTrackingReason::kVisualTrackingFailed);
        return output;
    }
    const double frontend_ms = GetElapsedMs(frontend_started);
    const std::int64_t cpu_after_frontend = cpu_profile ? GetProcessCpuNs() : 0;
    // Field telemetry: upstream sees only "the frame could not support the map". Print the
    // frontend's own accounting so a loss can be attributed to detection, the mono LK, the
    // stereo sweep or the vertical gate instead of being guessed at.
    {
        // Periodic rather than a fixed burst: the interesting state is minutes into a run.
        // The cadence counters separate "no keyframe was selected" from "keyframes arrive
        // but are lost downstream".
        const std::uint64_t frame_index = state.frontend_frame_++;
        if (visual.keyframe) {
            ++state.keyframe_count_;
            state.last_keyframe_at_ = frame_index;
        }
        if (frame_index % 300 == 0)
            std::fprintf(stderr, "VIO_SDK_KF frame=%llu total=%llu gap=%llu kf=%d(%s)\n",
                static_cast<unsigned long long>(frame_index),
                static_cast<unsigned long long>(state.keyframe_count_),
                static_cast<unsigned long long>(frame_index - state.last_keyframe_at_),
                static_cast<int>(visual.keyframe), visual.keyframe_reason.c_str());
        if (frame_index % 300 == 0) {
            const auto& c = state.async_keyframe_counters_;
            std::fprintf(stderr,
                "VIO_SDK_ASYNC submitted=%llu prepared=%llu completed=%llu adopted=%llu pending=%d "
                "overdue=%llu "
                "rej_error=%llu rej_epoch=%llu rej_stamp=%llu rej_last=%llu rej_result=%llu "
                "rej_prepare=%llu rej_threw=%llu rej_trial=%llu rej_bridge=%llu\n",
                static_cast<unsigned long long>(c.submitted),
                static_cast<unsigned long long>(c.prepared),
                static_cast<unsigned long long>(c.completed),
                static_cast<unsigned long long>(c.adopted),
                state.pending_keyframe_.has_value() ? 1 : 0,
                static_cast<unsigned long long>(state.overdue_keyframe_recoveries_),
                static_cast<unsigned long long>(c.reject_error),
                static_cast<unsigned long long>(c.reject_epoch),
                static_cast<unsigned long long>(c.reject_stamp),
                static_cast<unsigned long long>(c.reject_last_frame),
                static_cast<unsigned long long>(c.reject_result),
                static_cast<unsigned long long>(c.reject_prepare),
                static_cast<unsigned long long>(c.reject_trial_threw),
                static_cast<unsigned long long>(c.reject_trial),
                static_cast<unsigned long long>(c.reject_bridge));
        }
        static std::atomic<int> keyframe_reason_reports{200};
        if (visual.keyframe && keyframe_reason_reports.fetch_sub(1, std::memory_order_relaxed) > 0)
            std::fprintf(stderr, "VIO_SDK_KF1 ts=%lld reason=%s tracks=%zu\n",
                static_cast<long long>(timestamp), visual.keyframe_reason.c_str(),
                visual.tracks.size());
        if (frame_index % 300 == 0)
            std::fprintf(stderr,
                "VIO_SDK_FRONTEND lk=%d/%d pred=%d retries=%zu recovered=%zu "
                "stereo_lk=%zu vert_rej=%zu dy=%.2f patch=%zu seed=%zu "
                "motion=%zu/%zu tracks=%zu retained=%zu pose_in=%zu kf=%d(%s) ms=%.1f\n",
                visual.lk_window, visual.lk_levels, static_cast<int>(visual.predicted_lk),
                visual.prediction_retries, visual.prediction_recovered, visual.stereo_lk_matches,
                visual.stereo_vertical_rejects, visual.stereo_median_abs_dy,
                visual.stereo_patch_matches, visual.stereo_seed_matches,
                visual.motion_correspondences, visual.motion_inliers, visual.tracks.size(),
                visual.retained_map_tracks.size(), visual.pose_inputs.size(),
                static_cast<int>(visual.keyframe), visual.keyframe_reason.c_str(), frontend_ms);
    }
    // Opt-in per-stage breakdown for field profiling; the default build stays silent.
    static const bool kProfileStages = [] {
        const char* value = std::getenv("SPACEMIT_VSLAM_PROFILE");
        return value != nullptr && std::string_view(value) == "1";
    }();
    if (kProfileStages)
        std::fprintf(stderr,
            "VIO_PROF ts=%lld kf=%d frontend=%.2f rect=%.2f pyr=%.2f det=%.2f stereo=%.2f "
            "patch=%.2f tri=%.2f temporal=%.2f tracks=%zu seeds=%zu "
            "stereo_dy=%.2f stereo_vrej=%zu/%zu sparse=%d prepare=%.2f\n",
            static_cast<long long>(timestamp), visual.keyframe ? 1 : 0, frontend_ms,
            visual.rectify_ms, visual.pyramid_ms, visual.detection_ms, visual.stereo_ms,
            visual.patch_ms, visual.triangulation_ms, visual.temporal_ms, visual.tracks.size(),
            visual.pose_inputs.size(), visual.stereo_median_abs_dy, visual.stereo_vertical_rejects,
            visual.stereo_lk_matches, static_cast<int>(state.calibration_.sparse_fisheye),
            std::chrono::duration<double, std::milli>(frontend_started - started).count());
    frame.keyframe = visual.keyframe;
    frame.visual_body_pose = vio::CameraPoseToBody(visual.raw_left_pose, state.raw_left_);
    state.CollectFeatures(visual, output);
    if (output.diagnostics.available)
        output.diagnostics.metrics.push_back(
            {"tracking.frontend.stereo_seed_ready", ready_disparity.empty() ? 0.0 : 1.0});
    frame.tracks = std::move(visual.tracks);
    frame.lines = std::move(visual.lines);
    if (frame.tracks.size() < 12) {
        static std::atomic<int> low_reports{40};
        if (low_reports.fetch_sub(1, std::memory_order_relaxed) > 0)
            std::fprintf(stderr,
                "VIO_LOW_TRACKS ts=%lld tracks=%zu retained=%zu keyframe=%d reason=%s\n",
                static_cast<long long>(timestamp), frame.tracks.size(),
                visual.retained_map_tracks.size(), static_cast<int>(visual.keyframe),
                visual.keyframe_reason.c_str());
    }

    auto pose = frame.visual_body_pose;
    // The tail reports a generic inertial failure when no estimate matches this image.
    // Keep the estimator's own verdict so "still collecting" is distinguishable from
    // "returned a stale state".
    bool estimator_had_state = false;
    std::string estimator_diagnostic = "no_estimator";
    Eigen::Vector3d gravity_world = Eigen::Vector3d::Zero();
    double estimator_ms = 0.0, optimization_ms = 0.0, marginalization_ms = 0.0;
    double estimator_cpu_ms = 0.0;
    if (initialization_pending && output.diagnostics.available)
        output.diagnostics.metrics.push_back({"tracking.estimator.initialization_pending", 1.0});
    bool keyframe_submitted = false, keyframe_adopted = false;
    auto record_keyframe_metrics = [&] {
        if (output.diagnostics.available) {
            auto& metrics = output.diagnostics.metrics;
            metrics.push_back(
                {"tracking.estimator.async_keyframe_enabled", state.async_keyframes_ ? 1.0 : 0.0});
            metrics.push_back(
                {"tracking.estimator.async_keyframe_submitted", keyframe_submitted ? 1.0 : 0.0});
            metrics.push_back(
                {"tracking.estimator.async_keyframe_adopted", keyframe_adopted ? 1.0 : 0.0});
        }
    };
    if (state.estimator_ && !initialization_pending) {
        vio::OnlineResult result;
        try {
            const auto estimator_started = std::chrono::steady_clock::now();
            const std::int64_t cpu_estimator_start = cpu_profile ? GetProcessCpuNs() : 0;
            if (state.async_bootstrap_ && !state.initialization_complete_) {
                auto prepared = std::make_shared<vio::OnlineEstimator>(*state.estimator_);
                result = prepared->PrepareInitialization(frame);
                if (result.initialization_prepared) {
                    state.initialization_worker_->Submit(
                        state.worker_epoch_, [prepared, timestamp] {
                            vio::InitializationCompletion completion;
                            completion.timestamp_ns = timestamp;
                            completion.result = std::make_unique<vio::OnlineResult>(
                                prepared->FinishInitialization());
                            completion.estimator =
                                std::make_unique<vio::OnlineEstimator>(std::move(*prepared));
                            return completion;
                        });
                    state.bootstrap_backup_ = std::move(state.estimator_);
                    state.bootstrap_endpoint_ = state.previous_endpoint_;
                    state.previous_endpoint_ = endpoint;
                    // Keep the older IMU history until the solve succeeds.
                } else {
                    *state.estimator_ = std::move(*prepared);
                    state.TrimImu(std::move(endpoint));
                }
            } else {
                // The bootstrap window can retire landmarks still used by the frontend.
                // Seed a common stereo map at the first post-bootstrap image before
                // asking the live estimator to solve against a fixed map.
                const bool seed_handoff = state.async_keyframes_ &&
                    state.initialization_complete_ && !state.handoff_map_ready_;
                if (keyframe_overdue || recovery_keyframe) {
                    // This frame was forced into a keyframe. A candidate still in
                    // flight belongs to the old interval and must not be adopted
                    // after it: release its epoch before solving synchronously.
                    if (state.pending_keyframe_) {
                        state.pending_keyframe_.reset();
                        state.initialization_worker_->Reset(++state.worker_epoch_);
                        state.frontend_->CancelPreparation();
                    }
                    if (keyframe_overdue)
                        ++state.overdue_keyframe_recoveries_;
                    result = state.estimator_->Process(frame);
                } else
                    result = state.async_keyframes_ && state.handoff_map_ready_
                        ? state.ProcessAsyncKeyframe(frame, visual, endpoint, left, right,
                            output, keyframe_submitted, keyframe_adopted, preparation)
                        : state.estimator_->Process(frame);
                if (seed_handoff && result.initialized && frame.keyframe &&
                    result.full_window_optimization && !result.estimates.empty() &&
                    result.estimates.back().time_ns == timestamp)
                    state.handoff_map_ready_ = true;
                state.initialization_complete_ = result.initialized;
                if (result.initialized_now) {
                    ++state.world_epoch_;
                    state.status_.world_epoch = state.world_epoch_;
                }
                state.TrimImu(std::move(endpoint));
            }
            estimator_ms = GetElapsedMs(estimator_started);
            if (cpu_profile)
                estimator_cpu_ms =
                    static_cast<double>(GetProcessCpuNs() - cpu_estimator_start) / 1e6;
            optimization_ms = result.optimization_ms;
            marginalization_ms = result.marginalization_ms;
            estimator_had_state = result.initialized;
            estimator_diagnostic = result.diagnostic;
        } catch (const vio::EstimationFailure& failure) {
            // Every inertial failure is collapsed into one status reason, so the field
            // cannot tell an under-excited initialization from a stalled window solve.
            // Surface the thrown message for a bounded number of frames.
            static std::atomic<int> reported{80};
            if (reported.fetch_sub(1, std::memory_order_relaxed) > 0)
                std::fprintf(stderr, "VIO_SDK_FAIL what=%s\n", failure.what());
            // VO fallback: the estimator refused this frame's update, but the
            // frontend still produced a visual-only pose from its tracked map
            // points. Publish that pose instead of dropping the frame or
            // bridging on IMU alone, and keep the health timer from expiring.
            // Do not force a keyframe here: one forced keyframe succeeds and
            // the next ordinary frame fails the same way, which flips the mode
            // VO -> VIO -> VO every frame. Let the frontend's own keyframe
            // schedule restore map support and stay steadily in VO until then.
            // The visual-only pose belongs to the frontend's own frame chain.
            // Map it into the estimator's world frame with the transform
            // captured at the last accepted fused estimate so the switch
            // between the two sources does not jump.
            const auto fallback_pose = state.visual_to_world_
                ? vio::AlignVisualFallbackPose(frame.visual_body_pose, *state.visual_to_world_)
                : frame.visual_body_pose;
            output.image_pose.tracking_from_body =
                ExportPose(fallback_pose, state.native_body_from_rig_);
            state.last_output_pose_ = fallback_pose;
            output.visual_only_fallback = true;
            state.status_.local_tracking = LocalTrackingStatus::kVisualOnly;
            state.status_.local_reason = LocalTrackingReason::kInertialEstimationFailed;
            state.loss_anchor_.reset();
            vio::ObserveTrackingHealth(
                state.tracking_health_, state.tracking_health_options_, timestamp, true, true);
            state.status_.last_visual_pose_timestamp_ns = timestamp;
            static std::atomic<int> fallback_reports{80};
            if (fallback_reports.fetch_sub(1, std::memory_order_relaxed) > 0)
                std::fprintf(stderr, "VIO_SDK_VO_FALLBACK ts=%lld what=%s\n",
                    static_cast<long long>(timestamp), failure.what());
            record_keyframe_metrics();
            // Without accepted updates, the pending IMU interval keeps growing.
            // Export this VO pose before rebuilding a stalled estimator.
            if (!state.vo_fallback_since_)
                state.vo_fallback_since_ = timestamp;
            if (vio::RebuildAfterEstimatorRejection(
                    failure.what(), *state.vo_fallback_since_, timestamp)) {
                static std::atomic<int> reset_reports{80};
                if (reset_reports.fetch_sub(1, std::memory_order_relaxed) > 0)
                    std::fprintf(stderr,
                        "VIO_SDK_RESET ts=%lld source=estimator_rejection what=%s "
                        "epoch=%u fallback_ms=%.1f\n",
                        static_cast<long long>(timestamp), failure.what(), state.world_epoch_,
                        static_cast<double>(timestamp - *state.vo_fallback_since_) / 1e6);
                // Keep already queued real samples for exposures after the reset.
                auto queued = std::move(state.imu_);
                const auto stamps = state.camera_stamps_;
                Reset();
                const auto next = std::lower_bound(queued.begin(), queued.end(), timestamp,
                    [](const auto& sample, auto time) { return sample.time_ns < time; });
                state.imu_.assign(next == queued.begin() ? next : std::prev(next), queued.end());
                if (!state.imu_.empty())
                    state.status_.last_imu_sample_timestamp_ns = state.imu_.back().time_ns;
                state.camera_stamps_ = stamps;
                state.status_.latest_image_timestamp_ns = timestamp;
                state.status_.last_visual_pose_timestamp_ns = timestamp;
                state.current_image_ns_.store(timestamp);
                state.status_.local_tracking = LocalTrackingStatus::kVisualOnly;
                state.status_.local_reason = LocalTrackingReason::kInertialEstimationFailed;
            }
            return output;
        }
        if (state.estimator_)
            state.frontend_->SetEstimatorState(
                result.initialized, state.estimator_->GetMapTrackIds());
        if (!result.initialized && output.diagnostics.available) {
            auto& metrics = output.diagnostics.metrics;
            metrics.push_back({"tracking.estimator.initialization_collecting",
                result.diagnostic == "collecting_initialization" ? 1.0 : 0.0});
            metrics.push_back({"tracking.estimator.initialization_rejected",
                result.diagnostic.rfind("initialization_rejected:", 0) == 0 ? 1.0 : 0.0});
            metrics.push_back({"tracking.estimator.initialization_pending",
                result.initialization_prepared ? 1.0 : 0.0});
        }
        if (!result.initialized) {
            // The field only sees "VO - IMU INIT" forever; the estimator's own diagnostic is
            // the only way to tell collecting from a rejected alignment or a stalled solve.
            static std::atomic<std::uint64_t> init_frame{0};
            if (init_frame.fetch_add(1, std::memory_order_relaxed) % 300 == 0)
                std::fprintf(stderr,
                    "VIO_SDK_INIT diag=%s prepared=%d iter=%d excitation_t=%.3f "
                    "excitation_r=%.3f window_states=%zu estimates=%zu\n",
                    result.diagnostic.empty() ? "-" : result.diagnostic.c_str(),
                    static_cast<int>(result.initialization_prepared),
                    result.optimization.iterations, result.excitation_translation_m,
                    result.excitation_rotation_rad, result.window_states, result.estimates.size());
            state.status_.excitation_translation_m = result.excitation_translation_m;
            state.status_.excitation_rotation_rad = result.excitation_rotation_rad;
        }
        // The same frontend supplies the visual pose during inertial bootstrap.
        if (result.initialized && !result.estimates.empty()) {
            pose = result.estimates.back();
            if (pose.time_ns != timestamp) {
                static std::atomic<int> reported{60};
                if (reported.fetch_sub(1, std::memory_order_relaxed) > 0)
                    std::fprintf(stderr,
                        "VIO_SDK_INVALID kind=stale_inner diag=%s pose_t=%lld image_t=%lld "
                        "delta_ms=%.3f states=%zu estimates=%zu integrated_ns=%lld\n",
                        result.diagnostic.c_str(), static_cast<long long>(pose.time_ns),
                        static_cast<long long>(timestamp),
                        static_cast<double>(pose.time_ns - timestamp) / 1e6, result.window_states,
                        result.estimates.size(),
                        static_cast<long long>(result.integrated_interval_ns));
                record_keyframe_metrics();
                fail_frame(LocalTrackingReason::kInertialEstimationFailed);
                return output;
            }
            output.imu_fusion_active = true;
            const auto& inertial = state.estimator_->GetLatestVisualState();
            // Positive evidence only: join with the returned image pose by timestamp.
            // A current estimate alone does not prove the solver accepted an update.
            if (kProfileStages)
                std::fprintf(stderr,
                    "VIO_SOLVE ts=%lld pose_ts=%lld reset=%llu accepted=%d converged=%d "
                    "window=%d integrated_ns=%lld speed=%.6f bg=%.6f ba=%.6f\n",
                    static_cast<long long>(timestamp), static_cast<long long>(pose.time_ns),
                    static_cast<unsigned long long>(state.status_.local_reset_id),
                    static_cast<int>(result.optimization.accepted_steps),
                    static_cast<int>(result.optimization.converged),
                    static_cast<int>(result.full_window_optimization),
                    static_cast<long long>(result.integrated_interval_ns), inertial.velocity.norm(),
                    inertial.gyro_bias.norm(), inertial.accel_bias.norm());
            output.imu = InertialState{ExportVector(inertial.velocity),
                {ExportVector(inertial.gyro_bias), ExportVector(inertial.accel_bias)}};
            gravity_world = state.estimator_->GetGravity();
            // The exported pose is only as good as the inertial state behind it. Report the
            // estimated velocity, biases and world gravity for a bounded number of frames so a
            // runaway scale can be told apart from a mis-aligned world frame.
            static std::atomic<int> state_reports{120};
            if (state_reports.fetch_sub(1, std::memory_order_relaxed) > 0)
                std::fprintf(stderr,
                    "VIO_SDK_STATE v=(%.3f %.3f %.3f) |v|=%.3f ba=(%.3f %.3f %.3f) "
                    "bg=(%.4f %.4f %.4f) g_world=(%.3f %.3f %.3f) |g|=%.4f "
                    "diverge_ms=%.2f\n",
                    inertial.velocity.x(), inertial.velocity.y(), inertial.velocity.z(),
                    inertial.velocity.norm(), inertial.accel_bias.x(), inertial.accel_bias.y(),
                    inertial.accel_bias.z(), inertial.gyro_bias.x(), inertial.gyro_bias.y(),
                    inertial.gyro_bias.z(), gravity_world.x(), gravity_world.y(), gravity_world.z(),
                    gravity_world.norm(), result.optimization_ms);
            const Eigen::Quaterniond world_from_rig =
                pose.orientation * Eigen::Quaterniond(state.native_body_from_rig_.rotation());
            output.gravity = ExportVector(world_from_rig.conjugate() * gravity_world);
            if (output.diagnostics.available) {
                auto& metrics = output.diagnostics.metrics;
                metrics.push_back({"tracking.estimator.optimization_ms", result.optimization_ms});
                metrics.push_back(
                    {"tracking.estimator.marginalization_ms", result.marginalization_ms});
                metrics.push_back({"tracking.estimator.full_window",
                    result.full_window_optimization ? 1.0 : 0.0});
                metrics.push_back(
                    {"tracking.estimator.initialized_now", result.initialized_now ? 1.0 : 0.0});
                metrics.push_back(
                    {"tracking.estimator.converged", result.optimization.converged ? 1.0 : 0.0});
                metrics.push_back({"tracking.estimator.accepted_steps",
                    static_cast<double>(result.optimization.accepted_steps)});
                if (result.full_window_optimization) {
                    const auto& seed = result.full_window_seed;
                    metrics.push_back({"tracking.estimator.window_position_delta_m",
                        (inertial.position - seed.position).norm()});
                    metrics.push_back({"tracking.estimator.window_rotation_delta_rad",
                        inertial.world_from_body.angularDistance(seed.world_from_body)});
                    metrics.push_back({"tracking.estimator.window_velocity_delta_m_s",
                        (inertial.velocity - seed.velocity).norm()});
                    metrics.push_back({"tracking.estimator.window_gyro_bias_delta_rad_s",
                        (inertial.gyro_bias - seed.gyro_bias).norm()});
                    metrics.push_back({"tracking.estimator.window_accel_bias_delta_m_s2",
                        (inertial.accel_bias - seed.accel_bias).norm()});
                }
            }
        }
    }
    record_keyframe_metrics();
    if (pose.time_ns != timestamp) {
        static std::atomic<int> reported_missing{40};
        static std::atomic<int> reported_stale{40};
        const bool stale = estimator_had_state && pose.time_ns != 0;
        std::atomic<int>& budget = stale ? reported_stale : reported_missing;
        if (budget.fetch_sub(1, std::memory_order_relaxed) > 0)
            std::fprintf(stderr,
                "VIO_SDK_INVALID kind=%s diag=%s pose_t=%lld image_t=%lld "
                "delta_ms=%.3f epoch=%u\n",
                stale ? "stale_state" : "no_state", estimator_diagnostic.c_str(),
                static_cast<long long>(pose.time_ns), static_cast<long long>(timestamp),
                static_cast<double>(pose.time_ns - timestamp) / 1e6, state.world_epoch_);
        fail_frame(LocalTrackingReason::kInertialEstimationFailed);
        return output;
    }
    output.image_pose.tracking_from_body = ExportPose(pose, state.native_body_from_rig_);
    state.latest_tracking_from_rig_ = output.image_pose.tracking_from_body;
    state.last_output_pose_ = pose;
    // A fused estimate and the frontend's visual-only pose describe the same
    // body at the same instant; keep the transform between their frame chains
    // so a later VO fallback starts from this pose instead of jumping to the
    // other source.
    if (estimator_had_state)
        state.visual_to_world_ = vio::VisualToWorldAlignment(pose, frame.visual_body_pose);
    state.vo_fallback_since_.reset();
    state.last_track_stamp_ = timestamp;
    if (output.diagnostics.available) {
        auto& metrics = output.diagnostics.metrics;
        metrics.push_back({"tracking.processing_ms", GetElapsedMs(started)});
        metrics.push_back({"tracking.image_preparation_ms",
            std::chrono::duration<double, std::milli>(frontend_started - started).count()});
        metrics.push_back({"tracking.frontend_ms", frontend_ms});
        metrics.push_back({"tracking.frontend.rectify_ms", visual.rectify_ms});
        metrics.push_back(
            {"tracking.frontend.sparse_fisheye", state.calibration_.sparse_fisheye ? 1.0 : 0.0});
        metrics.push_back({"tracking.frontend.pyramid_ms", visual.pyramid_ms});
        metrics.push_back({"tracking.frontend.temporal_ms", visual.temporal_ms});
        metrics.push_back({"tracking.frontend.motion_ms", visual.motion_ms});
#ifdef SPACEMIT_VSLAM_PREDICTED_LK
        metrics.push_back(
            {"tracking.frontend.rotation_only_prediction", rotation_only_prediction ? 1.0 : 0.0});
#endif
        metrics.push_back({"tracking.frontend.predicted_lk", visual.predicted_lk ? 1.0 : 0.0});
        metrics.push_back(
            {"tracking.frontend.prediction_fallback", visual.prediction_fallback_used ? 1.0 : 0.0});
        metrics.push_back(
            {"tracking.frontend.motion_inliers", static_cast<double>(visual.motion_inliers)});
        metrics.push_back({"tracking.frontend.detection_ms", visual.detection_ms});
        metrics.push_back({"tracking.frontend.stereo_ms", visual.stereo_ms});
        metrics.push_back({"tracking.frontend.patch_ms", visual.patch_ms});
        metrics.push_back({"tracking.frontend.triangulation_ms", visual.triangulation_ms});
        metrics.push_back({"tracking.frontend.line_ms", visual.line_ms});
        metrics.push_back({"tracking.frontend.line_detection_parallel",
            visual.line_detection_parallel ? 1.0 : 0.0});
        if (state.IsImuEnabled() && !initialization_pending)
            metrics.push_back({"tracking.estimator_ms", estimator_ms});
    }

    if (state.mapper_) {
        const auto map_started = std::chrono::steady_clock::now();
        try {
            state.mapper_->Submit(frame, pose, left, gravity_world, &right);
            if (!state.options_.mapping.asynchronous)
                state.mapper_->Drain();
            output.map_pose = ExportPose(state.mapper_->Correct(pose), state.native_body_from_rig_);
        } catch (const std::exception& error) {
            output.map_error = error.what();
        }
        output.map_submit_ms = GetElapsedMs(map_started);
    }
    state.status_.local_tracking = output.imu_fusion_active ? LocalTrackingStatus::kVisualInertial
                                                            : LocalTrackingStatus::kVisualOnly;
    state.status_.local_reason = LocalTrackingReason::kNone;
    state.loss_anchor_.reset();
    state.recovery_attempts_ = 0;
    state.recovery_start_.reset();
    state.recovery_deadline_.reset();
    {
        const auto health = vio::ObserveTrackingHealth(
            state.tracking_health_, state.tracking_health_options_, timestamp, true, true);
        if (health.force_keyframe)
            state.force_keyframe_pending_ = true;
    }
    state.status_.last_visual_pose_timestamp_ns = timestamp;
    if (output.imu_fusion_active)
        state.status_.last_fused_pose_timestamp_ns = timestamp;
    if (state.robot_frame_)
        state.robot_frame_->Observe(output);
    {
        // Periodic estimator state so a slow velocity/position divergence is
        // visible in the field log without a profiling build.
        static std::atomic<std::uint64_t> pose_reports{0};
        if (pose_reports.fetch_add(1, std::memory_order_relaxed) % 300 == 0 && state.estimator_) {
            const auto& latest = state.estimator_->GetLatestVisualState();
            std::fprintf(stderr, "VIO_SDK_POSE ts=%lld p=(%.2f %.2f %.2f) |v|=%.3f\n",
                static_cast<long long>(timestamp), pose.position.x(), pose.position.y(),
                pose.position.z(), latest.velocity.norm());
        }
    }
    if (cpu_profile) {
        static std::uint64_t cpu_frames = 0;
        static double sum_prepare = 0, sum_frontend = 0, sum_estimator = 0, sum_total = 0,
                    sum_wall = 0;
        const double frame_cpu_ms = static_cast<double>(GetProcessCpuNs() - cpu_started) / 1e6;
        sum_prepare += static_cast<double>(cpu_frontend_start - cpu_started) / 1e6;
        sum_frontend += static_cast<double>(cpu_after_frontend - cpu_frontend_start) / 1e6;
        sum_estimator += estimator_cpu_ms;
        sum_total += frame_cpu_ms;
        sum_wall += GetElapsedMs(started);
        if (++cpu_frames % 60 == 0) {
            std::fprintf(stderr,
                "VIO_SDK_CPU frames=60 prepare_cpu_ms=%.2f frontend_cpu_ms=%.2f "
                "estimator_cpu_ms=%.2f frame_cpu_ms=%.2f frame_wall_ms=%.2f\n",
                sum_prepare / 60, sum_frontend / 60, sum_estimator / 60, sum_total / 60,
                sum_wall / 60);
            sum_prepare = sum_frontend = sum_estimator = sum_total = sum_wall = 0;
        }
    }
    if (kProfileStages)
        std::fprintf(stderr,
            "VIO_TOTAL ts=%lld kf=%d total=%.2f frontend=%.2f estimator=%.2f opt=%.2f marg=%.2f\n",
            static_cast<long long>(timestamp), frame.keyframe ? 1 : 0, GetElapsedMs(started),
            frontend_ms, estimator_ms, optimization_ms, marginalization_ms);
    return output;
}

std::vector<FeatureObservation> Session::GetFeatures(std::uint32_t camera) const {
    const auto& state = Impl::RequireSession(impl_);
    if (camera >= state.cameras_.size())
        throw std::invalid_argument("Invalid stereo camera index");
    return camera == 0 ? state.observations_ : std::vector<FeatureObservation>{};
}

std::vector<FeatureObservation> Session::GetPoseInputs(std::uint32_t camera) const {
    const auto& state = Impl::RequireSession(impl_);
    if (camera >= state.cameras_.size())
        throw std::invalid_argument("Invalid stereo camera index");
    return camera == 0 && state.options_.export_pose_inputs ? state.pose_input_observations_
                                                            : std::vector<FeatureObservation>{};
}

std::vector<TimedPose> Session::GetTrajectory(std::uint32_t maximum_poses) const {
    const auto& state = Impl::RequireSession(impl_);
    if (!state.mapper_)
        return {};
    auto limit = state.options_.mapping.trajectory_limit;
    if (maximum_poses)
        limit = limit ? std::min(limit, maximum_poses) : maximum_poses;
    const auto poses = state.mapper_->GetTrajectory(limit);
    std::vector<TimedPose> output;
    output.reserve(poses.size());
    for (const auto& pose : poses)
        output.push_back({pose.time_ns, ExportPose(pose, state.native_body_from_rig_)});
    return output;
}

std::vector<TimedPose> Session::FinalizeTrajectory() {
    return FinalizeTrajectory(nullptr);
}

std::vector<TimedPose> Session::FinalizeTrajectory(std::vector<std::int64_t>* admitted_stamps_ns) {
    auto& state = Impl::RequireSession(impl_);
    const auto& directory = state.telemetry_directory_;
    if (!state.mapper_ || (admitted_stamps_ns && directory.empty()))
        throw std::logic_error("Keyframe history requires mapping with a telemetry directory");

    state.mapper_->Stop();
    if (directory.empty())
        return GetTrajectory();

    // The live snapshot precedes native export refinement. Return the solved IMU poses
    // written by the backend, converted to the same rig frame as Process().
    std::ifstream input(directory / "keyframes_map.tum");
    const auto poses = vio::ReadTum(input);
    const auto retained = state.mapper_->GetTrajectory();
    if (poses.size() != retained.size() ||
        !std::equal(poses.begin(), poses.end(), retained.begin(),
            [](const auto& a, const auto& b) { return a.time_ns == b.time_ns; }))
        throw std::runtime_error("Incomplete native keyframe export");

    if (admitted_stamps_ns) {
        // An asynchronous estimate can refer to an earlier exposure. Admission history
        // includes the exact timestamps of keyframes later culled from the graph.
        std::ifstream history(directory / "keyframes_history_odom.tum");
        const auto admitted = vio::ReadTum(history);
        if (admitted.size() != state.mapper_->GetStats().admitted)
            throw std::runtime_error("Incomplete native keyframe history");
        admitted_stamps_ns->clear();
        admitted_stamps_ns->reserve(admitted.size());
        for (const auto& sample : admitted)
            admitted_stamps_ns->push_back(sample.time_ns);
    }
    std::vector<TimedPose> output;
    output.reserve(poses.size());
    for (const auto& pose : poses)
        output.push_back({pose.time_ns, ExportPose(pose, state.native_body_from_rig_)});
    return output;
}

std::size_t Session::BuildLocalizationMap(const MapExportRequest& request,
    const std::vector<TimedPose>& poses,
    const std::function<std::vector<InputImage>(std::int64_t)>& load_images) {
    auto& state = Impl::RequireSession(impl_);
    if (state.mapper_)
        throw std::logic_error("Build the localization archive in a separate non-mapping session");
    if (!load_images || poses.empty() ||
        poses.size() > vio::GlobalBackendOptions::kMaxKeyframeLimit ||
        request.destination.empty() || request.destination.find('\0') != std::string::npos ||
        std::filesystem::exists(request.destination))
        throw std::invalid_argument("Expected keyframes, a stereo reader and a new destination");
    const auto encoder = state.EnsurePlace();
    auto* adapter = state.EnsureQueryLearned();
    if (!encoder || !adapter)
        throw std::runtime_error("Localization archive requires CosPlace and ALIKED/LAS2");

    const auto geometry = state.GetMapGeometry();
    const auto& calibration = geometry->calibration;
    const auto& camera = calibration.intrinsics;
    const auto limit = vio::GlobalBackendOptions{}.max_features;
    vio::GlobalLocalizationMap views;
    views.reserve(poses.size());
    std::int64_t previous = -1;
    for (const auto& pose : poses) {
        if (pose.timestamp_ns <= previous)
            throw std::invalid_argument("Map keyframe timestamps must strictly increase");
        previous = pose.timestamp_ns;
        const auto images = load_images(pose.timestamp_ns);
        const auto stereo = GetStereoImages(state.cameras_, images);
        if (stereo[0].image->timestamp_ns != previous || stereo[1].image->timestamp_ns != previous)
            throw std::invalid_argument("Image and optimized pose exposures differ");
        const auto left = geometry->RectifyLeft(ToMonoImage(stereo[0]));
        cv::Mat right;
        geometry->rectifier.RectifyRight(
            geometry->cameras[1].PrepareImage(ToMonoImage(stereo[1])), &right);
        const auto features = adapter->Extract(previous, left, right, geometry->camera_k,
            camera.baseline_m);
        vio::GlobalLocalizationView view;
        view.timestamp_ns = previous;
        view.map_from_camera = ToTransform(pose.pose) * calibration.rig_from_camera;
        view.learned_profile = features.profile;
        ProjectLearnedLandmarks(features, camera, limit,
            view.learned_points, view.learned_descriptors);
        if (view.learned_points.size() < vio::kMinMapLandmarks)
            continue;
        std::string error;
        view.embedding = encoder->Encode(left, &error);
        if (view.embedding.size() != PlaceEncoder::GetDimension())
            throw std::runtime_error("CosPlace encoding failed: " + error);
        views.push_back(std::move(view));
    }
    const auto revision =
        std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    WriteMap(request.destination, revision, calibration, views);
    return views.size();
}

std::vector<TimedPose> Session::GetLoopClosures() const {
    Impl::RequireSession(impl_);
    // The online backend counts verified loops without exporting live event poses.
    return {};
}

MapStatistics Session::GetMapStats() const {
    const auto& state = Impl::RequireSession(impl_);
    if (!state.mapper_)
        return {};
    const auto stats = state.mapper_->GetStats();
    return {state.last_track_stamp_,
        {{"mapping.submitted", static_cast<double>(stats.admitted)},
            {"mapping.integrated", static_cast<double>(stats.integrated)},
            {"mapping.dropped", static_cast<double>(stats.dropped)},
            {"mapping.verified_loop_count", static_cast<double>(stats.verified_loops)},
            {"mapping.optimization_count", static_cast<double>(stats.optimizations)}}};
}

ObservationSnapshot Session::CaptureObservation(const std::vector<InputImage>& images) const {
    const auto& state = Impl::RequireSession(impl_);
    const auto pair = GetStereoImages(state.cameras_, images);
    auto snapshot = std::make_shared<ObservationSnapshot::Impl>();
    snapshot->timestamp_ns = pair[0].image->timestamp_ns;
    snapshot->left = ToMonoImage(pair[0]).clone();
    // The learned query extractor consumes the rectified stereo pair, so the snapshot
    // keeps the right image next to the left one.
    snapshot->right = ToMonoImage(pair[1]).clone();
    snapshot->session_id = state.status_.session_id;
    snapshot->reset_id = state.status_.local_reset_id;
    snapshot->capture_time = std::chrono::steady_clock::now();
    if (state.status_.latest_image_timestamp_ns == snapshot->timestamp_ns)
        snapshot->tracking_from_rig = state.latest_tracking_from_rig_;
    return ObservationSnapshot(std::move(snapshot));
}

TaskId Session::SaveMap(
    const MapExportRequest& request, std::function<void(SaveOutcome)> completion) {
    auto& state = Impl::RequireSession(impl_);
    if (request.destination.empty() || request.destination.find('\0') != std::string::npos ||
        !completion)
        throw std::invalid_argument("Map export requires a destination and a completion callback");
    if (!state.mapper_)
        throw std::logic_error("Map export requires a mapping session");
    auto snapshot = state.mapper_->GetLocalizationSnapshot();
    const auto calibration = state.GetMapGeometry()->calibration;
    const auto instance = state.status_.session_id;
    return state.SubmitTask([snapshot = std::move(snapshot), calibration, instance, request,
                                completion = std::move(completion)](TaskId id) {
        SaveOutcome result;
        result.task = id;
        try {
            if (!snapshot || snapshot->empty())
                throw std::runtime_error("No completed mapping snapshot");
            const auto revision = std::to_string(instance) + "-" + std::to_string(id) + "-" +
                std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
            WriteMap(request.destination, revision, calibration, *snapshot);
            result.map = {request.destination, revision};
            for (const auto& view : *snapshot) {
                const auto pose = view.map_from_camera * calibration.rig_from_camera.inverse();
                vio::PoseSample sample;
                sample.time_ns = view.timestamp_ns;
                sample.position = pose.translation();
                sample.orientation = Eigen::Quaterniond(pose.linear());
                result.trajectory.push_back(
                    {sample.time_ns, ExportPose(sample, Eigen::Isometry3d::Identity())});
            }
            result.status = OperationStatus::kSucceeded;
        } catch (const std::exception& error) {
            result.error = error.what();
        }
        try {
            completion(std::move(result));
        } catch (...) {
        }
    });
}

TaskId Session::Relocalize(
    const RelocalizationRequest& request, std::function<void(LocalizationOutcome)> completion) {
    auto& state = Impl::RequireSession(impl_);
    if (request.map.location.empty() || request.map.location.find('\0') != std::string::npos ||
        request.observation.IsEmpty() || !completion)
        throw std::invalid_argument(
            "Relocalization requires a map, an observation and a completion callback");
    for (const auto extent : request.search.half_extent_m)
        if (!std::isfinite(extent) || extent <= 0)
            throw std::invalid_argument("Search half extents must be finite and positive");
    if (request.prior) {
        const auto& pose = request.prior->map_from_body;
        const auto& orientation = pose.orientation_xyzw;
        const Eigen::Quaterniond rotation(
            orientation[3], orientation[0], orientation[1], orientation[2]);
        if (!IsFinite(orientation) || !IsFinite(pose.translation_m) ||
            std::abs(rotation.squaredNorm() - 1.0) >= 0.002)
            throw std::invalid_argument(
                "A pose prior requires finite coordinates and a unit quaternion");
    }
    const auto observation = request.observation.impl_;
    if (observation->session_id != state.status_.session_id)
        throw std::invalid_argument("Observation belongs to a different session");
    const auto calibration = state.GetMapGeometry()->calibration;
    const auto retention =
        std::chrono::milliseconds(state.options_.mapping.observation_retention_ms);
    const auto prior = request.prior
        ? std::optional<Eigen::Isometry3d>{ToTransform(request.prior->map_from_body)}
        : std::nullopt;
    const auto extent = ToVector(request.search.half_extent_m);
    return state.SubmitTask([&state, observation, calibration, retention, prior, extent,
                                map = request.map, features = request.features,
                                completion = std::move(completion)](TaskId id) {
        using Clock = std::chrono::steady_clock;
        LocalizationOutcome result;
        result.task = id;
        result.source_timestamp_ns = observation->timestamp_ns;
        result.session_id = observation->session_id;
        result.local_reset_id = observation->reset_id;
        const auto stale = [&] {
            const auto latest = state.current_image_ns_.load();
            return observation->reset_id != state.map_reset_generation_.load() ||
                Clock::now() - observation->capture_time > retention ||
                (latest >= observation->timestamp_ns &&
                    std::chrono::nanoseconds(latest - observation->timestamp_ns) > retention);
        };
        try {
            if (!stale()) {
                const auto geometry = state.GetMapGeometry();
                const cv::Mat rectified = geometry->RectifyLeft(observation->left);
                const auto key = MapArchiveKey(map.location, map.revision);
                std::shared_ptr<const MapArchive> archive;
                {
                    std::lock_guard<std::mutex> lock(state.map_archive_mutex_);
                    if (state.map_archive_ && state.map_archive_key_ == key)
                        archive = state.map_archive_;
                }
                if (!archive) {
                    archive = LoadMap(map.location, map.revision, calibration);
                    std::lock_guard<std::mutex> lock(state.map_archive_mutex_);
                    state.map_archive_ = archive;
                    state.map_archive_key_ = key;
                }
                LocalFeatureSet query_features = features;
                if (query_features.features.empty() && IsLearnedArchive(archive) &&
                    state.options_.extract_query_features && !observation->right.empty()) {
                    if (auto* adapter = state.EnsureQueryLearned()) {
                        const auto& camera_k = geometry->camera_k;
                        const double baseline = calibration.intrinsics.baseline_m;
                        const auto learned_begin = Clock::now();
                        try {
                            const auto learned_set = adapter->Extract(observation->timestamp_ns,
                                rectified, observation->right, camera_k, baseline,
                                /*require_depth=*/false);
                            query_features.profile = learned_set.profile;
                            query_features.features.reserve(learned_set.features.size());
                            for (const auto& feature : learned_set.features) {
                                LocalFeature local;
                                local.pixel = feature.pixel;
                                local.descriptor.assign(
                                    feature.descriptor.begin(), feature.descriptor.end());
                                query_features.features.push_back(std::move(local));
                            }
                            std::cerr
                                << "learned_query_features count=" << query_features.features.size()
                                << " ms="
                                << std::chrono::duration<double, std::milli>(
                                        Clock::now() - learned_begin)
                                        .count()
                                << '\n';
                        } catch (const std::exception& error) {
                            std::cerr << "learned_query_features failed error=\"" << error.what()
                                    << "\"\n";
                            query_features = LocalFeatureSet{};
                        }
                    }
                }
                std::vector<char> shortlist;
                if (state.options_.place.IsEnabled() && !state.resolved_place_.IsEnabled())
                    throw std::runtime_error("Requested CosPlace assets are unavailable");
                if (auto encoder = state.EnsurePlace()) {
                    const auto coarse_begin = Clock::now();
                    std::string encode_error;
                    const auto query_embedding = encoder->Encode(rectified, &encode_error);
                    const auto coarse_ms =
                        std::chrono::duration<double, std::milli>(Clock::now() - coarse_begin)
                            .count();
                    shortlist =
                        ShortlistByEmbedding(archive, query_embedding, state.resolved_place_.top_k);
                    if (shortlist.empty() && state.options_.place.IsEnabled())
                        throw std::runtime_error("CosPlace retrieval failed: " + encode_error);
                    if (!shortlist.empty())
                        std::cerr << "place_shortlist candidates=" << shortlist.size()
                                << " kept=" << state.resolved_place_.top_k << " ms=" << coarse_ms
                                << '\n';
                }
                const auto search =
                    SearchArchive(archive, rectified, query_features, calibration, prior, extent,
                        std::min(Clock::now() + std::chrono::seconds(2),
                            observation->capture_time + retention),
                        shortlist.empty() ? nullptr : &shortlist);
                result.error = search.error;
                const auto* pose = search.pose ? &*search.pose : nullptr;
                if (pose)
                    result.status = OperationStatus::kSucceeded;
                else if (search.error == "unsupported descriptor profile" ||
                    search.error == "query descriptor profile mismatch")
                    result.status = OperationStatus::kUnsupported;
                else
                    result.status = OperationStatus::kNotFound;
                if (pose) {
                    vio::PoseSample sample;
                    sample.orientation = Eigen::Quaterniond(pose->linear());
                    sample.position = pose->translation();
                    result.map_from_body = ExportPose(sample, Eigen::Isometry3d::Identity());
                    if (observation->tracking_from_rig)
                        result.map_from_tracking = ExportPose(
                            sample, ToTransform(*observation->tracking_from_rig).inverse());
                }
            }
        } catch (const std::exception& error) {
            result.error = error.what();
        }
        if (stale()) {
            result.status = OperationStatus::kStaleObservation;
            result.map_from_body.reset();
            result.map_from_tracking.reset();
        }
        try {
            completion(std::move(result));
        } catch (...) {
        }
    });
}
}  // namespace spacemit_vslam::localization
