/**
 * @file session_status_test.cpp
 * @brief Exercise tracking, observation and map contracts through the public SDK.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
// Public client checks: no backend headers or shared algorithm objects.
#include "spacemit_vslam.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17): This target requires C++17.
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace sl = spacemit_vslam::localization;

void Require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class Exception, class Function>
void RequireThrows(Function function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Expected exception was not raised");
}

sl::RigCalibration MakeRig() {
    sl::CameraCalibration left;
    left.intrinsics.image = {320, 240};
    left.intrinsics.focal_length_px = {220, 220};
    left.intrinsics.principal_point_px = {160, 120};
    auto right = left;
    right.body_from_camera.translation_m[0] = 0.15F;
    sl::InertialCalibration imu;
    imu.sample_rate_hz = 200;
    imu.angular_noise = {0.01F, 0.001F};
    imu.linear_noise = {0.1F, 0.01F};
    return {{left, right}, {imu}};
}

struct StereoInput {
    explicit StereoInput(unsigned int pattern_seed = 12345) : left(320 * 240), right(left.size()) {
        unsigned int seed = pattern_seed;
        for (auto& pixel : left) {
            seed = seed * 1664525U + 1013904223U;
            pixel = 20 + (seed >> 24) % 210;
        }
        for (int row = 0; row < 240; ++row)
            for (int col = 0; col < 312; ++col)
                right[row * 320 + col] = left[row * 320 + col + 8];
    }

    std::vector<sl::InputImage> GetImages(std::int64_t timestamp_ns) const {
        sl::InputImage left_image, right_image;
        left_image.pixels = left.data();
        right_image.pixels = right.data();
        left_image.width = right_image.width = 320;
        left_image.height = right_image.height = 240;
        left_image.timestamp_ns = right_image.timestamp_ns = timestamp_ns;
        right_image.camera_index = 1;
        return {left_image, right_image};
    }

    std::vector<unsigned char> left, right;
};

// Exercise the public query symbols through the shared library, including the
// empty state before any tracking or mapping work has been submitted.
void CheckSessionQueries() {
    const auto capabilities = sl::Session::GetCapabilities();
    Require((capabilities & static_cast<std::uint64_t>(sl::Capability::kStereo)) != 0,
        "Stereo capability missing");
    sl::PlaceOptions place;
    Require(!place.IsEnabled(), "Unconfigured place retrieval is enabled");
    place.config = "place.yaml";
    place.model = "place.onnx";
    place.top_k = 1;
    Require(place.IsEnabled(), "Complete place settings were rejected");

    const sl::ObservationSnapshot empty;
    Require(empty.IsEmpty() && empty.GetTimestampNs() == 0, "Unexpected empty snapshot");
    sl::Session session(MakeRig());
    const auto snapshot = session.CaptureObservation(StereoInput().GetImages(42));
    Require(!snapshot.IsEmpty() && snapshot.GetTimestampNs() == 42, "Snapshot lost its timestamp");
    Require(session.GetTrajectory().empty() && session.GetLoopClosures().empty() &&
            session.GetMapStats().metrics.empty(),
        "Mapping data exported by a tracking-only session");
}

void CheckStereoState() {
    sl::Session session(MakeRig());
    const auto projection = session.GetStereoProjection();
    Require(projection.left.image.width_px == 320 && projection.left.image.height_px == 240 &&
            std::abs(projection.baseline_m - 0.15) < 1e-6 &&
            std::abs(projection.left.focal_length_px[0] - 220) < 1e-3 &&
            std::abs(projection.rectified_from_left[0] - 1) < 1e-8,
        "Incorrect rectified stereo projection");
    Require(session.GetRobotState().availability == sl::RobotFrameAvailability::kNotConfigured,
        "Unconfigured robot output claims alignment");
    RequireThrows<std::logic_error>([&] { session.ConfigureRobotFrame({}); });
    const auto initial = session.GetStatus();
    Require(initial.session_id != 0 && initial.local_reset_id == 0, "Missing session identity");
    Require(initial.local_tracking == sl::LocalTrackingStatus::kNoObservation &&
            initial.local_reason == sl::LocalTrackingReason::kAwaitingObservation &&
            !initial.latest_image_timestamp_ns && !initial.last_visual_pose_timestamp_ns &&
            !initial.last_imu_sample_timestamp_ns && !initial.last_fused_pose_timestamp_ns &&
            !initial.global_reference_valid,
        "Initial state falsely reports observations");
    const StereoInput input;
    const auto first = session.Process(input.GetImages(0));
    const auto accepted = session.GetStatus();
    Require(first.image_pose.tracking_from_body.has_value(), "Missing synthetic stereo pose");
    Require(accepted.latest_image_timestamp_ns == 0 &&
            accepted.last_visual_pose_timestamp_ns == 0 &&
            accepted.local_tracking == sl::LocalTrackingStatus::kVisualOnly &&
            accepted.local_reason == sl::LocalTrackingReason::kNone &&
            !accepted.last_fused_pose_timestamp_ns && !accepted.global_reference_valid,
        "Timestamp zero or visual-only state incorrectly exported");
    Require(!initial.latest_image_timestamp_ns, "Owned snapshot changed after processing");

    RequireThrows<std::invalid_argument>([&] { session.Process(input.GetImages(0)); });
    Require(session.GetStatus().local_tracking == accepted.local_tracking &&
            session.GetStatus().latest_image_timestamp_ns == accepted.latest_image_timestamp_ns,
        "Rejected timestamp changed accepted state");
    auto invalid = input.GetImages(100000000);
    invalid[0].pixels = nullptr;
    RequireThrows<std::invalid_argument>([&] { session.Process(invalid); });
    Require(
        session.GetStatus().latest_image_timestamp_ns == 0, "Rejected pixels changed timestamp");

    float sample_disparity = 1.0F;
    sl::ReadyStereoDisparity optional_depth{&sample_disparity, 1, {3, 3}, 100000000, 100000000};
    RequireThrows<std::invalid_argument>(
        [&] { session.Process(input.GetImages(100000000), {}, optional_depth); });
    Require(session.GetStatus().latest_image_timestamp_ns == 0,
        "Invalid disparity consumed the stereo pair");
    optional_depth.right_timestamp_ns -= 1;
    const auto second = session.Process(input.GetImages(100000000), {}, optional_depth);
    Require(second.image_pose.tracking_from_body.has_value(), "Second stereo pose unavailable");
    StereoInput blank;
    std::fill(blank.left.begin(), blank.left.end(), 0);
    std::fill(blank.right.begin(), blank.right.end(), 0);
    const auto failed = session.Process(blank.GetImages(200000000));
    const auto lost = session.GetStatus();
    Require(!failed.image_pose.tracking_from_body &&
            lost.local_tracking == sl::LocalTrackingStatus::kUnavailable &&
            lost.local_reason == sl::LocalTrackingReason::kVisualTrackingFailed &&
            lost.latest_image_timestamp_ns == 200000000 &&
            lost.last_visual_pose_timestamp_ns == 100000000,
        "Failed frame reused historical pose as current");

    session.Reset();
    const auto reset = session.GetStatus();
    Require(reset.session_id == initial.session_id && reset.local_reset_id == 1 &&
            reset.local_tracking == sl::LocalTrackingStatus::kNoObservation &&
            !reset.latest_image_timestamp_ns && !reset.last_visual_pose_timestamp_ns &&
            !reset.global_reference_valid,
        "Reset retained old observations or identity");
    Require(session.Process(input.GetImages(0)).image_pose.tracking_from_body.has_value(),
        "Reset did not permit a fresh input clock");
    sl::Session moved(std::move(session));
    Require(
        moved.GetStatus().session_id == initial.session_id && moved.GetStatus().local_reset_id == 1,
        "Move changed session identity");
    RequireThrows<std::logic_error>([&] { session.GetStatus(); });
    sl::Session other(MakeRig());
    Require(
        other.GetStatus().session_id != initial.session_id, "Different sessions share identity");
    other = std::move(moved);
    Require(other.GetStatus().session_id == initial.session_id, "Move assignment changed identity");
    RequireThrows<std::logic_error>([&] { moved.GetStatus(); });
}

void CheckInertialCoverage() {
    sl::Options options;
    options.input_mode = sl::InputMode::kStereoInertial;
    sl::Session session(MakeRig(), options);
    const StereoInput input;
    const auto missing = session.Process(input.GetImages(100000000));
    Require(!missing.image_pose.tracking_from_body &&
            session.GetStatus().local_reason == sl::LocalTrackingReason::kMissingInertialCoverage &&
            session.GetStatus().local_tracking == sl::LocalTrackingStatus::kUnavailable &&
            !session.GetStatus().last_visual_pose_timestamp_ns,
        "Missing IMU coverage masquerades as a current pose");
    sl::InertialSample sample;
    sample.timestamp_ns = 200000000;
    sample.acceleration_m_s2[2] = 9.81F;
    session.SubmitImu(sample);
    Require(session.GetStatus().last_imu_sample_timestamp_ns == sample.timestamp_ns,
        "Actual IMU sample time unavailable");
    RequireThrows<std::invalid_argument>([&] { session.SubmitImu(sample); });
    auto nonfinite = sample;
    nonfinite.timestamp_ns += 1;
    nonfinite.acceleration_m_s2[0] = std::numeric_limits<float>::quiet_NaN();
    RequireThrows<std::invalid_argument>([&] { session.SubmitImu(nonfinite); });
    Require(session.GetStatus().last_imu_sample_timestamp_ns == sample.timestamp_ns,
        "Rejected IMU changed real observation metadata");
    const auto bootstrap = session.Process(input.GetImages(sample.timestamp_ns));
    Require(bootstrap.image_pose.tracking_from_body && !bootstrap.imu_fusion_active &&
            session.GetStatus().local_tracking == sl::LocalTrackingStatus::kVisualOnly &&
            !session.GetStatus().last_fused_pose_timestamp_ns,
        "Inertial bootstrap mislabeled as fused");
    const auto before_gap = session.GetStatus();
    Require(before_gap.last_visual_pose_timestamp_ns == sample.timestamp_ns,
        "Bootstrap lost its real visual timestamp before coverage failed");
    const auto stale = session.Process(input.GetImages(400000000));
    const auto after_gap = session.GetStatus();
    Require(!stale.image_pose.tracking_from_body && !stale.imu_fusion_active &&
            after_gap.local_tracking == sl::LocalTrackingStatus::kUnavailable &&
            after_gap.local_reason == sl::LocalTrackingReason::kMissingInertialCoverage &&
            after_gap.latest_image_timestamp_ns == 400000000 &&
            after_gap.local_reset_id == before_gap.local_reset_id + 1 &&
            !after_gap.last_visual_pose_timestamp_ns && !after_gap.last_fused_pose_timestamp_ns &&
            after_gap.last_imu_sample_timestamp_ns == sample.timestamp_ns,
        "Coverage reset must clear old poses but retain the last real IMU sample");
    const auto gap_reset = session.Process(input.GetImages(1'200'000'001));
    const auto prolonged = session.GetStatus();
    const char* vio_defer_imu_tail_setting = std::getenv("VIO_DEFER_IMU_TAIL");
    const bool coalesce =
        vio_defer_imu_tail_setting && std::string_view(vio_defer_imu_tail_setting) == "1";
    Require(!gap_reset.image_pose.tracking_from_body && !gap_reset.imu_fusion_active &&
            prolonged.local_reset_id == after_gap.local_reset_id + (coalesce ? 0 : 1) &&
            prolonged.latest_image_timestamp_ns == 1'200'000'001 &&
            prolonged.local_tracking == sl::LocalTrackingStatus::kUnavailable &&
            prolonged.local_reason == sl::LocalTrackingReason::kMissingInertialCoverage &&
            !prolonged.last_visual_pose_timestamp_ns && !prolonged.last_fused_pose_timestamp_ns &&
            prolonged.last_imu_sample_timestamp_ns == sample.timestamp_ns,
        "Repeated uncovered images must remain invalid without advancing IMU history");
    session.Reset();
    Require(!session.GetStatus().last_imu_sample_timestamp_ns &&
            !session.GetStatus().last_fused_pose_timestamp_ns,
        "Reset retained IMU history");
}

void CheckInertialFusion() {
    sl::Options options;
    options.input_mode = sl::InputMode::kStereoInertial;
    options.allow_stationary_initialization = true;
    options.export_quality = true;
    sl::Session session(MakeRig(), options);
    session.ConfigureRobotFrame({});
    Require(session.GetRobotState().availability ==
                sl::RobotFrameAvailability::kAwaitingInertialAlignment &&
            !session.GetRobotState().odom_from_base,
        "Robot output available before fusion");
    const StereoInput input;
    Require(!session.SubmitIntermediateImage(input.GetImages(0)[0]),
        "Uninitialized session accepted an intermediate image");
    RequireThrows<std::invalid_argument>(
        [&] { session.SubmitIntermediateImage(input.GetImages(0)[1]); });
    std::int64_t next_imu_ns = 0;
    bool fused = false;
    bool saw_current_state = false;
    int current_state_run = 0;
    const char* async_setting = std::getenv("VIO_SDK_ASYNC_INITIALIZATION");
    const bool asynchronous = async_setting && std::string_view(async_setting) == "1";
    const int frame_limit = asynchronous ? 140 : 30;
    auto pace = [&] {
        if (asynchronous)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
    };
    for (int frame = 0; frame < frame_limit; ++frame) {
        const std::int64_t stamp = frame * 50000000LL;
        while (next_imu_ns <= stamp) {
            sl::InertialSample sample;
            sample.timestamp_ns = next_imu_ns;
            sample.acceleration_m_s2[2] = 9.81F;
            session.SubmitImu(sample);
            next_imu_ns += 5000000;
        }
        const auto result = session.Process(input.GetImages(stamp));
        const auto status = session.GetStatus();
        const auto robot = session.GetRobotState();
        Require(robot.session_id == status.session_id &&
                robot.local_reset_id == status.local_reset_id &&
                robot.latest_image_timestamp_ns == stamp,
            "Robot snapshot disagrees with session identity or current timestamp");
        Require(
            result.image_pose.tracking_from_body.has_value(), "Stationary input lost visual pose");
        const auto& metrics = result.diagnostics.metrics;
        const auto find_metric = [&metrics](std::string_view name) {
            return std::find_if(metrics.begin(), metrics.end(),
                [name](const auto& metric) { return metric.name == name; });
        };
        const auto optimization = find_metric("tracking.estimator.optimization_ms");
        const auto marginalization = find_metric("tracking.estimator.marginalization_ms");
        const auto full_window = find_metric("tracking.estimator.full_window");
        const auto initialized_now = find_metric("tracking.estimator.initialized_now");
        const auto converged = find_metric("tracking.estimator.converged");
        const auto accepted_steps = find_metric("tracking.estimator.accepted_steps");
        Require(result.diagnostics.available, "Quality export disabled");
        if (result.imu_fusion_active) {
            Require(optimization != metrics.end() && optimization->value >= 0.0 &&
                    marginalization != metrics.end() && marginalization->value >= 0.0 &&
                    full_window != metrics.end() &&
                    (full_window->value == 0.0 || full_window->value == 1.0) &&
                    initialized_now != metrics.end() &&
                    initialized_now->value == (!fused && !asynchronous ? 1.0 : 0.0) &&
                    (initialized_now->value == 0.0 || full_window->value == 1.0) &&
                    converged != metrics.end() &&
                    (converged->value == 0.0 || converged->value == 1.0) &&
                    accepted_steps != metrics.end() && accepted_steps->value >= 0.0 &&
                    (initialized_now->value == 1.0 || converged->value == 1.0 ||
                        accepted_steps->value > 0.0),
                "Fused frame solve diagnostics missing or inconsistent");
            const bool current_state = full_window->value == 0.0;
            current_state_run = current_state ? current_state_run + 1 : 0;
#if SPACEMIT_VSLAM_KEYFRAME_SCHEDULING
            // The session schedules by sensor time, not the standalone
            // frame-count option. Check the serial full-window path only.
            if (!asynchronous && current_state) {
                const auto elapsed_ns = current_state_run * (stamp / frame);
                Require(elapsed_ns < 3'000'000'000LL && current_state_run < 600,
                    "No full-window solve by the session keyframe deadline");
            }
#endif
            saw_current_state |= current_state;
            fused = true;
            Require(status.local_tracking == sl::LocalTrackingStatus::kVisualInertial &&
                    status.last_fused_pose_timestamp_ns == stamp &&
                    status.last_visual_pose_timestamp_ns == stamp &&
                    status.last_imu_sample_timestamp_ns == stamp,
                "Successful fusion metadata disagrees with returned estimate");
            Require(robot.availability == sl::RobotFrameAvailability::kAvailable &&
                    robot.odom_from_base && robot.odom_from_tracking &&
                    robot.last_fused_pose_timestamp_ns == stamp,
                "Fused robot output unavailable");
        } else {
            Require(optimization == metrics.end() && marginalization == metrics.end() &&
                    full_window == metrics.end() && initialized_now == metrics.end() &&
                    converged == metrics.end() && accepted_steps == metrics.end(),
                "Visual bootstrap reported a completed inertial solve");
            Require(!robot.odom_from_base && !robot.odom_from_tracking,
                "Visual bootstrap exported unaligned robot output");
        }
        RequireThrows<std::logic_error>([&] { session.ConfigureRobotFrame({}); });
        if (asynchronous && fused && (!SPACEMIT_VSLAM_KEYFRAME_SCHEDULING || saw_current_state))
            break;
        pace();
    }
    Require(fused, "Synthetic stationary VIO did not initialize");
    Require(saw_current_state == static_cast<bool>(SPACEMIT_VSLAM_KEYFRAME_SCHEDULING),
        "VIO update cadence disagrees with the build configuration");
    const auto saved = session.GetRobotState();
    const auto bridge_stamp = *saved.latest_image_timestamp_ns + 25'000'000;
    const auto bridge = input.GetImages(bridge_stamp);
    RequireThrows<std::invalid_argument>([&] {
        auto malformed = bridge[0];
        malformed.pitch = 1;
        session.SubmitIntermediateImage(malformed);
    });
    Require(session.SubmitIntermediateImage(bridge[0]) ==
            static_cast<bool>(SPACEMIT_VSLAM_KEYFRAME_SCHEDULING),
        "Intermediate image admission disagrees with the keyframe configuration");
    Require(session.GetRobotState().latest_image_timestamp_ns == saved.latest_image_timestamp_ns &&
            session.GetRobotState().last_fused_pose_timestamp_ns ==
                saved.last_fused_pose_timestamp_ns &&
            session.GetRobotState().odom_from_base.has_value(),
        "Intermediate image changed the published pose epoch");
#if SPACEMIT_VSLAM_KEYFRAME_SCHEDULING
    RequireThrows<std::invalid_argument>([&] { session.SubmitIntermediateImage(bridge[0]); });
    RequireThrows<std::invalid_argument>([&] { session.Process(bridge); });
#endif
    // Check coverage loss in the reinitialized epoch below. The bridge
    // requires an uninterrupted real IMU stream from the saved visual pose.
    auto check_missing_coverage = [&](sl::Session& active) {
        const auto snapshot = active.GetRobotState();
        const auto stamp = *snapshot.latest_image_timestamp_ns + 500000000;
        const auto result = active.Process(input.GetImages(stamp));
        const auto missing = active.GetRobotState();
        const auto status = active.GetStatus();
        Require(!result.image_pose.tracking_from_body && !result.imu_fusion_active &&
                status.local_tracking == sl::LocalTrackingStatus::kUnavailable &&
                status.local_reason == sl::LocalTrackingReason::kMissingInertialCoverage &&
                missing.latest_image_timestamp_ns == stamp &&
                missing.local_reset_id == snapshot.local_reset_id + 1 &&
                missing.availability == sl::RobotFrameAvailability::kAwaitingInertialAlignment &&
                !missing.odom_from_base && !missing.odom_from_tracking &&
                !missing.last_fused_pose_timestamp_ns && !status.last_visual_pose_timestamp_ns &&
                snapshot.odom_from_base && snapshot.odom_from_tracking &&
                snapshot.last_fused_pose_timestamp_ns == snapshot.latest_image_timestamp_ns,
            "Coverage reset retained a robot pose or mutated a saved snapshot");
    };
    StereoInput blank;
    std::fill(blank.left.begin(), blank.left.end(), 0);
    std::fill(blank.right.begin(), blank.right.end(), 0);
    const auto last_visual = *saved.latest_image_timestamp_ns;
    for (; next_imu_ns <= last_visual + 4'100'000'000; next_imu_ns += 5'000'000) {
        sl::InertialSample sample;
        sample.timestamp_ns = next_imu_ns;
        sample.acceleration_m_s2 = {1.0F, 0.0F, 9.81F};
        session.SubmitImu(sample);
    }
    for (const auto dt : {750'000'000, 1'000'000'000}) {
        const auto prediction = session.Process(blank.GetImages(last_visual + dt));
        const auto predicted = session.GetStatus();
        Require(prediction.image_pose.tracking_from_body && prediction.imu &&
                prediction.imu->velocity_tracking_m_s[0] > 0.5F && !prediction.imu_fusion_active &&
                predicted.local_tracking == sl::LocalTrackingStatus::kInertialOnly &&
                predicted.last_visual_pose_timestamp_ns == last_visual &&
                predicted.last_fused_pose_timestamp_ns == last_visual &&
                predicted.local_reset_id == saved.local_reset_id,
            "Short PnP loss must propagate actual IMU without renewing visual availability");
    }
    const auto timed_out = session.Process(blank.GetImages(last_visual + 1'000'000'001));
    // The bridge timeout does not rebuild the world frame immediately: recovery
    // before reset is on by default, so this frame forces a recovery keyframe
    // and keeps the epoch alive with the held pose.
    Require(timed_out.image_pose.tracking_from_body && timed_out.visual_only_fallback &&
            session.GetStatus().local_tracking == sl::LocalTrackingStatus::kVisualOnly &&
            session.GetStatus().local_reason == sl::LocalTrackingReason::kTrackingTimeout &&
            session.GetStatus().local_reset_id == saved.local_reset_id &&
            session.GetStatus().last_fused_pose_timestamp_ns == last_visual,
        "Loss beyond one second must attempt recovery before rebuilding the epoch");
    for (const auto dt : {2'000'000'002LL, 3'000'000'003LL}) {
        const auto retry = session.Process(blank.GetImages(last_visual + dt));
        Require(retry.image_pose.tracking_from_body && retry.visual_only_fallback &&
                session.GetStatus().local_tracking == sl::LocalTrackingStatus::kVisualOnly &&
                session.GetStatus().local_reset_id == saved.local_reset_id,
            "Recovery attempts must not rebuild the world frame");
    }
    const auto exhausted = session.Process(blank.GetImages(last_visual + 4'000'000'004));
    // Three attempts spent: the next deadline rebuilds the epoch but still
    // exports the held pose for this frame instead of dropping it to LOST.
    Require(exhausted.image_pose.tracking_from_body && exhausted.visual_only_fallback &&
            session.GetStatus().local_tracking == sl::LocalTrackingStatus::kVisualOnly &&
            session.GetStatus().local_reset_id == saved.local_reset_id + 1 &&
            !session.GetStatus().last_fused_pose_timestamp_ns,
        "Loss beyond one second must start a fresh local epoch with a held pose");
    session.Reset();
    Require(!session.GetStatus().last_fused_pose_timestamp_ns,
        "Reset retained a fused pose from the old coordinate frame");
    const auto reset = session.GetRobotState();
    Require(reset.local_reset_id == saved.local_reset_id + 2 &&
            reset.session_id == saved.session_id && !reset.odom_from_tracking &&
            !reset.odom_from_base && !reset.latest_image_timestamp_ns &&
            reset.availability == sl::RobotFrameAvailability::kAwaitingInertialAlignment,
        "Reset retained a robot reference or lost configuration");
    // Drop IMU at 0.30 s and lose PnP at 0.65 s in the new epoch. Only the
    // continuous run starting at 0.70 s can contribute to stationary startup.
    for (int frame = 0; frame < frame_limit + 15; ++frame) {
        const auto stamp = frame * 50000000LL;
        for (auto time = frame ? stamp - 45000000 : 0; frame != 6 && time <= stamp;
            time += 5000000) {
            sl::InertialSample sample;
            sample.timestamp_ns = time;
            sample.acceleration_m_s2[2] = 9.81F;
            session.SubmitImu(sample);
        }
        const auto result = session.Process((frame == 13 ? blank : input).GetImages(stamp));
        if (frame == 6)
            Require(!result.image_pose.tracking_from_body &&
                    session.GetStatus().local_reason ==
                        sl::LocalTrackingReason::kMissingInertialCoverage,
                "Pre-init failure event");
        if (frame == 13)
            // A pre-init visual loss keeps the last VO pose alive as a
            // gyro-rotated fallback instead of dropping the frame to LOST.
            Require(result.image_pose.tracking_from_body && result.visual_only_fallback &&
                    !result.imu_fusion_active &&
                    session.GetStatus().local_reason ==
                        sl::LocalTrackingReason::kVisualTrackingFailed,
                "Pre-init failure event");
        if (stamp < 1'700'000'000)
            Require(!result.imu_fusion_active, "Stationary window spans a failed frame");
        if (asynchronous && result.imu_fusion_active)
            break;
        pace();
    }
    Require(session.GetRobotState().odom_from_base.has_value(),
        "Preserved robot configuration failed to reinitialize");
    sl::Session moved(std::move(session));
    Require(moved.GetRobotState().session_id == saved.session_id &&
            moved.GetRobotState().odom_from_base.has_value(),
        "Move discarded robot output configuration");
    check_missing_coverage(moved);
    RequireThrows<std::logic_error>([&] { session.GetRobotState(); });
}

bool HasDiagnosticFlag(const sl::TrackingResult& result, std::string_view name) {
    const auto& metrics = result.diagnostics.metrics;
    const auto item = std::find_if(
        metrics.begin(), metrics.end(), [name](const auto& metric) { return metric.name == name; });
    if (!result.diagnostics.available || item == metrics.end() ||
        (item->value != 0.0 && item->value != 1.0))
        throw std::runtime_error("Missing or non-boolean diagnostic: " + std::string(name));
    return item->value == 1.0;
}

// Build isolated corners at known integer sensor pixels, independent of the
// frontend's detector. Different rectangle sizes avoid ambiguous LK matches.
std::vector<bool> MakeFisheyePattern(StereoInput& input) {
    std::fill(input.left.begin(), input.left.end(), 15);
    std::fill(input.right.begin(), input.right.end(), 15);
    std::vector<bool> corners(input.left.size());
    unsigned int seed = 12345;
    auto random_byte = [&] {
        seed = seed * 1664525U + 1013904223U;
        return static_cast<int>(seed >> 24);
    };
    for (int row = 0; row < 240; row += 20) {
        for (int col = 0; col < 320; col += 20) {
            const int x = col + 2 + random_byte() % 6;
            const int y = row + 2 + random_byte() % 6;
            const int width = 5 + random_byte() % 6;
            const int height = 5 + random_byte() % 6;
            const auto value = static_cast<unsigned char>(80 + random_byte() % 165);
            for (int i = y; i < y + height; ++i)
                std::fill_n(input.left.begin() + 320 * i + x, width, value);
            for (int i : {y, y + height - 1})
                for (int j : {x, x + width - 1}) {
                    // FAST suppresses equal scores on a perfectly flat rectangle.
                    // Give each known corner a unique peak above its neighbours.
                    input.left[320 * i + j] = value + 10;
                    corners[320 * i + j] = true;
                }
        }
    }
    // Right pixels shift (+8, +6), but the principal point shifts (+16, +6).
    // Applying either the disparity or the vertical gate in sensor space fails.
    for (int row = 0; row < 234; ++row)
        std::copy_n(input.left.begin() + 320 * row, 312, input.right.begin() + 320 * (row + 6) + 8);
    return corners;
}

// Check both the physical sensor observations and the rectified backend contract.
void CheckSparseFisheye() {
    auto rig = MakeRig();
    for (auto& camera : rig.cameras) {
        camera.intrinsics.focal_length_px = {110, 110};
        camera.distortion.model = sl::LensDistortion::Model::kEquidistant;
        // Valid corner rays can have a distorted radius above pi/2.
        camera.distortion.coefficients = {0.45F, 0.45F, -0.435F, 0.16F};
    }
    rig.cameras[1].intrinsics.principal_point_px = {176, 126};
    sl::Options options;
    options.export_features = options.export_pose_inputs = options.export_quality = true;
    StereoInput input;
    const auto corners = MakeFisheyePattern(input);
    const StereoInput next = input;
    constexpr char kFisheyeSetting[] = "SPACEMIT_VSLAM_SPARSE_FISHEYE";
    const char* original = std::getenv(kFisheyeSetting);
    const bool had_setting = original != nullptr;
    const std::string saved = original ? original : "";
    Require(unsetenv(kFisheyeSetting) == 0, "Cannot test default fisheye mode");
    sl::StereoProjection projection;
    {
        sl::Session session(rig, options);
        projection = session.GetStereoProjection();
        const auto first = session.Process(input.GetImages(0));
        Require(first.image_pose.tracking_from_body &&
                HasDiagnosticFlag(first, "tracking.frontend.sparse_fisheye"),
            "Equidistant rig did not track in sensor space");
        const auto features = session.GetFeatures(0);
        Require(features.size() >= 12, "Insufficient physical stereo observations");
        bool saw_outer_ray = false;
        for (const auto& feature : features) {
            const auto [x, y] = feature.pixel;
            Require(feature.sensor_id == 0 && x >= 0 && y >= 0 && x <= 319 && y <= 239 &&
                    std::abs(x - std::round(x)) < 0.01F && std::abs(y - std::round(y)) < 0.01F &&
                    corners[320 * std::lround(y) + std::lround(x)],
                "Exported feature does not match a raw sensor corner");
            if (std::hypot(x - 160, y - 120) > 110 * std::acos(0.0))
                saw_outer_ray = true;
        }
        Require(saw_outer_ray, "Lost valid wide-angle corners");

        // A DMA producer can recycle both borrowed images immediately after process().
        std::fill(input.left.begin(), input.left.end(), 0);
        std::fill(input.right.begin(), input.right.end(), 0);
        const auto second = session.Process(next.GetImages(50000000));
        const auto inputs = session.GetPoseInputs(0);
        Require(second.image_pose.tracking_from_body && inputs.size() >= 12 &&
                inputs.size() == second.diagnostics.pose_inputs.size(),
            "Recycling the previous stereo pair lost temporal support");
        for (const auto& point : inputs) {
            const auto source = std::find_if(features.begin(), features.end(),
                [&](const auto& feature) { return feature.track_id == point.track_id; });
            Require(source != features.end() && point.sensor_id == 0 &&
                    std::abs(source->pixel[0] - point.pixel[0]) < 0.05F &&
                    std::abs(source->pixel[1] - point.pixel[1]) < 0.05F,
                "Stationary PnP observation was not projected back to its sensor pixel");
        }
    }
    Require(setenv(kFisheyeSetting, "0", 1) == 0, "Cannot select dense fisheye mode");
    {
        sl::Session reference(rig, options);
        const auto dense = reference.GetStereoProjection();
        Require(dense.left.focal_length_px == projection.left.focal_length_px &&
                dense.left.principal_point_px == projection.left.principal_point_px &&
                dense.rectified_from_left == projection.rectified_from_left &&
                std::abs(dense.baseline_m - projection.baseline_m) < 1e-8,
            "Sparse tracking changed the rectified camera geometry");
        const auto result = reference.Process(next.GetImages(0));
        Require(result.image_pose.tracking_from_body &&
                !HasDiagnosticFlag(result, "tracking.frontend.sparse_fisheye"),
            "Dense fisheye compatibility mode failed");
    }
    Require(
        (had_setting ? setenv(kFisheyeSetting, saved.c_str(), 1) : unsetenv(kFisheyeSetting)) == 0,
        "Cannot restore fisheye mode");
}

// A detached stereo job starts from an ordinary tracking frame. Once the
// worker has triangulated it, its original timestamp must appear in the map.
void CheckDeferredMapping() {
    sl::Options options;
    options.input_mode = sl::InputMode::kStereoInertial;
    options.allow_stationary_initialization = true;
    options.export_features = true;
    options.mapping.enabled = true;
    options.mapping.asynchronous = false;
    sl::Session session(MakeRig(), options);
    const StereoInput input;
    // Hide the same half of the scene in both eyes during bootstrap (8 px disparity).
    StereoInput masked = input;
    for (int row = 0; row < 240; ++row) {
        std::fill_n(masked.left.begin() + row * 320 + 160, 160, 0);
        std::fill_n(masked.right.begin() + row * 320 + 152, 168, 0);
    }
    bool checked_landmarks = false;
    std::int64_t next_imu = 0;
    std::optional<std::int64_t> initialized;
    constexpr auto kFrameNs = 50'000'000LL;
    constexpr auto kRevealDelayNs = 500'000'000LL;
    // Include the 3 s sensor-time keyframe trigger and a full bridge interval.
    constexpr auto kObservationNs = 4'500'000'000LL;
    for (int frame = 0; frame < 180; ++frame) {
        const auto stamp = frame * kFrameNs;
        while (next_imu <= stamp) {
            sl::InertialSample sample;
            sample.timestamp_ns = next_imu;
            sample.acceleration_m_s2[2] = 9.81F;
            session.SubmitImu(sample);
            next_imu += 5'000'000;
        }
        const bool revealed = initialized && stamp - *initialized >= kRevealDelayNs;
        // The first image after adoption must already track the newly visible area.
        // A later synchronous refresh could otherwise hide a rejected set of new IDs.
        const auto previous = session.GetTrajectory(1);
        const auto result = session.Process((revealed ? input : masked).GetImages(stamp));
        Require(result.map_error.empty(), "Map submission failed");
        if (!checked_landmarks && revealed && !previous.empty() &&
            previous.back().timestamp_ns >= *initialized + kRevealDelayNs) {
            const auto features = session.GetFeatures(0);
            Require(result.imu_fusion_active &&
                    std::any_of(features.begin(), features.end(),
                        [](const auto& point) { return point.pixel[0] > 200; }),
                "New stereo landmarks did not reach live tracking");
            checked_landmarks = true;
        }
        if (result.imu_fusion_active && !initialized)
            initialized = stamp;
        if (initialized && stamp - *initialized >= kObservationNs)
            break;
        // Let the real worker finish before its eight-frame bridge expires.
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    const auto poses = session.GetTrajectory();
    Require(checked_landmarks, "No keyframe adopted after revealing the scene");
    Require(initialized && !poses.empty() &&
            poses.back().timestamp_ns > *initialized + kObservationNs / 2,
        "Post-initialization stereo keyframes never reached the global map");
}

void CheckKeyframeWorker(bool allow_background, bool expect_worker) {
    sl::Options options;
    options.input_mode = sl::InputMode::kStereoInertial;
    options.allow_stationary_initialization = true;
    options.export_quality = true;
    options.asynchronous_processing = allow_background;
    sl::Session session(MakeRig(), options);
    const StereoInput input;
    const auto id = session.GetStatus().session_id;
    for (int epoch = 0; epoch < (expect_worker ? 2 : 1); ++epoch) {
        bool outstanding = false, saw_adoption = false, saw_sync_keyframe = false;
        std::int64_t next_imu_ns = 0;
        // A stationary sequence needs two 3 s refresh intervals after bootstrap.
        // The frame-count stride does not bound this sensor-time policy.
        constexpr int kFrameLimit = 240;
        for (int frame = 0; frame < kFrameLimit; ++frame) {
            const auto stamp = frame * 50'000'000LL;
            while (next_imu_ns <= stamp) {
                sl::InertialSample sample;
                sample.timestamp_ns = next_imu_ns;
                sample.acceleration_m_s2[2] = 9.81F;
                session.SubmitImu(sample);
                next_imu_ns += 5'000'000;
            }
            const auto result = session.Process(input.GetImages(stamp));
            const auto status = session.GetStatus();
            if (!result.image_pose.tracking_from_body || result.image_pose.timestamp_ns != stamp ||
                status.latest_image_timestamp_ns != stamp ||
                status.last_visual_pose_timestamp_ns != stamp) {
                std::cerr << "Keyframe failure: background=" << allow_background
                        << " worker=" << expect_worker << " epoch=" << epoch << " frame=" << frame
                        << " input=" << stamp << " pose=" << result.image_pose.timestamp_ns
                        << " pose_valid=" << result.image_pose.tracking_from_body.has_value()
                        << " latest=" << status.latest_image_timestamp_ns.value_or(-1)
                        << " visual=" << status.last_visual_pose_timestamp_ns.value_or(-1)
                        << " reason=" << static_cast<int>(status.local_reason) << '\n';
                throw std::runtime_error(
                    "Keyframe processing published a missing or historical image pose");
            }
            Require(HasDiagnosticFlag(result, "tracking.estimator.async_keyframe_enabled") ==
                    expect_worker,
                "Incorrect SDK keyframe worker activation");
            const bool submitted =
                HasDiagnosticFlag(result, "tracking.estimator.async_keyframe_submitted");
            const bool adopted =
                HasDiagnosticFlag(result, "tracking.estimator.async_keyframe_adopted");
            if (!result.imu_fusion_active) {
                Require(
                    !submitted && !adopted, "Visual bootstrap reported keyframe worker activity");
                Require(!status.last_fused_pose_timestamp_ns,
                    "Keyframe sequence lost fusion or restored a previous epoch");
                if (allow_background)
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }
            Require(status.last_fused_pose_timestamp_ns == stamp,
                "Keyframe processing rolled back fused pose time");
            if (!expect_worker) {
                Require(!submitted && !adopted, "Synchronous session reported worker activity");
                if (HasDiagnosticFlag(result, "tracking.estimator.full_window") &&
                    !HasDiagnosticFlag(result, "tracking.estimator.initialized_now")) {
                    saw_sync_keyframe = true;
                    break;
                }
            } else {
                if (adopted) {
                    Require(outstanding, "Adopted a keyframe without a submission in this epoch");
                    saw_adoption = true;
                    outstanding = false;
                }
                outstanding |= submitted;
                // Reset after a submission not yet adopted; a ready result is just as stale
                // across reset as one still being computed. Restart the input clock at zero.
                if (saw_adoption && (epoch != 0 || outstanding))
                    break;
                if (outstanding)
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        Require(expect_worker ? saw_adoption : saw_sync_keyframe,
            "Did not observe the expected post-initialization keyframe path");
        if (expect_worker && epoch == 0) {
            Require(outstanding, "No outstanding submission to exercise reset");
            session.Reset();
            const auto reset = session.GetStatus();
            Require(reset.session_id == id && reset.local_reset_id == 1 &&
                    !reset.latest_image_timestamp_ns && !reset.last_fused_pose_timestamp_ns,
                "Keyframe reset retained the old pose epoch");
        }
    }
}

// Feed the synthetic 20 Hz sensor at its capture rate. Otherwise all eight seconds
// of samples can arrive before the K3 initialization worker finishes its first solve.
template <class ImuFeeder>
std::int64_t InitializeForOcclusion(
    sl::Session& session, const StereoInput& input, const ImuFeeder& imu_to) {
    constexpr auto kFramePeriod = std::chrono::milliseconds(50);
    constexpr auto kFrameNs = std::chrono::duration_cast<std::chrono::nanoseconds>(kFramePeriod);
    constexpr int kInitializationFrames = 160;
    std::int64_t stamp = 0;
    for (int frame = 0; frame < kInitializationFrames; ++frame) {
        const auto next = std::chrono::steady_clock::now() + kFramePeriod;
        imu_to(stamp);
        const auto result = session.Process(input.GetImages(stamp));
        stamp += kFrameNs.count();
        if (result.imu_fusion_active && result.image_pose.tracking_from_body)
            return stamp;
        std::this_thread::sleep_until(next);
    }
    throw std::runtime_error("Synthetic stationary VIO did not initialize before the occlusion");
}

void CheckRecoverBeforeReset() {
    sl::Options options;
    options.input_mode = sl::InputMode::kStereoInertial;
    options.allow_stationary_initialization = true;
    options.export_quality = true;
    sl::Session session(MakeRig(), options);
    session.ConfigureRobotFrame({});
    const StereoInput input;
    const StereoInput scene(54321);
    StereoInput blank;
    std::fill(blank.left.begin(), blank.left.end(), 0);
    std::fill(blank.right.begin(), blank.right.end(), 0);
    std::int64_t next_imu_ns = 0;
    auto imu_to = [&](std::int64_t stamp) {
        while (next_imu_ns <= stamp) {
            sl::InertialSample sample;
            sample.timestamp_ns = next_imu_ns;
            sample.acceleration_m_s2[2] = 9.81F;
            session.SubmitImu(sample);
            next_imu_ns += 5000000;
        }
    };
    auto stamp = InitializeForOcclusion(session, input, imu_to);
    const auto before = session.GetRobotState();
    // Complete occlusion: the frontend throws on every frame for longer than the
    // one-second bridge deadline. Recovery before reset is on by default, so the
    // session must schedule forced keyframes instead of rebuilding the world
    // frame on the first deadline: a pending forced keyframe has to reach the
    // frontend.
    const auto loss_start = stamp;
    for (; stamp < loss_start + 2'000'000'000LL; stamp += 50000000LL) {
        imu_to(stamp);
        session.Process(blank.GetImages(stamp));
        Require(session.GetStatus().local_reset_id == before.local_reset_id,
            "Bridge recovery reset the world frame while it still had attempts");
    }
    // The occlusion ends inside the recovery window. The stale reference chain
    // cannot track this new scene, so the forced keyframe must be re-acquired
    // from the current stereo pair and resume fusion in the same epoch.
    bool recovered = false;
    for (int frame = 0; frame < 20 && !recovered; ++frame, stamp += 50000000LL) {
        imu_to(stamp);
        const auto result = session.Process(scene.GetImages(stamp));
        recovered = result.imu_fusion_active && result.image_pose.tracking_from_body.has_value();
    }
    Require(recovered, "Forced keyframe did not restore fusion after the occlusion");
    const auto after = session.GetStatus();
    Require(after.local_reset_id == before.local_reset_id &&
            after.local_tracking == sl::LocalTrackingStatus::kVisualInertial,
        "Recovered tracking changed the world frame");
}

void CheckRecoverDisabled() {
    sl::Options options;
    options.input_mode = sl::InputMode::kStereoInertial;
    options.allow_stationary_initialization = true;
    sl::Session session(MakeRig(), options);
    const StereoInput input;
    StereoInput blank;
    std::fill(blank.left.begin(), blank.left.end(), 0);
    std::fill(blank.right.begin(), blank.right.end(), 0);
    std::int64_t next_imu_ns = 0;
    auto imu_to = [&](std::int64_t stamp) {
        while (next_imu_ns <= stamp) {
            sl::InertialSample sample;
            sample.timestamp_ns = next_imu_ns;
            sample.acceleration_m_s2[2] = 9.81F;
            session.SubmitImu(sample);
            next_imu_ns += 5000000;
        }
    };
    auto stamp = InitializeForOcclusion(session, input, imu_to);
    const auto before = session.GetStatus();
    // With VIO_RECOVER_BEFORE_RESET=0 the bridge deadline rebuilds the epoch on
    // the first timeout instead of scheduling recovery keyframes.
    const auto loss_start = stamp;
    bool rebuilt = false;
    for (; stamp < loss_start + 1'500'000'000LL; stamp += 50000000LL) {
        imu_to(stamp);
        session.Process(blank.GetImages(stamp));
        const auto status = session.GetStatus();
        if (status.local_reset_id == before.local_reset_id + 1) {
            rebuilt = true;
            Require(status.local_reason == sl::LocalTrackingReason::kTrackingTimeout,
                "VIO_RECOVER_BEFORE_RESET=0 reset for a different reason");
            break;
        }
        Require(status.local_reset_id == before.local_reset_id && !rebuilt,
            "VIO_RECOVER_BEFORE_RESET=0 reset more than once");
    }
    Require(rebuilt, "VIO_RECOVER_BEFORE_RESET=0 must rebuild the epoch at the bridge deadline");
}

void CheckLineDetectionWorker() {
    const StereoInput input;
    for (bool allow_background : {false, true}) {
        sl::Options options;
        options.export_quality = true;
        options.asynchronous_processing = allow_background;
        sl::Session session(MakeRig(), options);
        for (int frame = 0; frame < 2; ++frame) {
            const auto result = session.Process(input.GetImages(frame * 50000000LL));
            const auto& metrics = result.diagnostics.metrics;
            const auto parallel =
                std::find_if(metrics.begin(), metrics.end(), [](const auto& item) {
                    return item.name == "tracking.frontend.line_detection_parallel";
                });
            const bool expected = SPACEMIT_VSLAM_PARALLEL_LSD && allow_background && frame != 0;
            Require(parallel != metrics.end() && parallel->value == (expected ? 1.0 : 0.0),
                "LSD worker activation disagrees with build or session settings");
        }
    }
}

// Each caller owns one session. Overlap frontend telemetry and reset with the other
// session's keyframes so a thread sanitizer can also check for shared mutable state.
void CheckConcurrentSessions() {
    const StereoInput input;
    const auto track = [&](int reset_frame) {
        sl::Session session(MakeRig());
        const auto id = session.GetStatus().session_id;
        for (int frame = 0; frame < 6; ++frame) {
            if (frame == reset_frame)
                session.Reset();
            const auto stamp = frame * 100000000LL;
            const auto result = session.Process(input.GetImages(stamp));
            const auto status = session.GetStatus();
            Require(result.image_pose.tracking_from_body.has_value() && status.session_id == id &&
                    status.latest_image_timestamp_ns == stamp &&
                    status.local_reset_id == (frame >= reset_frame ? 1U : 0U),
                "Independent sessions lost their frame or reset state");
        }
        return id;
    };
    auto first = std::async(std::launch::async, track, 2);
    const auto second = track(4);
    Require(first.get() != second, "Concurrent sessions shared an identity");
}

// A blank first frame in a new tracking reference cannot inherit the old pose.
void CheckResetPose(bool automatic) {
    sl::Options options;
    options.input_mode = sl::InputMode::kStereoInertial;
    sl::Session session(MakeRig(), options);
    StereoInput input;
    sl::InertialSample sample;
    sample.acceleration_m_s2[2] = 9.81F;
    sample.timestamp_ns = 100000000;
    session.SubmitImu(sample);
    const auto first = session.Process(input.GetImages(sample.timestamp_ns));
    Require(first.image_pose.tracking_from_body.has_value(),
        "Reset test requires a previous visual pose");
    if (automatic)
        session.Process(input.GetImages(300000000));
    else
        session.Reset();
    Require(session.GetStatus().local_reset_id == 1, "Expected a new tracking reference");

    std::fill(input.left.begin(), input.left.end(), 0);
    std::fill(input.right.begin(), input.right.end(), 0);
    sample.timestamp_ns = 400000000;
    session.SubmitImu(sample);
    const auto lost = session.Process(input.GetImages(sample.timestamp_ns));
    const auto status = session.GetStatus();
    Require(status.local_reset_id == 1 &&
            status.local_reason == sl::LocalTrackingReason::kVisualTrackingFailed &&
            status.local_tracking == sl::LocalTrackingStatus::kUnavailable &&
            !lost.image_pose.tracking_from_body && !lost.visual_only_fallback,
        "Reset reused a fallback pose from a different tracking reference");
}

void CheckNativeTrajectoryExport() {
    namespace fs = std::filesystem;
    const auto root = fs::current_path() / ("sdk-trajectory-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    Require(fs::create_directory(root), "Cannot reserve a trajectory test directory");
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(root, ignored);
        }
    } cleanup{root};
    const auto graph = root / "pose_graph";
    sl::Options options;
    options.mapping.enabled = true;
    options.mapping.asynchronous = false;
    options.asynchronous_keyframes = false;
    options.mapping.trajectory_limit = 1;
    options.mapping.telemetry_directory = graph.string();
    // Legacy caller settings cannot enable descriptor extraction during pose estimation.
    options.mapping.loop_verify_learned = true;
    options.mapping.learned_feature_manifest = (root / "missing.json").string();
    sl::Session mapping(MakeRig(), options, sl::MapOutput::kTrajectoryOnly);
    const StereoInput input;
    constexpr std::int64_t kStartNs = 4878601073123LL;
    constexpr std::int64_t kPeriodNs = 100000000LL;
    for (int frame = 0; frame < 14; ++frame)
        mapping.Process(input.GetImages(kStartNs + frame * kPeriodNs));
    std::vector<std::int64_t> admitted;
    const auto poses = mapping.FinalizeTrajectory(&admitted);
    Require(poses.size() >= 2 && poses.size() == admitted.size() &&
                mapping.GetTrajectory().size() == 1,
            "Final trajectory was truncated to the display history");
    for (std::size_t i = 0; i < poses.size(); ++i)
        Require(poses[i].timestamp_ns == admitted[i] &&
                    (admitted[i] - kStartNs) % kPeriodNs == 0,
                "Native export changed the exposure time");
    Require(fs::is_regular_file(graph / "keyframes_map.tum") &&
                fs::is_regular_file(graph / "summary.json") && !fs::exists(graph / "map.bin"),
            "Trajectory export did not finish independently of the localization archive");
    sl::Session builder(MakeRig());
    RequireThrows<std::logic_error>([&] { builder.FinalizeTrajectory(); });
    RequireThrows<std::logic_error>([&] {
        mapping.BuildLocalizationMap({(root / "archive").string()}, poses,
            [&](std::int64_t stamp) { return input.GetImages(stamp); });
    });
    RequireThrows<std::invalid_argument>([&] {
        builder.BuildLocalizationMap({graph.string()}, poses,
            [&](std::int64_t stamp) { return input.GetImages(stamp); });
    });
}

void CheckTelemetryReset() {
    namespace fs = std::filesystem;
    auto directory = (fs::temp_directory_path() / "vslam_test_XXXXXX").string();
    Require(::mkdtemp(directory.data()) != nullptr, "Cannot create telemetry test directory");

    struct Cleanup {
        fs::path root;

        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(root, ignored);
        }
    } cleanup{directory};

    sl::Options options;
    options.input_mode = sl::InputMode::kStereoInertial;
    options.mapping.enabled = true;
    const auto root = cleanup.root / "logs";
    options.mapping.telemetry_directory = root.string();
    {
        sl::Session session(MakeRig(), options);
        session.Reset();
        session.Process(StereoInput().GetImages(100000000));
        Require(session.GetStatus().local_reset_id == 2, "IMU gap must reset the backend");
    }
    int runs = 0;
    for (const auto& entry : fs::directory_iterator(root)) {
        Require(entry.is_directory() && fs::is_regular_file(entry.path() / "events.jsonl") &&
                fs::is_regular_file(entry.path() / "summary.json"),
            "A reset lost an earlier backend's diagnostic files");
        ++runs;
    }
    Require(runs == 3, "Each backend instance needs a separate telemetry directory");
}

void CheckMappingIsNotPublishedLocalization() {
    sl::Options options;
    options.mapping.enabled = true;
    options.mapping.asynchronous = false;
    sl::Session session(MakeRig(), options);
    const StereoInput input;
    for (int frame = 0; frame < 4; ++frame) {
        const auto result = session.Process(input.GetImages(frame * 100000000LL));
        Require(result.map_pose.has_value(), "Synthetic online map pose unavailable");
        Require(!session.GetStatus().global_reference_valid,
            "Online optimized pose falsely certified released-map localization");
    }
    session.Reset();
    Require(!session.GetStatus().global_reference_valid, "Reset retained a global reference");
}

// Online snapshots must still support a complete ORB save and query without ONNX.
void CheckOrbSnapshot() {
    namespace fs = std::filesystem;
    const auto path = fs::current_path() /
        ("sdk-map-round-trip-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    struct Cleanup {
        fs::path path;

        ~Cleanup() {
            std::error_code ignored;
            fs::remove(path / "map.yaml", ignored);
            fs::remove(path / ".pending.yaml", ignored);
            fs::remove(path, ignored);
        }
    } cleanup{path};

    sl::Options options;
    options.mapping.enabled = true;
    options.mapping.asynchronous = false;
    sl::Session mapping(MakeRig(), options);
    const StereoInput input;
    for (int frame = 0; frame < 4; ++frame)
        mapping.Process(input.GetImages(frame * 100000000LL));
    std::promise<sl::SaveOutcome> saved;
    const auto save_id = mapping.SaveMap(
        {path.string()}, [&](sl::SaveOutcome result) { saved.set_value(std::move(result)); });
    const auto map = saved.get_future().get();
    if (map.status != sl::OperationStatus::kSucceeded)
        throw std::runtime_error("Map save failed: " + map.error);
    Require(save_id == map.task && !map.map.revision.empty() && !map.trajectory.empty(),
        "Save did not produce a versioned map and trajectory");

    sl::Session localization(MakeRig());
    localization.Process(input.GetImages(100000000LL));
    const auto observation = localization.CaptureObservation(input.GetImages(100000000LL));
    std::promise<sl::LocalizationOutcome> fixed;
    const auto query_id = localization.Relocalize({map.map, observation, {}, {}},
        [&](sl::LocalizationOutcome result) { fixed.set_value(std::move(result)); });
    const auto result = fixed.get_future().get();
    if (result.status != sl::OperationStatus::kSucceeded)
        throw std::runtime_error("Saved-map search failed: " + result.error);
    Require(query_id == result.task && result.source_timestamp_ns == 100000000LL &&
            result.session_id == localization.GetStatus().session_id &&
            result.local_reset_id == localization.GetStatus().local_reset_id &&
            result.map_from_body && result.map_from_tracking,
        "Search did not return geometry in the observation's tracking reference");
}

void CheckTrajectoryWithoutModels() {
    namespace fs = std::filesystem;
    const auto path = fs::current_path() /
        ("sdk-trajectory-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    struct Cleanup {
        fs::path path;

        ~Cleanup() {
            std::error_code ignored;
            fs::remove(path / "map.bin", ignored);
            fs::remove(path / ".pending.bin", ignored);
            fs::remove(path, ignored);
        }
    } cleanup{path};

    sl::Options options;
    options.mapping.enabled = true;
    options.mapping.asynchronous = false;
    sl::Session mapping(MakeRig(), options, sl::MapOutput::kTrajectoryOnly);
    const StereoInput input;
    for (int frame = 0; frame < 4; ++frame)
        mapping.Process(input.GetImages(frame * 100000000LL));
    std::promise<sl::SaveOutcome> saved;
    const auto save_id = mapping.SaveMap(
        {path.string()}, [&](sl::SaveOutcome result) { saved.set_value(std::move(result)); });
    const auto map = saved.get_future().get();
    Require(save_id == map.task && map.status == sl::OperationStatus::kFailed &&
            !fs::exists(path),
        "A trajectory-only session published an unconfigured localization map");
    Require(!mapping.FinalizeTrajectory().empty(), "No optimized keyframes after tracking");
    const auto stats = mapping.GetMapStats();
    Require(std::any_of(stats.metrics.begin(), stats.metrics.end(),
                [](const auto& metric) {
                    return metric.name == "mapping.optimization_count" && metric.value == 1;
                }),
        "Synchronous export did not finalize the graph before returning the map");

    sl::Session reset_session(MakeRig());
    const auto stale_observation = reset_session.CaptureObservation(input.GetImages(0));
    reset_session.Reset();
    std::promise<sl::LocalizationOutcome> stale;
    reset_session.Relocalize({{path.string(), ""}, stale_observation, {}, {}},
        [&](sl::LocalizationOutcome result) { stale.set_value(std::move(result)); });
    const auto rejected = stale.get_future().get();
    Require(rejected.status == sl::OperationStatus::kStaleObservation &&
            !rejected.map_from_tracking && !rejected.map_from_body,
        "Reset leaked a historical map localization result");
}

void CheckDepthProjection() {
    sl::CameraIntrinsics source{{5, 3}, {8, 8}, {2, 1}};
    sl::StereoProjection target{{{5, 3}, {2, 2}, {2, 1}}, 0.25, {1, 0, 0, 0, 1, 0, 0, 0, 1}};
    std::vector<float> depth(18, 0);
    depth[7] = 1;
    depth[8] = 4;
    depth[11] = 0.1F;  // Row padding.
    depth[12] = std::numeric_limits<float>::quiet_NaN();
    const auto projected =
        sl::ProjectDepthDisparity(depth.data(), depth.size(), 6, source, {}, target);
    Require(projected.size() == 15 && projected[7] == 0.5F &&
            std::count(projected.begin(), projected.end(), 0.0F) == 14,
        "Depth occlusion or padding mismatch");
    RequireThrows<std::invalid_argument>(
        [&] { sl::ProjectDepthDisparity(depth.data(), 16, 6, source, {}, target); });
    // A point on the source optical axis at 2 m translates to (1,0,2)
    // in the left camera and rotates to (0,1,2) in its rectified frame.
    std::fill(depth.begin(), depth.end(), 0);
    depth[8] = 2;
    sl::Pose left_from_depth;
    left_from_depth.translation_m[0] = 1;
    target.rectified_from_left = {0, -1, 0, 1, 0, 0, 0, 0, 1};
    const auto rotated =
        sl::ProjectDepthDisparity(depth.data(), depth.size(), 6, source, left_from_depth, target);
    Require(rotated[12] == 0.25F && std::count(rotated.begin(), rotated.end(), 0.0F) == 14,
        "Incorrect composition of depth extrinsics and left rectification");
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--sparse-fisheye") {
            CheckSparseFisheye();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--orb-snapshot") {
            CheckOrbSnapshot();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--deferred-mapping") {
            CheckDeferredMapping();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--recover-before-reset") {
            // The recovery knobs are process-wide (read once), so the mode runs
            // in its own process instead of toggling them inside the session.
            // Recovery before reset is on by default, so run under the defaults.
            Require(unsetenv("VIO_RECOVER_BEFORE_RESET") == 0 &&
                    unsetenv("VIO_RECAPTURE_KEYFRAME") == 0,
                "Cannot clear bridge recovery overrides");
            CheckRecoverBeforeReset();
            std::cout << "bridge recovery keeps the world frame PASS\n";
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--recover-disabled") {
            Require(setenv("VIO_RECOVER_BEFORE_RESET", "0", 1) == 0,
                "Cannot disable bridge recovery switch");
            CheckRecoverDisabled();
            std::cout << "bridge recovery switch restores the immediate reset PASS\n";
            return 0;
        }
        CheckSessionQueries();
        CheckConcurrentSessions();
        CheckStereoState();
        CheckDepthProjection();
        CheckInertialCoverage();
        CheckResetPose(false);
        CheckResetPose(true);
        CheckTelemetryReset();
        CheckNativeTrajectoryExport();
        // Keep the original full-window cadence assertions on the synchronous path.
        // No session or worker is alive while the process-local override is changed.
        const char* setting = std::getenv("VIO_ASYNC_KEYFRAMES");
        const bool had_setting = setting != nullptr;
        const std::string saved_setting = setting ? setting : "";
        Require(setenv("VIO_ASYNC_KEYFRAMES", "0", 1) == 0, "Cannot disable keyframe worker");
        CheckInertialFusion();
        CheckKeyframeWorker(true, false);
        Require(unsetenv("VIO_ASYNC_KEYFRAMES") == 0, "Cannot test default keyframe mode");
        CheckKeyframeWorker(true, SPACEMIT_VSLAM_KEYFRAME_SCHEDULING);
        Require(setenv("VIO_ASYNC_KEYFRAMES", "1", 1) == 0, "Cannot enable keyframe worker");
        CheckKeyframeWorker(false, false);
        CheckKeyframeWorker(true, SPACEMIT_VSLAM_KEYFRAME_SCHEDULING);
        Require((had_setting ? setenv("VIO_ASYNC_KEYFRAMES", saved_setting.c_str(), 1)
                            : unsetenv("VIO_ASYNC_KEYFRAMES")) == 0,
            "Cannot restore keyframe worker setting");
        CheckLineDetectionWorker();
        CheckMappingIsNotPublishedLocalization();
        CheckTrajectoryWithoutModels();
        std::cout << "SDK state availability, failure, IMU, reset and move contracts PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
