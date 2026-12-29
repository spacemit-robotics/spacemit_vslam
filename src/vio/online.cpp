/**
 * @file online.cpp
 * @brief Advance the visual-inertial estimator and manage its initialization window.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/online.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <atomic>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace vio {
namespace {
// Opt-in per-phase timing (SPACEMIT_VSLAM_PROFILE=timing). Averages over 60
// frames keep the output bounded while separating the fixed per-frame copies
// from the IMU history that grows toward the next keyframe.
struct TimingProfile {
    unsigned frames = 0;
    double total = 0, copy = 0, preint = 0, transient_copy = 0, opt = 0, reintegrate = 0;
    double max_total = 0, max_preint = 0;
    std::size_t preint_calls = 0, preint_samples = 0;
};

bool IsProfilingEnabled() {
    static const bool kProfilingEnabled = [] {
        const char* value = std::getenv("SPACEMIT_VSLAM_PROFILE");
        return value && std::string_view(value) == "timing";
    }();
    return kProfilingEnabled;
}

TimingProfile& GetProfile() {
    static thread_local TimingProfile profile;
    return profile;
}

template <class Clock>
double MsSince(typename Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// A stalled window solve is the field's dominant tracking loss, but the reason the
// Levenberg-Marquardt loop refused every step is invisible from the outside. Report a
// bounded number of stalls with the solver's own accounting so the failure can be
// attributed to conditioning, iteration budget or cost geometry.
void ReportSolveFailure(
    const char* site, const WindowResult& result, std::size_t states, std::size_t points) {
    static std::atomic<int> remaining{60};
    if (remaining.fetch_sub(1, std::memory_order_relaxed) <= 0)
        return;
    std::fprintf(stderr,
        "VIO_SDK_SOLVE_FAIL site=%s stop=%s iters=%d accepted=%d rejected=%d "
        "cost=%.9g->%.9g grad_inf=%.3e scaled_grad_inf=%.3e states=%zu points=%zu\n",
        site, WindowStopName(result.stop), result.iterations, result.accepted_steps,
        result.rejected_steps, result.initial_cost, result.final_cost, result.final_gradient_inf,
        result.final_scaled_gradient_inf, states, points);
}
}  // namespace

bool OnlineEstimator::PredictBodyRotation(TimeNs begin, TimeNs end,
    const std::vector<ImuSample>& interval, Eigen::Matrix3d* rotation) const {
    if (!rotation)
        throw std::runtime_error("null rotation prediction output");
    if (!initialized_ || !have_visual_state_)
        return false;
    if (begin < last_time_ || end <= begin || interval.empty() ||
        interval.front().time_ns != begin || interval.back().time_ns != end)
        throw std::runtime_error("rotation prediction requires exact frontend IMU interval");
    const auto delta = IntegrateImuNominal(interval, latest_visual_state_.gyro_bias,
        latest_visual_state_.accel_bias, options_.max_imu_gap_ns);
    *rotation = delta.rotation.conjugate().toRotationMatrix();
    return true;
}

bool OnlineEstimator::PredictBodyMotion(TimeNs time, const std::vector<ImuSample>& interval,
    Eigen::Matrix3d* rotation, Eigen::Vector3d* translation) const {
    if (!rotation || !translation)
        throw std::runtime_error("null motion prediction output");
    if (!initialized_ || !have_visual_state_)
        return false;
    if (time <= last_time_ || interval.empty() || interval.front().time_ns != last_time_ ||
        interval.back().time_ns != time)
        throw std::runtime_error("motion prediction requires exact incremental IMU interval");
    const auto& previous = latest_visual_state_;
    const auto delta = IntegrateImuNominal(
        interval, previous.gyro_bias, previous.accel_bias, options_.max_imu_gap_ns);
    const double dt = delta.duration_s;
    const Eigen::Vector3d position = previous.position + previous.velocity * dt +
        .5 * window_.gravity * dt * dt + previous.world_from_body * delta.position;
    const auto orientation = (previous.world_from_body * delta.rotation).normalized();
    *rotation = (orientation.conjugate() * previous.world_from_body).toRotationMatrix();
    *translation = orientation.conjugate() * (previous.position - position);
    return true;
}

namespace {
// Guards for the weak-support retry. Below the 12-observation floor the current
// state is only weakly constrained, so a solve is accepted only when it stays
// close to the IMU-propagated seed and still explains the observations.
// Rejecting keeps the previous behaviour: the frame fails and the caller falls
// back to the visual-only pose.
struct WeakSupportLimits {
    double position_m = 0.05;
    double rotation_rad = 2.0 * 3.14159265358979323846 / 180.0;
    double velocity_m_s = 0.10;
    double gyro_bias = 0.05;
    double accel_bias = 0.5;
    double residual_px = 2.0;
};

bool WeakSupportAccepted(const WindowProblem& problem, const InertialState& seed,
    const WindowResult& optimization, const WeakSupportLimits& limits) {
    if (optimization.accepted_steps == 0)
        return false;
    const auto& state = problem.states.back();
    if (!state.position.allFinite() || !state.velocity.allFinite() ||
        !state.world_from_body.coeffs().allFinite())
        return false;
    if ((state.position - seed.position).norm() > limits.position_m)
        return false;
    if (state.world_from_body.angularDistance(seed.world_from_body) > limits.rotation_rad)
        return false;
    if ((state.velocity - seed.velocity).norm() > limits.velocity_m_s)
        return false;
    if ((state.gyro_bias - seed.gyro_bias).norm() > limits.gyro_bias ||
        (state.accel_bias - seed.accel_bias).norm() > limits.accel_bias)
        return false;
    std::vector<double> residuals;
    const std::size_t last = problem.states.size() - 1;
    for (const auto& observation : problem.observations) {
        if (observation.state != last)
            continue;
        if (observation.camera >= problem.cameras.size() ||
            observation.point >= problem.points.size())
            return false;
        const auto& camera = problem.cameras[observation.camera];
        try {
            const auto factor = Reproject(state, problem.points[observation.point],
                observation.pixel, camera.intrinsics, camera.extrinsics, observation.sigma);
            residuals.push_back(factor.residual.norm() * observation.sigma);
        } catch (const std::runtime_error&) {
            return false;
        }
    }
    if (residuals.empty())
        return false;
    std::sort(residuals.begin(), residuals.end());
    return residuals[residuals.size() / 2] <= limits.residual_px;
}

// Enabled by default: a tracked frame below the 12-observation floor is solved
// with the reduced floor and the weak-support guards; VIO_WEAK_SUPPORT=0
// restores the hard rejection. Read per call so tests and field runs can flip
// it; the branch only runs when a frame already failed the floor, so this is
// not a hot path.
bool WeakSupportEnabled() {
    const char* value = std::getenv("VIO_WEAK_SUPPORT");
    return !(value && value[0] == '0' && value[1] == '\0');
}

// Preserve the original admission order when every initialization view already
// has enough budgeted tracks. Otherwise reserve support across the whole window
// before filling the remaining slots with persistent/recent landmarks.
std::vector<std::uint64_t> InitializationTrackBudget(
    const std::vector<OnlineFrame>& frames, std::size_t budget) {
    std::set<std::uint64_t> original;
    for (const auto& frame : frames)
        for (const auto& track : frame.tracks)
            if (original.size() < budget)
                original.insert(track.id);
    bool covered = true;
    std::map<std::uint64_t, std::pair<std::size_t, std::size_t>> frequency;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        std::size_t count = 0;
        for (const auto& track : frames[i].tracks) {
            count += original.count(track.id);
            auto& entry = frequency[track.id];
            ++entry.first;
            entry.second = i;
        }
        covered = covered && count >= 12;
    }
    if (covered)
        return {};
    std::set<std::uint64_t> selected;
    for (const auto& frame : frames) {
        std::vector<Eigen::Vector2d> pixels;
        for (const auto& track : frame.tracks)
            if (selected.count(track.id))
                pixels.push_back(track.left);
        while (pixels.size() < 12) {
            const StereoTrackMeasurement* best = nullptr;
            std::size_t best_frequency = 0;
            double best_distance = -1;
            for (const auto& track : frame.tracks) {
                if (selected.count(track.id))
                    continue;
                double distance = std::numeric_limits<double>::infinity();
                for (const auto& pixel : pixels)
                    distance = std::min(distance, (track.left - pixel).squaredNorm());
                const auto count = frequency.at(track.id).first;
                if (!best || count > best_frequency ||
                    (count == best_frequency && distance > best_distance) ||
                    (count == best_frequency && distance == best_distance && track.id < best->id)) {
                    best = &track;
                    best_frequency = count;
                    best_distance = distance;
                }
            }
            if (!best || selected.size() >= budget)
                throw EstimationFailure("initialization track budget cannot cover every view");
            selected.insert(best->id);
            pixels.push_back(best->left);
        }
    }
    std::vector<std::uint64_t> ranked;
    for (const auto& entry : frequency)
        ranked.push_back(entry.first);
    std::sort(ranked.begin(), ranked.end(), [&](auto lhs, auto rhs) {
        if (frequency.at(lhs) != frequency.at(rhs))
            return frequency.at(lhs) > frequency.at(rhs);
        return lhs < rhs;
    });
    for (auto id : ranked)
        if (selected.size() < budget)
            selected.insert(id);
    return {selected.begin(), selected.end()};
}

PoseSample Pose(TimeNs time_ns, const InertialState& body_state) {
    return {time_ns, body_state.position, body_state.world_from_body};
}

void ValidateFrame(const OnlineFrame& frame, bool have_frame, TimeNs previous, TimeNs gap) {
    if (frame.time_ns < 0 || (have_frame && frame.time_ns <= previous) ||
        frame.visual_body_pose.time_ns != frame.time_ns ||
        !frame.visual_body_pose.position.allFinite() ||
        !frame.visual_body_pose.orientation.coeffs().allFinite() ||
        std::abs(frame.visual_body_pose.orientation.norm() - 1) > 1e-8 ||
        frame.tracks.size() < 12 || frame.tracks.size() > 1000)
        throw std::runtime_error("invalid online frame, pose or stereo support");
    std::vector<std::uint64_t> ids;
    for (const auto& track : frame.tracks) {
        if (!track.id || !track.left.allFinite() || !track.right.allFinite() ||
            !track.point_in_left.allFinite() || track.point_in_left.z() <= 0 ||
            (frame.keyframe && !track.has_stereo))
            throw std::runtime_error("invalid online stereo track");
        ids.push_back(track.id);
    }
    if (frame.lines.size() > 80)
        throw std::runtime_error("online line budget exceeded");
    for (const auto& line : frame.lines) {
        if (line.support_ids.size() < 3 || line.support_ids.size() > 1000 ||
            !std::is_sorted(line.support_ids.begin(), line.support_ids.end()) ||
            !line.support_ids.front() ||
            std::adjacent_find(line.support_ids.begin(), line.support_ids.end()) !=
                line.support_ids.end() ||
            !line.left_first.allFinite() || !line.left_second.allFinite() ||
            (line.left_first - line.left_second).norm() < 5 || (frame.keyframe && !line.has_stereo))
            throw std::runtime_error("invalid online line measurement");
        if (line.has_stereo) {
            ValidateSpatialLine(line.line_in_left);
            if (!line.right_first.allFinite() || !line.right_second.allFinite() ||
                (line.right_first - line.right_second).norm() < 5)
                throw std::runtime_error("invalid stereo line endpoints");
        }
    }
    std::sort(ids.begin(), ids.end());
    for (const auto& line : frame.lines)
        for (auto id : line.support_ids)
            if (!std::binary_search(ids.begin(), ids.end(), id))
                throw std::runtime_error("line support ID absent from frame tracks");
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end())
        throw std::runtime_error("duplicate online track ID");
    if (!have_frame) {
        if (!frame.imu_from_previous.empty())
            throw std::runtime_error("first frame cannot contain IMU interval");
    } else {
        const auto& samples = frame.imu_from_previous;
        if (samples.size() < 3 || samples.front().time_ns != previous ||
            samples.back().time_ns != frame.time_ns)
            throw std::runtime_error(
                "online IMU interval requires exact endpoints and >=3 samples");
        // Also validates every sample and gap before any estimator state changes.
        IntegrateImuNominal(samples, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), gap);
    }
}

// Test adjacent observations of the same landmark in the left image. A stereo
// detection without a temporal correspondence provides no stillness evidence.
bool IsPixelMotionStatic(const OnlineFrame& previous, const OnlineFrame& current) {
    std::map<std::uint64_t, Eigen::Vector2d> pixels;
    for (const auto& measurement : previous.tracks)
        pixels.emplace(measurement.id, measurement.left);
    std::vector<double> motion;
    for (const auto& measurement : current.tracks) {
        auto it = pixels.find(measurement.id);
        if (it != pixels.end())
            motion.push_back((it->second - measurement.left).norm());
    }
    if (motion.size() < 30)
        return false;
    std::sort(motion.begin(), motion.end());
    return (motion[(motion.size() - 1) / 2] + motion[motion.size() / 2]) * 0.5 <= 1.5;
}

// Each stereo landmark supplies an independent depth for checking later views.
// Retain the first observation so small, systematic pose errors can accumulate
// across the window. Missing correspondences provide no evidence of contradiction.
void CheckBootstrapReprojections(
    const std::vector<OnlineFrame>& frames, const WindowCamera& left, double pixel_sigma) {
    std::map<std::uint64_t, Eigen::Vector3d> anchors;
    // Both the source and target pixels carry measurement noise.
    const double gate_squared = 2.0 * 9.0 * pixel_sigma * pixel_sigma;
    for (const auto& frame : frames) {
        const auto& pose = frame.visual_body_pose;
        const Eigen::Quaterniond world_from_camera =
            pose.orientation * left.extrinsics.body_from_camera;
        const Eigen::Vector3d origin =
            pose.position + pose.orientation * left.extrinsics.camera_origin_in_body;
        std::size_t shared = 0, inliers = 0;
        for (const auto& track : frame.tracks) {
            const auto it = anchors.find(track.id);
            if (it == anchors.end()) {
                anchors.emplace(track.id, origin + world_from_camera * track.point_in_left);
                continue;
            }
            ++shared;
            const Eigen::Vector3d point = world_from_camera.conjugate() * (it->second - origin);
            if (point.z() <= 0)
                continue;
            const auto& intrinsics = left.intrinsics;
            const Eigen::Vector2d pixel(intrinsics.fx * point.x() / point.z() + intrinsics.cx,
                intrinsics.fy * point.y() / point.z() + intrinsics.cy);
            if ((pixel - track.left).squaredNorm() <= gate_squared)
                ++inliers;
        }
        if (shared >= 12 && 2 * inliers <= shared)
            throw std::runtime_error("inconsistent bootstrap landmark reprojections");
    }
}

// The live optimizer admits at most 20 states. Keep both endpoints and all
// intervening IMU samples when selecting its visual keyframes.
std::vector<OnlineFrame> SelectBootstrapFrames(
    const std::vector<OnlineFrame>& history, std::size_t begin, std::size_t budget) {
    const auto span = history.size() - begin;
    const auto count = std::min(span, budget);
    std::vector<OnlineFrame> frames{history[begin]};
    frames.front().imu_from_previous.clear();
    auto previous = begin;
    for (std::size_t k = 1; k < count; ++k) {
        const auto index = begin + k * (span - 1) / (count - 1);
        frames.push_back(history[index]);
        auto& imu = frames.back().imu_from_previous;
        imu = history[previous + 1].imu_from_previous;
        for (auto j = previous + 2; j <= index; ++j) {
            const auto& part = history[j].imu_from_previous;
            imu.insert(imu.end(), part.begin() + 1, part.end());
        }
        previous = index;
    }
    return frames;
}
}  // namespace

OnlineEstimator::OnlineEstimator(
    const WindowCamera& left, const WindowCamera& right, const OnlineOptions& options)
    : options_(options) {
    if (options.initialization_frames < 8 || options.initialization_frames > 20 ||
        options.window_states < 3 || options.window_states > 20 || options.max_points < 12 ||
        options.max_points > 1000 || options.max_imu_gap_ns <= 0 ||
        options.max_pending_keyframe_interval_ns <= 0 || options.max_lines < 1 ||
        options.max_lines > 80 || !std::isfinite(options.line_sigma) || options.line_sigma <= 0)
        throw std::runtime_error("invalid online estimator capacity");
    for (double value : {options.gyro_noise, options.accel_noise, options.gyro_walk,
            options.accel_walk, options.pixel_sigma})
        if (!std::isfinite(value) || value <= 0)
            throw std::runtime_error("online noise must be positive");
    // Use the factor's normal input checks for both calibrated cameras.
    for (const auto& camera : {left, right}) {
        const Eigen::Vector3d point = camera.extrinsics.camera_origin_in_body +
            camera.extrinsics.body_from_camera * Eigen::Vector3d(0, 0, 4);
        Reproject(
            InertialState{}, point, Eigen::Vector2d::Zero(), camera.intrinsics, camera.extrinsics);
    }
    const Eigen::Vector3d left_to_right = left.extrinsics.body_from_camera.conjugate() *
        (right.extrinsics.camera_origin_in_body - left.extrinsics.camera_origin_in_body);
    if (left.extrinsics.body_from_camera.angularDistance(right.extrinsics.body_from_camera) >
            1e-8 ||
        (left_to_right - Eigen::Vector3d(left.intrinsics.baseline_m, 0, 0)).norm() > 1e-8 ||
        left.intrinsics.baseline_m <= 0 || left.intrinsics.fx != right.intrinsics.fx ||
        left.intrinsics.fy != right.intrinsics.fy || left.intrinsics.cx != right.intrinsics.cx ||
        left.intrinsics.cy != right.intrinsics.cy)
        throw std::runtime_error("online estimator requires calibrated rectified stereo");
    window_.cameras = {left, right};
}

void OnlineEstimator::ResetInitializationTimeline() {
    if (initialized_)
        throw std::logic_error("cannot clear initialization timeline after bootstrap");
    *this = OnlineEstimator(window_.cameras[0], window_.cameras[1], options_);
}

OnlineResult OnlineEstimator::Process(const OnlineFrame& frame) {
    static std::atomic<std::uint64_t> est_frames{0}, est_keyframes{0};
    const std::uint64_t est_index = est_frames.fetch_add(1, std::memory_order_relaxed);
    if (frame.keyframe)
        ++est_keyframes;
    if (initialization_prepared_)
        throw std::runtime_error("finish prepared initialization before processing more frames");
    ValidateFrame(frame, have_frame_, last_time_, options_.max_imu_gap_ns);
    const bool profiling = IsProfilingEnabled();
    auto& profile = GetProfile();
    const auto profile_start =
        profiling ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto candidate = *this;
    if (profiling)
        profile.copy += MsSince<std::chrono::steady_clock>(profile_start);
    auto merged = frame;
    if (candidate.initialized_) {
        const bool accumulated = !frame.keyframe || !candidate.imu_since_keyframe_.empty();
        auto& samples = candidate.imu_since_keyframe_;
        if (samples.empty())
            samples = frame.imu_from_previous;
        else {
            if (samples.back().time_ns != frame.imu_from_previous.front().time_ns ||
                (samples.back().angular_velocity - frame.imu_from_previous.front().angular_velocity)
                        .norm() > 1e-12 ||
                (samples.back().acceleration - frame.imu_from_previous.front().acceleration)
                        .norm() > 1e-12)
                throw std::runtime_error("inconsistent accumulated IMU endpoint");
            samples.insert(
                samples.end(), frame.imu_from_previous.begin() + 1, frame.imu_from_previous.end());
        }
        // A keyframe immediately closes the full factor. Only pending ordinary
        // history has a duration ceiling; never truncate its IMU measurements.
        if (accumulated && samples.size() > 20000)
            throw EstimationFailure("keyframe IMU interval exceeds bounded budget");
        if (!frame.keyframe &&
            samples.back().time_ns - samples.front().time_ns >
                options_.max_pending_keyframe_interval_ns) {
            std::fprintf(stderr,
                "VIO_SDK_EST_BUDGET frames=%llu kf=%llu span_ms=%lld limit_ms=%lld samples=%zu\n",
                static_cast<unsigned long long>(est_index),
                static_cast<unsigned long long>(est_keyframes.load()),
                static_cast<long long>(
                    (samples.back().time_ns - samples.front().time_ns) / 1000000),
                static_cast<long long>(options_.max_pending_keyframe_interval_ns / 1000000),
                samples.size());
            throw PendingImuDurationFailure("keyframe IMU interval exceeds bounded budget");
        }
        merged.imu_from_previous = samples;
        if (est_index % 300 == 0)
            std::fprintf(stderr, "VIO_SDK_EST frames=%llu kf=%llu span_ms=%lld samples=%zu\n",
                static_cast<unsigned long long>(est_index),
                static_cast<unsigned long long>(est_keyframes.load()),
                samples.empty() ? 0LL
                                : static_cast<long long>(
                                    (samples.back().time_ns - samples.front().time_ns) / 1000000),
                samples.size());
    } else if (!frame.keyframe)
        throw std::runtime_error("initialization requires stereo keyframes");
    if (!candidate.initialized_) {
        candidate.initialization_history_.push_back(frame);
        const TimeNs keep_after = frame.time_ns - 25000000000LL;
        while (candidate.initialization_history_.size() > 200 ||
            candidate.initialization_history_.front().time_ns < keep_after) {
            candidate.initialization_history_.erase(candidate.initialization_history_.begin());
            if (!candidate.initialization_history_.empty())
                candidate.initialization_history_.front().imu_from_previous.clear();
        }
    }
    OnlineResult result;
    try {
        result = candidate.Advance(merged, frame.imu_from_previous);
    } catch (const ProjectionFailure& error) {
        throw EstimationFailure(error.what());
    }
    if (frame.keyframe) {
        candidate.imu_since_keyframe_.clear();
        candidate.preintegration_cache_ = OnlineEstimator::PreintegrationCache{};
    }
    candidate.last_time_ = frame.time_ns;
    candidate.have_frame_ = true;
    *this = std::move(candidate);
    if (profiling) {
        profile.opt += result.optimization_ms;
        const double total = MsSince<std::chrono::steady_clock>(profile_start);
        profile.total += total;
        profile.max_total = std::max(profile.max_total, total);
        if (++profile.frames >= 60) {
            const unsigned count = profile.frames;
            std::fprintf(stderr,
                "VIO_SDK_PROFILE frames=%u avg_ms total=%.2f copy=%.2f preint=%.2f "
                "samples_per_call=%.1f preint_calls=%.1f tcopy=%.2f opt=%.2f reint=%.2f "
                "max_total=%.2f max_preint=%.2f\n",
                count, profile.total / count, profile.copy / count, profile.preint / count,
                profile.preint_calls
                    ? static_cast<double>(profile.preint_samples) / profile.preint_calls
                    : 0.0,
                static_cast<double>(profile.preint_calls) / count, profile.transient_copy / count,
                profile.opt / count, profile.reintegrate / count, profile.max_total,
                profile.max_preint);
            profile = TimingProfile{};
        }
    }
    return result;
}

OnlineResult OnlineEstimator::PrepareInitialization(const OnlineFrame& frame) {
    if (initialized_ || initialization_prepared_)
        throw std::runtime_error("initialization is already prepared or completed");
    auto candidate = *this;
    candidate.defer_initialization_ = true;
    auto result = candidate.Process(frame);
    candidate.defer_initialization_ = false;
    *this = std::move(candidate);
    return result;
}

OnlineResult OnlineEstimator::FinishInitialization() {
    if (!initialization_prepared_ || initialized_)
        throw std::runtime_error("no prepared initialization to finish");
    auto candidate = *this;
    candidate.initialization_prepared_ = false;
    candidate.initialized_ = true;
    auto result = candidate.prepared_result_;
    result.initialized_now = true;
    try {
        result = candidate.FinishWindow(std::move(result));
    } catch (const ProjectionFailure& error) {
        throw EstimationFailure(error.what());
    }
    candidate.prepared_result_ = OnlineResult{};
    *this = std::move(candidate);
    return result;
}

std::size_t OnlineEstimator::AddObservations(const OnlineFrame& frame, std::size_t state,
    const std::vector<std::uint64_t>* initialization_ids) {
    const auto& body_state = window_.states[state];
    const auto& extrinsics = window_.cameras[0].extrinsics;
    std::size_t admitted = 0, rejected_projection_observations = 0, capacity_rejected = 0;
    for (const auto& track : frame.tracks) {
        if (initialization_ids &&
            !std::binary_search(initialization_ids->begin(), initialization_ids->end(), track.id)) {
            ++capacity_rejected;
            continue;
        }
        auto it = std::find(point_ids_.begin(), point_ids_.end(), track.id);
        std::size_t index = it - point_ids_.begin();
        const bool new_point = it == point_ids_.end();
        if (new_point && point_ids_.size() >= options_.max_points) {
            ++capacity_rejected;
            continue;
        }
        Eigen::Vector3d point;
        if (new_point)
            point = body_state.position +
                body_state.world_from_body *
                    (extrinsics.camera_origin_in_body +
                        extrinsics.body_from_camera * track.point_in_left);
        else
            point = window_.points[index];
        bool projectable = true;
        for (std::size_t camera = 0; camera < 2; ++camera) {
            const auto& camera_model = window_.cameras[camera];
            try {
                Reproject(body_state, point, camera ? track.right : track.left,
                    camera_model.intrinsics, camera_model.extrinsics, options_.pixel_sigma);
            } catch (const ProjectionFailure&) {
                projectable = false;
            }
        }
        if (!projectable) {
            ++rejected_projection_observations;
            continue;
        }
        if (new_point) {
            point_ids_.push_back(track.id);
            window_.points.push_back(point);
        }
        window_.observations.push_back({state, index, 0, track.left, options_.pixel_sigma});
        window_.observations.push_back({state, index, 1, track.right, options_.pixel_sigma});
        ++admitted;
    }
    if (admitted < 12)
        throw EstimationFailure(
            "insufficient admitted visual constraints; refusing IMU-only update: admitted=" +
            std::to_string(admitted) + " tracks=" + std::to_string(frame.tracks.size()) +
            " rejected_projection=" + std::to_string(rejected_projection_observations) +
            " rejected_capacity=" + std::to_string(capacity_rejected));
    return rejected_projection_observations;
}

std::size_t OnlineEstimator::FindLine(const std::vector<std::uint64_t>& support) const {
    std::size_t best = line_supports_.size(), score = 0;
    bool tie = false;
    for (std::size_t i = 0; i < line_supports_.size(); ++i) {
        std::size_t shared = 0;
        for (auto id : support)
            if (std::binary_search(line_supports_[i].begin(), line_supports_[i].end(), id))
                ++shared;
        if (shared < 3 || shared < 0.6 * std::min(support.size(), line_supports_[i].size()))
            continue;
        if (shared > score) {
            score = shared;
            best = i;
            tie = false;
        } else if (shared == score)
            tie = true;
    }
    return tie ? line_supports_.size() : best;
}

void OnlineEstimator::AddLineObservations(const OnlineFrame& frame, std::size_t state) {
    if (!options_.line_factors || (options_.keyframe_lines_only && !frame.keyframe))
        return;
    std::vector<std::size_t> used;
    for (const auto& measurement : frame.lines) {
        std::size_t index = FindLine(measurement.support_ids);
        if (index == line_supports_.size()) {
            if (!measurement.has_stereo || line_supports_.size() >= options_.max_lines)
                continue;
            const auto& body_state = window_.states[state];
            const auto& extrinsics = window_.cameras[0].extrinsics;
            SpatialLine world;
            world.direction = body_state.world_from_body * extrinsics.body_from_camera *
                measurement.line_in_left.direction;
            const Eigen::Vector3d p = body_state.position +
                body_state.world_from_body *
                    (extrinsics.camera_origin_in_body +
                        extrinsics.body_from_camera * measurement.line_in_left.closest);
            world.closest = p - world.direction * world.direction.dot(p);
            ValidateSpatialLine(world);
            bool valid = true;
            for (std::size_t camera = 0; camera < 2; ++camera) {
                const auto& camera_model = window_.cameras[camera];
                try {
                    const auto line_factor = ReprojectLine(body_state, world,
                        camera ? measurement.right_first : measurement.left_first,
                        camera ? measurement.right_second : measurement.left_second,
                        camera_model.intrinsics, camera_model.extrinsics, options_.line_sigma);
                    if (line_factor.residual.cwiseAbs().maxCoeff() > 4)
                        valid = false;
                } catch (const std::runtime_error&) {
                    valid = false;
                }
            }
            if (!valid)
                continue;
            window_.lines.push_back(world);
            line_supports_.push_back(measurement.support_ids);
        }
        if (std::find(used.begin(), used.end(), index) != used.end())
            continue;
        // Reject an identity hypothesis that fails the existing map projection.
        bool valid = true;
        for (std::size_t camera = 0; camera < (measurement.has_stereo ? 2U : 1U); ++camera) {
            const auto& camera_model = window_.cameras[camera];
            try {
                const auto line_factor = ReprojectLine(window_.states[state], window_.lines[index],
                    camera ? measurement.right_first : measurement.left_first,
                    camera ? measurement.right_second : measurement.left_second,
                    camera_model.intrinsics, camera_model.extrinsics, options_.line_sigma);
                if (line_factor.residual.cwiseAbs().maxCoeff() > 4)
                    valid = false;
            } catch (const std::runtime_error&) {
                valid = false;
            }
        }
        if (!valid)
            continue;
        used.push_back(index);
        window_.line_observations.push_back({state, index, 0, measurement.left_first,
            measurement.left_second, options_.line_sigma});
        if (measurement.has_stereo)
            window_.line_observations.push_back({state, index, 1, measurement.right_first,
                measurement.right_second, options_.line_sigma});
    }
}

std::size_t OnlineEstimator::PruneLineOutliers() {
    std::vector<bool> drop(window_.lines.size(), false);
    for (const auto& observation : window_.line_observations) {
        const auto& camera = window_.cameras[observation.camera];
        try {
            const auto factor = ReprojectLine(window_.states[observation.state],
                window_.lines[observation.line], observation.first, observation.second,
                camera.intrinsics, camera.extrinsics, observation.sigma);
            if (factor.residual.cwiseAbs().maxCoeff() > 3.0)
                drop[observation.line] = true;
        } catch (const std::runtime_error&) {
            drop[observation.line] = true;
        }
    }
    std::vector<SpatialLine> retained;
    std::vector<std::vector<std::uint64_t>> supports;
    std::vector<std::size_t> remap(drop.size(), 0);
    std::size_t removed = 0;
    for (std::size_t i = 0; i < drop.size(); ++i) {
        if (drop[i]) {
            ++removed;
            continue;
        }
        remap[i] = retained.size();
        retained.push_back(window_.lines[i]);
        supports.push_back(line_supports_[i]);
    }
    std::vector<WindowLineObservation> observations;
    for (auto observation : window_.line_observations)
        if (!drop[observation.line]) {
            observation.line = remap[observation.line];
            observations.push_back(observation);
        }
    window_.lines = std::move(retained);
    line_supports_ = std::move(supports);
    window_.line_observations = std::move(observations);
    return removed;
}

void OnlineEstimator::Reintegrate() {
    window_.imu.clear();
    for (std::size_t i = 0; i < intervals_.size(); ++i) {
        const auto& state = window_.states[i];
        window_.imu.push_back({i, i + 1,
            PreintegrateImu(intervals_[i], state.gyro_bias, state.accel_bias, options_.gyro_noise,
                options_.accel_noise, options_.max_imu_gap_ns, options_.gyro_walk,
                options_.accel_walk)});
    }
}

void OnlineEstimator::ShiftOldest() {
    std::vector<bool> drop(point_ids_.size(), false);
    for (const auto& obs : window_.observations)
        if (obs.state == 0)
            drop[obs.point] = true;
    std::vector<std::uint64_t> retained;
    for (std::size_t i = 0; i < point_ids_.size(); ++i)
        if (!drop[i])
            retained.push_back(point_ids_[i]);
    std::vector<bool> drop_lines(line_supports_.size(), false);
    for (const auto& obs : window_.line_observations)
        if (obs.state == 0)
            drop_lines[obs.line] = true;
    std::vector<std::vector<std::uint64_t>> kept_lines;
    for (std::size_t i = 0; i < line_supports_.size(); ++i)
        if (!drop_lines[i])
            kept_lines.push_back(line_supports_[i]);
    MarginalizeOldest(&window_, options_.solver.huber);
    line_supports_ = std::move(kept_lines);
    point_ids_ = std::move(retained);
    times_.erase(times_.begin());
    intervals_.erase(intervals_.begin());
}

const ImuPreintegration& OnlineEstimator::PreintegrateInterval(
    const std::vector<ImuSample>& samples, const Eigen::Vector3d& gyro_bias,
    const Eigen::Vector3d& accel_bias) {
    PreintegrationCache& cache = preintegration_cache_;
    const bool reusable = cache.valid && cache.sample_count >= 1 &&
        samples.size() > cache.sample_count && cache.first_time_ns == samples.front().time_ns &&
        cache.last_time_ns == samples[cache.sample_count - 1].time_ns &&
        cache.gyro_bias.cwiseEqual(gyro_bias).all() &&
        cache.accel_bias.cwiseEqual(accel_bias).all();
    if (!reusable) {
        cache.state = PreintegrateImuState(samples, gyro_bias, accel_bias, options_.gyro_noise,
            options_.accel_noise, options_.max_imu_gap_ns, options_.gyro_walk, options_.accel_walk);
        cache.sample_count = samples.size();
        cache.first_time_ns = cache.state.first_time_ns;
        cache.last_time_ns = cache.state.last_time_ns;
        cache.gyro_bias = gyro_bias;
        cache.accel_bias = accel_bias;
        cache.valid = true;
        preintegration_last_samples_ = samples.size();
        return cache.state.measurement;
    }
    // ExtendPreintegration commits only on success, so a failure leaves the
    // previously valid cache untouched.
    ExtendPreintegration(cache.state, samples, cache.sample_count, options_.gyro_noise,
        options_.accel_noise, options_.max_imu_gap_ns, options_.gyro_walk, options_.accel_walk);
    preintegration_last_samples_ = samples.size() - cache.sample_count;
    cache.sample_count = samples.size();
    cache.last_time_ns = cache.state.last_time_ns;
    return cache.state.measurement;
}

OnlineResult OnlineEstimator::Advance(
    const OnlineFrame& frame, const std::vector<ImuSample>& incremental_imu) {
    OnlineResult result;
    using Clock = std::chrono::steady_clock;
    const bool profiling = IsProfilingEnabled();
    auto& profile = GetProfile();
    auto retire = [&]() {
        const auto begin = Clock::now();
        ShiftOldest();
        result.marginalization_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    };
    if (!initialized_) {
        const auto& history = initialization_history_;
        auto start = [&](TimeNs span, std::size_t minimum) {
            auto index = history.size() > minimum ? history.size() - minimum : 0;
            while (index && frame.time_ns - history[index].time_ns < span)
                --index;
            return index;
        };
        std::vector<std::vector<ImuSample>> intervals;
        auto solve = [&](const std::vector<OnlineFrame>& frames,
                        const InitializationOptions& options) {
            std::vector<PoseSample> poses;
            intervals.clear();
            for (const auto& sample_frame : frames) {
                if (!poses.empty())
                    intervals.push_back(sample_frame.imu_from_previous);
                poses.push_back(sample_frame.visual_body_pose);
            }
            return InitializeMetricVi(poses, intervals, options_.max_imu_gap_ns, options);
        };
        InitializationResult initialization;
        const auto stationary_span =
            static_cast<TimeNs>(options_.initialization.stationary_min_duration_s * 1e9);
        const auto stationary_begin = start(stationary_span, 10);
        if (options_.initialization.allow_stationary && history.size() - stationary_begin >= 10 &&
            frame.time_ns - history[stationary_begin].time_ns >= stationary_span &&
            history.size() - stationary_begin <= 200) {
            bool still = true;
            for (auto i = stationary_begin + 1; still && i < history.size(); ++i)
                still = IsPixelMotionStatic(history[i - 1], history[i]);
            if (still) {
                auto options = options_.initialization;
                options.allow_dynamic = false;
                pending_ = SelectBootstrapFrames(history, stationary_begin, 20);
                try {
                    initialization = solve(pending_, options);
                } catch (const std::runtime_error&) {
                    // A rejected stationary candidate leaves the dynamic timeline intact.
                }
            }
        }
        if (!initialization.stationary_assumption) {
            const auto begin =
                start(options_.initialization_min_span_ns, options_.initialization_frames);
            // Report the path and accumulated rotation of the collection window.
            // Weak translation does not block bootstrap: the solver falls back to
            // mean-acceleration gravity with an unobservable accelerometer bias.
            // The metrics make that fallback visible to the caller instead.
            auto path = [&](std::size_t first, double* translation, double* rotation) {
                *translation = 0;
                *rotation = 0;
                for (auto i = first + 1; i < history.size(); ++i) {
                    const auto& before = history[i - 1].visual_body_pose;
                    const auto& after = history[i].visual_body_pose;
                    *translation += (after.position - before.position).norm();
                    *rotation += before.orientation.angularDistance(after.orientation);
                }
            };
            path(begin, &result.excitation_translation_m, &result.excitation_rotation_rad);
            if (history.size() < options_.initialization_frames ||
                frame.time_ns - history[begin].time_ns < options_.initialization_min_span_ns) {
                result.diagnostic = "collecting_initialization";
                return result;
            }
            auto options = options_.initialization;
            options.allow_stationary = false;
            initialization_started_ = true;
            pending_ = SelectBootstrapFrames(history, begin, options_.initialization_frames);
            try {
                CheckBootstrapReprojections(
                    pending_, window_.cameras.front(), options_.pixel_sigma);
                initialization = solve(pending_, options);
            } catch (const std::runtime_error& error) {
                result.diagnostic = std::string("initialization_rejected: ") + error.what();
                return result;
            }
        }
        initialization_history_.clear();
        window_.states = initialization.states;
        window_.gravity = initialization.gravity;
        result.stationary_bootstrap = initialization.stationary_assumption;
        result.accel_bias_observable_at_bootstrap = initialization.accel_bias_observable;
        intervals_ = std::move(intervals);
        const auto initialization_ids = InitializationTrackBudget(pending_, options_.max_points);
        result.initialization_capacity_balanced = !initialization_ids.empty();
        for (std::size_t i = 0; i < pending_.size(); ++i) {
            times_.push_back(pending_[i].time_ns);
            result.rejected_projection_observations += AddObservations(
                pending_[i], i, initialization_ids.empty() ? nullptr : &initialization_ids);
            AddLineObservations(pending_[i], i);
        }
        Reintegrate();
        if (defer_initialization_) {
            initialization_prepared_ = true;
            prepared_result_ = result;
            result.initialization_prepared = true;
            result.diagnostic = "initialization_prepared";
            return result;
        }
        initialized_ = true;
        result.initialized_now = true;
    } else {
        auto available = [&]() {
            std::size_t shared = 0;
            for (const auto& track : frame.tracks)
                if (std::find(point_ids_.begin(), point_ids_.end(), track.id) != point_ids_.end())
                    ++shared;
            return shared +
                std::min(options_.max_points - point_ids_.size(), frame.tracks.size() - shared);
        };
        auto state = window_.states.back();
        const auto preint_begin = profiling ? Clock::now() : Clock::time_point{};
        const auto& preintegration =
            PreintegrateInterval(frame.imu_from_previous, state.gyro_bias, state.accel_bias);
        if (profiling) {
            const double preint_ms = MsSince<Clock>(preint_begin);
            profile.preint += preint_ms;
            profile.max_preint = std::max(profile.max_preint, preint_ms);
            profile.preint_calls += 1;
            profile.preint_samples += preintegration_last_samples_;
        }
        const double dt = preintegration.delta.duration_s;
        state.position += state.velocity * dt + 0.5 * window_.gravity * dt * dt +
            state.world_from_body * preintegration.delta.position;
        state.velocity +=
            window_.gravity * dt + state.world_from_body * preintegration.delta.velocity;
        state.world_from_body =
            (state.world_from_body * preintegration.delta.rotation).normalized();
        if (options_.reuse_visual_seed && have_visual_state_) {
            // The factor still spans the complete keyframe interval. This shorter
            // propagation changes only the trial state, never factor information.
            if (incremental_imu.empty() || incremental_imu.front().time_ns != last_time_ ||
                incremental_imu.back().time_ns != frame.time_ns)
                throw std::runtime_error("visual seed requires exact incremental IMU interval");
            state = latest_visual_state_;
            const auto prediction = IntegrateImuNominal(
                incremental_imu, state.gyro_bias, state.accel_bias, options_.max_imu_gap_ns);
            const double elapsed = prediction.duration_s;
            state.position += state.velocity * elapsed + 0.5 * window_.gravity * elapsed * elapsed +
                state.world_from_body * prediction.position;
            state.velocity +=
                window_.gravity * elapsed + state.world_from_body * prediction.velocity;
            state.world_from_body = (state.world_from_body * prediction.rotation).normalized();
            result.reused_visual_seed = true;
        }
        result.integrated_interval_ns =
            frame.imu_from_previous.back().time_ns - frame.imu_from_previous.front().time_ns;
        // A trial may be rejected later. This reports integration inputs, not fusion.
        static const bool kTraceIntervals = [] {
            const char* value = std::getenv("SPACEMIT_VSLAM_PROFILE");
            return value && value[0] == '1' && value[1] == '\0';
        }();
        if (kTraceIntervals)
            std::fprintf(stderr,
                "VIO_INTERVAL ts=%lld factor_begin=%lld factor_end=%lld seed_used=%d "
                "seed_begin=%lld seed_end=%lld kf=%d\n",
                static_cast<long long>(frame.time_ns),
                static_cast<long long>(frame.imu_from_previous.front().time_ns),
                static_cast<long long>(frame.imu_from_previous.back().time_ns),
                static_cast<int>(result.reused_visual_seed),
                result.reused_visual_seed ? static_cast<long long>(incremental_imu.front().time_ns)
                                        : -1LL,
                result.reused_visual_seed ? static_cast<long long>(incremental_imu.back().time_ns)
                                        : -1LL,
                static_cast<int>(frame.keyframe));
        if (!frame.keyframe) {
            // A transient visual correction never adds a map variable or a prior.
            // The next keyframe integrates the entire interval once from its anchor.
            const auto transient_copy_begin = profiling ? Clock::now() : Clock::time_point{};
            auto transient = window_;
            if (profiling)
                profile.transient_copy += MsSince<Clock>(transient_copy_begin);
            transient.states.push_back(state);
            transient.imu.push_back(
                {window_.states.size() - 1, window_.states.size(), preintegration});
            transient.observations.clear();
            transient.line_observations.clear();
            for (const auto& track : frame.tracks) {
                const auto it = std::find(point_ids_.begin(), point_ids_.end(), track.id);
                if (it == point_ids_.end())
                    continue;
                const auto& camera = transient.cameras[0];
                try {
                    Reproject(state, transient.points[it - point_ids_.begin()], track.left,
                        camera.intrinsics, camera.extrinsics, options_.pixel_sigma);
                } catch (const ProjectionFailure&) {
                    ++result.rejected_projection_observations;
                    continue;
                }
                transient.observations.push_back(
                    {transient.states.size() - 1, static_cast<std::size_t>(it - point_ids_.begin()),
                        0, track.left, options_.pixel_sigma});
            }
            if (options_.line_factors && !options_.keyframe_lines_only) {
                std::vector<std::size_t> used;
                for (const auto& measurement : frame.lines) {
                    const auto index = FindLine(measurement.support_ids);
                    if (index == line_supports_.size() ||
                        std::find(used.begin(), used.end(), index) != used.end())
                        continue;
                    const auto& camera_model = transient.cameras[0];
                    try {
                        const auto line_factor = ReprojectLine(state, transient.lines[index],
                            measurement.left_first, measurement.left_second,
                            camera_model.intrinsics, camera_model.extrinsics, options_.line_sigma);
                        if (line_factor.residual.cwiseAbs().maxCoeff() > 4)
                            continue;
                    } catch (const std::runtime_error&) {
                        continue;
                    }
                    used.push_back(index);
                    transient.line_observations.push_back({transient.states.size() - 1, index, 0,
                        measurement.left_first, measurement.left_second, options_.line_sigma});
                }
            }
            result.line_constraints = transient.line_observations.size();
            result.window_lines = window_.lines.size();
            result.monocular_constraints = transient.observations.size();
            bool weak_support = false;
            if (result.monocular_constraints < 12) {
                // Upstream the estimator collapses every failure into one status reason, so a
                // frame that simply cannot support the map looks identical to an IMU problem.
                // Print the counts that produced the decision, bounded like the other probes.
                static std::atomic<int> map_support_reports{80};
                if (map_support_reports.fetch_sub(1, std::memory_order_relaxed) > 0)
                    std::fprintf(stderr,
                        "VIO_SDK_MAPSUPPORT cons=%zu tracks=%zu points=%zu rej_proj=%zu "
                        "window_states=%zu keyframe=%d\n",
                        transient.observations.size(), frame.tracks.size(), point_ids_.size(),
                        result.rejected_projection_observations, window_.states.size(),
                        static_cast<int>(frame.keyframe));
                // A tracked frame that cannot reach the 12-observation floor still
                // carries the IMU edge and a few visual factors. Solve it with the
                // reduced floor and the weak-support guards instead of dropping the
                // update; dropping is what accumulates into the 3 s VO fallback and
                // the world-frame reset. Enabled by default; VIO_WEAK_SUPPORT=0
                // restores the hard rejection.
                if (!WeakSupportEnabled() || result.monocular_constraints < 4)
                    throw MapSupportFailure("insufficient map support for tracked frame");
                weak_support = true;
            }
            const auto begin = Clock::now();
            const InertialState weak_seed = transient.states.back();
            const std::size_t observation_floor =
                weak_support ? result.monocular_constraints : std::size_t{12};
            result.optimization =
                OptimizeCurrentState(&transient, options_.solver, observation_floor);
            if (weak_support &&
                !WeakSupportAccepted(
                    transient, weak_seed, result.optimization, WeakSupportLimits{})) {
                result.weak_support_rejected = true;
                throw MapSupportFailure("insufficient map support for tracked frame");
            }
            result.weak_support_update = weak_support;
            if (!result.optimization.converged && result.optimization.accepted_steps == 0 &&
                !transient.line_observations.empty()) {
                result.line_factors_dropped_on_retry = transient.line_observations.size();
                transient.line_observations.clear();
                result.line_constraints = 0;
                result.optimization = OptimizeCurrentState(&transient, options_.solver);
            }
            result.optimization_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            if (!result.optimization.converged && result.optimization.accepted_steps == 0) {
                ReportSolveFailure("tracked-frame", result.optimization, transient.states.size(),
                    transient.observations.size());
                throw EstimationFailure("tracked-frame optimization stalled");
            }
            result.estimates.push_back(Pose(frame.time_ns, transient.states.back()));
            latest_visual_state_ = transient.states.back();
            have_visual_state_ = true;
            result.initialized = true;
            result.full_window_optimization = false;
            result.window_states = window_.states.size();
            result.window_points = window_.points.size();
            result.diagnostic = weak_support
                ? "tracked_weak_support_update"
                : (result.optimization.converged ? "tracked_visual_inertial_update"
                                                : "tracked_visual_inertial_update_not_converged");
            return result;
        }
        window_.states.push_back(state);
        times_.push_back(frame.time_ns);
        {
            const auto reintegrate_begin = profiling ? Clock::now() : Clock::time_point{};
            Reintegrate();
            if (profiling)
                profile.reintegrate += MsSince<Clock>(reintegrate_begin);
        }
        intervals_.push_back(frame.imu_from_previous);
        // The motion seed used the same interval and preceding state biases.
        window_.imu.push_back(
            {window_.states.size() - 2, window_.states.size() - 1, preintegration});
        // Include the new inertial edge before retiring old factors, keeping at
        // least the previous/current states and their IMU link in the live window.
        while (available() < 12 && window_.states.size() >= 3) {
            retire();
            ++result.capacity_shifts;
        }
        // Reserve only retiring tracks if fewer than 12 active IDs would
        // survive. Reserved measurements never enter the outgoing prior.
        static const bool kSplitGeneration = [] {
            const auto* vio_split_generation_setting = std::getenv("VIO_SPLIT_GENERATION");
            return !vio_split_generation_setting ||
                (vio_split_generation_setting[0] == '1' && !vio_split_generation_setting[1]);
        }();
        if (kSplitGeneration && !options_.line_factors && frame.tracks.size() >= 96 &&
            window_.states.size() == options_.window_states && point_ids_.size() >= 96) {
            std::vector<bool> outgoing(point_ids_.size(), false);
            for (const auto& obs : window_.observations)
                if (obs.state == 0)
                    outgoing.at(obs.point) = true;
            std::vector<std::size_t> retiring;
            for (std::size_t i = 0; i < frame.tracks.size(); ++i) {
                const auto it = std::find(point_ids_.begin(), point_ids_.end(), frame.tracks[i].id);
                if (it != point_ids_.end() && outgoing[it - point_ids_.begin()])
                    retiring.push_back(i);
            }
            const auto survivors = frame.tracks.size() - retiring.size();
            if (survivors < 12 && retiring.size() >= 96 &&
                std::count(outgoing.begin(), outgoing.end(), false) < 12) {
                OnlineFrame active = frame, fresh = frame;
                active.tracks.clear();
                fresh.tracks.clear();
                std::size_t next = 0;
                for (std::size_t i = 0; i < frame.tracks.size(); ++i) {
                    if (next < retiring.size() && retiring[next] == i) {
                        fresh.tracks.push_back(frame.tracks[i]);
                        next += 4;
                    } else {
                        active.tracks.push_back(frame.tracks[i]);
                    }
                }
                result.rejected_projection_observations +=
                    AddObservations(active, window_.states.size() - 1);
                auto finished = FinishWindow(std::move(result));
                finished.rejected_projection_observations +=
                    AddObservations(fresh, window_.states.size() - 1);
                finished.window_points = window_.points.size();
                return finished;
            }
        }
        result.rejected_projection_observations +=
            AddObservations(frame, window_.states.size() - 1);
        AddLineObservations(frame, window_.states.size() - 1);
    }
    return FinishWindow(std::move(result));
}

OnlineResult OnlineEstimator::FinishWindow(OnlineResult result) {
    using Clock = std::chrono::steady_clock;
    const auto optimization_begin = Clock::now();
    result.full_window_optimization = true;
    result.full_window_seed = window_.states.back();
    auto solver = options_.solver;
    if (!result.initialized_now && options_.full_window_max_iterations > 0)
        solver.max_iterations = options_.full_window_max_iterations;
    result.optimization = OptimizeWindow(&window_, solver);
    // An optional line block must not strand an otherwise solvable point/IMU
    // update. A stalled zero-step solve leaves the accepted state untouched.
    // Retire suspect active line measurements, retaining the existing prior;
    // retry the same state with point/IMU factors and report the dropped count.
    if (!result.optimization.converged && result.optimization.accepted_steps == 0 &&
        !window_.line_observations.empty()) {
        result.line_factors_dropped_on_retry = window_.line_observations.size();
        window_.line_observations.clear();
        window_.lines.clear();
        line_supports_.clear();
        result.optimization = OptimizeWindow(&window_, solver);
    }
    if (options_.line_factors && options_.prune_line_outliers) {
        result.line_landmarks_pruned = PruneLineOutliers();
        if (result.line_landmarks_pruned)
            result.optimization = OptimizeWindow(&window_, solver);
    }
    result.optimization_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - optimization_begin).count();
    if (!result.optimization.converged && result.optimization.accepted_steps == 0) {
        ReportSolveFailure(
            "window", result.optimization, window_.states.size(), window_.points.size());
        throw EstimationFailure("online optimization stalled without convergence");
    }
    UpdatePeriodicGravity(result);
    if (result.initialized_now) {
        for (std::size_t i = 0; i < times_.size(); ++i)
            result.estimates.push_back(Pose(times_[i], window_.states[i]));
        pending_.clear();
    } else
        result.estimates.push_back(Pose(times_.back(), window_.states.back()));
    result.line_constraints = window_.line_observations.size();
    latest_visual_state_ = window_.states.back();
    have_visual_state_ = true;
    while (window_.states.size() >= options_.window_states) {
        const auto begin = Clock::now();
        ShiftOldest();
        result.marginalization_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }
    result.initialized = true;
    result.diagnostic = result.optimization.converged ? "visual_inertial_update"
                                                    : "visual_inertial_update_not_converged";
    result.window_states = window_.states.size();
    result.window_points = window_.points.size();
    result.window_lines = window_.lines.size();
    return result;
}
}  // namespace vio
