/**
 * @file frontend.cpp
 * @brief Track and replenish stereo landmarks with optional intermediate left exposures.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/frontend.h"
#include "vio/tracking_health.h"
#ifdef VIO_STEREO_GEOMETRY_PROBE
#include "vio/stereo_geometry.h"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <mutex>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace vio {
namespace {
struct LineDetectionResult {
    std::vector<LineSegment> segments;
    double elapsed_ms = 0;
};

// One persistent worker per calling frontend thread. Frontend copies do not
// share a worker, and each Advance joins its own image before returning.
class LineDetectionWorker {
public:
    LineDetectionWorker() : worker_([this] { RunWorker(); }) {}

    ~LineDetectionWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        worker_.join();
    }

    std::future<LineDetectionResult> Submit(cv::Mat gray, PointLineOptions options) {
        std::packaged_task<LineDetectionResult()> task([gray = std::move(gray), options] {
            const auto begin = std::chrono::steady_clock::now();
            auto segments = DetectLineSegments(gray, options);
            const double elapsed =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                    .count();
            return LineDetectionResult{std::move(segments), elapsed};
        });
        auto future = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (queued_.valid() || stopping_)
                throw std::runtime_error("line detection worker already occupied");
            queued_ = std::move(task);
        }
        ready_.notify_one();
        return future;
    }

private:
    void RunWorker() {
        for (;;) {
            std::packaged_task<LineDetectionResult()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [&] { return stopping_ || queued_.valid(); });
                if (stopping_ && !queued_.valid())
                    return;
                task = std::move(queued_);
            }
            task();
        }
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::packaged_task<LineDetectionResult()> queued_;
    bool stopping_ = false;
    std::thread worker_;
};

struct JoinedLineDetection {
    std::future<LineDetectionResult> result;

    ~JoinedLineDetection() {
        // packaged_task futures do not join automatically on a PnP exception.
        if (result.valid())
            result.wait();
    }
};
#ifdef VIO_BUILD_STEREO_PARTITION_PROBE
class StereoTrackingWorker {
public:
    StereoTrackingWorker() : worker_([this] { RunWorker(); }) {}

    ~StereoTrackingWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        worker_.join();
    }

    std::future<TrackResult> Submit(const TrackingPyramid& left, const TrackingPyramid& right,
        std::vector<TrackPoint> points, const OpticalFlowOptions& flow) {
        std::packaged_task<TrackResult()> task([&left, &right, points = std::move(points), flow] {
            return TrackGridFeatures(left, right, points, 30, 1.0, flow);
        });
        auto future = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (queued_.valid() || stopping_)
                throw std::runtime_error("stereo tracking worker already occupied");
            queued_ = std::move(task);
        }
        ready_.notify_one();
        return future;
    }

private:
    void RunWorker() {
        for (;;) {
            std::packaged_task<TrackResult()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [&] { return stopping_ || queued_.valid(); });
                if (stopping_ && !queued_.valid())
                    return;
                task = std::move(queued_);
            }
            task();
        }
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::packaged_task<TrackResult()> queued_;
    bool stopping_ = false;
    std::thread worker_;
};

TrackResult TrackStereoPartitioned(const TrackingPyramid& left, const TrackingPyramid& right,
    const std::vector<TrackPoint>& points, const OpticalFlowOptions& flow) {
    if (points.size() < 64)
        return TrackGridFeatures(left, right, points, 30, 1.0, flow);
    thread_local StereoTrackingWorker worker;
    const auto middle = points.begin() + points.size() / 2;
    auto pending = worker.Submit(left, right, {middle, points.end()}, flow);
    TrackResult result;
    try {
        result = TrackGridFeatures(left, right, {points.begin(), middle}, 30, 1.0, flow);
    } catch (...) {
        pending.wait();
        throw;
    }
    auto remainder = pending.get();
    result.points.insert(result.points.end(), remainder.points.begin(), remainder.points.end());
    result.rejected += remainder.rejected;
    return result;
}
#endif
std::vector<TrackPoint> WithoutDepth(const std::vector<TrackPoint>& features,
    const std::vector<StereoTrackMeasurement>& measurements) {
    std::vector<TrackPoint> missing;
    missing.reserve(features.size() - measurements.size());
    for (const auto& feature : features)
        if (std::none_of(measurements.begin(), measurements.end(),
                [&](const auto& measurement) { return measurement.id == feature.id; }))
            missing.push_back(feature);
    return missing;
}

// Stereo depth diagnostics. The vertical gate is the first thing to lose depth
// when the epipolar geometry drifts, and the median |dy| says whether depth
// collapsed because the scene is far away or because the matches no longer sit
// on the epipolar line. Both are cheap and were reported as constant zeros.
struct StereoDepthStats {
    std::size_t matches = 0, vertical_rejects = 0;
    // Breakdown of the remaining rejections in AppendStereoDepth: the virtual-rig
    // projection can drop a match before triangulation, and the disparity/depth
    // bounds drop what the gate let through.
    std::size_t rectify_rejects = 0, disparity_rejects = 0, depth_rejects = 0, accepted = 0;
    // The stereo candidate set is bounded by the feature budget (max 1024), so
    // the samples live in a fixed array: the diagnostics add no heap traffic to
    // the keyframe stereo path.
    static constexpr std::size_t kMaximumSamples = 1024;
    std::array<double, kMaximumSamples> abs_dy{};
    std::size_t abs_dy_count = 0;

    void AddAbsDy(double value) {
        if (abs_dy_count < kMaximumSamples)
            abs_dy[abs_dy_count++] = value;
    }

    double MedianAbsDy() {
        if (abs_dy_count == 0)
            return 0.0;
        const auto middle = abs_dy.begin() + abs_dy_count / 2;
        std::nth_element(abs_dy.begin(), middle, abs_dy.begin() + abs_dy_count);
        const double upper = *middle;
        if (abs_dy_count % 2)
            return upper;
        return 0.5 * (upper + *std::max_element(abs_dy.begin(), middle));
    }
};

// VIO_STEREO_TAN_LIMIT bounds the virtual-rig field of view the stereo depth
// path accepts (0 = the rectified-image bounds test, the historical behaviour).
// The virtual pinhole covers only about half of an equidistant sensor, and the
// textured part of a scene often sits in the border it cannot see: a keyframe
// then fails the 12-depth floor on matches whose epipolar alignment is perfect.
double StereoTanLimit() {
    static const double value = [] {
        const char* text = std::getenv("VIO_STEREO_TAN_LIMIT");
        if (!text || !*text)
            return 0.0;
        char* end = nullptr;
        const double parsed = std::strtod(text, &end);
        if (!end || *end || !std::isfinite(parsed) || parsed < 0.0 || parsed > 4.0)
            return 0.0;
        return parsed;
    }();
    return value;
}

void AppendStereoDepth(const std::vector<TrackPoint>& features, const TrackResult& matches,
    const StereoIntrinsics& camera, double max_vertical_px,
    std::vector<StereoTrackMeasurement>* measurements,
    const StereoRectifier* tracking_geometry = nullptr, StereoDepthStats* stats = nullptr) {
    for (const auto& match : matches.points) {
        const auto source = std::find_if(features.begin(), features.end(),
            [&](const auto& tracked_feature) { return tracked_feature.id == match.id; });
        if (source == features.end())
            throw std::runtime_error("stereo match has unknown feature ID");
        auto left = source->point, right = match.point;
        // Horizontal disparity and the vertical residual are only meaningful
        // after both LK measurements have been projected onto the virtual rig.
        if (tracking_geometry && tracking_geometry->IsUsingSensorPixels()) {
            const double tan_limit = StereoTanLimit();
            const bool projected = tan_limit > 0.0
                ? (tracking_geometry->RectifyPointWide(source->point, false, left, tan_limit) &&
                    tracking_geometry->RectifyPointWide(match.point, true, right, tan_limit))
                : (tracking_geometry->RectifyPoint(source->point, false, left) &&
                    tracking_geometry->RectifyPoint(match.point, true, right));
            if (!projected) {
                if (stats)
                    ++stats->rectify_rejects;
                continue;
            }
        }
        if (stats) {
            ++stats->matches;
            const double abs_dy = std::abs(static_cast<double>(left.y) - right.y);
            stats->AddAbsDy(abs_dy);
            if (abs_dy > max_vertical_px)
                ++stats->vertical_rejects;
        }
        const auto point = TriangulateStereo({left}, {right}, camera, 0.75, 100, max_vertical_px);
        if (!point.empty()) {
            measurements->push_back(
                {match.id, {left.x, left.y}, {right.x, right.y}, point.front().point});
            if (stats)
                ++stats->accepted;
        } else if (stats) {
            const double disparity = static_cast<double>(left.x) - right.x;
            if (disparity < 0.75)
                ++stats->disparity_rejects;
            else
                ++stats->depth_rejects;
        }
    }
}

// The constrained patch sweep and an optional external disparity image use
// rectified coordinates. Materialize that grid only if those paths run.
struct RecoveryPair {
    const StereoRectifier& rectifier;
    const cv::Mat& left;
    const cv::Mat& right;
    cv::Mat first, second;

    std::vector<TrackPoint> Prepare(const std::vector<TrackPoint>& points) {
        if (!rectifier.IsUsingSensorPixels()) {
            first = left;
            second = right;
            return points;
        }
        if (first.empty())
            rectifier.Rectify(left, right, &first, &second);
        std::vector<TrackPoint> projected;
        projected.reserve(points.size());
        for (auto point : points) {
            if (rectifier.RectifyPoint(point.point, false, point.point))
                projected.push_back(point);
        }
        return projected;
    }
};

// Enabled by default: a forced estimator keyframe whose temporal chain fails
// discards the stale reference image and re-acquires a fresh stereo keyframe
// from the current pair instead of losing the frame. VIO_RECAPTURE_KEYFRAME=0
// turns it off. Read per call so tests and field runs can flip it; only the
// failure path pays for it.
bool RecaptureKeyframeEnabled() {
    const char* value = std::getenv("VIO_RECAPTURE_KEYFRAME");
    return !(value && value[0] == '0' && value[1] == '\0');
}

// Built-in grid detector: FAST-9 by default on the same grid as GFTT.
// SPACEMIT_VSLAM_DETECTOR=gftt selects the GFTT detector instead; unset and
// the explicit value "fast" both keep FAST-9. Read per call so tests and
// field runs can flip it; detection only runs on keyframe detection.
bool GfttDetectorEnabled() {
    const char* value = std::getenv("SPACEMIT_VSLAM_DETECTOR");
    return value && std::string(value) == "gftt";
}
}  // namespace

struct StereoPreparationIdentity {
    TimeNs time = -1;
    std::uint64_t first_id = 0, end_id = 0;
};

struct StereoKeyframePreparation::Impl {
    std::shared_ptr<const StereoPreparationIdentity> identity_;
    std::unique_ptr<StereoFrontend> frontend_;
    TimeNs time_ = -1;
    cv::Mat gray_, right_;
    std::vector<TrackingPyramid> pyramid_;
    std::vector<LineSegment> segments_;
    bool lines_detected_ = false;
    StereoFrontendResult result_;
};

StereoKeyframePreparation::StereoKeyframePreparation(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

StereoKeyframePreparation::~StereoKeyframePreparation() = default;
StereoKeyframePreparation::StereoKeyframePreparation(
    StereoKeyframePreparation&&) noexcept = default;
StereoKeyframePreparation& StereoKeyframePreparation::operator=(
    StereoKeyframePreparation&&) noexcept = default;

FrontendFrameCompletion StereoKeyframePreparation::Finish() {
    if (!impl_ || !impl_->frontend_)
        throw std::runtime_error("stereo preparation already consumed");
    // Consume even if stereo geometry fails. The source frontend is unaffected.
    auto pending = std::move(impl_);
    auto result = pending->frontend_->FinishStereoKeyframe(pending->time_, pending->gray_,
        pending->right_, cv::Mat{}, std::move(pending->pyramid_.front()), {},
        std::move(pending->segments_), pending->lines_detected_, std::move(pending->result_));
    pending->frontend_->completed_preparation_identity_ = pending->identity_;
    return {std::move(result), std::move(pending->frontend_)};
}

StereoFrontend::StereoFrontend(const StereoCalibration& calibration, const MotionOptions& motion,
    int max_features, bool interleave_grid, CandidateDetector detector, int replenish_min_tracks,
    TemporalRecovery recovery, PointLineOptions point_line, KeyframeOptions keyframe,
    LineDetector line_detector, bool line_factors, int initialized_max_features,
    OpticalFlowOptions initialized_flow, OpticalFlowOptions initialization_flow,
    bool geometric_lk_retry, int detection_threads, int stereo_candidate_budget,
    int stereo_candidate_min_depths, bool parallel_lines)
    : rectifier_(calibration),
    motion_(motion),
    max_features_(max_features),
    interleave_grid_(interleave_grid),
    detector_(std::move(detector)),
    replenish_min_tracks_(replenish_min_tracks),
    recovery_(std::move(recovery)),
    line_detector_(std::move(line_detector)),
    line_factors_(line_factors),
    point_line_(point_line),
    keyframe_(keyframe) {
    if (rectifier_.IsUsingSensorPixels() && (point_line_.enabled || recovery_))
        throw std::invalid_argument("line and learned recovery require rectified tracking");
    initialized_max_features_ = initialized_max_features;
    initialized_flow_ = initialized_flow;
    initialization_flow_ = initialization_flow;
    geometric_lk_retry_ = geometric_lk_retry;
    detection_threads_ = detection_threads;
    parallel_lines_ = parallel_lines;
    if (parallel_lines_ && (!point_line_.enabled || detector_ || line_detector_ || recovery_))
        throw std::runtime_error(
            "parallel lines require built-in detector/LSD point-line frontend");
    stereo_candidate_budget_ = stereo_candidate_budget;
    stereo_candidate_min_depths_ = stereo_candidate_min_depths;
    if (const char* patch_first = std::getenv("SPACEMIT_VSLAM_PATCH_FIRST")) {
        const std::string_view value(patch_first);
        if (value != "0" && value != "1")
            throw std::runtime_error("SPACEMIT_VSLAM_PATCH_FIRST must be 0 or 1");
        stereo_patch_first_ = value == "1";
    }
    if (const char* vertical = std::getenv("SPACEMIT_VSLAM_STEREO_VERTICAL_PX")) {
        std::size_t used = 0;
        const std::string text(vertical);
        const double parsed = std::stod(text, &used);
        if (used != text.size() || !std::isfinite(parsed) || parsed < 0.5 || parsed > 3.0)
            throw std::runtime_error("SPACEMIT_VSLAM_STEREO_VERTICAL_PX must be in 0.5..3.0");
        stereo_vertical_px_ = parsed;
        stereo_vertical_search_px_ = std::clamp(static_cast<int>(std::ceil(parsed)), 1, 3);
    }
    if ((detection_threads_ != 1 && detection_threads_ != 2) ||
        (detection_threads_ == 2 && detector_))
        throw std::runtime_error(
            "frontend_detection_threads requires 1 or 2 with built-in detector");
    ValidateOpticalFlowOptions(initialized_flow_);
    ValidateOpticalFlowOptions(initialization_flow_);
    if (line_factors_ && !point_line_.enabled)
        throw std::runtime_error("line factors require point_line_enabled");
    ValidatePointLineOptions(point_line_);
    ValidateKeyframeOptions(keyframe_);
    ValidateMotionOptions(motion_);
    if (max_features_ < 32 || max_features_ > 576)
        throw std::runtime_error("frontend_max_features must be in 32..576");
    if (initialized_max_features_ &&
        (initialized_max_features_ < 32 || initialized_max_features_ > max_features_))
        throw std::runtime_error(
            "frontend_initialized_max_features must be 0 or in 32..frontend_max_features");
    if (stereo_candidate_budget_ < 0 || stereo_candidate_budget_ > 576 ||
        (stereo_candidate_budget_ && stereo_candidate_budget_ < initialized_max_features_) ||
        stereo_candidate_min_depths_ < 0 || stereo_candidate_min_depths_ > 576 ||
        (stereo_candidate_min_depths_ && !stereo_candidate_budget_))
        throw std::runtime_error("invalid stereo candidate budget or minimum-depth trigger");
    if (replenish_min_tracks_ < 0 || replenish_min_tracks_ > max_features_)
        throw std::runtime_error(
            "frontend_replenish_min_tracks must be in 0..frontend_max_features");
}

std::vector<LineSegment> StereoFrontend::DetectLines(const cv::Mat& gray) const {
    // Preserve the established OpenCV LSD contract (subpixel endpoints may
    // extend slightly beyond the image). External model outputs are bounded.
    if (!line_detector_)
        return DetectLineSegments(gray, point_line_);
    auto lines = line_detector_(gray);
    if (lines.size() > static_cast<std::size_t>(point_line_.max_lines))
        throw std::runtime_error("line detector exceeds budget");
    for (const auto& line : lines)
        if (!line.first.allFinite() || !line.second.allFinite() ||
            (line.first - line.second).norm() < point_line_.min_length_px ||
            line.first.minCoeff() < 0 || line.second.minCoeff() < 0 ||
            line.first.x() >= gray.cols || line.second.x() >= gray.cols ||
            line.first.y() >= gray.rows || line.second.y() >= gray.rows)
            throw std::runtime_error("invalid detected line segment");
    return lines;
}

void StereoFrontend::EnableAcceptedTrackRetention(bool enabled) {
    if (last_time_ >= 0 ||
        (enabled &&
            (!keyframe_.enabled || detector_ || line_detector_ || recovery_ || line_factors_)))
        throw std::runtime_error(
            "accepted-track retention requires unused standard point frontend");
    retain_accepted_tracks_ = enabled;
}

void StereoFrontend::SetEstimatorState(
    bool initialized, const std::vector<std::uint64_t>& map_ids) {
    estimator_initialized_ = initialized;
    estimator_map_ids_ = map_ids;
    if (!initialized) {
        intermediate_images_.clear();
        intermediate_points_.clear();
    }
}

FrontendIntermediateResult StereoFrontend::TrackIntermediateImage(
    TimeNs time, const cv::Mat& left) {
    if (time < 0 || time <= last_time_ ||
        (!intermediate_images_.empty() && time <= intermediate_images_.back().time))
        throw std::runtime_error("intermediate image timestamp not increasing");
    FrontendIntermediateResult result;
    if (!keyframe_.enabled || !estimator_initialized_ || previous_pyramid_.empty() ||
        time - last_time_ > 200000000 || intermediate_images_.size() >= 3)
        return result;
    cv::Mat gray;
    if (rectifier_.IsUsingSensorPixels())
        gray = left;
    else
        rectifier_.RectifyLeft(left, &gray);
    TrackingPyramid current(gray);
    const auto& source = intermediate_images_.empty() ? previous_pyramid_.front()
                                                    : intermediate_images_.back().pyramid;
    const auto& points = intermediate_images_.empty() ? features_ : intermediate_points_;
    result.input_tracks = points.size();
    auto tracked = TrackGridFeatures(source, current, points, 30, 1.0);
    result.tracked_tracks = tracked.points.size();
    if (tracked.points.size() < 6)
        return result;
    intermediate_images_.push_back({time, std::move(current)});
    intermediate_points_ = std::move(tracked.points);
    result.accepted = true;
    return result;
}

TrackResult StereoFrontend::GetIntermediateTracks(
    TimeNs time, const TrackingPyramid& current) const {
    TrackResult result;
    if (intermediate_images_.empty() || time <= intermediate_images_.back().time ||
        time - last_time_ > 200000000)
        return result;
    result = TrackGridFeatures(
        intermediate_images_.back().pyramid, current, intermediate_points_, 30, 1.0);
    auto returned = result;
    const TrackingPyramid* from = &current;
    for (auto it = intermediate_images_.rbegin(); it != intermediate_images_.rend(); ++it) {
        returned = TrackGridFeatures(*from, it->pyramid, returned.points, 30, 1.0);
        from = &it->pyramid;
    }
    returned = TrackGridFeatures(*from, previous_pyramid_.front(), returned.points, 30, 1.0);
    result.points.erase(
        std::remove_if(result.points.begin(), result.points.end(),
            [&](const auto& point) {
                const auto original = std::find_if(features_.begin(), features_.end(),
                    [&](const auto& feature) { return feature.id == point.id; });
                const auto reverse = std::find_if(returned.points.begin(), returned.points.end(),
                    [&](const auto& feature) { return feature.id == point.id; });
                return original == features_.end() || reverse == returned.points.end() ||
                    cv::norm(original->point - reverse->point) > 1.0;
            }),
        result.points.end());
    return result;
}

// A visually lost chain keeps the last accepted reference image and landmarks
// because every frame since has been rolled back. Nothing derived from that
// stale image may seed the next frame: drop it together with the tracked
// features so the keyframe path detects and triangulates a fresh stereo set.
void StereoFrontend::DiscardVisualChain() {
    previous_.release();
    previous_pyramid_.clear();
    previous_right_raw_.release();
    features_.clear();
    landmarks_.clear();
    keyframe_anchors_.clear();
    intermediate_images_.clear();
    intermediate_points_.clear();
    previous_lines_.clear();
}

StereoFrontendResult StereoFrontend::Process(TimeNs time, const cv::Mat& left, const cv::Mat& right,
    const MotionEstimate* prediction, bool force_keyframe, bool defer_optional_keyframe,
    bool export_pose_inputs, const cv::Mat& ready_disparity) {
    if (!recovery_ && !point_line_.enabled && !keyframe_.enabled && !geometric_lk_retry_ &&
        !stereo_seed_provider_) {
        try {
            auto result = Advance(time, left, right, prediction, force_keyframe,
                defer_optional_keyframe, nullptr, export_pose_inputs, ready_disparity);
            consecutive_failures_ = 0;
            return result;
        } catch (...) {
            ++consecutive_failures_;
            throw;
        }
    }
    // Copy-on-success for opt-in recovery: no partial pose/ID/landmark commit.
    auto candidate = *this;
    try {
        auto result = candidate.Advance(time, left, right, prediction, force_keyframe,
            defer_optional_keyframe, nullptr, export_pose_inputs, ready_disparity);
        *this = std::move(candidate);
        consecutive_failures_ = 0;
        return result;
    } catch (const TrackingFailure& error) {
        // A forced estimator handoff must carry real stereo measurements, but
        // the temporal chain throws before the keyframe decision is reached
        // once the camera has lost the scene, and the rollback above keeps the
        // stale reference image. Re-acquire from this pair instead: the same
        // keyframe path then detects fresh features and triangulates them.
        if (force_keyframe && !previous_.empty() && RecaptureKeyframeEnabled()) {
            auto fresh = *this;
            fresh.DiscardVisualChain();
            bool recaptured = false;
            StereoFrontendResult result;
            try {
                result = fresh.Advance(time, left, right, prediction, true, defer_optional_keyframe,
                    nullptr, export_pose_inputs, ready_disparity);
                recaptured = true;
            } catch (const std::exception&) {
                // No stereo support in this pair either; report the original failure.
            }
            static std::atomic<int> recapture_reports{80};
            if (recapture_reports.fetch_sub(1, std::memory_order_relaxed) > 0)
                std::fprintf(stderr, "VIO_SDK_RECAPTURE ts=%lld result=%s tracks=%zu what=%s\n",
                    static_cast<long long>(time), recaptured ? "ok" : "failed",
                    recaptured ? result.tracks.size() : 0, error.what());
            if (recaptured) {
                fresh.consecutive_failures_ = 0;
                *this = std::move(fresh);
                return result;
            }
        }
        ++consecutive_failures_;
        throw;
    } catch (...) {
        ++consecutive_failures_;
        throw;
    }
}

void StereoFrontend::SetStereoSeedProvider(
    StereoSeedProvider provider, std::size_t minimum_depths) {
    if (last_time_ >= 0 || !provider || minimum_depths == 0 ||
        minimum_depths > static_cast<std::size_t>(max_features_))
        throw std::runtime_error("invalid stereo seed provider configuration");
    stereo_seed_provider_ = std::move(provider);
    stereo_seed_minimum_depths_ = minimum_depths;
}

FrontendFrameStart StereoFrontend::PrepareFrame(TimeNs time, const cv::Mat& left,
    const cv::Mat& right, const MotionEstimate* prediction, bool force_keyframe) const {
    if (preparation_identity_)
        throw std::runtime_error("stereo preparation already pending");
    if (detector_ || line_detector_ || recovery_ || stereo_seed_provider_ || line_factors_ ||
        !keyframe_.enabled)
        throw std::runtime_error("stereo preparation requires standard keyframe point frontend");
    FrontendFrameStart started;
    started.frontend = std::make_unique<StereoFrontend>(*this);
    auto pending = std::make_unique<StereoKeyframePreparation::Impl>();
    started.tracking = started.frontend->Advance(
        time, left, right, prediction, force_keyframe, false, pending.get());
    if (pending->frontend_) {
        started.reserved_feature_id_begin = pending->frontend_->next_id_;
        started.reserved_feature_id_end = started.frontend->next_id_;
        started.preparation = std::unique_ptr<StereoKeyframePreparation>(
            new StereoKeyframePreparation(std::move(pending)));
    }
    return started;
}

void StereoFrontend::CancelPreparation() {
    preparation_identity_.reset();
    completed_preparation_identity_.reset();
    preparation_steps_.clear();
    preparation_current_segments_.clear();
}

void StereoFrontend::AppendPreparationBridge(TimeNs time, const MotionEstimate& motion,
    const OpticalFlowOptions& flow, const TrackingPyramid& pyramid,
    const std::vector<LineSegment>& segments) {
    if (!preparation_identity_)
        return;
    if (time < preparation_identity_->time)
        throw std::runtime_error("preparation history precedes its snapshot");
    if (time == preparation_identity_->time)
        return;
    constexpr std::size_t kMaximumBridgeSteps = 8;
    constexpr TimeNs kMaximumBridgeIntervalNs = 1000000000;
    if (time - preparation_identity_->time > kMaximumBridgeIntervalNs ||
        preparation_steps_.size() >= kMaximumBridgeSteps) {
        // Expire only the optional bridge. Existing current-frame tracking is
        // still valid and no new point is smuggled into its map.
        CancelPreparation();
        return;
    }
    if (!preparation_steps_.empty() && time <= preparation_steps_.back().time)
        throw std::runtime_error("preparation bridge timestamps not increasing");
    PreparationBridgeStep step;
    step.time = time;
    step.motion = motion;
    step.flow = flow;
    step.pyramid.push_back(pyramid);
    preparation_steps_.push_back(std::move(step));
    preparation_current_segments_ = segments;
}

FrontendPreparationAdoption StereoFrontend::AdoptPreparedKeyframe(
    const FrontendFrameCompletion& completed, const std::vector<std::uint64_t>& accepted_map_ids) {
    FrontendPreparationAdoption result;
    auto reject = [&](const char* reason) {
        result.reason = reason;
        result.adopted_new_points = 0;
        result.refreshed_existing_points = 0;
        return result;
    };
    if (!preparation_identity_ || !completed.frontend ||
        completed.frontend->completed_preparation_identity_ != preparation_identity_)
        return reject("preparation_identity_mismatch_or_expired");
    const auto& source = *completed.frontend;
    const auto& identity = *preparation_identity_;
    if (source.last_time_ != identity.time ||
        completed.result.raw_left_pose.time_ns != identity.time || !completed.result.keyframe ||
        source.previous_pyramid_.size() != 1 ||
        (preparation_steps_.empty() ? last_time_ != identity.time
                                    : preparation_steps_.back().time != last_time_))
        return reject("preparation_timestamp_or_state_mismatch");
    auto map_ids = accepted_map_ids;
    std::sort(map_ids.begin(), map_ids.end());
    if (map_ids.empty() || map_ids.front() == 0 ||
        std::adjacent_find(map_ids.begin(), map_ids.end()) != map_ids.end())
        return reject("invalid_accepted_map_ids");
    auto in_map = [&](std::uint64_t id) {
        return std::binary_search(map_ids.begin(), map_ids.end(), id);
    };
    std::vector<Landmark> refreshed_existing;
    for (const auto& feature : source.features_) {
        if (feature.id >= identity.first_id)
            continue;
        const auto current = std::find_if(features_.begin(), features_.end(),
            [&](const auto& point) { return point.id == feature.id; });
        if (current == features_.end())
            continue;
        const auto measured = std::find_if(source.landmarks_.begin(), source.landmarks_.end(),
            [&](const auto& point) { return point.id == feature.id; });
        if (measured == source.landmarks_.end())
            return reject("prepared_feature_has_no_stereo_depth");
        Eigen::Vector3d point = measured->point;
        bool valid = point.allFinite() && point.z() > 0.05;
        for (const auto& step : preparation_steps_) {
            if (!valid)
                break;
            point = (step.motion.rotation * point + step.motion.translation).eval();
            valid = point.allFinite() && point.z() > 0.05;
        }
        if (valid) {
            const Eigen::Vector2d projected(
                rectifier_.camera_.fx * point.x() / point.z() + rectifier_.camera_.cx,
                rectifier_.camera_.fy * point.y() / point.z() + rectifier_.camera_.cy);
            cv::Point2f measured_pixel;
            valid = rectifier_.RectifyPoint(current->point, false, measured_pixel) &&
                (projected - Eigen::Vector2d(measured_pixel.x, measured_pixel.y)).norm() <= 2.0;
        }
        if (valid)
            refreshed_existing.push_back({feature.id, point});
        else
            ++result.rejected_existing_depths;
    }
    std::vector<TrackPoint> new_features;
    std::vector<Landmark> new_landmarks;
    for (const auto& feature : source.features_) {
        if (feature.id < identity.first_id || feature.id >= identity.end_id || !in_map(feature.id))
            continue;
        const auto landmark = std::find_if(source.landmarks_.begin(), source.landmarks_.end(),
            [&](const auto& point) { return point.id == feature.id; });
        if (landmark == source.landmarks_.end())
            return reject("prepared_feature_has_no_stereo_depth");
        new_features.push_back(feature);
        new_landmarks.push_back(*landmark);
    }
    const std::size_t new_count = new_features.size();
    auto previous_pyramid = source.previous_pyramid_.front();
    for (const auto& step : preparation_steps_) {
        std::vector<TrackPoint> eligible;
        std::vector<Landmark> predicted_landmarks;
        std::vector<cv::Point2f> predicted_pixels;
        for (std::size_t index = 0; index < new_features.size(); ++index) {
            const Eigen::Vector3d point =
                step.motion.rotation * new_landmarks[index].point + step.motion.translation;
            if (!point.allFinite() || point.z() <= 0.05) {
                ++result.projection_rejected_points;
                continue;
            }
            const auto& intrinsics = rectifier_.camera_;
            const cv::Point2f projected(
                static_cast<float>(intrinsics.fx * point.x() / point.z() + intrinsics.cx),
                static_cast<float>(intrinsics.fy * point.y() / point.z() + intrinsics.cy));
            const auto pixel = rectifier_.GetTrackingPixel(projected);
            if (pixel.x < 0 || pixel.y < 0 || pixel.x >= previous_.cols ||
                pixel.y >= previous_.rows) {
                ++result.projection_rejected_points;
                continue;
            }
            eligible.push_back(new_features[index]);
            predicted_landmarks.push_back({new_features[index].id, point});
            predicted_pixels.push_back(pixel);
        }
        if (eligible.empty()) {
            new_features.clear();
            new_landmarks.clear();
            break;
        }
        const auto tracked = TrackGridFeaturesPredicted(
            previous_pyramid, step.pyramid.front(), eligible, predicted_pixels, 30, 1.0, step.flow);
        result.lk_rejected_points += eligible.size() - tracked.points.size();
        new_features.clear();
        new_landmarks.clear();
        for (const auto& feature : tracked.points) {
            const auto predicted =
                std::find_if(predicted_landmarks.begin(), predicted_landmarks.end(),
                    [&](const auto& point) { return point.id == feature.id; });
            if (predicted == predicted_landmarks.end())
                return reject("bridge_tracker_returned_unknown_id");
            const auto index = static_cast<std::size_t>(predicted - predicted_landmarks.begin());
            // Geometric validation uses actual LK pixels. Projection alone is
            // never a measurement or sufficient reason to admit a new point.
            if (cv::norm(feature.point - predicted_pixels[index]) > 2.0) {
                ++result.reprojection_rejected_points;
                continue;
            }
            new_features.push_back(feature);
            new_landmarks.push_back(*predicted);
        }
        previous_pyramid = step.pyramid.front();
    }
    result.tracked_new_points = new_features.size();
    result.rejected_new_points = new_count - new_features.size();
    auto candidate = *this;
    std::vector<TrackPoint> merged_features;
    std::vector<Landmark> merged_landmarks;
    const auto budget = static_cast<std::size_t>(
        initialized_max_features_ ? initialized_max_features_ : max_features_);
    auto append = [&](const TrackPoint& feature, const Landmark& landmark, bool new_point) {
        if (merged_features.size() >= budget)
            return;
        if (std::any_of(merged_features.begin(), merged_features.end(), [&](const auto& previous) {
                return previous.id == feature.id ||
                    (previous.point - feature.point).dot(previous.point - feature.point) < 49.0F;
            }))
            return;
        merged_features.push_back(feature);
        merged_landmarks.push_back(landmark);
        if (in_map(feature.id))
            ++result.map_supported_points;
        if (new_point)
            ++result.adopted_new_points;
    };
    auto append_current = [&](bool mapped) {
        for (const auto& feature : features_) {
            if (in_map(feature.id) != mapped)
                continue;
            const auto landmark = std::find_if(landmarks_.begin(), landmarks_.end(),
                [&](const auto& point) { return point.id == feature.id; });
            if (landmark != landmarks_.end()) {
                const auto refreshed =
                    std::find_if(refreshed_existing.begin(), refreshed_existing.end(),
                        [&](const auto& point) { return point.id == feature.id; });
                const auto before = merged_features.size();
                append(
                    feature, refreshed == refreshed_existing.end() ? *landmark : *refreshed, false);
                if (refreshed != refreshed_existing.end() && merged_features.size() != before)
                    ++result.refreshed_existing_points;
            }
        }
    };
    append_current(true);
    for (std::size_t index = 0; index < new_features.size(); ++index)
        append(new_features[index], new_landmarks[index], true);
    append_current(false);
    if (result.map_supported_points < 12)
        return reject("insufficient_current_map_support_after_bridge");
    candidate.features_ = std::move(merged_features);
    candidate.landmarks_ = std::move(merged_landmarks);
    candidate.estimator_map_ids_ = std::move(map_ids);
    candidate.keyframe_anchors_ = source.keyframe_anchors_;
    candidate.last_keyframe_time_ = identity.time;
    candidate.frames_since_keyframe_ = static_cast<int>(preparation_steps_.size());
    if (point_line_.enabled) {
        std::vector<PointLineSample> samples;
        for (std::size_t index = 0; index < candidate.features_.size(); ++index) {
            const auto& feature = candidate.features_[index];
            samples.push_back({feature.id, {feature.point.x, feature.point.y},
                candidate.landmarks_[index].point});
        }
        candidate.previous_lines_ =
            AssociatePointLines(preparation_current_segments_, samples, point_line_);
    }
    candidate.CancelPreparation();
    result.current_left_pose = {candidate.last_time_, candidate.position_,
        Eigen::Quaterniond(candidate.rotation_ * rectifier_.rectified_from_left_)};
    for (std::size_t index = 0; index < candidate.features_.size(); ++index) {
        const auto& feature = candidate.features_[index];
        cv::Point2f measured;
        if (!rectifier_.RectifyPoint(feature.point, false, measured))
            return reject("adopted_point_outside_stereo_projection");
        result.current_tracks.push_back({feature.id, {measured.x, measured.y},
            Eigen::Vector2d::Zero(), candidate.landmarks_[index].point, false});
    }
    *this = std::move(candidate);
    result.accepted = true;
    result.reason = "accepted_causally_tracked_map_points";
    return result;
}

std::size_t StereoFrontend::RefreshPreviousDepth() {
    cv::Mat right;
    if (rectifier_.IsUsingSensorPixels())
        right = previous_right_raw_;
    else
        rectifier_.RectifyRight(previous_right_raw_, &right);
    TrackingPyramid right_pyramid(right);
#ifdef VIO_STEREO_GEOMETRY_PROBE
    auto matches = TrackStereoGeometry(
        previous_pyramid_.front(), right_pyramid, features_, rectifier_.camera_);
#else
    auto matches = TrackGridFeatures(previous_pyramid_.front(), right_pyramid, features_, 30, 1.0);
#endif
    std::vector<StereoTrackMeasurement> measurements;
    measurements.reserve(matches.points.size());
    AppendStereoDepth(
        features_, matches, rectifier_.camera_, stereo_vertical_px_, &measurements, &rectifier_);
    if (measurements.size() < 12) {
        RecoveryPair pair{rectifier_, previous_, right, {}, {}};
        const auto missing = pair.Prepare(WithoutDepth(features_, measurements));
        const auto recovery =
            MatchStereoPatches(pair.first, pair.second, missing, 128, stereo_vertical_search_px_);
        AppendStereoDepth(
            missing, recovery, rectifier_.camera_, stereo_vertical_px_, &measurements);
    }
    if (measurements.size() < 12)
        throw std::runtime_error("previous stereo depth refresh lacks support");
    std::vector<Landmark> fresh;
    fresh.reserve(measurements.size());
    for (const auto& measurement : measurements)
        fresh.push_back({measurement.id, measurement.point_in_left});
    landmarks_ = std::move(fresh);
    return landmarks_.size();
}

StereoFrontendResult StereoFrontend::Advance(TimeNs time, const cv::Mat& left, const cv::Mat& right,
    const MotionEstimate* prediction, bool force_keyframe, bool defer_optional_keyframe,
    StereoKeyframePreparation::Impl* preparation, bool export_pose_inputs,
    const cv::Mat& ready_disparity) {
    if (time < 0 || time <= last_time_ ||
        (!intermediate_images_.empty() && time <= intermediate_images_.back().time))
        throw std::runtime_error("frontend timestamp not increasing");
    StereoFrontendResult result;
    const bool retry_allowed = FrontendRetryAllowed(consecutive_failures_);
    auto flow = estimator_initialized_ ? initialized_flow_ : initialization_flow_;
    // Keep both pyramids available across the first fast transition. Only cap
    // temporal search for short, low-rotation steps with a valid IMU prior.
    static const bool kAdaptiveTemporal = [] {
        const char* value = std::getenv("VIO_LK_ADAPTIVE_TEMPORAL");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    if (kAdaptiveTemporal && prediction && last_time_ >= 0 && time - last_time_ <= 50000000 &&
        prediction->rotation.trace() > 1.0 + 2.0 * std::cos(0.17453292519943295))
        flow.max_level = std::min(flow.max_level, 3);
    result.lk_window = flow.window_size;
    result.lk_levels = flow.max_level;
    auto stage_begin = std::chrono::steady_clock::now();
    auto stage_ms = [&]() {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double, std::milli>(now - stage_begin).count();
        stage_begin = now;
        return elapsed;
    };
    cv::Mat gray, other;
    if (rectifier_.IsUsingSensorPixels()) {
        if (left.type() != CV_8UC1 || right.type() != CV_8UC1 || left.size() != right.size())
            throw std::runtime_error("invalid equidistant stereo pair");
        gray = left;
        other = right;
    } else if (keyframe_.enabled) {
        if (right.type() != CV_8UC1 || right.size() != left.size())
            throw std::runtime_error("invalid cached right image");
        rectifier_.RectifyLeft(left, &gray);
    } else {
        // Left and right rectification are independent remaps; run the right side while the
        // left is being produced instead of adding the two latencies together.
        std::exception_ptr right_error;
        std::thread right_thread([&] {
            try {
                rectifier_.RectifyRight(right, &other);
            } catch (...) {
                right_error = std::current_exception();
            }
        });
        rectifier_.RectifyLeft(left, &gray);
        right_thread.join();
        if (right_error)
            std::rethrow_exception(right_error);
    }
    if (!rectifier_.IsUsingSensorPixels())
        result.rectify_ms = stage_ms();
    JoinedLineDetection line_task;
    if (parallel_lines_ && !previous_.empty()) {
        thread_local LineDetectionWorker worker;
        // Rectification allocated gray in this call; both branches only read it.
        // Capture its owning Mat and options, never a mutable frontend pointer.
        line_task.result = worker.Submit(gray, point_line_);
        result.line_detection_parallel = true;
    }
    std::vector<TrackingPyramid> right_storage;
    std::optional<TrackingPyramid> right_pyramid;
    std::exception_ptr pyramid_error;
    std::thread pyramid_thread;
    if (!keyframe_.enabled) {
        // The two pyramid builds are independent as well; overlap them.
        pyramid_thread = std::thread([&] {
            try {
                right_pyramid.emplace(other);
            } catch (...) {
                pyramid_error = std::current_exception();
            }
        });
    }
    TrackingPyramid current_pyramid(gray);
    if (pyramid_thread.joinable()) {
        pyramid_thread.join();
        if (pyramid_error)
            std::rethrow_exception(pyramid_error);
        right_storage.push_back(std::move(*right_pyramid));
    }
    result.pyramid_ms = stage_ms();
    std::size_t motion_correspondences = 0, motion_inliers = 0;
    double motion_ms = 0;
    std::vector<LineSegment> current_segments;
    bool lines_detected = false;
    MotionEstimate temporal_motion;
    auto line_samples = [&](const std::vector<TrackPoint>& points) {
        std::vector<PointLineSample> samples;
        for (const auto& tracked_feature : points) {
            const auto it = std::find_if(
                landmarks_.begin(), landmarks_.end(), [&](const auto& matched_landmark) {
                    return matched_landmark.id == tracked_feature.id;
                });
            if (it != landmarks_.end())
                samples.push_back({tracked_feature.id,
                    {tracked_feature.point.x, tracked_feature.point.y}, it->point});
        }
        return samples;
    };
    if (!previous_.empty()) {
        std::vector<cv::Point2f> initial;
        if (prediction) {
            if (!prediction->rotation.allFinite() || !prediction->translation.allFinite())
                throw std::runtime_error("nonfinite frontend prediction");
            for (const auto& feature : features_) {
                auto pixel = feature.point;
                const auto landmark = std::find_if(landmarks_.begin(), landmarks_.end(),
                    [&](const auto& point) { return point.id == feature.id; });
                if (landmark != landmarks_.end()) {
                    const Eigen::Vector3d point =
                        prediction->rotation * landmark->point + prediction->translation;
                    if (point.allFinite() && point.z() > 0.05) {
                        const auto& intrinsics = rectifier_.camera_;
                        pixel = rectifier_.GetTrackingPixel(
                            {static_cast<float>(
                                intrinsics.fx * point.x() / point.z() + intrinsics.cx),
                                static_cast<float>(
                                    intrinsics.fy * point.y() / point.z() + intrinsics.cy)});
                    }
                }
                initial.push_back(pixel);
            }
        }
        auto tracks = prediction ? TrackGridFeaturesPredicted(previous_pyramid_.front(),
                                        current_pyramid, features_, initial, 30, 1.0, flow)
                                : TrackGridFeatures(previous_pyramid_.front(), current_pyramid,
                                        features_, 30, 1.0, flow);
        TrackResult direct_tracks;
        if (!intermediate_images_.empty())
            direct_tracks = tracks;
        result.intermediate_bridge_frames = intermediate_images_.size();
        TrackResult bridge_tracks;
        if (!intermediate_images_.empty()) {
            const auto direct_depths =
                std::count_if(tracks.points.begin(), tracks.points.end(), [&](const auto& track) {
                    return std::any_of(landmarks_.begin(), landmarks_.end(),
                        [&](const auto& landmark) { return landmark.id == track.id; });
                });
            // Preserve healthy direct tracking. Reuse the existing keyframe
            // low-support threshold rather than replacing every track set
            // whose intermediate chain happens to retain one more point.
            if (direct_depths < keyframe_.min_tracks)
                bridge_tracks = GetIntermediateTracks(time, current_pyramid);
        }
        result.intermediate_bridge_tracks = bridge_tracks.points.size();
        // Both alternatives use actual current pixels. A bridge never adds a
        // point ID or a depth, and is tried only when it retained more support.
        if (bridge_tracks.points.size() > tracks.points.size()) {
            tracks = std::move(bridge_tracks);
            result.intermediate_bridge_selected = true;
        }
        intermediate_images_.clear();
        intermediate_points_.clear();
        result.predicted_lk = prediction != nullptr;
        result.prediction_retries = tracks.prediction_retries;
        result.prediction_recovered = tracks.prediction_recovered;
        std::vector<Eigen::Vector3d> object;
        std::vector<cv::Point2f> image;
        auto correspondences = [&]() {
            object.clear();
            image.clear();
            result.pose_inputs.clear();
            for (const auto& track : tracks.points) {
                const auto it = std::find_if(landmarks_.begin(), landmarks_.end(),
                    [&](const auto& matched_landmark) { return matched_landmark.id == track.id; });
                if (it != landmarks_.end()) {
                    auto measured = track;
                    if (!rectifier_.RectifyPoint(track.point, false, measured.point))
                        continue;
                    object.push_back(it->point);
                    image.push_back(measured.point);
                    if (export_pose_inputs)
                        result.pose_inputs.push_back(measured);
                }
            }
        };
        correspondences();
        std::optional<MotionEstimate> bridge_motion;
        if (result.intermediate_bridge_selected) {
            try {
                // Reject a chain with insufficient geometric support before any
                // later recovery or stereo refresh can modify the source map.
                bridge_motion = EstimateCameraMotion(object, image, rectifier_.camera_, motion_);
            } catch (const TrackingFailure&) {
                tracks = direct_tracks;
                result.intermediate_bridge_selected = false;
                result.intermediate_bridge_rejected = true;
                correspondences();
            }
        }
        // Test the cost and recovery yield of equalized tracking when a motion prior exists.
        static const bool kSkipPredictedEqualization = [] {
            const char* value = std::getenv("VIO_SKIP_PREDICTED_EQUALIZATION");
            return value && value[0] == '1' && value[1] == '\0';
        }();
        if (retry_allowed && object.size() < 12 && !(prediction && kSkipPredictedEqualization)) {
            result.temporal_recovery_attempted = true;
            cv::Mat normalized_previous, normalized_current;
            cv::equalizeHist(previous_, normalized_previous);
            cv::equalizeHist(gray, normalized_current);
            auto recovery =
                TrackGridFeatures(normalized_previous, normalized_current, features_, 30, 1.0);
            const auto original = tracks;
            const auto original_count = object.size();
            tracks = std::move(recovery);
            correspondences();
            if (object.size() <= original_count) {
                tracks = original;
                correspondences();
            } else {
                bridge_motion.reset();
                result.intermediate_bridge_selected = false;
            }
        }
        result.temporal_ms = stage_ms();
        const auto motion_begin = std::chrono::steady_clock::now();
        MotionEstimate motion;
        std::size_t recovery_candidates = 0;
        std::size_t relaxed_candidates = 0;
        bool prediction_fallback_used = false;
        try {
            motion = bridge_motion
                ? *bridge_motion
                : EstimateCameraMotion(object, image, rectifier_.camera_, motion_);
        } catch (const std::runtime_error&) {
            bool refreshed_motion = false;
            if (retry_allowed && object.size() < 12) {
                // A difficult frame may fail only because the strict 1 px
                // round-trip gate rejects otherwise geometrically consistent
                // tracks. Retry once with a bounded 3 px gate, then require
                // the same PnP consensus before accepting any result.
                result.relaxed_lk_retry_attempted = true;
                const char* retry_profile = std::getenv("SPACEMIT_VSLAM_PROFILE");
                if (retry_profile && retry_profile[0] == '1' && retry_profile[1] == '\0')
                    std::fprintf(stderr,
                        "VIO_BEFORE_RELAXED previous=%lld initial_motion_ms=%.3f "
                        "tracks=%zu pnp=%zu\n",
                        static_cast<long long>(last_time_),
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - motion_begin)
                            .count(),
                        tracks.points.size(), object.size());
                const auto original = tracks;
                const auto relaxed = prediction
                    ? TrackGridFeaturesPredicted(previous_pyramid_.front(), current_pyramid,
                        features_, initial, 30, 3.0, OpticalFlowOptions{})
                    : TrackGridFeatures(previous_pyramid_.front(), current_pyramid, features_, 30,
                        3.0, OpticalFlowOptions{});
                relaxed_candidates = relaxed.points.size();
                tracks = relaxed;
                correspondences();
                try {
                    motion = EstimateCameraMotion(object, image, rectifier_.camera_, motion_);
                    refreshed_motion = true;
                    result.relaxed_lk_retry_succeeded = true;
                    result.lk_window = 21;
                    result.lk_levels = 3;
                } catch (const TrackingFailure&) {
                    tracks = original;
                    correspondences();
                }
            }
            if (!refreshed_motion && retry_allowed && geometric_lk_retry_ &&
                (flow.window_size < 21 || flow.max_level < 3)) {
                result.geometric_lk_retry_attempted = true;
                const auto original = tracks;
                tracks = TrackGridFeatures(previous_pyramid_.front(), current_pyramid, features_,
                    30, 1.0, OpticalFlowOptions{});
                correspondences();
                try {
                    motion = EstimateCameraMotion(object, image, rectifier_.camera_, motion_);
                    refreshed_motion = true;
                    result.geometric_lk_retry_succeeded = true;
                    result.lk_window = 21;
                    result.lk_levels = 3;
                } catch (const TrackingFailure&) {
                    tracks = original;
                    correspondences();
                }
            }
            if (!refreshed_motion && retry_allowed && keyframe_.enabled &&
                !previous_right_raw_.empty()) {
                result.stereo_depth_refresh_attempted = true;
                const auto refresh_begin = std::chrono::steady_clock::now();
                const auto before_refresh = object.size();
                try {
                    result.refreshed_depths = RefreshPreviousDepth();
                    correspondences();
                    if (object.size() < 12)
                        throw std::runtime_error("refreshed temporal support insufficient");
                    motion = EstimateCameraMotion(object, image, rectifier_.camera_, motion_);
                    refreshed_motion = true;
                    result.stereo_depth_refresh_succeeded = true;
                } catch (const std::runtime_error&) {
                    // Existing failure-only recovery remains available.
                }
                const auto refresh_end = std::chrono::steady_clock::now();
                const char* profile = std::getenv("SPACEMIT_VSLAM_PROFILE");
                if (profile && profile[0] == '1' && profile[1] == '\0')
                    std::fprintf(stderr,
                        "VIO_DEPTH_RETRY previous=%lld before_ms=%.3f refresh_ms=%.3f "
                        "tracks=%zu pnp_before=%zu pnp_after=%zu recovered=%d\n",
                        static_cast<long long>(last_time_),
                        std::chrono::duration<double, std::milli>(refresh_begin - motion_begin)
                            .count(),
                        std::chrono::duration<double, std::milli>(refresh_end - refresh_begin)
                            .count(),
                        tracks.points.size(), before_refresh, object.size(),
                        static_cast<int>(refreshed_motion));
            }
            if (!refreshed_motion) {
                if (prediction && keyframe_.enabled && keyframe_.allow_prediction_only_refresh &&
                    object.size() < 12) {
                    // Keep the frame alive with the exact IMU-predicted camera
                    // motion, then force a stereo keyframe refresh below. The
                    // backend still receives fresh >=12-point stereo support.
                    motion = *prediction;
                    motion.inliers = 0;
                    motion_correspondences = 0;
                    prediction_fallback_used = true;
                    refreshed_motion = true;
                }
            }
            if (!refreshed_motion) {
                if (!recovery_) {
                    if (result.relaxed_lk_retry_attempted) {
                        // Preserve timing on the throw path: the caller never receives result.
                        const char* profile = std::getenv("SPACEMIT_VSLAM_PROFILE");
                        if (profile && profile[0] == '1' && profile[1] == '\0') {
                            const double retry_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - motion_begin)
                                                        .count();
                            std::fprintf(stderr,
                                "VIO_LK_FAIL previous=%lld temporal_ms=%.3f "
                                "motion_recovery_ms=%.3f "
                                "geometric=%d depth_refresh=%d final_pnp=%zu relaxed_tracks=%zu\n",
                                static_cast<long long>(last_time_), result.temporal_ms, retry_ms,
                                static_cast<int>(result.geometric_lk_retry_attempted),
                                static_cast<int>(result.stereo_depth_refresh_attempted),
                                object.size(), relaxed_candidates);
                        }
                        throw TrackingFailure(
                            "insufficient PnP correspondences after relaxed LK: strict=" +
                            std::to_string(object.size()) +
                            " relaxed=" + std::to_string(relaxed_candidates));
                    }
                    throw;
                }
                result.learned_recovery_attempted = true;
                RecoveryRequest request;
                request.source_time_ns = last_time_;
                request.target_time_ns = time;
                request.source_gray = previous_;
                request.target_gray = gray;
                for (const auto& tracked_feature : features_) {
                    const auto matched_landmark = std::find_if(landmarks_.begin(), landmarks_.end(),
                        [&](const auto& v) { return v.id == tracked_feature.id; });
                    if (matched_landmark != landmarks_.end())
                        request.anchors.push_back(
                            {tracked_feature.id, tracked_feature.point, matched_landmark->point});
                }
                ValidateRecoveryRequest(request);
                const auto recovered = ValidateTemporalRecovery(
                    request, recovery_(request), rectifier_.camera_, motion_);
                motion = recovered.motion;
                tracks.points = recovered.tracks;
                recovery_candidates = recovered.candidates;
                result.learned_recovery_accepted = true;
                result.pose_inputs.clear();
            }
        }
        motion_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - motion_begin)
                        .count();
        motion_correspondences = prediction_fallback_used
            ? 0
            : (result.learned_recovery_accepted ? recovery_candidates : object.size());
        motion_inliers = motion.inliers;
        result.prediction_fallback_used = prediction_fallback_used;
        if (point_line_.enabled && !prediction_fallback_used) {
            const auto line_begin = std::chrono::steady_clock::now();
            // Check if we should detect lines this frame based on interval
            const bool should_detect_lines =
                (keyframes_since_line_detection_ >= point_line_.line_detection_interval);
            if (should_detect_lines) {
                if (line_task.result.valid()) {
                    const auto waiting = std::chrono::steady_clock::now();
                    auto detection = line_task.result.get();
                    result.line_wait_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - waiting)
                                            .count();
                    result.line_detection_ms = detection.elapsed_ms;
                    current_segments = std::move(detection.segments);
                } else {
                    const auto detection_begin = std::chrono::steady_clock::now();
                    current_segments = DetectLines(gray);
                    result.line_detection_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - detection_begin)
                                                    .count();
                }
                lines_detected = true;
                // Reset counter after detecting lines
                keyframes_since_line_detection_ = 0;
            } else {
                // Reuse previous line segments when skipping detection
                current_segments =
                    current_segments.empty() ? std::vector<LineSegment>() : current_segments;
            }
            const auto associated =
                AssociatePointLines(current_segments, line_samples(tracks.points), point_line_);
            const auto check = FilterPointLineMotion(previous_lines_, associated,
                line_samples(features_), motion, rectifier_.camera_, point_line_);
            result.matched_lines = check.matches;
            result.line_checked_points = check.checked_points;
            result.line_rejected_points = check.rejected_ids.size();
            if (!check.rejected_ids.empty()) {
                tracks.points.erase(std::remove_if(tracks.points.begin(), tracks.points.end(),
                                        [&](const auto& tracked_feature) {
                                            return std::binary_search(check.rejected_ids.begin(),
                                                check.rejected_ids.end(), tracked_feature.id);
                                        }),
                    tracks.points.end());
                correspondences();
                if (object.size() < 12)
                    throw TrackingFailure("point-line filtering leaves insufficient support");
                motion = EstimateCameraMotion(object, image, rectifier_.camera_, motion_);
                motion_correspondences = object.size();
                motion_inliers = motion.inliers;
            }
            result.line_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - line_begin)
                                .count();
        }
        temporal_motion = motion;
        rotation_ = (rotation_ * motion.rotation.transpose()).eval();
        position_ -= rotation_ * motion.translation;
        features_ = tracks.points;
    }
    const auto decision = SelectKeyframe(keyframe_anchors_, features_, frames_since_keyframe_ + 1,
        estimator_initialized_, keyframe_, keyframe_stride_phase_, keyframe_low_match_);
    keyframe_stride_phase_ = (keyframe_stride_phase_ + 1) % keyframe_.max_interval;
    result.keyframe = decision.selected;
    result.keyframe_reason = decision.reason;
    if (force_keyframe) {
        result.keyframe = true;
        result.keyframe_reason = "estimator_handoff";
    }
    if (keyframe_.enabled && !result.keyframe && keyframe_.max_interval_ms &&
        last_keyframe_time_ >= 0 &&
        time - last_keyframe_time_ >= static_cast<TimeNs>(keyframe_.max_interval_ms) * 1000000) {
        result.keyframe = true;
        result.keyframe_reason = "sensor_time_interval";
    }
    if (keyframe_.enabled && !keyframe_.absolute_stride && !result.keyframe &&
        motion_correspondences &&
        static_cast<double>(motion_inliers) <
            keyframe_.min_motion_inlier_ratio * motion_correspondences) {
        result.keyframe = true;
        result.keyframe_reason = "low_motion_inliers";
    }
    if (result.stereo_depth_refresh_attempted) {
        result.keyframe = true;
        result.keyframe_reason = "depth_refresh";
    }
    std::size_t known = 0;
    for (const auto& feature : features_)
        if (std::find(estimator_map_ids_.begin(), estimator_map_ids_.end(), feature.id) !=
            estimator_map_ids_.end())
            ++known;
    if (!result.keyframe && known < 12) {
        result.keyframe = true;
        result.keyframe_reason = "low_map_support";
    }
    if (defer_optional_keyframe && keyframe_.enabled && estimator_initialized_ && result.keyframe &&
        !force_keyframe && !result.stereo_depth_refresh_attempted && known > 12) {
        // Keep tracking existing IDs while mapping has no capacity. Do not
        // advance the stereo anchor or create depths that cannot enter its map.
        // At the support floor stereo is no longer optional. Fresh depth can
        // preserve temporal tracking, but still needs real backend admission.
        result.keyframe = false;
        result.keyframe_reason = "mapping_busy";
    }
    // Update line detection counter after keyframe decision is finalized
    if (result.keyframe && keyframe_.enabled) {
        keyframes_since_line_detection_++;
    }
    if (preparation && estimator_initialized_ && result.keyframe && !force_keyframe &&
        !result.stereo_depth_refresh_attempted && known > 12) {
        constexpr std::uint64_t kMaximumDetected = 8 * 6 * 12;
        if (next_id_ > std::numeric_limits<std::uint64_t>::max() - kMaximumDetected)
            throw std::runtime_error("insufficient feature IDs for stereo preparation");
        preparation->frontend_ = std::make_unique<StereoFrontend>(*this);
        const auto identity = std::make_shared<StereoPreparationIdentity>(
            StereoPreparationIdentity{time, next_id_, next_id_ + kMaximumDetected});
        preparation->identity_ = identity;
        preparation_identity_ = identity;
        preparation_steps_.clear();
        preparation_current_segments_ = current_segments;
        preparation->time_ = time;
        // Pyramid level zero owns its pixels even for borrowed DMA input.
        preparation->gray_ = current_pyramid.GetLevels().front();
        preparation->right_ = right.clone();
        preparation->pyramid_.push_back(current_pyramid);
        preparation->segments_ = current_segments;
        preparation->lines_detected_ = lines_detected;
        preparation->result_ = result;
        preparation->result_.motion_ms = motion_ms;
        preparation->result_.motion_correspondences = motion_correspondences;
        preparation->result_.motion_inliers = motion_inliers;
        // Future live tracking cannot allocate IDs from the task's range.
        // Reserving unused IDs is harmless; reclaiming requires sole ownership.
        next_id_ += kMaximumDetected;
        result.keyframe = false;
        result.keyframe_reason = "stereo_preparation_deferred";
    }
    // Feed the low-match tracker the decision-time tracked supply, before the
    // ordinary-frame path reduces features_ to the map-retained set.
    if (keyframe_.enabled)
        ObserveKeyframeLowMatch(keyframe_low_match_, result.keyframe,
            static_cast<std::uint32_t>(features_.size()),
            static_cast<std::uint32_t>(keyframe_.min_tracks));
    if (!result.keyframe) {
        // Propagated depths seed the following PnP only; they are never fabricated
        // right-image measurements and never admitted as new backend landmarks.
        std::vector<Landmark> propagated;
        std::vector<TrackPoint> retained;
        for (const auto& tracked_feature : features_) {
            const auto it = std::find_if(
                landmarks_.begin(), landmarks_.end(), [&](const auto& matched_landmark) {
                    return matched_landmark.id == tracked_feature.id;
                });
            if (it == landmarks_.end())
                continue;
            const Eigen::Vector3d p =
                temporal_motion.rotation * it->point + temporal_motion.translation;
            if (!p.allFinite() || p.z() <= 0)
                continue;
            cv::Point2f measured;
            if (!rectifier_.RectifyPoint(tracked_feature.point, false, measured))
                continue;
            propagated.push_back({tracked_feature.id, p});
            retained.push_back(tracked_feature);
            result.tracks.push_back(
                {tracked_feature.id, {measured.x, measured.y}, Eigen::Vector2d::Zero(), p, false});
        }
        if (result.tracks.size() < 12)
            throw TrackingFailure("insufficient propagated tracked depth");
        landmarks_ = std::move(propagated);
        features_ = std::move(retained);
        if (point_line_.enabled) {
            const auto begin = std::chrono::steady_clock::now();
            previous_lines_ =
                AssociatePointLines(current_segments, line_samples(features_), point_line_);
            result.supported_lines = previous_lines_.size();
            if (line_factors_ && !keyframe_.enabled)
                for (const auto& line : previous_lines_) {
                    LineTrackMeasurement line_measurement;
                    line_measurement.support_ids = line.ids;
                    line_measurement.left_first = line.segment.first;
                    line_measurement.left_second = line.segment.second;
                    line_measurement.has_stereo = false;
                    result.lines.push_back(std::move(line_measurement));
                }
            result.line_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                    .count();
        }
        AppendPreparationBridge(time, temporal_motion, flow, current_pyramid, current_segments);
        result.motion_ms = motion_ms;
        result.motion_correspondences = motion_correspondences;
        result.motion_inliers = motion_inliers;
        result.raw_left_pose = {
            time, position_, Eigen::Quaterniond(rotation_ * rectifier_.rectified_from_left_)};
        previous_ = current_pyramid.GetLevels().front();
        previous_pyramid_.clear();
        previous_pyramid_.push_back(std::move(current_pyramid));
        last_time_ = time;
        previous_right_raw_ = right.clone();
        ++frames_since_keyframe_;
        return result;
    }
    result.motion_ms = motion_ms;
    result.motion_correspondences = motion_correspondences;
    result.motion_inliers = motion_inliers;
    if (retain_accepted_tracks_ && estimator_initialized_) {
        // Only synchronous stereo refresh needs this bridge. Deferred tasks
        // return above and must not label old monocular depth as new stereo.
        for (const auto& feature : features_) {
            if (std::find(estimator_map_ids_.begin(), estimator_map_ids_.end(), feature.id) ==
                estimator_map_ids_.end())
                continue;
            const auto old = std::find_if(landmarks_.begin(), landmarks_.end(),
                [&](const auto& point) { return point.id == feature.id; });
            if (old == landmarks_.end())
                continue;
            const Eigen::Vector3d point =
                temporal_motion.rotation * old->point + temporal_motion.translation;
            if (!point.allFinite() || point.z() <= 0.05)
                continue;
            const Eigen::Vector2d projected(
                rectifier_.camera_.fx * point.x() / point.z() + rectifier_.camera_.cx,
                rectifier_.camera_.fy * point.y() / point.z() + rectifier_.camera_.cy);
            cv::Point2f measured;
            if (!rectifier_.RectifyPoint(feature.point, false, measured))
                continue;
            const Eigen::Vector2d pixel(measured.x, measured.y);
            if ((projected - pixel).norm() <= 2.0)
                result.retained_map_tracks.push_back(
                    {feature.id, pixel, Eigen::Vector2d::Zero(), point, false});
        }
    }
    return FinishStereoKeyframe(time, gray, right, std::move(other), std::move(current_pyramid),
        std::move(right_storage), std::move(current_segments), lines_detected, std::move(result),
        ready_disparity);
}

StereoFrontendResult StereoFrontend::FinishStereoKeyframe(TimeNs time, const cv::Mat& gray,
    const cv::Mat& right, cv::Mat other, TrackingPyramid current_pyramid,
    std::vector<TrackingPyramid> right_storage, std::vector<LineSegment> current_segments,
    bool lines_detected, StereoFrontendResult result, const cv::Mat& ready_disparity) {
    CancelPreparation();
    const auto flow = estimator_initialized_ ? initialized_flow_ : initialization_flow_;
    auto stage_begin = std::chrono::steady_clock::now();
    auto stage_ms = [&]() {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double, std::milli>(now - stage_begin).count();
        stage_begin = now;
        return elapsed;
    };
    auto line_samples = [&](const std::vector<TrackPoint>& points) {
        std::vector<PointLineSample> samples;
        for (const auto& feature : points) {
            const auto landmark = std::find_if(landmarks_.begin(), landmarks_.end(),
                [&](const auto& point) { return point.id == feature.id; });
            if (landmark != landmarks_.end())
                samples.push_back(
                    {feature.id, {feature.point.x, feature.point.y}, landmark->point});
        }
        return samples;
    };
    if (keyframe_.enabled) {
        const auto begin = std::chrono::steady_clock::now();
        if (rectifier_.IsUsingSensorPixels()) {
            other = right;
        } else {
            rectifier_.RectifyRight(right, &other);
            result.rectify_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                    .count();
        }
        const auto pyramid_begin = std::chrono::steady_clock::now();
        right_storage.emplace_back(other);
        result.pyramid_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - pyramid_begin)
                                .count();
    }
    const auto& right_pyramid = right_storage.front();
    // Pose composition and retained-track assignment are small unclassified
    // overhead between the temporal/PnP and detection stages.
    stage_begin = std::chrono::steady_clock::now();
    // Bootstrap frames are all keyframes and pay detection plus the stereo
    // sweep on every frame, so startup frames exceed the live budget. A smaller
    // initialization-only budget (SPACEMIT_VSLAM_INIT_FEATURES, 32..576) trims
    // those frames; the initialized budget below is unchanged.
    static const int initialization_feature_budget = [] {
        const char* text = std::getenv("SPACEMIT_VSLAM_INIT_FEATURES");
        if (!text || !*text)
            return 0;
        char* end = nullptr;
        const long parsed = std::strtol(text, &end, 10);
        if (!end || *end || parsed < 32 || parsed > 576)
            return 0;
        return static_cast<int>(parsed);
    }();
    const int active_budget = estimator_initialized_ && initialized_max_features_
        ? initialized_max_features_
        : (estimator_initialized_ || initialization_feature_budget == 0
                ? max_features_
                : std::min(max_features_, initialization_feature_budget));
    if (features_.size() > static_cast<std::size_t>(active_budget)) {
        // Preserve spatial coverage and stable IDs. Only a stereo keyframe may
        // shrink the set; initialization and non-keyframe map observations keep
        // their existing budget and never acquire synthetic right measurements.
        features_ = InterleaveGridFeatures(features_, gray.size(), 8, 6);
        features_.resize(active_budget);
    }
    std::vector<TrackPoint> detected;
    result.retained_tracks_before_detection = features_.size();
    result.detector_invoked = replenish_min_tracks_ == 0 ||
        features_.size() < static_cast<std::size_t>(replenish_min_tracks_);
    if (result.detector_invoked && detector_) {
        const auto candidates = detector_(gray);
        if (candidates.size() > 576)
            throw std::runtime_error("candidate detector exceeds grid budget");
        for (const auto& point : candidates) {
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0 || point.y < 0 ||
                point.x >= gray.cols || point.y >= gray.rows)
                throw std::runtime_error("invalid detector pixel");
            if (next_id_ == std::numeric_limits<std::uint64_t>::max())
                throw std::runtime_error("feature ID exhausted");
            detected.push_back({next_id_++, point, 0.0F});
        }
    } else if (result.detector_invoked) {
        // Built-in grid detector: FAST-9 by default on the same grid as GFTT.
        // SPACEMIT_VSLAM_DETECTOR=gftt selects GFTT instead. LK keeps doing
        // tracking and sub-pixel refinement.
        static const int kFastThreshold = [] {
            const char* value = std::getenv("SPACEMIT_VSLAM_FAST_THRESHOLD");
            if (!value || !*value)
                return 20;
            char* end = nullptr;
            const long parsed = std::strtol(value, &end, 10);
            if (!end || *end || parsed < 1 || parsed > 255)
                return 20;
            return static_cast<int>(parsed);
        }();
        static const float kFastMinDistance = [] {
            const char* value = std::getenv("SPACEMIT_VSLAM_FAST_MIN_DISTANCE");
            if (!value || !*value)
                return 7.0F;
            char* end = nullptr;
            const float parsed = std::strtof(value, &end);
            if (!end || *end || !std::isfinite(parsed) || parsed < 0.0F || parsed > 64.0F)
                return 7.0F;
            return parsed;
        }();
        if (GfttDetectorEnabled())
            detected = DetectGridFeatures(gray, 8, 6, 12, &next_id_, detection_threads_);
        else
            detected = DetectGridFeaturesFast(
                gray, 8, 6, 12, kFastThreshold, kFastMinDistance, &next_id_, detection_threads_);
    }
    // A row-major budget would spend most candidates near a distorted edge.
    // Spread detections across the sensor before applying the feature limit.
    if (interleave_grid_ || rectifier_.IsUsingSensorPixels())
        detected = InterleaveGridFeatures(detected, gray.size(), 8, 6);
    for (const auto& point : detected) {
        if (features_.size() >= static_cast<std::size_t>(active_budget))
            break;
        if (std::none_of(features_.begin(), features_.end(), [&](const auto& tracked_feature) {
                const auto pixel_delta = tracked_feature.point - point.point;
                return pixel_delta.dot(pixel_delta) < 49.0F;
            }))
            features_.push_back(point);
    }
    result.detection_ms = stage_ms();
    auto track_stereo = [&](const std::vector<TrackPoint>& candidates) {
#ifdef VIO_BUILD_STEREO_PARTITION_PROBE
        const char* partition = std::getenv("VIO_STEREO_PARTITION");
        if (partition && std::string(partition) == "1")
            return TrackStereoPartitioned(current_pyramid, right_pyramid, candidates, flow);
        if (partition)
            throw std::runtime_error("VIO_STEREO_PARTITION must be 1 or unset");
#endif
#ifdef VIO_STEREO_GEOMETRY_PROBE
        return TrackStereoGeometry(
            current_pyramid, right_pyramid, candidates, rectifier_.camera_, flow);
#else
        // The forward-backward round-trip gate is the stereo match limit in the
        // field: on an equidistant rig the right image is a different projection,
        // so a genuine match can still land above 1 px. The vertical gate and the
        // disparity/depth bounds below reject what the round trip lets through.
        static const double stereo_round_trip = [] {
            const char* value = std::getenv("SPACEMIT_VSLAM_STEREO_FB");
            if (!value || !*value)
                return 1.0;
            char* end = nullptr;
            const double parsed = std::strtod(value, &end);
            if (!end || *end || !std::isfinite(parsed) || parsed < 0.5 || parsed > 8.0)
                return 1.0;
            return parsed;
        }();
        return TrackGridFeatures(
            current_pyramid, right_pyramid, candidates, 30, stereo_round_trip, flow);
#endif
    };
    std::vector<StereoTrackMeasurement> measurements;
    // Rectified stereo only admits mismatches along the epipolar line; the constrained
    // patch matcher enforces that, while the unconstrained LK search keeps its own vertical
    // drift. Measure both and let the constrained pass supply depth first.
    std::size_t patch_matches = 0, lk_tracked = 0;
    StereoDepthStats stereo_depth;
    RecoveryPair pair{rectifier_, gray, other, {}, {}};
    if (stereo_patch_first_ && estimator_initialized_) {
        const auto projected = pair.Prepare(features_);
        const auto constrained =
            MatchStereoPatches(pair.first, pair.second, projected, 128, stereo_vertical_search_px_);
        patch_matches = constrained.points.size();
        AppendStereoDepth(projected, constrained, rectifier_.camera_, stereo_vertical_px_,
            &measurements, nullptr, &stereo_depth);
        result.stereo_ms = stage_ms();
    }
    if (!stereo_patch_first_ || measurements.size() < 12) {
        // A partial patch result already owns its IDs. Only track the rest.
        auto stereo = measurements.empty() ? track_stereo(features_)
                                            : track_stereo(WithoutDepth(features_, measurements));
        lk_tracked = stereo.points.size();
        measurements.reserve(measurements.size() + stereo.points.size());
        AppendStereoDepth(features_, stereo, rectifier_.camera_, stereo_vertical_px_, &measurements,
            &rectifier_, &stereo_depth);
        result.stereo_candidate_initial_depths = measurements.size();
        result.stereo_ms += stage_ms();
        const bool low_stereo_support = stereo_candidate_min_depths_ == 0 ||
            measurements.size() < static_cast<std::size_t>(stereo_candidate_min_depths_);
        if (estimator_initialized_ && result.keyframe && low_stereo_support &&
            stereo_candidate_budget_ > active_budget &&
            detected.size() > static_cast<std::size_t>(active_budget)) {
            const auto candidate_limit = static_cast<std::size_t>(stereo_candidate_budget_);
            std::vector<TrackPoint> expansion;
            expansion.reserve(candidate_limit - features_.size());
            for (const auto& point : detected) {
                if (features_.size() >= candidate_limit)
                    break;
                if (std::none_of(features_.begin(), features_.end(), [&](const auto& feature) {
                        const auto delta = feature.point - point.point;
                        return delta.dot(delta) < 49.0F;
                    })) {
                    features_.push_back(point);
                    expansion.push_back(point);
                }
            }
            if (!expansion.empty()) {
                result.stereo_candidate_expansion_triggered = true;
                const auto expanded_stereo = track_stereo(expansion);
                AppendStereoDepth(expansion, expanded_stereo, rectifier_.camera_,
                    stereo_vertical_px_, &measurements, &rectifier_);
                result.stereo_ms += stage_ms();
            }
        }
    }
    const auto valid_depth = measurements.size();
    if (valid_depth < 12) {
        // Keep valid LK depths; patch recovery only fills missing measurements. The sweep is
        // the most expensive stage of a replenish frame (27 ms for ~240 features), so it stops
        // once enough depth exists and skips disparities the field never shows (>=64 px means
        // <0.2 m, closer than the rig's minimum range).
        const auto missing = pair.Prepare(WithoutDepth(features_, measurements));
        const auto recovery = MatchStereoPatches(
            pair.first, pair.second, missing, 64, stereo_vertical_search_px_, 96);
        patch_matches += recovery.points.size();
        AppendStereoDepth(missing, recovery, rectifier_.camera_, stereo_vertical_px_, &measurements,
            nullptr, &stereo_depth);
    }
    constexpr std::size_t kLiveSeedMinimumDepths = 60;
    const auto minimum_depths =
        ready_disparity.empty() ? stereo_seed_minimum_depths_ : kLiveSeedMinimumDepths;
    if (result.keyframe && estimator_initialized_ && measurements.size() < minimum_depths &&
        (!ready_disparity.empty() || stereo_seed_provider_)) {
        const auto missing = pair.Prepare(WithoutDepth(features_, measurements));
        const auto disparity = ready_disparity.empty()
            ? stereo_seed_provider_(time, pair.first, pair.second)
            : ready_disparity;
        if (!disparity.empty()) {
            result.stereo_seed_attempted = true;
            const auto refined =
                RefineStereoSeeds(pair.first, pair.second, missing, disparity, rectifier_.camera_);
            const auto before = measurements.size();
            AppendStereoDepth(missing, refined, rectifier_.camera_, stereo_vertical_px_,
                &measurements, nullptr, &stereo_depth);
            result.stereo_seed_matches = measurements.size() - before;
        }
    }
    result.patch_ms = stage_ms();
    result.stereo_candidate_pool = features_.size();
    result.stereo_candidate_depths_before_cap = measurements.size();
    auto& retained = result.retained_map_tracks;
    retained.erase(std::remove_if(retained.begin(), retained.end(),
                        [&](const auto& point) {
                            return std::none_of(features_.begin(), features_.end(),
                                    [&](const auto& tracked_feature) {
                                        return tracked_feature.id == point.id;
                                    }) ||
                                std::any_of(measurements.begin(), measurements.end(),
                                    [&](const auto& tracked_feature) {
                                        return tracked_feature.id == point.id;
                                    });
                        }),
        retained.end());
    if (retained.size() > static_cast<std::size_t>(active_budget - 12))
        retained.resize(static_cast<std::size_t>(active_budget - 12));
    const auto depth_budget = static_cast<std::size_t>(active_budget) - retained.size();
    if (estimator_initialized_ && (initialized_max_features_ || !retained.empty()) &&
        measurements.size() > depth_budget) {
        std::vector<TrackPoint> supported;
        supported.reserve(measurements.size());
        for (const auto& measurement : measurements) {
            const auto source = std::find_if(features_.begin(), features_.end(),
                [&](const auto& point) { return point.id == measurement.id; });
            if (source == features_.end())
                throw std::runtime_error("stereo support has unknown feature ID");
            supported.push_back(*source);
        }
        auto selected = InterleaveGridFeatures(supported, gray.size(), 8, 6);
        selected.resize(depth_budget);
        measurements.erase(
            std::remove_if(measurements.begin(), measurements.end(),
                [&](const auto& measurement) {
                    return std::none_of(selected.begin(), selected.end(),
                        [&](const auto& point) { return point.id == measurement.id; });
                }),
            measurements.end());
    }
    // How much support the previous landmark set could still propagate: the
    // count that an ordinary frame would report if this keyframe were skipped.
    const std::size_t prior_landmarks = landmarks_.size();
    std::size_t propagatable = 0;
    for (const auto& feature : features_)
        if (std::any_of(landmarks_.begin(), landmarks_.end(),
                [&](const auto& matched_landmark) { return matched_landmark.id == feature.id; }))
            ++propagatable;
    landmarks_.clear();
    std::vector<TrackPoint> supported_features;
    result.stereo_patch_recovery = valid_depth < 12;
    result.stereo_patch_matches = patch_matches;
    result.stereo_lk_matches = stereo_depth.matches;
    result.stereo_vertical_rejects = stereo_depth.vertical_rejects;
    result.stereo_median_abs_dy = stereo_depth.MedianAbsDy();
    for (const auto& measurement : measurements) {
        const auto source = std::find_if(features_.begin(), features_.end(),
            [&](const auto& tracked_feature) { return tracked_feature.id == measurement.id; });
        landmarks_.push_back({measurement.id, measurement.point_in_left});
        supported_features.push_back(*source);
        result.tracks.push_back(measurement);
    }
    if (landmarks_.size() < 12)
        throw TrackingFailure("insufficient valid stereo depth: valid=" +
            std::to_string(landmarks_.size()) + " lk_tracked=" + std::to_string(lk_tracked) +
            " lk_valid=" + std::to_string(valid_depth) +
            " patch_tracked=" + std::to_string(patch_matches) +
            " patch_valid=" + std::to_string(measurements.size() - valid_depth) +
            " candidates=" + std::to_string(features_.size()) +
            " median_dy=" + std::to_string(result.stereo_median_abs_dy) +
            " vertical_rejects=" + std::to_string(stereo_depth.vertical_rejects) +
            " gate=" + std::to_string(stereo_vertical_px_) +
            " rect_rej=" + std::to_string(stereo_depth.rectify_rejects) +
            " disp_rej=" + std::to_string(stereo_depth.disparity_rejects) +
            " depth_rej=" + std::to_string(stereo_depth.depth_rejects) +
            " accepted=" + std::to_string(stereo_depth.accepted) + " prior_landmarks=" +
            std::to_string(prior_landmarks) + " propagatable=" + std::to_string(propagatable));
    // The mapper still receives real stereo measurements only. Optional old
    // accepted IDs use their actual left pixels and propagated prediction seed.
    for (const auto& point : retained) {
        const auto source = std::find_if(features_.begin(), features_.end(),
            [&](const auto& tracked_feature) { return tracked_feature.id == point.id; });
        landmarks_.push_back({point.id, point.point_in_left});
        supported_features.push_back(*source);
    }
    features_ = std::move(supported_features);
    result.raw_left_pose = {
        time, position_, Eigen::Quaterniond(rotation_ * rectifier_.rectified_from_left_)};
    previous_ = current_pyramid.GetLevels().front();
    previous_pyramid_.clear();
    previous_pyramid_.push_back(std::move(current_pyramid));
    last_time_ = time;
    result.triangulation_ms = stage_ms();
    if (keyframe_.enabled) {
        keyframe_anchors_ = features_;
        frames_since_keyframe_ = 0;
        last_keyframe_time_ = time;
        previous_right_raw_ = right.clone();
    }
    if (point_line_.enabled) {
        const auto begin = std::chrono::steady_clock::now();
        if (!lines_detected)
            current_segments = DetectLines(gray);
        previous_lines_ =
            AssociatePointLines(current_segments, line_samples(features_), point_line_);
        result.supported_lines = previous_lines_.size();
        if (line_factors_) {
            std::vector<PointLineSample> right_samples;
            for (const auto& track : result.tracks)
                right_samples.push_back({track.id, track.right, track.point_in_left});
            const auto right_lines =
                AssociatePointLines(DetectLines(other), right_samples, point_line_);
            const auto pairs = MatchSupportedLines(previous_lines_, right_lines, point_line_);
            for (const auto& pair : pairs) {
                const auto& left_line = previous_lines_[pair.source];
                const auto& right_line = right_lines[pair.target];
                std::vector<Eigen::Vector3d> support;
                std::vector<std::uint64_t> ids;
                for (const auto& track : result.tracks)
                    if (std::binary_search(left_line.ids.begin(), left_line.ids.end(), track.id) &&
                        std::binary_search(
                            right_line.ids.begin(), right_line.ids.end(), track.id)) {
                        support.push_back(track.point_in_left);
                        ids.push_back(track.id);
                    }
                try {
                    const auto fit = FitSpatialLine(support);
                    const CameraExtrinsics left;
                    auto right = left;
                    right.camera_origin_in_body.x() = rectifier_.camera_.baseline_m;
                    const auto f0 = ReprojectLine(InertialState{}, fit, left_line.segment.first,
                        left_line.segment.second, rectifier_.camera_, left);
                    const auto f1 = ReprojectLine(InertialState{}, fit, right_line.segment.first,
                        right_line.segment.second, rectifier_.camera_, right);
                    if (f0.residual.cwiseAbs().maxCoeff() > 2 ||
                        f1.residual.cwiseAbs().maxCoeff() > 2)
                        continue;
                    std::sort(ids.begin(), ids.end());
                    result.lines.push_back({ids, left_line.segment.first, left_line.segment.second,
                        right_line.segment.first, right_line.segment.second, fit, true});
                } catch (const std::runtime_error&) {
                    // No line admitted on degenerate/noisy stereo support.
                }
            }
        }
        result.line_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                .count();
    }
    return result;
}

InertialCalibration ReadInertialCalibration(const std::string& filename) {
    cv::FileStorage input(filename, cv::FileStorage::READ);
    if (!input.isOpened())
        throw std::runtime_error("cannot open inertial calibration");
    InertialCalibration calibration;
    cv::Mat rotation, translation;
    input["body_from_left_rotation"] >> rotation;
    input["left_origin_in_body"] >> translation;
    if (rotation.type() != CV_64FC1 || rotation.rows != 3 || rotation.cols != 3 ||
        !cv::checkRange(rotation) || translation.type() != CV_64FC1 || translation.rows != 3 ||
        translation.cols != 1 || !cv::checkRange(translation) ||
        cv::norm(rotation.t() * rotation - cv::Mat::eye(3, 3, CV_64F)) > 1e-8 ||
        std::abs(cv::determinant(rotation) - 1) > 1e-8)
        throw std::runtime_error("invalid body-from-left calibration");
    Eigen::Matrix3d r;
    for (int i = 0; i < 3; ++i) {
        calibration.raw_left.camera_origin_in_body[i] = translation.at<double>(i);
        for (int j = 0; j < 3; ++j)
            r(i, j) = rotation.at<double>(i, j);
    }
    calibration.raw_left.body_from_camera = Eigen::Quaterniond(r).normalized();
    auto scalar = [&](const char* name, double* value) {
        const auto node = input[name];
        if (node.empty() || (!node.isReal() && !node.isInt()))
            throw std::runtime_error(std::string("missing numeric calibration: ") + name);
        *value = static_cast<double>(node);
        if (!std::isfinite(*value) || *value <= 0)
            throw std::runtime_error(std::string("invalid calibration: ") + name);
    };
    scalar("gyro_noise_density", &calibration.options.gyro_noise);
    scalar("accel_noise_density", &calibration.options.accel_noise);
    scalar("gyro_bias_walk_density", &calibration.options.gyro_walk);
    scalar("accel_bias_walk_density", &calibration.options.accel_walk);
    scalar("pixel_sigma", &calibration.options.pixel_sigma);
    auto optional_int = [&](const char* name, int* target) {
        const auto node = input[name];
        if (node.empty())
            return;
        if (!node.isInt())
            throw std::runtime_error(std::string(name) + " must be integer");
        *target = static_cast<int>(node);
    };
    auto optional_real = [&](const char* name, double* target) {
        const auto node = input[name];
        if (node.empty())
            return;
        if (!node.isInt() && !node.isReal())
            throw std::runtime_error(std::string(name) + " must be numeric");
        *target = static_cast<double>(node);
    };
    auto optional_bool = [&](const char* name, bool* target) {
        int value = *target;
        optional_int(name, &value);
        if (value != 0 && value != 1)
            throw std::runtime_error(std::string(name) + " must be 0 or 1");
        *target = value;
    };
    optional_bool("line_factors_enabled", &calibration.options.line_factors);
    if (calibration.options.line_factors)
        throw std::runtime_error(
            "backend line factors retired; set line_factors_enabled: 0; LSD frontend remains "
            "available");
    optional_real("line_sigma", &calibration.options.line_sigma);
    int max_lines = static_cast<int>(calibration.options.max_lines);
    optional_int("backend_max_lines", &max_lines);
    if (max_lines < 1 || max_lines > 80 || !std::isfinite(calibration.options.line_sigma) ||
        calibration.options.line_sigma <= 0)
        throw std::runtime_error("invalid backend line capacity or sigma");
    calibration.options.max_lines = static_cast<std::size_t>(max_lines);
    optional_bool("point_line_enabled", &calibration.point_line.enabled);
    optional_bool("frontend_predicted_lk", &calibration.frontend_predicted_lk);
    optional_bool("frontend_geometric_lk_retry", &calibration.frontend_geometric_lk_retry);
    optional_int("point_line_max_lines", &calibration.point_line.max_lines);
    optional_int("point_line_min_support", &calibration.point_line.min_support);
    optional_real("point_line_min_length_px", &calibration.point_line.min_length_px);
    optional_real("point_line_association_px", &calibration.point_line.association_px);
    optional_real("point_line_match_fraction", &calibration.point_line.match_fraction);
    optional_real(
        "point_line_projection_threshold_px", &calibration.point_line.projection_threshold_px);
    optional_real("point_line_detection_scale", &calibration.point_line.detection_scale);
    optional_bool("keyframe_enabled", &calibration.keyframe.enabled);
    optional_bool("solver_reuse_visual_seed", &calibration.options.reuse_visual_seed);
    optional_int("keyframe_max_interval", &calibration.keyframe.max_interval);
    optional_int("keyframe_max_interval_ms", &calibration.keyframe.max_interval_ms);
    optional_int("keyframe_min_tracks", &calibration.keyframe.min_tracks);
    optional_real("keyframe_min_shared_ratio", &calibration.keyframe.min_shared_ratio);
    optional_real("keyframe_max_displacement_px", &calibration.keyframe.max_displacement_px);
    optional_real(
        "keyframe_min_motion_inlier_ratio", &calibration.keyframe.min_motion_inlier_ratio);
    ValidatePointLineOptions(calibration.point_line);
    ValidateKeyframeOptions(calibration.keyframe);
    const auto detector = input["frontend_detector"];
    if (!detector.empty()) {
        if (!detector.isString())
            throw std::runtime_error("frontend_detector must be a mode string");
        detector >> calibration.frontend_detector;
        if (calibration.frontend_detector != "gftt" &&
            calibration.frontend_detector != "superpoint" &&
            calibration.frontend_detector != "plnet" &&
            calibration.frontend_detector != "aliked_cache")
            throw std::runtime_error(
                "unsupported frontend_detector: " + calibration.frontend_detector);
    }
    if (calibration.options.line_factors && !calibration.point_line.enabled)
        throw std::runtime_error("line factors require point_line_enabled");
    if (calibration.frontend_detector == "plnet") {
        if (!calibration.point_line.enabled)
            throw std::runtime_error("PLNet requires point_line_enabled");
        for (auto setting :
            {std::pair<const char*, std::string*>{"plnet_stage0", &calibration.plnet_stage0},
                {"plnet_stage1", &calibration.plnet_stage1}}) {
            const auto node = input[setting.first];
            if (!node.isString())
                throw std::runtime_error("PLNet requires pinned stage model names");
            node >> *setting.second;
        }
        const auto provider = input["plnet_stage0_provider"];
        if (!provider.empty()) {
            if (!provider.isString())
                throw std::runtime_error("PLNet provider must be a mode string");
            provider >> calibration.plnet_stage0_provider;
            if (calibration.plnet_stage0_provider != "cpu" &&
                calibration.plnet_stage0_provider != "spacemit_conv")
                throw std::runtime_error("PLNet provider must be cpu or spacemit_conv");
        }
        if (calibration.plnet_stage0 != "plnet_s0.onnx" ||
            calibration.plnet_stage1 != "plnet_s1.onnx")
            throw std::runtime_error("PLNet requires pinned stage model names");
    } else if (!input["plnet_stage0"].empty() || !input["plnet_stage1"].empty())
        throw std::runtime_error("PLNet model paths require frontend_detector=plnet");
    const auto model = input["superpoint_model"];
    if (calibration.frontend_detector == "superpoint") {
        if (model.empty() || !model.isString())
            throw std::runtime_error("superpoint_model must be pinned model.onnx");
        model >> calibration.superpoint_model;
        if (calibration.superpoint_model != "model.onnx")
            throw std::runtime_error("superpoint_model must be pinned model.onnx");
    } else if (!model.empty())
        throw std::runtime_error("superpoint_model requires frontend_detector=superpoint");
    const auto aliked_cache = input["aliked_cache_file"];
    if (calibration.frontend_detector == "aliked_cache") {
        if (!aliked_cache.isString())
            throw std::runtime_error("aliked_cache_file must name a precomputed feature cache");
        aliked_cache >> calibration.aliked_cache_file;
        if (calibration.aliked_cache_file.empty() ||
            calibration.aliked_cache_file.find("..") != std::string::npos ||
            calibration.aliked_cache_file.front() == '/')
            throw std::runtime_error("aliked_cache_file must be a relative workspace path");
    } else if (!aliked_cache.empty()) {
        throw std::runtime_error("aliked_cache_file requires frontend_detector=aliked_cache");
    }
    const auto threads = input["opencv_threads"];
    if (!threads.empty()) {
        if (!threads.isInt())
            throw std::runtime_error("opencv_threads must be an integer");
        calibration.opencv_threads = static_cast<int>(threads);
        if (calibration.opencv_threads < 1 || calibration.opencv_threads > 8)
            throw std::runtime_error("opencv_threads must be in 1..8");
    }
    int parallel_lines = 0;
    optional_int("frontend_parallel_lines", &parallel_lines);
    if (parallel_lines < 0 || parallel_lines > 1 ||
        (parallel_lines &&
            (calibration.frontend_detector != "gftt" || !calibration.point_line.enabled ||
                calibration.opencv_threads != 1)))
        throw std::runtime_error(
            "frontend_parallel_lines requires 0 or 1 with built-in detector/LSD and "
            "opencv_threads=1");
    calibration.frontend_parallel_lines = parallel_lines != 0;
    const auto feature_budget = input["frontend_max_features"];
    optional_int("frontend_detection_threads", &calibration.frontend_detection_threads);
    if ((calibration.frontend_detection_threads != 1 &&
            calibration.frontend_detection_threads != 2) ||
        (calibration.frontend_detection_threads == 2 &&
            (calibration.frontend_detector != "gftt" || calibration.opencv_threads != 1)))
        throw std::runtime_error(
            "frontend_detection_threads requires 1 or 2 with built-in detector and "
            "opencv_threads=1");
    if (!feature_budget.empty()) {
        if (!feature_budget.isInt())
            throw std::runtime_error("frontend_max_features must be an integer");
        calibration.frontend_max_features = static_cast<int>(feature_budget);
        if (calibration.frontend_max_features < 32 || calibration.frontend_max_features > 576)
            throw std::runtime_error("frontend_max_features must be in 32..576");
    }
    const auto feature_order = input["frontend_feature_order"];
    const auto initialized_budget = input["frontend_initialized_max_features"];
    const auto stereo_candidate_budget = input["frontend_stereo_candidate_budget"];
    const auto stereo_candidate_min_depths = input["frontend_stereo_candidate_min_depths"];
    optional_int(
        "frontend_initialization_lk_window", &calibration.frontend_initialization_flow.window_size);
    optional_int(
        "frontend_initialization_lk_levels", &calibration.frontend_initialization_flow.max_level);
    ValidateOpticalFlowOptions(calibration.frontend_initialization_flow);
    optional_int(
        "frontend_initialized_lk_window", &calibration.frontend_initialized_flow.window_size);
    optional_int(
        "frontend_initialized_lk_levels", &calibration.frontend_initialized_flow.max_level);
    ValidateOpticalFlowOptions(calibration.frontend_initialized_flow);
    if (!initialized_budget.empty()) {
        if (!initialized_budget.isInt())
            throw std::runtime_error("frontend_initialized_max_features must be an integer");
        calibration.frontend_initialized_max_features = static_cast<int>(initialized_budget);
        if (calibration.frontend_initialized_max_features &&
            (calibration.frontend_initialized_max_features < 32 ||
                calibration.frontend_initialized_max_features > calibration.frontend_max_features))
            throw std::runtime_error(
                "frontend_initialized_max_features must be 0 or in 32..frontend_max_features");
    }
    if (!stereo_candidate_budget.empty()) {
        if (!stereo_candidate_budget.isInt())
            throw std::runtime_error("frontend_stereo_candidate_budget must be an integer");
        calibration.frontend_stereo_candidate_budget = static_cast<int>(stereo_candidate_budget);
        if (calibration.frontend_stereo_candidate_budget < 0 ||
            calibration.frontend_stereo_candidate_budget > 576 ||
            (calibration.frontend_stereo_candidate_budget &&
                calibration.frontend_stereo_candidate_budget <
                    calibration.frontend_initialized_max_features))
            throw std::runtime_error(
                "frontend_stereo_candidate_budget must be 0 or in initialized_budget..576");
    }
    if (!stereo_candidate_min_depths.empty()) {
        if (!stereo_candidate_min_depths.isInt())
            throw std::runtime_error("frontend_stereo_candidate_min_depths must be an integer");
        calibration.frontend_stereo_candidate_min_depths =
            static_cast<int>(stereo_candidate_min_depths);
        if (calibration.frontend_stereo_candidate_min_depths < 0 ||
            calibration.frontend_stereo_candidate_min_depths > 576 ||
            (calibration.frontend_stereo_candidate_min_depths &&
                !calibration.frontend_stereo_candidate_budget))
            throw std::runtime_error(
                "frontend_stereo_candidate_min_depths must be 0..576 and requires a candidate "
                "budget");
    }
    const auto replenish = input["frontend_replenish_min_tracks"];
    if (!replenish.empty()) {
        if (!replenish.isInt())
            throw std::runtime_error("frontend_replenish_min_tracks must be an integer");
        calibration.frontend_replenish_min_tracks = static_cast<int>(replenish);
        if (calibration.frontend_replenish_min_tracks < 0 ||
            calibration.frontend_replenish_min_tracks > calibration.frontend_max_features)
            throw std::runtime_error(
                "frontend_replenish_min_tracks must be in 0..frontend_max_features");
    }
    if (!feature_order.empty()) {
        if (!feature_order.isString())
            throw std::runtime_error("frontend_feature_order must be a mode string");
        std::string order;
        feature_order >> order;
        if (order == "round_robin_grid")
            calibration.frontend_interleave_grid = true;
        else if (order != "detector_order")
            throw std::runtime_error("unsupported frontend_feature_order: " + order);
    }
    const auto method = input["pnp_method"];
    if (!method.empty()) {
        if (!method.isString())
            throw std::runtime_error("pnp_method must be a method name string");
        std::string name;
        method >> name;
        calibration.motion.method = ParseMotionConsensus(name);
    }
    for (const auto& setting :
        {std::pair<const char*, int*>{"pnp_max_iterations", &calibration.motion.max_iterations},
            {"pnp_seed", &calibration.motion.seed}}) {
        const auto value = input[setting.first];
        if (!value.empty()) {
            if (!value.isInt())
                throw std::runtime_error(std::string(setting.first) + " must be an integer");
            *setting.second = static_cast<int>(value);
        }
    }
    for (const auto& setting :
        {std::pair<const char*, double*>{"pnp_threshold_px", &calibration.motion.threshold_px},
            {"pnp_confidence", &calibration.motion.confidence}}) {
        const auto value = input[setting.first];
        if (!value.empty()) {
            if (!value.isInt() && !value.isReal())
                throw std::runtime_error(std::string(setting.first) + " must be numeric");
            *setting.second = static_cast<double>(value);
        }
    }
    ValidateMotionOptions(calibration.motion);
    optional_bool("initialization_gravity_bias_prior",
        &calibration.options.initialization.gravity_bias_prior);
    for (const auto& setting : {std::pair<const char*, double*>{"initialization_position_sigma_m",
                                    &calibration.options.initialization.position_sigma_m},
            {"initialization_velocity_sigma_m_s",
                &calibration.options.initialization.velocity_sigma_m_s},
            {"initialization_accel_bias_prior_sigma_m_s2",
                &calibration.options.initialization.accel_bias_prior_sigma_m_s2}}) {
        optional_real(setting.first, setting.second);
        if (!std::isfinite(*setting.second) || *setting.second <= 0)
            throw std::runtime_error(std::string(setting.first) + " must be finite and positive");
    }
    const auto initialization_mode = input["initialization_mode"];
    if (!initialization_mode.empty()) {
        if (!initialization_mode.isString())
            throw std::runtime_error("initialization_mode must be a mode string");
        std::string mode;
        initialization_mode >> mode;
        if (mode == "stationary_or_dynamic")
            calibration.options.initialization.allow_stationary = true;
        else if (mode != "dynamic_only")
            throw std::runtime_error("unsupported initialization_mode: " + mode);
    }
    const auto iterations = input["solver_max_iterations"];
    if (!iterations.empty()) {
        if (!iterations.isInt())
            throw std::runtime_error("solver_max_iterations must be an integer");
        calibration.options.solver.max_iterations = static_cast<int>(iterations);
        if (calibration.options.solver.max_iterations < 1 ||
            calibration.options.solver.max_iterations > 100)
            throw std::runtime_error("solver_max_iterations must be in 1..100");
    }
    const auto damping = input["solver_initial_damping"];
    if (!damping.empty()) {
        if (!damping.isInt() && !damping.isReal())
            throw std::runtime_error("solver_initial_damping must be numeric");
        calibration.options.solver.initial_damping = static_cast<double>(damping);
        if (!std::isfinite(calibration.options.solver.initial_damping) ||
            calibration.options.solver.initial_damping <= 0)
            throw std::runtime_error("solver_initial_damping must be finite and positive");
    }
    std::string gap, offset;
    input["max_imu_gap_seconds"] >> gap;
    input["camera_to_imu_offset_ns"] >> offset;
    calibration.options.max_imu_gap_ns = ParseSeconds(gap);
    const auto parsed = std::from_chars(
        offset.data(), offset.data() + offset.size(), calibration.camera_to_imu_offset_ns);
    if (offset.empty() || parsed.ec != std::errc{} || parsed.ptr != offset.data() + offset.size() ||
        calibration.options.max_imu_gap_ns <= 0)
        throw std::runtime_error("invalid IMU gap or signed nanosecond offset string");
    const auto skew_node = input["stereo_max_skew_ns"];
    if (!skew_node.empty()) {
        if (!skew_node.isString())
            throw std::runtime_error("stereo_max_skew_ns must be a nanosecond string");
        std::string skew;
        skew_node >> skew;
        const auto value =
            std::from_chars(skew.data(), skew.data() + skew.size(), calibration.stereo_max_skew_ns);
        if (skew.empty() || value.ec != std::errc{} || value.ptr != skew.data() + skew.size() ||
            calibration.stereo_max_skew_ns < 0 || calibration.stereo_max_skew_ns > 5000000)
            throw std::runtime_error(
                "stereo_max_skew_ns must be in 0..5000000; motion compensation unavailable");
    }
    return calibration;
}
}  // namespace vio
