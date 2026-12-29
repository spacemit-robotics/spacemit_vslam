/**
 * @file vision.cpp
 * @brief Pair camera samples and track distributed feature points with optical flow.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <limits>
#include <mutex>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <functional>
#include <stdexcept>
#include <thread>

#include "vio/foundation.h"
#include "vio/lk_pyramid.h"

namespace vio {
namespace {
bool IsFinite(const cv::Point2f& pixel) {
    return std::isfinite(pixel.x) && std::isfinite(pixel.y);
}

void ValidateCameraStream(const std::vector<CameraSample>& samples) {
    TimeNs previous = -1;
    for (const auto& sample : samples) {
        if (sample.time_ns <= previous)
            throw std::runtime_error("invalid camera timestamp order");
        previous = sample.time_ns;
    }
}
}  // namespace

std::vector<StereoPair> PairStereo(const std::vector<CameraSample>& left,
    const std::vector<CameraSample>& right, TimeNs tolerance_ns) {
    if (tolerance_ns < 0 || left.empty() || right.empty())
        throw std::runtime_error("stereo streams and tolerance must be valid");
    ValidateCameraStream(left);
    ValidateCameraStream(right);
    std::vector<StereoPair> pairs;
    std::size_t j = 0;
    for (const auto& left_sample : left) {
        while (j < right.size() && right[j].time_ns < left_sample.time_ns - tolerance_ns)
            ++j;
        if (j == right.size())
            break;
        const auto candidate = right[j].time_ns;
        if (std::abs(candidate - left_sample.time_ns) <= tolerance_ns) {
            pairs.push_back({left_sample, right[j], candidate - left_sample.time_ns});
            ++j;
        }
    }
    return pairs;
}

cv::Mat ReadGrayImage(const std::string& filename) {
    if (filename.empty())
        throw std::runtime_error("empty image filename");
    cv::Mat image = cv::imread(filename, cv::IMREAD_UNCHANGED);
    if (image.empty())
        throw std::runtime_error("cannot decode image: " + filename);
    if (image.depth() != CV_8U)
        throw std::runtime_error(
            "only 8-bit images supported; explicit radiometric conversion required");
    cv::Mat gray;
    if (image.channels() == 1)
        gray = image;
    else if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else if (image.channels() == 4)
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    else
        throw std::runtime_error("unsupported image channels");
    return gray;
}

std::vector<TrackPoint> DetectGridFeatures(const cv::Mat& gray, int grid_x, int grid_y,
    int per_cell, std::uint64_t* next_id, int worker_count) {
    if (gray.empty() || gray.type() != CV_8UC1 || grid_x <= 0 || grid_y <= 0 ||
        grid_x > gray.cols || grid_y > gray.rows || per_cell <= 0 || next_id == nullptr ||
        (worker_count != 1 && worker_count != 2))
        throw std::runtime_error("invalid feature detector input");
    std::vector<TrackPoint> result;
    const int cell_w = std::max(1, gray.cols / grid_x);
    const int cell_h = std::max(1, gray.rows / grid_y);
    if (worker_count == 2) {
        // Every worker writes only its own cells. Assign the live ID counter
        // after joining, in exactly the original gy/gx/corner order.
        std::vector<std::vector<TrackPoint>> cells(static_cast<std::size_t>(grid_x) * grid_y);
        auto detect = [&](std::size_t begin, std::size_t end) {
            for (std::size_t index = begin; index < end; ++index) {
                const int gx = static_cast<int>(index % grid_x);
                const int gy = static_cast<int>(index / grid_x);
                const int x0 = gx * cell_w, y0 = gy * cell_h;
                const int x1 = gx == grid_x - 1 ? gray.cols : std::min(gray.cols, x0 + cell_w);
                const int y1 = gy == grid_y - 1 ? gray.rows : std::min(gray.rows, y0 + cell_h);
                if (x1 - x0 < 5 || y1 - y0 < 5)
                    continue;
                const auto roi = gray(cv::Rect(x0, y0, x1 - x0, y1 - y0));
                std::uint64_t local_id = 1;
                cells[index] = DetectGridFeatures(roi, 1, 1, per_cell, &local_id);
                for (auto& feature : cells[index])
                    feature.point += cv::Point2f(static_cast<float>(x0), static_cast<float>(y0));
            }
        };
        std::exception_ptr background_error, foreground_error;
        const auto middle = cells.size() / 2;
        std::thread background([&] {
            try {
                detect(middle, cells.size());
            } catch (...) {
                background_error = std::current_exception();
            }
        });
        try {
            detect(0, middle);
        } catch (...) {
            foreground_error = std::current_exception();
        }
        background.join();
        if (foreground_error)
            std::rethrow_exception(foreground_error);
        if (background_error)
            std::rethrow_exception(background_error);
        for (const auto& cell : cells)
            for (auto feature : cell) {
                if (*next_id == std::numeric_limits<std::uint64_t>::max())
                    throw std::runtime_error("feature ID exhausted");
                feature.id = (*next_id)++;
                result.push_back(feature);
            }
        return result;
    }
    for (int gy = 0; gy < grid_y; ++gy) {
        for (int gx = 0; gx < grid_x; ++gx) {
            const int x0 = gx * cell_w, y0 = gy * cell_h;
            const int x1 = gx == grid_x - 1 ? gray.cols : std::min(gray.cols, x0 + cell_w);
            const int y1 = gy == grid_y - 1 ? gray.rows : std::min(gray.rows, y0 + cell_h);
            if (x1 - x0 < 5 || y1 - y0 < 5)
                continue;
            cv::Mat roi = gray(cv::Rect(x0, y0, x1 - x0, y1 - y0));
            std::vector<cv::Point2f> corners;
            cv::goodFeaturesToTrack(roi, corners, per_cell, 0.01, 4.0);
            std::sort(corners.begin(), corners.end(), [](const auto& lhs, const auto& rhs) {
                return lhs.y == rhs.y ? lhs.x < rhs.x : lhs.y < rhs.y;
            });
            for (const auto& point : corners) {
                if (*next_id == std::numeric_limits<std::uint64_t>::max())
                    throw std::runtime_error("feature ID exhausted");
                result.push_back({(*next_id)++, cv::Point2f(point.x + x0, point.y + y0), 0.0F});
            }
        }
    }
    return result;
}

std::vector<TrackPoint> DetectGridFeaturesFast(const cv::Mat& gray, int grid_x, int grid_y,
    int per_cell, int threshold, float min_distance, std::uint64_t* next_id, int worker_count) {
    if (gray.empty() || gray.type() != CV_8UC1 || grid_x <= 0 || grid_y <= 0 ||
        grid_x > gray.cols || grid_y > gray.rows || per_cell <= 0 || next_id == nullptr ||
        threshold < 1 || threshold > 255 || !std::isfinite(min_distance) || min_distance < 0.0F ||
        (worker_count != 1 && worker_count != 2))
        throw std::runtime_error("invalid FAST feature detector input");
    // OpenCV's non-max suppression removes adjacent 3x3 candidates only; the
    // grid spacing below keeps the survivors spread inside each cell.
    std::vector<cv::KeyPoint> keypoints;
    cv::FAST(gray, keypoints, threshold, true, cv::FastFeatureDetector::TYPE_9_16);
    const int cell_w = std::max(1, gray.cols / grid_x);
    const int cell_h = std::max(1, gray.rows / grid_y);
    std::vector<std::vector<cv::KeyPoint>> cells(static_cast<std::size_t>(grid_x) * grid_y);
    for (const auto& keypoint : keypoints) {
        if (!std::isfinite(keypoint.pt.x) || !std::isfinite(keypoint.pt.y) || keypoint.pt.x < 0 ||
            keypoint.pt.y < 0 || keypoint.pt.x >= gray.cols || keypoint.pt.y >= gray.rows)
            continue;
        const int gx = std::min(grid_x - 1, static_cast<int>(keypoint.pt.x) / cell_w);
        const int gy = std::min(grid_y - 1, static_cast<int>(keypoint.pt.y) / cell_h);
        cells[static_cast<std::size_t>(gy) * grid_x + gx].push_back(keypoint);
    }
    const float min_distance_sq = min_distance * min_distance;
    std::vector<TrackPoint> result;
    for (auto& cell : cells) {
        std::sort(cell.begin(), cell.end(), [](const cv::KeyPoint& lhs, const cv::KeyPoint& rhs) {
            if (lhs.response != rhs.response)
                return lhs.response > rhs.response;
            return lhs.pt.y == rhs.pt.y ? lhs.pt.x < rhs.pt.x : lhs.pt.y < rhs.pt.y;
        });
        std::vector<cv::Point2f> selected;
        selected.reserve(std::min<std::size_t>(cell.size(), static_cast<std::size_t>(per_cell)));
        for (const auto& keypoint : cell) {
            if (static_cast<int>(selected.size()) >= per_cell)
                break;
            bool spaced = true;
            for (const auto& chosen : selected) {
                const auto delta = chosen - keypoint.pt;
                if (delta.dot(delta) < min_distance_sq) {
                    spaced = false;
                    break;
                }
            }
            if (spaced)
                selected.push_back(keypoint.pt);
        }
        for (const auto& point : selected) {
            if (*next_id == std::numeric_limits<std::uint64_t>::max())
                throw std::runtime_error("feature ID exhausted");
            result.push_back({(*next_id)++, point, 0.0F});
        }
    }
    return result;
}

std::vector<TrackPoint> InterleaveGridFeatures(
    const std::vector<TrackPoint>& features, cv::Size image_size, int grid_x, int grid_y) {
    if (grid_x <= 0 || grid_y <= 0 || grid_x > image_size.width || grid_y > image_size.height ||
        static_cast<std::size_t>(grid_x) * grid_y > 1000000)
        throw std::runtime_error("invalid feature selection grid");
    const int cell_w = image_size.width / grid_x, cell_h = image_size.height / grid_y;
    std::vector<std::vector<TrackPoint>> cells(static_cast<std::size_t>(grid_x) * grid_y);
    for (const auto& feature : features) {
        if (!IsFinite(feature.point) || feature.point.x < 0 || feature.point.y < 0 ||
            feature.point.x >= image_size.width || feature.point.y >= image_size.height)
            throw std::runtime_error("invalid feature selection point");
        const int x = std::min(grid_x - 1, static_cast<int>(feature.point.x) / cell_w);
        const int y = std::min(grid_y - 1, static_cast<int>(feature.point.y) / cell_h);
        auto& cell = cells[static_cast<std::size_t>(y) * grid_x + x];
        cell.push_back(feature);
    }
    std::vector<TrackPoint> result;
    result.reserve(features.size());
    std::vector<std::size_t> active, next;
    for (std::size_t i = 0; i < cells.size(); ++i)
        if (!cells[i].empty())
            active.push_back(i);
    next.reserve(active.size());
    for (std::size_t round = 0; !active.empty(); ++round) {
        next.clear();
        for (auto index : active) {
            result.push_back(cells[index][round]);
            if (round + 1 < cells[index].size())
                next.push_back(index);
        }
        active.swap(next);
    }
    return result;
}

void ValidateOpticalFlowOptions(const OpticalFlowOptions& options) {
    // Coarser levels help track large displacements between handheld frames.
    // The requested level is an upper bound. OpenCV can stop earlier when
    // the image becomes too small for the tracking window.
    if (options.window_size < 7 || options.window_size > 21 || options.window_size % 2 == 0 ||
        options.max_level < 1 || options.max_level > 5)
        throw std::runtime_error("invalid optical flow window or pyramid level");
}

// Every pyramidal LK of the frontend goes through vio::LkTrackPyramid, which
// selects the RVV window kernels when the inputs are derivative pyramids.
namespace {
TrackResult TrackInputs(cv::InputArray previous, cv::InputArray current, cv::Size size,
    const std::vector<TrackPoint>& features, double max_error, double max_distance,
    const OpticalFlowOptions& options, const std::vector<cv::Point2f>* initial = nullptr
#ifdef VIO_LK_COMPACT_BACKWARD
    ,
    bool compact = true
#endif
) {
    ValidateOpticalFlowOptions(options);
    if (!std::isfinite(max_error) || !std::isfinite(max_distance) || max_error < 0.0 ||
        max_distance < 0.0)
        throw std::runtime_error("invalid tracker input");
    if (features.empty())
        return {};
    std::vector<cv::Point2f> from, forward, backward;
    from.reserve(features.size());
    for (const auto& feature : features) {
        if (!IsFinite(feature.point) || feature.point.x < 0 || feature.point.y < 0 ||
            feature.point.x >= size.width || feature.point.y >= size.height)
            throw std::runtime_error("invalid source feature");
        from.push_back(feature.point);
    }
    std::vector<unsigned char> status_f, status_b;
    std::vector<float> error_f, error_b;
    if (initial) {
        if (initial->size() != features.size())
            throw std::runtime_error("predicted LK seed count mismatch");
        forward = *initial;
        for (std::size_t i = 0; i < forward.size(); ++i)
            if (!IsFinite(forward[i]) || forward[i].x < 0 || forward[i].y < 0 ||
                forward[i].x >= size.width || forward[i].y >= size.height)
                forward[i] = from[i];
    }
    LkTrackPyramid(previous, current, from, forward, status_f, error_f, options.window_size,
        options.max_level, initial ? cv::OPTFLOW_USE_INITIAL_FLOW : 0);
    // Failed forward estimates must never be passed back to LK as invalid coordinates.
    for (std::size_t i = 0; i < forward.size(); ++i)
        if (!IsFinite(forward[i]) || !status_f[i]) {
            status_f[i] = 0;
            forward[i] = from[i];
        }
#ifdef VIO_LK_COMPACT_BACKWARD
    if (compact) {
        std::vector<std::size_t> indices;
        std::vector<cv::Point2f> selected, returned;
        for (std::size_t i = 0; i < forward.size(); ++i)
            if (status_f[i] && IsFinite(forward[i]) && forward[i].x >= 0 && forward[i].y >= 0 &&
                forward[i].x < size.width && forward[i].y < size.height &&
                std::isfinite(error_f[i]) && error_f[i] <= max_error) {
                indices.push_back(i);
                selected.push_back(forward[i]);
            }
        backward.assign(features.size(), cv::Point2f(0, 0));
        status_b.assign(features.size(), 0);
        if (!selected.empty()) {
            std::vector<unsigned char> valid;
            // The reverse pass otherwise starts at the forward pixel even for
            // large predicted rotations. Enable only for a predicted wide shift.
            static const bool kReversePrior = [] {
                const char* value = std::getenv("VIO_LK_REVERSE_PRIOR");
                return value && value[0] == '1' && value[1] == '\0';
            }();
            bool seeded = false;
            if (kReversePrior && initial) {
                for (std::size_t j = 0; j < indices.size(); ++j) {
                    const auto i = indices[j];
                    const auto prior = (*initial)[i];
                    if (!IsFinite(prior) || prior.x < 0 || prior.y < 0 || prior.x >= size.width ||
                        prior.y >= size.height)
                        continue;
                    const auto delta = prior - from[i];
                    if (delta.dot(delta) <= 80.f * 80.f)
                        continue;
                    // Keep the measured forward residual, not the source pixel itself.
                    const auto guess = selected[j] - delta;
                    if (guess.x < 0 || guess.y < 0 || guess.x >= size.width ||
                        guess.y >= size.height)
                        continue;
                    if (!seeded) {
                        returned = selected;
                        seeded = true;
                    }
                    returned[j] = guess;
                }
            }
            LkTrackPyramid(current, previous, selected, returned, valid, error_b,
                options.window_size, options.max_level, seeded ? cv::OPTFLOW_USE_INITIAL_FLOW : 0);
            for (std::size_t j = 0; j < indices.size(); ++j) {
                backward[indices[j]] = returned[j];
                status_b[indices[j]] = valid[j];
            }
        }
    } else
#endif
        LkTrackPyramid(current, previous, forward, backward, status_b, error_b, options.window_size,
            options.max_level, 0);
    TrackResult result;
    result.points.reserve(features.size());
    for (std::size_t i = 0; i < features.size(); ++i) {
        const bool inside = i < forward.size() && forward[i].x >= 0 && forward[i].y >= 0 &&
            forward[i].x < size.width && forward[i].y < size.height;
        const double round_trip = inside && i < backward.size()
            ? cv::norm(from[i] - backward[i])
            : std::numeric_limits<double>::infinity();
        if (i >= status_f.size() || !status_f[i] || i >= status_b.size() || !status_b[i] ||
            !inside || !IsFinite(backward[i]) || !std::isfinite(error_f[i]) ||
            error_f[i] > max_error || round_trip > max_distance) {
            ++result.rejected;
            continue;
        }
        result.points.push_back({features[i].id, forward[i], error_f[i]});
    }
    return result;
}
}  // namespace

TrackingPyramid::TrackingPyramid(const cv::Mat& gray) {
    if (gray.empty() || gray.type() != CV_8UC1)
        throw std::runtime_error("invalid pyramid image");
    // At 640x400 level 4 is 40x25, still larger than the 21x21 LK window.
    // Permit one more level for callers requesting it; keep retry settings unchanged.
    static const int kPyramidLimit = [] {
        const char* vio_lk_pyramid_4_setting = std::getenv("VIO_LK_PYRAMID_4");
        return vio_lk_pyramid_4_setting && vio_lk_pyramid_4_setting[0] == '1' &&
                vio_lk_pyramid_4_setting[1] == '\0'
            ? 4
            : 3;
    }();
    cv::buildOpticalFlowPyramid(gray, levels_, cv::Size(21, 21), kPyramidLimit, true,
        cv::BORDER_REFLECT_101, cv::BORDER_CONSTANT, false);
}

TrackResult TrackGridFeatures(const cv::Mat& previous, const cv::Mat& current,
    const std::vector<TrackPoint>& features, double max_error, double max_distance,
    const OpticalFlowOptions& options) {
    if (previous.empty() || current.empty() || previous.type() != CV_8UC1 ||
        current.type() != CV_8UC1 || previous.size() != current.size())
        throw std::runtime_error("invalid tracker input");
    return TrackInputs(
        previous, current, previous.size(), features, max_error, max_distance, options);
}

namespace {
// Lateral LK is independent per feature, so the second half runs on a second core while the
// first half runs here. Points are merged in input order, which keeps the resulting track
// sequence - and the map built from it - identical to the single-threaded path.
constexpr std::size_t kLkSplitMinimum = 48;

// The split lane used to be a fresh std::thread on every call. OpenCV keeps the
// TLS data of a thread id forever (cv::TLSDataContainer), so a new thread per
// frame leaked its per-thread LK buffers (~800 B/frame live). Reuse one lane
// per calling thread: the work still runs on a second core, and the thread's
// OpenCV state is allocated once.
class ReusableLane {
public:
    ReusableLane() : worker_([this] { RunWorker(); }) {}

    ~ReusableLane() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        if (worker_.joinable())
            worker_.join();
    }

    ReusableLane(const ReusableLane&) = delete;
    ReusableLane& operator=(const ReusableLane&) = delete;

    void Submit(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = false;
            task_ = std::move(task);
        }
        ready_.notify_one();
    }

    void Wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        finished_.wait(lock, [this] { return done_; });
    }

private:
    void RunWorker() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [this] { return stopping_ || static_cast<bool>(task_); });
                if (!task_) {
                    if (stopping_)
                        return;
                    continue;
                }
                task.swap(task_);
            }
            task();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                done_ = true;
            }
            finished_.notify_one();
        }
    }

    std::mutex mutex_;
    std::condition_variable ready_, finished_;
    std::function<void()> task_;
    bool stopping_ = false, done_ = false;
    std::thread worker_;
};

TrackResult TrackSplit(const std::vector<TrackPoint>& features, double max_error,
    double max_distance,
    const std::function<TrackResult(
        const std::vector<TrackPoint>&, const std::vector<cv::Point2f>*)>& run) {
    if (features.size() < kLkSplitMinimum)
        return run(features, nullptr);
    const auto middle = features.begin() + static_cast<std::ptrdiff_t>(features.size() / 2);
    const std::vector<TrackPoint> head(features.begin(), middle);
    const std::vector<TrackPoint> tail(middle, features.end());
    TrackResult tail_result;
    std::exception_ptr tail_error;
    thread_local ReusableLane lane;
    lane.Submit([&] {
        try {
            tail_result = run(tail, nullptr);
        } catch (...) {
            tail_error = std::current_exception();
        }
    });
    TrackResult head_result;
    std::exception_ptr head_error;
    try {
        head_result = run(head, nullptr);
    } catch (...) {
        head_error = std::current_exception();
    }
    lane.Wait();
    if (head_error)
        std::rethrow_exception(head_error);
    if (tail_error)
        std::rethrow_exception(tail_error);
    TrackResult merged;
    merged.rejected = head_result.rejected + tail_result.rejected;
    merged.points = std::move(head_result.points);
    merged.points.insert(merged.points.end(), tail_result.points.begin(), tail_result.points.end());
    return merged;
}
}  // namespace

TrackResult TrackGridFeatures(const TrackingPyramid& previous, const TrackingPyramid& current,
    const std::vector<TrackPoint>& features, double max_error, double max_distance,
    const OpticalFlowOptions& options) {
    if (previous.GetSize() != current.GetSize())
        throw std::runtime_error("pyramid size mismatch");
    return TrackSplit(features, max_error, max_distance,
        [&](const std::vector<TrackPoint>& chunk, const std::vector<cv::Point2f>*) {
            return TrackInputs(previous.GetLevels(), current.GetLevels(), previous.GetSize(), chunk,
                max_error, max_distance, options);
        });
}
#ifdef VIO_LK_COMPACT_BACKWARD
// Independent candidate-only reference exports for the same-process oracle.
TrackResult TrackGridFeaturesDenseReference(const TrackingPyramid& previous,
    const TrackingPyramid& current, const std::vector<TrackPoint>& features, double max_error,
    double max_distance) {
    if (previous.GetSize() != current.GetSize())
        throw std::runtime_error("pyramid size mismatch");
    return TrackInputs(previous.GetLevels(), current.GetLevels(), previous.GetSize(), features,
        max_error, max_distance, {}, nullptr, false);
}
#endif

namespace {
TrackResult PredictRange(const TrackingPyramid& previous, const TrackingPyramid& current,
    const std::vector<TrackPoint>& features, const std::vector<cv::Point2f>& initial,
    double max_error, double max_distance, const OpticalFlowOptions& options) {
    auto predicted = TrackInputs(previous.GetLevels(), current.GetLevels(), previous.GetSize(),
        features, max_error, max_distance, options, &initial);
    std::vector<TrackPoint> failed;
    for (const auto& feature : features)
        if (std::none_of(predicted.points.begin(), predicted.points.end(),
                [&](const auto& point) { return point.id == feature.id; }))
            failed.push_back(feature);
    const auto retried =
        TrackGridFeatures(previous, current, failed, max_error, max_distance, options);
    TrackResult result;
    result.prediction_retries = failed.size();
    result.prediction_recovered = retried.points.size();
    for (const auto& feature : features) {
        const auto first = std::find_if(predicted.points.begin(), predicted.points.end(),
            [&](const auto& point) { return point.id == feature.id; });
        if (first != predicted.points.end()) {
            result.points.push_back(*first);
            continue;
        }
        const auto second = std::find_if(retried.points.begin(), retried.points.end(),
            [&](const auto& point) { return point.id == feature.id; });
        if (second != retried.points.end())
            result.points.push_back(*second);
        else
            ++result.rejected;
    }
    return result;
}
}  // namespace

TrackResult TrackGridFeaturesPredicted(const TrackingPyramid& previous,
    const TrackingPyramid& current, const std::vector<TrackPoint>& features,
    const std::vector<cv::Point2f>& initial, double max_error, double max_distance,
    const OpticalFlowOptions& options) {
    if (previous.GetSize() != current.GetSize() || initial.size() != features.size())
        throw std::runtime_error("invalid predicted LK input");
    if (features.size() < kLkSplitMinimum)
        return PredictRange(previous, current, features, initial, max_error, max_distance, options);
    const auto middle = static_cast<std::size_t>(features.size() / 2);
    const std::vector<TrackPoint> head(features.begin(), features.begin() + middle),
        tail(features.begin() + middle, features.end());
    const std::vector<cv::Point2f> head_initial(initial.begin(), initial.begin() + middle),
        tail_initial(initial.begin() + middle, initial.end());
    TrackResult tail_result;
    std::exception_ptr tail_error;
    thread_local ReusableLane lane;
    lane.Submit([&] {
        try {
            tail_result = PredictRange(
                previous, current, tail, tail_initial, max_error, max_distance, options);
        } catch (...) {
            tail_error = std::current_exception();
        }
    });
    TrackResult head_result;
    std::exception_ptr head_error;
    try {
        head_result =
            PredictRange(previous, current, head, head_initial, max_error, max_distance, options);
    } catch (...) {
        head_error = std::current_exception();
    }
    lane.Wait();
    if (head_error)
        std::rethrow_exception(head_error);
    if (tail_error)
        std::rethrow_exception(tail_error);
    TrackResult merged;
    merged.prediction_retries = head_result.prediction_retries + tail_result.prediction_retries;
    merged.prediction_recovered =
        head_result.prediction_recovered + tail_result.prediction_recovered;
    merged.rejected = head_result.rejected + tail_result.rejected;
    merged.points = std::move(head_result.points);
    merged.points.insert(merged.points.end(), tail_result.points.begin(), tail_result.points.end());
    return merged;
}

std::vector<StereoPoint> TriangulateStereo(const std::vector<cv::Point2f>& left,
    const std::vector<cv::Point2f>& right, const StereoIntrinsics& camera, double min_disparity,
    double max_depth_m, double max_vertical_error_px) {
    if (left.size() != right.size() || !std::isfinite(min_disparity) ||
        !std::isfinite(max_vertical_error_px) || max_vertical_error_px < 0 ||
        !std::isfinite(max_depth_m) || min_disparity <= 0.0 || max_depth_m <= 0.0 ||
        !std::isfinite(camera.fx) || !std::isfinite(camera.fy) || !std::isfinite(camera.cx) ||
        !std::isfinite(camera.cy) || !std::isfinite(camera.baseline_m) || camera.fx <= 0.0 ||
        camera.fy <= 0.0 || camera.baseline_m <= 0.0)
        throw std::runtime_error("invalid stereo geometry input");
    std::vector<StereoPoint> points;
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (!IsFinite(left[i]) || !IsFinite(right[i]) ||
            std::abs(static_cast<double>(left[i].y) - right[i].y) > max_vertical_error_px)
            continue;
        const double disparity = static_cast<double>(left[i].x) - right[i].x;
        if (!std::isfinite(disparity) || disparity < min_disparity)
            continue;
        const double depth = camera.fx * camera.baseline_m / disparity;
        if (!std::isfinite(depth) || depth <= 0.0 || depth > max_depth_m)
            continue;
        const double x = (left[i].x - camera.cx) * depth / camera.fx;
        const double y = (left[i].y - camera.cy) * depth / camera.fy;
        if (!std::isfinite(x) || !std::isfinite(y))
            continue;
        points.push_back({left[i], right[i], Eigen::Vector3d(x, y, depth)});
    }
    return points;
}
}  // namespace vio
