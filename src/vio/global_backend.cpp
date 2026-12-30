/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file global_backend.cpp
 * @brief Async geometry-verified loops, bounded rig map and optional global BA.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/global_backend.h"

#include "vio/global_patch_group.h"
#include "vio/global_landmark_voxels.h"
#include <tuple>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>  // NOLINT(build/c++17): This target requires C++17.
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <set>
#include <stdexcept>
#include <thread>

#include "vio/backend_affinity.h"
#include "vio/global_solver.h"
#include "vio/online.h"
#include "vio/stereo.h"

namespace vio {
namespace {
using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

PoseSample Compose(const PoseSample& lhs, const PoseSample& rhs) {
    PoseSample pose;
    pose.time_ns = rhs.time_ns;
    pose.orientation = (lhs.orientation * rhs.orientation).normalized();
    pose.position = lhs.position + lhs.orientation * rhs.position;
    return pose;
}

PoseSample Inverse(const PoseSample& pose) {
    PoseSample inverse;
    inverse.orientation = pose.orientation.conjugate();
    inverse.position = -(inverse.orientation * pose.position);
    return inverse;
}

void WritePose(std::ostream& file, const PoseSample& pose) {
    file << pose.time_ns << ' ' << pose.position.transpose() << ' ' << pose.orientation.x() << ' '
        << pose.orientation.y() << ' ' << pose.orientation.z() << ' ' << pose.orientation.w();
}

struct Feature {
    StereoTrackMeasurement measurement;
    std::array<unsigned char, 32> descriptor{};
};

struct PatchLandmark {
    std::uint64_t id;
    Eigen::Vector3d point_in_left;
    GlobalPatchGroup patches;
};

struct Node {
    std::vector<PatchLandmark> patch_landmarks;
    std::uint64_t id = 0;
    PoseSample odom, pose;
    // Accumulated odometry distance since the map started. Scalar, so it survives
    // pose-graph corrections far better than a position would.
    double odom_path_m = 0;
    std::vector<Feature> features;
    std::vector<Eigen::Vector3f> localization_points;
    std::vector<std::array<unsigned char, 32>> localization_descriptors;
    std::vector<Eigen::Vector3f> learned_points;
    std::vector<float> learned_descriptors;
    std::vector<float> place_embedding;
};

struct StoredEdge {
    std::uint64_t first, second;
    PoseSample measurement;
    double translation_sigma = 0.1, rotation_sigma = 0.05;
    bool loop = false;
};

struct Job {
    PoseSample pose, odom_delta;
    Eigen::Vector3d gravity_world = Eigen::Vector3d::Zero();
    std::vector<StereoTrackMeasurement> tracks;
    cv::Mat rectified_left, raw_right;
    std::vector<cv::Mat> query_pyramid;
    std::vector<PatchLandmark> patch_landmarks;
};

struct MatchResult {
    bool valid = false;
    PoseSample source_from_query;
    // Absolute proposal in the map frame; landmark matching does not compose keyframes.
    PoseSample world_from_body;
    int inliers = 0;
    int stage = 0, ratio_matches = 0;
    double residual_px = 0;
    int support_cells = 0;
    // 0 not run, 1 solve failed, 2 too few inliers, 3 weak spread, 4 residual.
    int pnp_state = 0;
};

float PatchAngle(const cv::Mat& image, const Eigen::Vector2d& uv) {
    const int x = static_cast<int>(std::lround(uv.x()));
    const int y = static_cast<int>(std::lround(uv.y()));
    if (x < 16 || y < 16 || x + 16 >= image.cols || y + 16 >= image.rows)
        return 0;
    double m10 = 0, m01 = 0;
    for (int dy = -15; dy <= 15; ++dy) {
        const int radius = static_cast<int>(std::sqrt(225 - dy * dy));
        const auto* row = image.ptr<unsigned char>(y + dy);
        for (int dx = -radius; dx <= radius; ++dx) {
            const double intensity = row[x + dx];
            m10 += dx * intensity;
            m01 += dy * intensity;
        }
    }
    return cv::fastAtan2(static_cast<float>(m01), static_cast<float>(m10));
}

Eigen::Vector3d CameraPointInWorld(
    const Node& node, const Eigen::Vector3d& point_in_left, const WindowCamera& camera) {
    const Eigen::Vector3d body = camera.extrinsics.body_from_camera * point_in_left +
        camera.extrinsics.camera_origin_in_body;
    return node.pose.position + node.pose.orientation * body;
}

Eigen::Vector3d WorldPointInCamera(
    const PoseSample& pose, const Eigen::Vector3d& world, const WindowCamera& camera) {
    const Eigen::Vector3d body = pose.orientation.conjugate() * (world - pose.position) -
        camera.extrinsics.camera_origin_in_body;
    return camera.extrinsics.body_from_camera.conjugate() * body;
}

// Shared geometric tail: RANSAC, spatial support, LM refinement, residual. Both
// descriptor families funnel through here, so a geometry change cannot apply to one
// verification path and not the other.
// hypothesis_minimum > 0 additionally publishes an *unverified* pose estimate when RANSAC
// finds at least that many inliers but fewer than the acceptance minimum. It exists only as
// a projection seed for the guided rematch: valid stays false, inliers are still compared
// against the unchanged minimum, and the caller re-verifies every guided match from scratch,
// so this path cannot accept a loop on its own.
MatchResult FinishVerification(MatchResult result, const std::vector<cv::Point3f>& points,
    const std::vector<cv::Point2f>& pixels, const WindowCamera& camera, int minimum,
    int hypothesis_minimum = 0) {
    const auto& intrinsics = camera.intrinsics;
    const cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << intrinsics.fx, 0, intrinsics.cx, 0,
        intrinsics.fy, intrinsics.cy, 0, 0, 1);
    cv::Mat rv, tv, mask;
    // Explicit seed is safe here: all geometry runs on this single worker.
    cv::setRNGSeed(17);
    // 500 iterations at 3 px: on EPnP's minimal sample this drops the inlier ratio a
    // consistent set needs from roughly 0.29 to 0.21, which matters because descriptor
    // matching on a landmark database routinely lands below that.
    if (!cv::solvePnPRansac(points, pixels, camera_matrix, cv::Mat(), rv, tv, false, 500, 3.0,
            0.999, mask, cv::SOLVEPNP_EPNP)) {
        result.inliers = -1;
        result.pnp_state = 1;
        return result;
    }
    result.inliers = static_cast<int>(mask.total());
    // Passing the count gate and publishing a seed are different questions: the first is
    // acceptance, the second only decides whether a guided rematch is worth attempting.
    const bool count_passed = mask.total() >= static_cast<std::size_t>(minimum);
    if (!count_passed &&
        (hypothesis_minimum <= 0 || mask.total() < static_cast<std::size_t>(hypothesis_minimum))) {
        result.pnp_state = 2;
        return result;
    }
    std::vector<cv::Point3f> selected_points;
    std::vector<cv::Point2f> selected_pixels;
    std::set<std::pair<int, int>> cells;
    for (int i = 0; i < mask.rows; ++i) {
        const int index = mask.at<int>(i);
        selected_points.push_back(points[index]);
        selected_pixels.push_back(pixels[index]);
        cells.insert(
            {static_cast<int>(pixels[index].x / 80), static_cast<int>(pixels[index].y / 80)});
    }
    if (cells.size() < 4) {
        result.support_cells = static_cast<int>(cells.size());
        result.pnp_state = 3;
        return result;
    }
    cv::solvePnPRefineLM(selected_points, selected_pixels, camera_matrix, cv::Mat(), rv, tv);
    std::vector<cv::Point2f> projected;
    cv::projectPoints(selected_points, rv, tv, camera_matrix, cv::Mat(), projected);
    double error = 0;
    for (std::size_t i = 0; i < projected.size(); ++i) {
        const auto delta = projected[i] - selected_pixels[i];
        error += delta.dot(delta);
    }
    result.residual_px = std::sqrt(error / projected.size());
    result.support_cells = static_cast<int>(cells.size());
    if (!std::isfinite(error) || result.residual_px > 1.5) {
        result.pnp_state = 4;
        return result;
    }
    result.stage = count_passed ? 3 : result.stage;
    // Landmarks live in the map frame, so one PnP pass returns the absolute camera
    // pose. No keyframe-to-keyframe composition and no metric prior are involved.
    cv::Mat rotation_matrix;
    cv::Rodrigues(rv, rotation_matrix);
    if (!cv::checkRange(rotation_matrix) || !cv::checkRange(tv))
        return result;
    for (const auto& point : selected_points) {
        const double z = rotation_matrix.at<double>(2, 0) * point.x +
            rotation_matrix.at<double>(2, 1) * point.y +
            rotation_matrix.at<double>(2, 2) * point.z + tv.at<double>(2);
        if (!(z > 0))
            return result;
    }
    Eigen::Matrix3d rotation;
    Eigen::Vector3d translation;
    for (int row = 0; row < 3; ++row) {
        translation[row] = tv.at<double>(row);
        for (int col = 0; col < 3; ++col)
            rotation(row, col) = rotation_matrix.at<double>(row, col);
    }
    // Object points are already map coordinates, so solvePnP returns camera_from_world.
    PoseSample camera_from_world;
    camera_from_world.orientation = Eigen::Quaterniond(rotation).normalized();
    camera_from_world.position = translation;
    PoseSample body_from_camera;
    body_from_camera.orientation = camera.extrinsics.body_from_camera;
    body_from_camera.position = camera.extrinsics.camera_origin_in_body;
    result.world_from_body = Compose(Inverse(camera_from_world), Inverse(body_from_camera));
    if (!count_passed) {
        // Seed only. inliers/support_cells/residual already describe the shortfall, and the
        // caller must treat this pose as a hypothesis, never as a verified loop.
        result.pnp_state = 2;
        return result;
    }
    result.inliers = static_cast<int>(selected_points.size());
    result.valid = true;
    result.stage = 4;
    return result;
}

// Recall and precision valves for the landmark patch matcher. Every value is resolved once
// per backend instance (constructor), so tuning costs nothing per keyframe and, because the matcher
// only runs on the worker thread, nothing on the producer's thread either.
//
// Two passes exist because recall and precision want opposite windows:
//  * the first pass sees only the drifting odometry pose, so it must search wide and must not
//    be too eager to call a peak ambiguous; PnP-RANSAC, not the matcher, is the arbiter;
//  * the guided pass runs against a pose the candidate itself produced, so it can search
//    tightly and stay strict.
// Neither pass changes an acceptance criterion: inliers >= min_inliers, support cells,
// residual, the pre-solve correction gates and confirmation frames all stay as they were.
struct LoopRecallTuning {
    // Entry gate for FinishVerification. It only decides who gets measured; acceptance still
    // needs inliers >= GlobalBackendOptions::min_inliers.
    int min_matches = 6;
    PatchMatchConfig coarse_pass;

    // Effective stage-1 gate. inliers <= matches, so a candidate below min_inliers can never be
    // accepted; the guided rematch is the only route that turns a short match set into a passing
    // one, and it needs guided_min_inliers of pose support. Taking the smaller of the two floors
    // spends PnP exactly where a loop could still be proven, and with the guided pass disabled it
    // degenerates to the historical "matches >= min_inliers" gate.
    int GetEntryMatchCount(int min_inliers) const {
        return std::max(
            min_matches, guided ? std::min(guided_min_inliers, min_inliers) : min_inliers);
    }

    // Optional guided rematching uses the same geometric acceptance gates.
    bool guided = false;
    // The first verified candidate can have fewer inliers than a later group.
    bool stop_on_verified = false;
    // Fewest RANSAC inliers worth steering a second pass with. Below this the pose is a
    // random consensus, and reprojecting from it would manufacture matches.
    int guided_min_inliers = 8;
    PatchMatchConfig guided_pass;

    LoopRecallTuning() {
        // Matching cost scales with the search area at the coarsest level.
        coarse_pass.coarse_radius = 12;
        coarse_pass.refinement_radius = 2;
        coarse_pass.minimum_ncc = 0.70;
        coarse_pass.uniqueness_gap = 0.03;
        guided_pass.coarse_radius = 8;
        guided_pass.refinement_radius = 2;
        guided_pass.minimum_ncc = 0.75;
        guided_pass.uniqueness_gap = 0.05;
        ReadThreshold("VIO_LOOP_MIN_MATCHES", &min_matches, 1, 512);
        ReadThreshold("VIO_LOOP_COARSE_RADIUS", &coarse_pass.coarse_radius, 1, 20);
        ReadThreshold("VIO_LOOP_GUIDED_RADIUS", &guided_pass.coarse_radius, 1, 20);
        ReadThreshold("VIO_LOOP_MIN_NCC", &coarse_pass.minimum_ncc, 0.0, 0.999);
        ReadThreshold("VIO_LOOP_GUIDED_MIN_NCC", &guided_pass.minimum_ncc, 0.0, 0.999);
        ReadThreshold("VIO_LOOP_UNIQUENESS_GAP", &coarse_pass.uniqueness_gap, 0.0, 2.0);
        ReadThreshold("VIO_LOOP_GUIDED_UNIQUENESS_GAP", &guided_pass.uniqueness_gap, 0.0, 2.0);
        ReadThreshold("VIO_LOOP_GUIDED_MIN_INLIERS", &guided_min_inliers, 4, 4096);
        int enabled = guided ? 1 : 0;
        ReadThreshold("VIO_LOOP_GUIDED", &enabled, 0, 1);
        guided = enabled != 0;
        int stop = stop_on_verified ? 1 : 0;
        ReadThreshold("VIO_LOOP_STOP_ON_VERIFIED", &stop, 0, 1);
        stop_on_verified = stop != 0;
    }

    // Ablation hooks only. A malformed value keeps the compiled default instead of aborting a
    // run: these are diagnostic switches, not a configuration contract.
    static void ReadThreshold(const char* name, int* value, int low, int high) {
        const char* text = std::getenv(name);
        if (!text || !*text)
            return;
        char* end = nullptr;
        const long parsed = std::strtol(text, &end, 10);
        if (!end || *end || parsed < low || parsed > high)
            return;
        *value = static_cast<int>(parsed);
    }

    static void ReadThreshold(const char* name, double* value, double low, double high) {
        const char* text = std::getenv(name);
        if (!text || !*text)
            return;
        char* end = nullptr;
        const double parsed = std::strtod(text, &end);
        if (!end || *end || !std::isfinite(parsed) || parsed < low || parsed > high)
            return;
        *value = parsed;
    }
};

}  // namespace

void ProjectLearnedLandmarks(const LearnedFeatureSet& features, const StereoIntrinsics& camera,
    std::size_t limit, std::vector<Eigen::Vector3f>& points, std::vector<float>& descriptors) {
    for (const auto& feature : features.features) {
        if (points.size() >= limit)
            break;
        if (!(feature.depth_m > 0.15F) || !std::isfinite(feature.depth_m))
            continue;
        const float depth = feature.depth_m;
        points.emplace_back(static_cast<float>((feature.pixel[0] - camera.cx) / camera.fx) * depth,
            static_cast<float>((feature.pixel[1] - camera.cy) / camera.fy) * depth, depth);
        descriptors.insert(descriptors.end(), feature.descriptor.begin(), feature.descriptor.end());
    }
}

struct GlobalBackend::Impl {
    GlobalBackendOptions options_;
    // Calibration maps are built once; concurrent rectification writes only to job-local images.
    const StereoRectifier rectifier_;
    WindowCamera left_, right_;
    std::filesystem::path output_;
    // Submit serializes timestamp filtering, snapshot preparation and odometry deltas.
    // The worker never takes submit_mutex, including while a producer is in Drain().
    std::mutex submit_mutex_, queue_mutex_, correction_mutex_, stop_mutex_;
    std::condition_variable ready_;
    std::deque<Job> queue_;
    std::thread worker_;
    std::exception_ptr error_;
    bool stopping_ = false, joined_ = false, processing_ = false;
    TimeNs last_submitted_ = -1;
    PoseSample last_admitted_pose_;
    PoseSample correction_;
    GlobalBackendStats completed_;
    std::vector<PoseSample> completed_trajectory_;
    std::vector<Node> nodes_;
    detail::LandmarkVoxels voxels_;
    std::vector<StoredEdge> edges_;
    std::map<std::uint64_t, Eigen::Vector3d> optimized_points_;
    std::uint64_t next_id_ = 0, last_loop_ = 0, pending_source_ = 0, pending_query_ = 0;
    int pending_count_ = 0;
    bool pending_valid_ = false;
    // Consecutive frames that produced no accepted candidate while a chain is pending.
    std::size_t pending_misses_ = 0;
    PoseSample pending_correction_;
    // Gravity is measured in the original estimator world, not body or camera axes.
    // Freeze the first valid initialization: a later visual-only snapshot cannot erase it.
    Eigen::Vector3d initialization_gravity_world_ = Eigen::Vector3d::Zero();

    Eigen::Vector3d GetGravityInMap(const Node& node) const {
        return node.pose.orientation * node.odom.orientation.conjugate() *
            initialization_gravity_world_;
    }

    // Contended try-lock admission increments this even without queue_mutex.
    std::atomic<std::size_t> dropped_{0};
    std::size_t admitted_ = 0, queue_peak_ = 0, culls_ = 0, loops_ = 0, proposals_ = 0;
    std::size_t optimizations_ = 0;
    std::size_t confirmed_loops_ = 0;
    std::size_t peak_nodes_ = 0, peak_points_ = 0, peak_observations_ = 0;
    double backend_ms_ = 0;
    double descriptor_ms_ = 0, proposal_ms_ = 0, verify_ms_ = 0, optimize_ms_ = 0;
    std::array<std::size_t, 6> verification_stages_{};
    std::size_t world_gate_rejected_ = 0, confirmation_wait_ = 0;
    std::size_t vertical_gate_rejected_ = 0, post_solve_rejected_ = 0;
    // Confirmation-chain outcomes under confirmation_miss_tolerance: chains kept alive across a
    // rejected frame, and chains actually cleared. Both are written to summary.json.
    std::size_t confirmation_missed_ = 0, confirmation_cleared_ = 0;
    std::size_t candidates_pruned_ = 0;
    // Graph edge sigmas. The odometry edge is the VIO relative pose between consecutive
    // keyframes; the loop edge is a PnP measurement against the retained landmark cloud.
    // Their ratio decides how a closure is spread across the trajectory.
    // The loop sigma follows the evidence that produced the closure (see
    // GlobalBackendOptions::loop_sigma_inlier_gain); the constructor copies all of these
    // from the options, so the compiled defaults live in one place.
    double odom_edge_sigma_m_ = 0.05, odom_edge_sigma_rad_ = 0.02;
    double loop_edge_sigma_m_ = 0.15, loop_edge_sigma_rad_ = 0.04;
    double loop_sigma_inlier_gain_ = 1.5;
    bool landmarks_refined_ = false, poses_refined_ = false;
    double export_pose_cost_ = 0, export_pose_ms_ = 0;
    double landmark_refinement_ms_ = 0;
    PointRefinement landmark_refinement_;
    int maximum_ratio_matches_ = 0;
    // Largest landmark pool a single query was verified against.
    std::size_t maximum_frustum_landmarks_ = 0;
    std::size_t span_gate_rejected_ = 0;
    // Rejection accounting below the legacy verification_stages histogram. The legacy array
    // counts only the winning candidate per query, which cannot tell "the matcher found too
    // little" apart from "PnP found matches but not enough agreed"; these counters can.
    std::size_t patch_attempts_ = 0, patch_out_of_image_ = 0, patch_low_variance_ = 0;
    std::size_t patch_low_ncc_ = 0, patch_ambiguous_ = 0;
    std::size_t stage1_matches_low_ = 0, stage2_solve_failed_ = 0, stage2_pnp_low_inliers_ = 0;
    std::size_t stage2_weak_spread_ = 0, stage2_residual_ = 0;
    std::size_t guided_attempts_ = 0, guided_recovered_ = 0;
    std::size_t subgraph_solves_ = 0, subgraph_rejected_ = 0;
    // 4-inlier buckets; the last bucket also absorbs >= 48.
    std::array<std::size_t, 13> inlier_histogram_{};
    LoopRecallTuning tuning_;
    cv::Ptr<cv::ORB> orb_;
    std::ofstream events_, history_;

    Impl(const StereoCalibration& raw, const WindowCamera& left_camera,
        const WindowCamera& right_camera, const std::string& folder,
        const GlobalBackendOptions& options)
        : options_(options),
        rectifier_(raw),
        left_(left_camera),
        right_(right_camera),
        output_(folder) {
        // Edge sigmas and the inlier gain come from the options; the environment hooks
        // below can still override them for a single diagnostic run.
        odom_edge_sigma_m_ = options_.odom_edge_sigma_m;
        odom_edge_sigma_rad_ = options_.odom_edge_sigma_rad;
        loop_edge_sigma_m_ = options_.loop_edge_sigma_m;
        loop_edge_sigma_rad_ = options_.loop_edge_sigma_rad;
        loop_sigma_inlier_gain_ = options_.loop_sigma_inlier_gain;
        // Read diagnostic overrides once. The graph summary reports the effective gates.
        if (const char* text = std::getenv("VIO_LOOP_SUBGRAPH")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 0 && parsed <= 128)
                options_.loop_subgraph_nodes = static_cast<std::size_t>(parsed);
        }
        if (const char* text = std::getenv("VIO_LOOP_MAX_EDGE_M")) {
            char* end = nullptr;
            const double parsed = std::strtod(text, &end);
            if (end && !*end && std::isfinite(parsed) && parsed > 0 && parsed <= 5)
                options_.maximum_loop_edge_translation_m = parsed;
        }
        // Rejected candidates can interrupt a pending chain without invalidating it.
        if (const char* text = std::getenv("VIO_LOOP_CONFIRM_MISSES")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 1 && parsed <= 4)
                options_.confirmation_miss_tolerance = static_cast<std::size_t>(parsed);
        }
        // Map budgets. The retained landmark cloud is the navigation map the offline
        // pass hands to planning, so its density is a delivery parameter rather than a
        // compile-time constant. The defaults are unchanged; the effective combination
        // lands in summary.json so a run cannot be misread.
        // Candidate-count budget. It is the search cost dial: every extra group costs a
        // full patch search, and the ranking already orders by visible landmarks, so the
        // count decides how far down that order the search looks. Same one-shot contract
        // as the other diagnostics; the effective value lands in summary.json.
        if (const char* text = std::getenv("VIO_ODOM_SIGMA_M")) {
            const double parsed = std::atof(text);
            if (parsed > 0 && std::isfinite(parsed) && parsed <= 10)
                odom_edge_sigma_m_ = parsed;
        }
        if (const char* text = std::getenv("VIO_ODOM_SIGMA_RAD")) {
            const double parsed = std::atof(text);
            if (parsed > 0 && std::isfinite(parsed) && parsed <= 1)
                odom_edge_sigma_rad_ = parsed;
        }
        if (const char* text = std::getenv("VIO_LOOP_SIGMA_M")) {
            const double parsed = std::atof(text);
            if (parsed > 0 && std::isfinite(parsed) && parsed <= 10)
                loop_edge_sigma_m_ = parsed;
        }
        if (const char* text = std::getenv("VIO_OPTIMIZE_STRIDE")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 1 && parsed <= 32)
                options_.optimize_stride = static_cast<int>(parsed);
        }
        if (const char* text = std::getenv("VIO_EXPORT_POSE")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && (parsed == 0 || parsed == 1))
                options_.export_pose_refinement = parsed == 1;
        }
        if (const char* text = std::getenv("VIO_EXPORT_VISUAL_SCALE")) {
            const double parsed = std::atof(text);
            if (parsed > 0 && std::isfinite(parsed) && parsed <= 100)
                options_.export_visual_sigma_scale = parsed;
        }
        if (const char* text = std::getenv("VIO_EXPORT_ITERATIONS")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 1 && parsed <= 12)
                options_.export_pose_iterations = static_cast<int>(parsed);
        }
        if (const char* text = std::getenv("VIO_LOOP_SIGMA_GAIN")) {
            const double parsed = std::atof(text);
            if (parsed >= 0 && std::isfinite(parsed) && parsed <= 100)
                loop_sigma_inlier_gain_ = parsed;
        }
        if (const char* text = std::getenv("VIO_LOOP_SIGMA_RAD")) {
            const double parsed = std::atof(text);
            if (parsed > 0 && std::isfinite(parsed) && parsed <= 1)
                loop_edge_sigma_rad_ = parsed;
        }
        if (const char* text = std::getenv("VIO_KEYFRAME_INTERVAL_S")) {
            char* end = nullptr;
            const double parsed = std::strtod(text, &end);
            if (end && !*end && std::isfinite(parsed) && parsed > 0.02 && parsed <= 10)
                options_.keyframe_interval_s = parsed;
        }
        if (const char* text = std::getenv("VIO_LOOP_MIN_S")) {
            char* end = nullptr;
            const double parsed = std::strtod(text, &end);
            if (end && !*end && std::isfinite(parsed) && parsed > 0 && parsed <= 120)
                options_.loop_minimum_s = parsed;
        }
        if (const char* text = std::getenv("VIO_LOOP_MIN_PATH_M")) {
            char* end = nullptr;
            const double parsed = std::strtod(text, &end);
            if (end && !*end && std::isfinite(parsed) && parsed >= 0 && parsed <= 200)
                options_.loop_minimum_path_m = parsed;
        }
        if (const char* text = std::getenv("VIO_LOOP_MAX_EDGES")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 1 && parsed <= 256)
                options_.max_loop_edges = static_cast<std::size_t>(parsed);
        }
        if (const char* text = std::getenv("VIO_LOOP_MIN_INLIERS")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 8 && parsed <= 576)
                options_.min_inliers = static_cast<int>(parsed);
        }
        if (const char* text = std::getenv("VIO_LOOP_CANDIDATES")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 1 && parsed <= 16)
                options_.candidates = static_cast<std::size_t>(parsed);
        }
        if (const char* text = std::getenv("VIO_GLOBAL_MAX_POINTS")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 24 && parsed <= 8192)
                options_.max_points = static_cast<std::size_t>(parsed);
        }
        if (const char* text = std::getenv("VIO_GLOBAL_MAX_OBSERVATIONS")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 96 && parsed <= 131072)
                options_.max_observations = static_cast<std::size_t>(parsed);
        }
        if (const char* text = std::getenv("VIO_GLOBAL_MAX_KEYFRAMES")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 4 && parsed <= 1024)
                options_.max_keyframes = static_cast<std::size_t>(parsed);
        }
        if (const char* text = std::getenv("VIO_GLOBAL_MAX_FEATURES")) {
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (end && !*end && parsed >= 24 && parsed <= 576)
                options_.max_features = static_cast<std::size_t>(parsed);
        }
        if (options.queue_capacity < 1 || options.queue_capacity > 8 || options.max_keyframes < 4 ||
            options.max_keyframes > GlobalBackendOptions::kMaxKeyframeLimit ||
            options.max_features < 24 || options.max_features > 576 || options.max_points < 24 ||
            options.max_points > 8192 || options.max_observations < 96 ||
            (options_.loop_subgraph_nodes &&
                (options_.loop_subgraph_nodes < 4 || options_.loop_subgraph_nodes > 128)) ||
            options.max_observations > 131072 || options.max_loop_edges < 1 ||
            options.max_loop_edges > 256 || options.candidates < 1 || options.candidates > 16 ||
            options.min_inliers < 8 || options.solver_iterations < 1 ||
            options.solver_iterations > 100 || !std::isfinite(options.keyframe_interval_s) ||
            options.keyframe_interval_s <= 0 || !std::isfinite(options.loop_minimum_s) ||
            options.loop_minimum_s <= 0 || !std::isfinite(options.max_landmarks_distance) ||
            options.max_landmarks_distance <= 0 || !std::isfinite(options.loop_minimum_path_m) ||
            options.loop_minimum_path_m < 0 || !std::isfinite(options.maximum_correction_m) ||
            options.maximum_correction_m <= 0 ||
            !std::isfinite(options.maximum_rotation_correction_rad) ||
            options.maximum_rotation_correction_rad <= 0 ||
            !std::isfinite(options.maximum_loop_edge_translation_m) ||
            options.maximum_loop_edge_translation_m <= 0 ||
            !std::isfinite(options.maximum_loop_edge_rotation_rad) ||
            options.maximum_loop_edge_rotation_rad <= 0 ||
            !std::isfinite(options.maximum_vertical_correction_m) ||
            options.maximum_vertical_correction_m <= 0 || options.confirmation_frames < 2 ||
            options.confirmation_frames > 10 || options_.confirmation_miss_tolerance < 1 ||
            options_.confirmation_miss_tolerance > 4)
            throw std::runtime_error("invalid asynchronous map budgets");
        if (!output_.empty()) {
            if (!std::filesystem::create_directory(output_))
                throw std::runtime_error("global output must be a fresh directory");
            events_.open(output_ / "events.jsonl");
            if (!events_)
                throw std::runtime_error("cannot create global event log");
            events_ << std::setprecision(17);
            history_.open(output_ / "keyframes_history_odom.tum");
            if (!history_)
                throw std::runtime_error("cannot create keyframe history");
        }
        orb_ = cv::ORB::create(static_cast<int>(options_.max_features));
        worker_ = std::thread([this] { RunWorker(); });
    }

    void Cull() {
        while (nodes_.size() > options_.max_keyframes) {
            // Keep anchor and recent pair. Prefer redundant old observations; loop
            // endpoints get a penalty, but never override the hard memory bound.
            std::map<std::uint64_t, std::size_t> coverage;
            for (const auto& map_node : nodes_) {
                std::set<std::uint64_t> ids;
                for (const auto& node_feature : map_node.features)
                    ids.insert(node_feature.measurement.id);
                for (auto id : ids)
                    ++coverage[id];
            }
            std::size_t worst = 1;
            double best = -3;
            for (std::size_t i = 1; i + 2 < nodes_.size(); ++i) {
                std::size_t shared = 0;
                for (const auto& feature : nodes_[i].features) {
                    if (coverage.at(feature.measurement.id) >= 4)
                        ++shared;
                }
                bool endpoint = false;
                for (const auto& edge : edges_)
                    endpoint |=
                        edge.loop && (edge.first == nodes_[i].id || edge.second == nodes_[i].id);
                const double score = static_cast<double>(shared) /
                        std::max<std::size_t>(1, nodes_[i].features.size()) -
                    (endpoint ? 2.0 : 0.0);
                if (score > best) {
                    best = score;
                    worst = i;
                }
            }
            const auto removed = nodes_[worst].id;
            StoredEdge bridge{nodes_[worst - 1].id, nodes_[worst + 1].id,
                RelativeGlobalPose(nodes_[worst - 1].odom, nodes_[worst + 1].odom)};
            for (const auto& edge : edges_)
                if (!edge.loop && (edge.second == removed || edge.first == removed)) {
                    bridge.translation_sigma =
                        std::hypot(bridge.translation_sigma, edge.translation_sigma);
                    bridge.rotation_sigma = std::hypot(bridge.rotation_sigma, edge.rotation_sigma);
                }
            edges_.erase(std::remove_if(edges_.begin(), edges_.end(),
                            [&](const StoredEdge& edge) {
                                return edge.first == removed || edge.second == removed;
                            }),
                edges_.end());
            edges_.push_back(bridge);
            nodes_.erase(nodes_.begin() + worst);
            ++culls_;
        }
    }

    GlobalProblem GetProblem() {
        GlobalProblem problem;
        problem.cameras = {left_, right_};
        std::map<std::uint64_t, std::size_t> node_index, point_index;
        for (const auto& node : nodes_) {
            node_index[node.id] = problem.poses.size();
            problem.poses.push_back(node.pose);
        }
        for (const auto& edge : edges_)
            problem.edges.push_back({node_index.at(edge.first), node_index.at(edge.second),
                edge.measurement, edge.translation_sigma, edge.rotation_sigma, edge.loop});

        struct Seen {
            std::size_t node;
            const StereoTrackMeasurement* track;
        };

        std::map<std::uint64_t, std::vector<Seen>> sightings;
        for (std::size_t i = 0; i < nodes_.size(); ++i)
            for (const auto& node_feature : nodes_[i].features)
                sightings[node_feature.measurement.id].push_back({i, &node_feature.measurement});
        // Round-robin through keyframes; shared tracks first. A point budget
        // must not leave the recent half of the map without visual constraints.
        for (int pass = 0; pass < 2; ++pass)
            for (std::size_t slot = 0; slot < options_.max_features; ++slot)
                for (const auto& node : nodes_) {
                    if (slot >= node.features.size() ||
                        problem.points.size() >= options_.max_points)
                        continue;
                    const auto id = node.features[slot].measurement.id;
                    if (point_index.count(id))
                        continue;
                    const auto& seen = sightings.at(id);
                    if (pass == 0 && seen.size() < 2)
                        continue;
                    const auto seed = std::find_if(seen.begin(), seen.end(),
                        [](const Seen& seen_feature) { return seen_feature.track->has_stereo; });
                    if (seed == seen.end())
                        continue;
                    const auto& track = *seed->track;
                    const auto& origin = nodes_[seed->node].pose;
                    const Eigen::Vector3d body =
                        left_.extrinsics.body_from_camera * track.point_in_left +
                        left_.extrinsics.camera_origin_in_body;
                    const Eigen::Vector3d world = origin.orientation * body + origin.position;
                    const auto index = problem.points.size();
                    point_index[id] = index;
                    const auto found = optimized_points_.find(id);
                    problem.points.push_back(
                        {id, found == optimized_points_.end() ? world : found->second});
                    for (const auto& sight : seen) {
                        if (problem.observations.size() + 2 > options_.max_observations)
                            break;
                        problem.observations.push_back(
                            {sight.node, index, 0, sight.track->left, 1.5});
                        if (sight.track->has_stereo)
                            problem.observations.push_back(
                                {sight.node, index, 1, sight.track->right, 1.5});
                    }
                }
        peak_points_ = std::max(peak_points_, problem.points.size());
        peak_observations_ = std::max(peak_observations_, problem.observations.size());
        return problem;
    }

    void OptimizeSubgraph(const GlobalProblem& full) {
        auto selected = SelectGlobalSubgraph(full, options_.loop_subgraph_nodes);
        if (selected.original_indices.empty()) {
            ++subgraph_rejected_;
            if (events_.is_open())
                events_ << "{\"type\":\"pgo_subgraph_rejected\",\"reason\":\"node_budget\"}\n";
            return;
        }
        ++subgraph_solves_;
        GlobalSolverOptions solver;
        solver.iterations = options_.solver_iterations;
        solver.switchable_loops = options_.switchable_loops;
        auto quality = OptimizeVerifiedGlobalMap(&selected.problem, solver,
            options_.post_solve_gate ? 0.75 : 1e30, options_.post_solve_gate ? 0.2 : 1e30,
            options_.post_solve_gate ? 0.1 : 0.0, GetGravityInMap(nodes_.back()),
            options_.vertical_gate ? options_.maximum_vertical_correction_m
                                    : std::numeric_limits<double>::infinity());
        for (const auto& rejection : quality.rejected) {
            const auto first = nodes_[selected.original_indices[rejection.edge.first]].id;
            const auto second = nodes_[selected.original_indices[rejection.edge.second]].id;
            edges_.erase(std::remove_if(edges_.begin(), edges_.end(),
                            [&](const StoredEdge& edge) {
                                return edge.loop && edge.first == first && edge.second == second;
                            }),
                edges_.end());
        }
        post_solve_rejected_ += quality.rejected.size();
        for (std::size_t i = 0; i < selected.original_indices.size(); ++i)
            nodes_[selected.original_indices[i]].pose = selected.problem.poses[i];
        {
            std::lock_guard<std::mutex> lock(correction_mutex_);
            correction_ = Compose(nodes_.back().pose, Inverse(nodes_.back().odom));
        }
        ++optimizations_;
        if (events_.is_open())
            events_ << "{\"type\":\"pgo_subgraph\",\"nodes\":" << selected.problem.poses.size()
                    << ",\"fixed\":"
                    << std::count(selected.problem.fixed_poses.begin(),
                            selected.problem.fixed_poses.end(), true)
                    << ",\"ms\":" << quality.solver.milliseconds
                    << ",\"final_cost\":" << quality.solver.final_cost << "}\n";
    }

    void Optimize(bool on_loop = false) {
        auto problem = GetProblem();
        if (on_loop && options_.loop_subgraph_nodes && !options_.bundle_adjustment) {
            OptimizeSubgraph(problem);
            return;
        }
        GlobalSolverOptions solver;
        solver.iterations = options_.solver_iterations;
        solver.switchable_loops = options_.switchable_loops;
        // First reconcile the graph so loop-associated depths are consistent before BA.
        const auto before_graph = problem.poses;
        auto quality = OptimizeVerifiedGlobalMap(&problem, solver,
            options_.post_solve_gate ? 0.75 : 1e30, options_.post_solve_gate ? 0.2 : 1e30,
            options_.post_solve_gate ? 0.1 : 0.0, GetGravityInMap(nodes_.back()),
            options_.vertical_gate ? options_.maximum_vertical_correction_m
                                    : std::numeric_limits<double>::infinity());
        post_solve_rejected_ += quality.rejected.size();
        auto result = quality.solver;
        for (const auto& rejected : quality.rejected) {
            const auto first = nodes_[rejected.edge.first].id,
                        second = nodes_[rejected.edge.second].id;
            edges_.erase(std::remove_if(edges_.begin(), edges_.end(),
                            [&](const StoredEdge& edge) {
                                return edge.loop && edge.first == first && edge.second == second;
                            }),
                edges_.end());
            if (events_.is_open())
                events_ << "{\"type\":\"loop_rejected_post_solve\",\"source\":" << first
                        << ",\"target\":" << second
                        << ",\"translation_residual_m\":" << rejected.translation_m
                        << ",\"rotation_residual_rad\":" << rejected.rotation_rad
                        << ",\"switch_weight\":" << rejected.switch_weight
                        << ",\"vertical_correction_m\":" << rejected.vertical_m << "}\n";
        }
        if (events_.is_open())
            events_ << "{\"type\":\"pgo_solve\",\"ms\":" << result.milliseconds
                    << ",\"initial_cost\":" << result.initial_cost
                    << ",\"final_cost\":" << result.final_cost << "}\n";
        // Move a landmark with its first observing body after the graph update.
        // Otherwise graph-only pose corrections invalidate the BA initialization.
        std::set<std::size_t> moved;
        for (const auto& obs : problem.observations)
            if (moved.insert(obs.point).second) {
                const auto update =
                    Compose(problem.poses[obs.state], Inverse(before_graph[obs.state]));
                auto& point = problem.points[obs.point].position;
                point = update.orientation * point + update.position;
            }
        if (options_.bundle_adjustment) {
            solver.bundle_adjustment = true;
            solver.graph_regularizer = options_.graph_regularizer;
            solver.float_reduction = options_.float_reduction;
            const auto observation_count = problem.observations.size();
            problem.observations.erase(
                std::remove_if(problem.observations.begin(), problem.observations.end(),
                    [&](const WindowObservation& obs) {
                        InertialState state;
                        state.position = problem.poses[obs.state].position;
                        state.world_from_body = problem.poses[obs.state].orientation;
                        try {
                            Reproject(state, problem.points[obs.point].position, obs.pixel,
                                problem.cameras[obs.camera].intrinsics,
                                problem.cameras[obs.camera].extrinsics, obs.sigma);
                            return false;
                        } catch (const std::runtime_error&) {
                            return true;
                        }
                    }),
                problem.observations.end());
            if (events_.is_open())
                events_ << "{\"type\":\"ba_observations\",\"kept\":" << problem.observations.size()
                        << ",\"invalid_dropped\":"
                        << observation_count - problem.observations.size() << "}\n";
            try {
                result = OptimizeGlobalMap(&problem, solver);
            } catch (const std::runtime_error&) {
                if (events_.is_open())
                    events_ << "{\"type\":\"ba_rejected\",\"reason\":\"invalid_geometry\"}\n";
            }
        }
        for (std::size_t i = 0; i < nodes_.size(); ++i)
            nodes_[i].pose = problem.poses[i];
        optimized_points_.clear();
        if (options_.bundle_adjustment)
            for (const auto& point : problem.points)
                optimized_points_.emplace(point.id, point.position);
        {
            std::lock_guard<std::mutex> lock(correction_mutex_);
            correction_ = Compose(nodes_.back().pose, Inverse(nodes_.back().odom));
        }
        ++optimizations_;
        if (events_.is_open())
            events_ << "{\"type\":\"solve\",\"nodes\":" << nodes_.size()
                    << ",\"initial_cost\":" << result.initial_cost
                    << ",\"final_cost\":" << result.final_cost
                    << ",\"accepted\":" << result.accepted_steps
                    << ",\"converged\":" << result.converged
                    << ",\"float_fallback\":" << result.float_fallback
                    << ",\"ms\":" << result.milliseconds << "}\n";
    }

    void PrepareLocalizationView(const cv::Mat& left_image, const cv::Mat& raw_right, Node* node) {
        cv::Mat right;
        rectifier_.RectifyRight(raw_right, &right);
        std::vector<cv::KeyPoint> keys;
        cv::Mat descriptors;
        orb_->detectAndCompute(left_image, cv::noArray(), keys, descriptors);
        std::vector<TrackPoint> source;
        for (std::size_t index = 0; index < keys.size(); ++index)
            source.push_back({index, keys[index].pt, 0.0F});
        const auto tracked = TrackGridFeatures(left_image, right, source, 15.0, 0.5);
        for (const auto& match : tracked.points) {
            const auto points = TriangulateStereo(
                {keys[match.id].pt}, {match.point}, rectifier_.camera_, 1.5, 40, 0.75);
            if (points.empty() || points.front().point.z() <= 0.15)
                continue;
            std::array<unsigned char, 32> descriptor;
            std::copy_n(descriptors.ptr<unsigned char>(match.id), 32, descriptor.begin());
            node->localization_points.push_back(points.front().point.cast<float>());
            node->localization_descriptors.push_back(descriptor);
        }
        StoreLearnedLandmarks(left_image, right, node);
    }

    // Learned landmarks are metric straight from the adapter's disparity, so they need
    // no triangulation here: the profile already encodes that depth contract.
    void StoreLearnedLandmarks(const cv::Mat& left_image, const cv::Mat& right_image, Node* node) {
        if (!options_.learned_features)
            return;
        ProjectLearnedLandmarks(options_.learned_features(left_image, right_image),
            rectifier_.camera_, options_.max_features, node->learned_points,
            node->learned_descriptors);
    }

    double LoopTranslationSigma(int inliers) const {
        if (!(loop_sigma_inlier_gain_ > 0))
            return loop_edge_sigma_m_;
        const double scaled = loop_sigma_inlier_gain_ / std::max(1, inliers);
        return std::clamp(scaled, 0.004, loop_edge_sigma_m_);
    }

    // Match each historical observation group independently. Projected pixels are only
    // search centres: PnP receives coordinates measured in the current image.
    MatchResult PatchProposal(const Node& query, const std::vector<cv::Mat>& pyramid,
        std::size_t* anchor, std::size_t* winner_visible) {
        const auto& intrinsics = left_.intrinsics;
        const auto size = pyramid.front().size();
        const auto rotation = query.pose.orientation * left_.extrinsics.body_from_camera;
        const auto origin = CameraPointInWorld(query, Eigen::Vector3d::Zero(), left_);
        const std::array<Eigen::Vector3d, 5> normals{{{0, 0, 1}, {intrinsics.fx, 0, intrinsics.cx},
            {-intrinsics.fx, 0, size.width - intrinsics.cx}, {0, intrinsics.fy, intrinsics.cy},
            {0, -intrinsics.fy, size.height - intrinsics.cy}}};
        std::array<Eigen::Vector4d, 5> planes;
        for (std::size_t i = 0; i < planes.size(); ++i) {
            const Eigen::Vector3d normal = rotation * normals[i].normalized();
            planes[i] << normal, -normal.dot(origin) - (i == 0 ? 0.1 : 0.0);
        }

        struct Hit {
            std::size_t slot;
            Eigen::Vector3d world;
            cv::Point2f pixel;
        };

        std::map<std::size_t, std::vector<Hit>> groups;
        std::size_t visible_total = 0;
        voxels_.Query(planes, origin, options_.max_landmarks_distance,
            [&](const detail::LandmarkVoxels::Entry& entry) {
                const auto xyz = WorldPointInCamera(query.pose, entry.world, left_);
                if (!(xyz.z() > 0.1))
                    return;
                const cv::Point2f pixel(intrinsics.fx * xyz.x() / xyz.z() + intrinsics.cx,
                    intrinsics.fy * xyz.y() / xyz.z() + intrinsics.cy);
                if (!(pixel.x >= 0 && pixel.x < size.width && pixel.y >= 0 &&
                        pixel.y < size.height))
                    return;
                const auto& source = nodes_[entry.source];
                if ((query.odom.time_ns - source.odom.time_ns) * 1e-9 < options_.loop_minimum_s ||
                    query.odom_path_m - source.odom_path_m < options_.loop_minimum_path_m)
                    return;
                groups[entry.source].push_back({entry.observation, entry.world, pixel});
                ++visible_total;
            });
        std::vector<std::size_t> ranked;
        for (const auto& item : groups)
            ranked.push_back(item.first);
        std::sort(ranked.begin(), ranked.end(), [&](auto lhs, auto rhs) {
            const auto na = groups.at(lhs).size(), nb = groups.at(rhs).size();
            return na != nb ? na > nb : lhs < rhs;
        });
        if (ranked.size() > static_cast<std::size_t>(options_.candidates))
            ranked.resize(options_.candidates);
        if (events_.is_open())
            events_ << "{\"type\":\"voxel_frustum_query\",\"target\":" << query.id
                    << ",\"visible\":" << visible_total << ",\"groups\":" << groups.size()
                    << ",\"selected\":" << ranked.size() << "}\n";
        // One candidate group, one matching pass. seed == nullptr means the only available
        // projection is the drifting odometry pose; a seed is that candidate's own PnP pose,
        // which is what makes the guided pass both tighter and more accurate.
        auto match_group = [&](std::size_t index, std::vector<Hit>& hits, const PoseSample* seed,
                                const PatchMatchConfig& config, PatchMatchStats* stats,
                                std::vector<cv::Point3f>* points,
                                std::vector<cv::Point2f>* pixels) {
            const auto& source = nodes_[index];
            std::set<std::pair<int, int>> used_pixels;
            points->clear();
            pixels->clear();
            for (const auto& hit : hits) {
                const auto& observation = source.patch_landmarks[hit.slot];
                cv::Point2f predicted = hit.pixel;
                if (seed) {
                    const auto xyz = WorldPointInCamera(*seed, hit.world, left_);
                    if (!(xyz.z() > 0.1))
                        continue;
                    predicted = cv::Point2f(intrinsics.fx * xyz.x() / xyz.z() + intrinsics.cx,
                        intrinsics.fy * xyz.y() / xyz.z() + intrinsics.cy);
                }
                cv::Point2f measured;
                if (!MatchGlobalPatchGroup(
                        observation.patches, pyramid, predicted, measured, config, stats) ||
                    !used_pixels.emplace(cvRound(measured.x), cvRound(measured.y)).second)
                    continue;
                points->emplace_back(hit.world.x(), hit.world.y(), hit.world.z());
                pixels->push_back(measured);
            }
            return static_cast<int>(points->size());
        };
        auto merge_stats = [&](const PatchMatchStats& patch_stats) {
            patch_attempts_ += static_cast<std::size_t>(patch_stats.attempts);
            patch_out_of_image_ += static_cast<std::size_t>(patch_stats.out_of_image);
            patch_low_variance_ += static_cast<std::size_t>(patch_stats.low_variance);
            patch_low_ncc_ += static_cast<std::size_t>(patch_stats.low_ncc);
            patch_ambiguous_ += static_cast<std::size_t>(patch_stats.ambiguous);
        };
        // Recorded once per candidate group that reaches PnP, after both passes: the histogram
        // is what shows whether a failure is "no matches" or "matches, but not enough agree".
        auto record_attempt = [&](const MatchResult& match_result) {
            const auto bucket =
                static_cast<std::size_t>(std::clamp(match_result.inliers, 0,
                                            4 * static_cast<int>(inlier_histogram_.size()) - 1) /
                    4);
            ++inlier_histogram_[bucket];
            switch (match_result.pnp_state) {
                case 1:
                    ++stage2_solve_failed_;
                    break;
                case 2:
                    ++stage2_pnp_low_inliers_;
                    break;
                case 3:
                    ++stage2_weak_spread_;
                    break;
                case 4:
                    ++stage2_residual_;
                    break;
                default:
                    break;
            }
        };
        MatchResult result;
        bool winner_guided = false;
        for (auto index : ranked) {
            const auto& source = nodes_[index];
            auto& hits = groups.at(index);
            std::sort(hits.begin(), hits.end(),
                [](const Hit& lhs, const Hit& rhs) { return lhs.slot < rhs.slot; });
            const auto visible = hits.size();
            // The winner is chosen by (valid, inliers, ratio_matches) and inliers never
            // exceed the number of matched pixels, which never exceeds the visible group.
            // Once a group verifies, a later group whose whole visible set is already
            // smaller than that inlier count cannot win on any of the three keys, so its
            // patch search is pure cost. The same bound after matching (coarse_matches
            // <= result.inliers) skips only the PnP. Both are exact, not a heuristic:
            // the guided rematch, the only route that can raise inliers above the coarse
            // match count, is off by default.
            if (!tuning_.guided && result.valid &&
                visible <= static_cast<std::size_t>(result.inliers)) {
                ++candidates_pruned_;
                continue;
            }
            std::vector<cv::Point3f> points;
            std::vector<cv::Point2f> pixels;
            PatchMatchStats pass_stats;
            const int entry_matches = tuning_.GetEntryMatchCount(options_.min_inliers);
            const auto coarse_matches = match_group(
                index, hits, nullptr, tuning_.coarse_pass, &pass_stats, &points, &pixels);
            merge_stats(pass_stats);
            if (events_.is_open())
                events_ << "{\"type\":\"patch_group\",\"source\":" << source.id
                        << ",\"target\":" << query.id << ",\"visible\":" << visible
                        << ",\"matches\":" << coarse_matches << ",\"pass\":0}\n";
            MatchResult candidate;
            candidate.stage = 1;
            candidate.ratio_matches = coarse_matches;
            bool candidate_guided = false;
            if (!tuning_.guided && result.valid && coarse_matches <= result.inliers) {
                ++candidates_pruned_;
                continue;
            }
            if (candidate.ratio_matches >= entry_matches) {
                candidate.stage = 2;
                const auto verify_begin = Clock::now();
                candidate = FinishVerification(candidate, points, pixels, left_,
                    options_.min_inliers, tuning_.guided ? tuning_.guided_min_inliers : 0);
                verify_ms_ += Milliseconds(verify_begin);
                // Guide by constraint: a rejected candidate that still produced a coherent
                // pose is re-measured against that pose. The refined set must pass the very
                // same acceptance test, so this can only add evidence, never relax it.
                if (tuning_.guided && !candidate.valid && candidate.pnp_state == 2 &&
                    candidate.inliers >= tuning_.guided_min_inliers) {
                    ++guided_attempts_;
                    std::vector<cv::Point3f> guided_points;
                    std::vector<cv::Point2f> guided_pixels;
                    PatchMatchStats guided_stats;
                    const auto guided_matches = match_group(index, hits, &candidate.world_from_body,
                        tuning_.guided_pass, &guided_stats, &guided_points, &guided_pixels);
                    merge_stats(guided_stats);
                    if (events_.is_open())
                        events_ << "{\"type\":\"patch_group\",\"source\":" << source.id
                                << ",\"target\":" << query.id << ",\"visible\":" << visible
                                << ",\"matches\":" << guided_matches << ",\"pass\":1}\n";
                    if (guided_matches >= entry_matches) {
                        MatchResult refined;
                        refined.stage = 2;
                        refined.ratio_matches = guided_matches;
                        const auto refined_begin = Clock::now();
                        refined = FinishVerification(
                            refined, guided_points, guided_pixels, left_, options_.min_inliers, 0);
                        verify_ms_ += Milliseconds(refined_begin);
                        if (std::tie(refined.valid, refined.inliers, refined.ratio_matches) >
                            std::tie(candidate.valid, candidate.inliers, candidate.ratio_matches)) {
                            candidate = refined;
                            candidate_guided = true;
                            if (refined.valid)
                                ++guided_recovered_;
                        }
                    }
                }
            } else {
                ++stage1_matches_low_;
            }
            if (candidate.stage >= 2)
                record_attempt(candidate);
            if (*anchor == nodes_.size() ||
                std::tie(candidate.valid, candidate.inliers, candidate.ratio_matches) >
                    std::tie(result.valid, result.inliers, result.ratio_matches)) {
                *anchor = index;
                *winner_visible = visible;
                result = candidate;
                winner_guided = candidate_guided;
            }
            // This optional shortcut skips the remaining candidate groups.
            if (result.valid && tuning_.stop_on_verified)
                break;
        }
        if (*anchor == nodes_.size())
            return result;
        if (events_.is_open())
            events_ << "{\"type\":\"patch_winner\",\"source\":" << nodes_[*anchor].id
                    << ",\"target\":" << query.id << ",\"visible\":" << *winner_visible
                    << ",\"matches\":" << result.ratio_matches << ",\"inliers\":" << result.inliers
                    << ",\"pnp\":" << result.pnp_state << ",\"stage\":" << result.stage
                    << ",\"guided\":" << (winner_guided ? 1 : 0) << ",\"valid\":" << result.valid
                    << "}\n";
        return result;
    }

    void IndexNode(std::size_t index) {
        const auto& map_node = nodes_[index];
        for (std::size_t i = 0; i < map_node.patch_landmarks.size(); ++i) {
            const auto& patch_landmark = map_node.patch_landmarks[i];
            const auto optimized = optimized_points_.find(patch_landmark.id);
            voxels_.Insert({optimized != optimized_points_.end()
                    ? optimized->second
                    : CameraPointInWorld(map_node, patch_landmark.point_in_left, left_),
                index, i});
        }
    }

    void RebuildIndex() {
        voxels_.Clear();
        for (std::size_t i = 0; i < nodes_.size(); ++i)
            IndexNode(i);
    }

    void Process(Job job) {
        const auto begin = Clock::now();
        const cv::Mat& rectified = job.rectified_left;
        Node node;
        node.id = next_id_++;
        node.odom = job.pose;
        if (history_.is_open()) {
            WriteTum(history_, {job.pose});
            history_.flush();
            if (!history_)
                throw std::runtime_error("keyframe history write failed");
        }
        node.odom_path_m =
            nodes_.empty() ? 0 : nodes_.back().odom_path_m + job.odom_delta.position.norm();
        node.pose = nodes_.empty() ? job.pose : Compose(nodes_.back().pose, job.odom_delta);
        node.patch_landmarks = std::move(job.patch_landmarks);
        if (initialization_gravity_world_.isZero(0) && job.gravity_world.norm() > 1e-6)
            initialization_gravity_world_ = job.gravity_world;
        std::vector<cv::KeyPoint> keypoints;
        for (std::size_t i = 0; i < job.tracks.size(); ++i) {
            const auto& uv = job.tracks[i].left;
            cv::KeyPoint point(cv::Point2f(uv.x(), uv.y()), 31);
            // Provided keypoints do not acquire an orientation from compute().
            // Use the circular patch intensity centroid without detecting new points.
            point.angle = PatchAngle(rectified, uv);
            point.class_id = i;
            keypoints.push_back(point);
        }
        if (options_.place_embedding) {
            try {
                node.place_embedding = options_.place_embedding(rectified);
            } catch (const std::exception& error) {
                std::cerr << "place_embedding_failed " << error.what() << std::endl;
                node.place_embedding.clear();
            }
        }
        cv::Mat descriptors;
        // Worker-side cost attribution. These timers are steady_clock reads per keyframe, so
        // they explain where an async-backend regression came from without guessing.
        const auto descriptor_begin = Clock::now();
        orb_->compute(rectified, keypoints, descriptors);
        for (std::size_t i = 0; i < keypoints.size(); ++i) {
            Feature feature;
            feature.measurement = job.tracks.at(keypoints[i].class_id);
            std::copy(descriptors.ptr<unsigned char>(i), descriptors.ptr<unsigned char>(i) + 32,
                feature.descriptor.begin());
            node.features.push_back(feature);
        }
        if (!job.raw_right.empty())
            PrepareLocalizationView(rectified, job.raw_right, &node);
        if (!nodes_.empty()) {
            auto odom_edge = StoredEdge{nodes_.back().id, node.id, job.odom_delta};
            odom_edge.translation_sigma = odom_edge_sigma_m_;
            odom_edge.rotation_sigma = odom_edge_sigma_rad_;
            edges_.push_back(odom_edge);
        }
        descriptor_ms_ += Milliseconds(descriptor_begin);
        std::size_t anchor = nodes_.size(), pool_size = 0;
        MatchResult verified;
        if (node.id >= last_loop_ + 3) {
            const auto proposal_begin = Clock::now();
            verified = PatchProposal(node, job.query_pyramid, &anchor, &pool_size);
            proposal_ms_ += Milliseconds(proposal_begin);
        }
        bool found = false, confirmed = false;
        if (anchor != nodes_.size() &&
            pool_size >= static_cast<std::size_t>(options_.min_inliers)) {
            ++proposals_;
            ++verification_stages_[verified.stage];
            maximum_ratio_matches_ = std::max(maximum_ratio_matches_, verified.ratio_matches);
            maximum_frustum_landmarks_ = std::max(maximum_frustum_landmarks_, pool_size);
            if (!verified.valid && events_.is_open())
                events_ << "{\"type\":\"loop_verification\",\"target\":" << node.id
                        << ",\"landmarks\":" << pool_size
                        << ",\"matches\":" << verified.ratio_matches
                        << ",\"inliers\":" << verified.inliers
                        << ",\"cells\":" << verified.support_cells
                        << ",\"residual_px\":" << verified.residual_px
                        << ",\"pnp\":" << verified.pnp_state << ",\"stage\":" << verified.stage
                        << "}\n";
            bool accepted = verified.valid;
            PoseSample proposed;
            if (accepted) {
                proposed = verified.world_from_body;
                const auto discrepancy = RelativeGlobalPose(node.pose, proposed);
                // The edge asserts source and query are the same place, so the query pose
                // expressed in the source frame must be near identity. This is the direct
                // test; the correction bound below only measures how far the estimate moves.
                const auto edge_span = Compose(Inverse(nodes_[anchor].pose), proposed);
                const bool span_bad =
                    edge_span.position.norm() > options_.maximum_loop_edge_translation_m ||
                    Eigen::AngleAxisd(edge_span.orientation).angle() >
                        options_.maximum_loop_edge_rotation_rad;
                const auto world_delta = proposed.position - node.pose.position;
                const auto map_gravity = GetGravityInMap(node);
                const bool vertical_bad = options_.vertical_gate && map_gravity.norm() > 1e-6 &&
                    std::abs(map_gravity.normalized().dot(world_delta)) >
                        options_.maximum_vertical_correction_m;
                if (span_bad || vertical_bad ||
                    discrepancy.position.norm() > options_.maximum_correction_m ||
                    Eigen::AngleAxisd(discrepancy.orientation).angle() >
                        options_.maximum_rotation_correction_rad) {
                    ++world_gate_rejected_;
                    if (span_bad)
                        ++span_gate_rejected_;
                    if (vertical_bad)
                        ++vertical_gate_rejected_;
                    if (events_.is_open())
                        // The magnitude is logged because "rejected" alone cannot say
                        // which bound fired, and the translation and rotation bounds are
                        // tuned independently.
                        events_ << "{\"type\":\"loop_rejected_pre_solve\",\"source\":"
                                << nodes_[anchor].id << ",\"target\":" << node.id
                                << ",\"vertical\":" << vertical_bad
                                << ",\"span_m\":" << edge_span.position.norm() << ",\"span_rad\":"
                                << Eigen::AngleAxisd(edge_span.orientation).angle()
                                << ",\"translation_m\":" << discrepancy.position.norm()
                                << ",\"rotation_rad\":"
                                << Eigen::AngleAxisd(discrepancy.orientation).angle()
                                // Inliers and pool size are logged because the rejection
                                // list is only actionable when a candidate can be ranked by
                                // the evidence it had: a weak edge and a strong edge that
                                // tripped a 1 m bound are different problems.
                                << ",\"inliers\":" << verified.inliers
                                << ",\"landmarks\":" << pool_size << "}\n";
                    accepted = false;
                }
            }
            if (accepted) {
                const auto update = Compose(proposed, Inverse(node.odom));
                const auto change = RelativeGlobalPose(pending_correction_, update);
                const bool consistent = pending_valid_ && node.id - pending_query_ <= 2 &&
                    std::abs(static_cast<long long>(nodes_[anchor].id) -
                        static_cast<long long>(pending_source_)) <= 6 &&
                    change.position.norm() < 0.3 &&
                    Eigen::AngleAxisd(change.orientation).angle() < 0.08;
                pending_count_ = consistent ? pending_count_ + 1 : 1;
                confirmed = pending_count_ >= options_.confirmation_frames;
                pending_valid_ = true;
                pending_misses_ = 0;
                pending_query_ = node.id;
                pending_source_ = nodes_[anchor].id;
                pending_correction_ = update;
                found = true;
                const auto source_from_query = Compose(Inverse(nodes_[anchor].pose), proposed);
                if (events_.is_open())
                    events_ << "{\"type\":\"loop_candidate_confirmation\",\"source\":"
                            << nodes_[anchor].id << ",\"target\":" << node.id
                            << ",\"inliers\":" << verified.inliers << ",\"landmarks\":" << pool_size
                            << ",\"consecutive_count\":" << pending_count_
                            << ",\"confirmed\":" << confirmed << "}\n";
                if (!confirmed)
                    ++confirmation_wait_;
                if (confirmed) {
                    edges_.push_back({nodes_[anchor].id, node.id, source_from_query,
                        LoopTranslationSigma(verified.inliers), loop_edge_sigma_rad_, true});
                    ++loops_;
                    last_loop_ = node.id;
                    pending_valid_ = false;
                    pending_misses_ = 0;
                    // PGO changes pose constraints only. Feature identity fusion is
                    // deferred until a separately validated map-fusion transaction.
                    if (events_.is_open())
                        events_ << "{\"type\":\"loop\",\"source\":" << nodes_[anchor].id
                                << ",\"target\":" << node.id
                                << ",\"source_ns\":" << nodes_[anchor].odom.time_ns
                                << ",\"target_ns\":" << node.odom.time_ns
                                << ",\"inliers\":" << verified.inliers << ",\"translation\":["
                                << source_from_query.position.x() << ','
                                << source_from_query.position.y() << ','
                                << source_from_query.position.z() << "],\"quaternion_xyzw\":["
                                << source_from_query.orientation.x() << ','
                                << source_from_query.orientation.y() << ','
                                << source_from_query.orientation.z() << ','
                                << source_from_query.orientation.w() << "]}\n";
                }
            }
        }
        // A missing candidate only counts against a chain that is actually pending, and it
        // clears that chain only after confirmation_miss_tolerance consecutive misses. While it
        // survives, pending_query/source/correction/count stay untouched, so the next good
        // candidate is still judged by the unrelaxed consistency test (gap <= 2 keyframes,
        // source within 6, < 0.3 m and < 0.08 rad): tolerance buys the chain time, it never
        // widens the geometry.
        if (!found && pending_valid_) {
            ++pending_misses_;
            if (pending_misses_ >= options_.confirmation_miss_tolerance) {
                ++confirmation_cleared_;
                pending_valid_ = false;
                pending_misses_ = 0;
            } else {
                ++confirmation_missed_;
            }
        }
        nodes_.push_back(std::move(node));
        const auto before_cull = nodes_.size();
        Cull();
        while (static_cast<std::size_t>(std::count_if(edges_.begin(), edges_.end(),
                    [](const StoredEdge& edge) { return edge.loop; })) > options_.max_loop_edges) {
            const auto oldest_loop = std::find_if(
                edges_.begin(), edges_.end(), [](const StoredEdge& edge) { return edge.loop; });
            edges_.erase(oldest_loop);
        }
        peak_nodes_ = std::max(peak_nodes_, nodes_.size());
        if (confirmed) {
            ++confirmed_loops_;
            const bool solve_now =
                options_.optimize_stride <= 1 ||
                confirmed_loops_ % static_cast<std::size_t>(options_.optimize_stride) == 0;
            if (solve_now) {
                const auto optimize_begin = Clock::now();
                Optimize(true);
                optimize_ms_ += Milliseconds(optimize_begin);
            }
        }
        if (confirmed || nodes_.size() != before_cull)
            RebuildIndex();
        else
            IndexNode(nodes_.size() - 1);
        backend_ms_ += Milliseconds(begin);
        if (events_.is_open()) {
            events_.flush();
            if (!events_)
                throw std::runtime_error("global events write failed");
        }
    }

    std::shared_ptr<const GlobalLocalizationMap> localization_snapshot_;

    std::shared_ptr<const GlobalLocalizationMap> SnapshotForLocalization() const {
        auto views = std::make_shared<GlobalLocalizationMap>();
        Eigen::Isometry3d body_from_camera = Eigen::Isometry3d::Identity();
        body_from_camera.linear() = left_.extrinsics.body_from_camera.toRotationMatrix();
        body_from_camera.translation() = left_.extrinsics.camera_origin_in_body;
        for (const auto& node : nodes_) {
            GlobalLocalizationView view;
            view.timestamp_ns = node.pose.time_ns;
            Eigen::Isometry3d map_from_body = Eigen::Isometry3d::Identity();
            map_from_body.linear() = node.pose.orientation.toRotationMatrix();
            map_from_body.translation() = node.pose.position;
            view.map_from_camera = map_from_body * body_from_camera;
            view.camera_points = node.localization_points;
            view.descriptors = node.localization_descriptors;
            view.learned_profile = node.learned_descriptors.empty()
                ? std::string()
                : std::string(AlikedAdapter::GetProfile());
            view.learned_points = node.learned_points;
            view.learned_descriptors = node.learned_descriptors;
            view.embedding = node.place_embedding;
            if (view.camera_points.size() >= 20)
                views->push_back(std::move(view));
        }
        return views;
    }

    void PublishState() {
        std::vector<PoseSample> trajectory;
        trajectory.reserve(nodes_.size());
        for (const auto& node : nodes_)
            trajectory.push_back(node.pose);
        auto snapshot = options_.retain_localization_snapshot ? SnapshotForLocalization() : nullptr;
        std::lock_guard<std::mutex> lock(correction_mutex_);
        localization_snapshot_ = std::move(snapshot);
        completed_.integrated = next_id_;
        completed_.verified_loops = loops_;
        completed_.optimizations = optimizations_;
        completed_trajectory_.swap(trajectory);
    }

    void GetSnapshot(const std::string& name, bool refine_landmarks = false) {
        auto problem = GetProblem();
        if (refine_landmarks) {
            // The exported cloud is what a navigation consumer reads, and its points were
            // seeded by one stereo match each. Refitting them against every keyframe that
            // observed them is a pure export step: the online causal trajectory stays
            // exactly as solved, because the correction chain it reads is already fixed.
            const auto begin = std::chrono::steady_clock::now();
            landmark_refinement_ = RetriangulateGlobalPoints(&problem, 3.0, 2);
            if (options_.export_pose_refinement) {
                // Down-weight visual residuals to limit the effect of stereo bias on
                // the graph. Only exported poses change after the final live snapshot.
                for (auto& observation : problem.observations)
                    observation.sigma *= options_.export_visual_sigma_scale;
                vio::GlobalSolverOptions solver;
                solver.iterations = options_.export_pose_iterations;
                solver.bundle_adjustment = true;
                solver.graph_regularizer = true;
                const auto pose_begin = Clock::now();
                try {
                    const auto refined = OptimizeGlobalMap(&problem, solver);
                    export_pose_cost_ = refined.final_cost;
                    export_pose_ms_ = Milliseconds(pose_begin);
                    for (std::size_t i = 0; i < nodes_.size() && i < problem.poses.size(); ++i)
                        nodes_[i].pose = problem.poses[i];
                    poses_refined_ = true;
                } catch (const std::exception&) {
                    // A refinement that cannot solve leaves the graph solution in place:
                    // the export must still describe the map the run actually reached.
                }
            }
            landmark_refinement_ms_ =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                    .count();
            landmarks_refined_ = true;
        }
        std::ofstream file(output_ / name);
        file << std::setprecision(17) << "VIO_GLOBAL_MAP 1\n";
        file << nodes_.size() << ' ' << problem.points.size() << ' ' << problem.observations.size()
            << ' ' << edges_.size() << '\n';
        for (const auto& camera : problem.cameras) {
            const auto& intrinsics = camera.intrinsics;
            file << intrinsics.fx << ' ' << intrinsics.fy << ' ' << intrinsics.cx << ' '
                << intrinsics.cy << ' ' << intrinsics.baseline_m << '\n';
            PoseSample extrinsic;
            extrinsic.orientation = camera.extrinsics.body_from_camera;
            extrinsic.position = camera.extrinsics.camera_origin_in_body;
            WritePose(file, extrinsic);
            file << '\n';
        }
        for (const auto& node : nodes_) {
            file << node.id << ' ';
            WritePose(file, node.odom);
            file << ' ';
            WritePose(file, node.pose);
            file << ' ' << node.features.size() << '\n';
            for (const auto& feature : node.features) {
                const auto& measurement = feature.measurement;
                file << measurement.id << ' ' << measurement.has_stereo << ' '
                    << measurement.left.transpose() << ' ' << measurement.right.transpose() << ' '
                    << measurement.point_in_left.transpose();
                for (auto byte : feature.descriptor)
                    file << ' ' << static_cast<int>(byte);
                file << '\n';
            }
        }
        for (const auto& point : problem.points)
            file << point.id << ' ' << point.position.transpose() << '\n';
        for (const auto& obs : problem.observations)
            file << obs.state << ' ' << obs.point << ' ' << obs.camera << ' '
                << obs.pixel.transpose() << ' ' << obs.sigma << '\n';
        for (const auto& edge : edges_) {
            file << edge.first << ' ' << edge.second << ' ' << edge.loop << ' '
                << edge.translation_sigma << ' ' << edge.rotation_sigma << ' ';
            WritePose(file, edge.measurement);
            file << '\n';
        }
        file << "END\n";
        file.flush();
        if (!file)
            throw std::runtime_error("global map write failed");
    }

    void Save() {
        GetSnapshot("map.txt", options_.export_landmark_refinement);
        std::ofstream raw(output_ / "keyframes_odom.tum"), optimized(output_ / "keyframes_map.tum");
        for (const auto& node : nodes_) {
            WriteTum(raw, {node.odom});
            WriteTum(optimized, {node.pose});
        }
        raw.flush();
        optimized.flush();
        if (!raw || !optimized)
            throw std::runtime_error("global trajectory write failed");
        std::ofstream summary(output_ / "summary.json");
        summary << std::setprecision(17) << "{\"initialization_gravity_world\":";
        if (initialization_gravity_world_.isZero(0))
            summary << "null";
        else
            summary << '[' << initialization_gravity_world_.x() << ','
                    << initialization_gravity_world_.y() << ',' << initialization_gravity_world_.z()
                    << ']';
        summary << ",\"drain_after_submit\":" << (options_.drain_after_submit ? "true" : "false")
                << ",\"map_budgets\":{\"max_points\":" << options_.max_points
                << ",\"max_observations\":" << options_.max_observations
                << ",\"max_features\":" << options_.max_features << "}"
                << ",\"landmark_refinement\":{\"enabled\":"
                << (options_.export_landmark_refinement ? "true" : "false")
                << ",\"applied\":" << (landmarks_refined_ ? "true" : "false")
                << ",\"points\":" << landmark_refinement_.points
                << ",\"dropped_points\":" << landmark_refinement_.dropped_points
                << ",\"observations\":" << landmark_refinement_.observations
                << ",\"dropped_observations\":" << landmark_refinement_.dropped_observations
                << ",\"initial_median_px\":" << landmark_refinement_.initial_median_px
                << ",\"initial_p95_px\":" << landmark_refinement_.initial_p95_px
                << ",\"final_median_px\":" << landmark_refinement_.final_median_px
                << ",\"final_p95_px\":" << landmark_refinement_.final_p95_px
                << ",\"ms\":" << landmark_refinement_ms_ << "}"
                << ",\"export_pose_refinement\":{\"enabled\":"
                << (options_.export_pose_refinement ? "true" : "false")
                << ",\"applied\":" << (poses_refined_ ? "true" : "false")
                << ",\"iterations\":" << options_.export_pose_iterations
                << ",\"visual_sigma_scale\":" << options_.export_visual_sigma_scale
                << ",\"final_cost\":" << export_pose_cost_ << ",\"ms\":" << export_pose_ms_ << "}"
                << ",\"queue_capacity\":" << options_.queue_capacity
                << ",\"max_keyframes\":" << options_.max_keyframes
                << ",\"candidates\":" << options_.candidates
                << ",\"loop_gates\":{\"keyframe_interval_s\":" << options_.keyframe_interval_s
                << ",\"loop_minimum_s\":" << options_.loop_minimum_s
                << ",\"loop_minimum_path_m\":" << options_.loop_minimum_path_m
                << ",\"max_loop_edges\":" << options_.max_loop_edges
                << ",\"min_inliers\":" << options_.min_inliers
                << ",\"odom_sigma_m\":" << odom_edge_sigma_m_
                << ",\"odom_sigma_rad\":" << odom_edge_sigma_rad_
                << ",\"loop_sigma_m\":" << loop_edge_sigma_m_
                << ",\"loop_sigma_rad\":" << loop_edge_sigma_rad_
                << ",\"loop_sigma_inlier_gain\":" << loop_sigma_inlier_gain_
                << ",\"optimize_stride\":" << options_.optimize_stride << "}"
                << ",\"max_landmarks_distance\":" << options_.max_landmarks_distance
                << ",\"verification_stages\":[";
        for (std::size_t i = 0; i < verification_stages_.size(); ++i)
            summary << (i ? "," : "") << verification_stages_[i];
        summary << "],\"verification_rejections\":{\"stage1_matches_low\":" << stage1_matches_low_
                << ",\"stage2_solve_failed\":" << stage2_solve_failed_
                << ",\"stage2_pnp_low_inliers\":" << stage2_pnp_low_inliers_
                << ",\"stage2_weak_spread\":" << stage2_weak_spread_
                << ",\"stage2_residual\":" << stage2_residual_
                << ",\"guided_attempts\":" << guided_attempts_
                << ",\"guided_recovered\":" << guided_recovered_
                << ",\"gate_rejected\":" << world_gate_rejected_
                << ",\"span_gate_rejected\":" << span_gate_rejected_
                << ",\"vertical_gate_rejected\":" << vertical_gate_rejected_
                << ",\"confirmation_wait\":" << confirmation_wait_
                << "}"
                // Every entry here is measured on the worker thread; the producer never pays
                // for a wider search or a second verification pass.
                << ",\"loop_recall\":{\"min_matches\":" << tuning_.min_matches
                << ",\"entry_matches\":" << tuning_.GetEntryMatchCount(options_.min_inliers)
                << ",\"min_inliers\":" << options_.min_inliers
                << ",\"coarse_radius\":" << tuning_.coarse_pass.coarse_radius
                << ",\"coarse_min_ncc\":" << tuning_.coarse_pass.minimum_ncc
                << ",\"coarse_uniqueness_gap\":" << tuning_.coarse_pass.uniqueness_gap
                << ",\"stop_on_verified\":" << (tuning_.stop_on_verified ? "true" : "false")
                << ",\"guided\":" << (tuning_.guided ? "true" : "false")
                << ",\"guided_min_inliers\":" << tuning_.guided_min_inliers
                << ",\"guided_radius\":" << tuning_.guided_pass.coarse_radius
                << ",\"guided_min_ncc\":" << tuning_.guided_pass.minimum_ncc
                << ",\"guided_uniqueness_gap\":" << tuning_.guided_pass.uniqueness_gap
                << ",\"patch_attempts\":" << patch_attempts_
                << ",\"patch_out_of_image\":" << patch_out_of_image_
                << ",\"patch_low_variance\":" << patch_low_variance_
                << ",\"patch_low_ncc\":" << patch_low_ncc_
                << ",\"patch_ambiguous\":" << patch_ambiguous_ << ",\"inlier_histogram\":[";
        for (std::size_t i = 0; i < inlier_histogram_.size(); ++i)
            summary << (i ? "," : "") << inlier_histogram_[i];
        summary << "]}"
                // The confirmation semantics that actually ran, after the
                // VIO_LOOP_CONFIRM_MISSES override, plus what they did: a run with fewer loops
                // than expected can then tell "the chain was never given a second chance" apart
                // from "the chain was retried and still failed the consistency test".
                << ",\"confirmation_miss_tolerance\":" << options_.confirmation_miss_tolerance
                << ",\"candidates_pruned\":" << candidates_pruned_
                << ",\"confirmation_missed\":" << confirmation_missed_
                << ",\"confirmation_cleared\":"
                << confirmation_cleared_
                // Which solve path actually ran, so a subgraph ablation cannot be confused with
                // a full-graph run: per_loop is what Optimize(on_loop=true) takes, and the final
                // reconcile at Stop is always the full graph.
                << ",\"optimizer\":{\"loop_subgraph_nodes\":"
                << options_.loop_subgraph_nodes
                // The span gate that actually ran, after the VIO_LOOP_MAX_EDGE_M override.
                << ",\"maximum_loop_edge_translation_m\":"
                << options_.maximum_loop_edge_translation_m
                << ",\"bundle_adjustment\":" << (options_.bundle_adjustment ? "true" : "false")
                << ",\"per_loop\":\""
                << (options_.bundle_adjustment
                    ? "bundle_adjustment"
                    : (options_.loop_subgraph_nodes ? "bounded_subgraph" : "full_graph"))
                << "\",\"final_reconcile\":\"full_graph\""
                << ",\"subgraph_solves\":" << subgraph_solves_
                << ",\"subgraph_rejected\":" << subgraph_rejected_
                << "}"
                // Async-backend cost attribution. proposal_ms includes verify_ms (PnP-RANSAC
                // and LM), so pure patch matching is proposal_ms - verify_ms.
                << ",\"worker_breakdown\":{\"descriptor_ms\":" << descriptor_ms_
                << ",\"proposal_ms\":" << proposal_ms_ << ",\"verify_ms\":" << verify_ms_
                << ",\"optimize_ms\":" << optimize_ms_ << ",\"unattributed_ms\":"
                << (backend_ms_ - descriptor_ms_ - proposal_ms_ - optimize_ms_) << "}"
                << ",\"maximum_ratio_matches\":" << maximum_ratio_matches_
                << ",\"maximum_frustum_landmarks\":" << maximum_frustum_landmarks_
                << ",\"span_gate_rejected\":" << span_gate_rejected_
                << ",\"world_gate_rejected\":" << world_gate_rejected_
                << ",\"vertical_gate_rejected\":" << vertical_gate_rejected_
                << ",\"post_solve_rejected\":" << post_solve_rejected_
                << ",\"retained_loop_edges\":"
                << std::count_if(edges_.begin(), edges_.end(),
                    [](const StoredEdge& edge) { return edge.loop; })
                << ",\"switchable_loops\":" << options_.switchable_loops
                << ",\"post_solve_gate\":" << options_.post_solve_gate
                << ",\"vertical_gate\":" << options_.vertical_gate
                << ",\"confirmation_frames\":" << options_.confirmation_frames
                << ",\"confirmation_wait\":" << confirmation_wait_ << ',';
        summary << "\"complete\":true,\"admitted\":" << admitted_ << ",\"dropped\":" << dropped_
                << ",\"queue_peak\":" << queue_peak_ << ",\"retained_keyframes\":" << nodes_.size()
                << ",\"culled\":" << culls_ << ",\"loop_edges_added\":" << loops_
                << ",\"candidate_verifications\":" << proposals_
                << ",\"peak_nodes\":" << peak_nodes_ << ",\"peak_points\":" << peak_points_
                << ",\"peak_observations\":" << peak_observations_
                << ",\"worker_ms\":" << backend_ms_
                << ",\"bundle_adjustment\":" << options_.bundle_adjustment
                << ",\"graph_regularizer\":" << options_.graph_regularizer
                << ",\"float_reduction\":" << options_.float_reduction
                << ",\"cosplace_queries\":0,\"retrieval\":\""
                << "landmark_voxel_frustum_patch_pnp"
                << "\","
                    "\"accuracy_accepted\":false}\n";
        summary.flush();
        if (!summary)
            throw std::runtime_error("global summary write failed");
    }

    void RunWorker() {
        ConfigureBackendAffinity("vio_pgo");
        try {
            while (true) {
                Job job;
                {
                    std::unique_lock<std::mutex> lock(queue_mutex_);
                    ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
                    if (queue_.empty())
                        break;
                    job = std::move(queue_.front());
                    queue_.pop_front();
                    processing_ = true;
                }
                Process(std::move(job));
                PublishState();
                {
                    std::lock_guard<std::mutex> lock(queue_mutex_);
                    processing_ = false;
                }
                ready_.notify_all();
            }
            if (!output_.empty())
                GetSnapshot("map_before_final.txt");
            if (!nodes_.empty()) {
                Optimize();
                RebuildIndex();
                PublishState();
            }
            if (!output_.empty())
                Save();
        } catch (...) {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            error_ = std::current_exception();
            stopping_ = true;
            queue_.clear();
            processing_ = false;
            ready_.notify_all();
        }
    }
};

GlobalBackend::GlobalBackend(const StereoCalibration& raw, const WindowCamera& left,
    const WindowCamera& right, const std::string& output, const GlobalBackendOptions& options)
    : impl_(std::make_unique<Impl>(raw, left, right, output, options)) {}

void GlobalBackend::Drain() {
    auto& backend = *impl_;
    std::unique_lock<std::mutex> lock(backend.queue_mutex_);
    backend.ready_.wait(
        lock, [&] { return backend.error_ || (backend.queue_.empty() && !backend.processing_); });
    if (backend.error_)
        std::rethrow_exception(backend.error_);
}

GlobalBackend::~GlobalBackend() {
    try {
        Stop();
    } catch (...) {
        // Explicit Stop surfaces errors; destruction must always join the worker.
    }
}

bool GlobalBackend::Submit(const OnlineFrame& frame, const PoseSample& pose, const cv::Mat& image,
    const Eigen::Vector3d& gravity_world, const cv::Mat* raw_right) {
    auto& backend = *impl_;
    if (!frame.keyframe)
        return false;
    const auto acquire = [&](std::unique_lock<std::mutex>& lock) {
        if (backend.options_.drain_after_submit) {
            lock.lock();
            return true;
        }
        if (lock.try_lock())
            return true;
        ++backend.dropped_;
        return false;
    };
    std::unique_lock<std::mutex> producer(backend.submit_mutex_, std::defer_lock);
    std::unique_lock<std::mutex> lock(backend.queue_mutex_, std::defer_lock);
    if (!acquire(producer) || !acquire(lock))
        return false;
    if (backend.error_)
        std::rethrow_exception(backend.error_);
    if (backend.stopping_)
        throw std::runtime_error("global backend stopped");
    if (pose.time_ns != frame.time_ns || pose.time_ns < 0 || image.empty() ||
        image.type() != CV_8UC1 || !pose.position.allFinite() ||
        !pose.orientation.coeffs().allFinite() || std::abs(pose.orientation.norm() - 1) > 1e-7)
        throw std::runtime_error("invalid global snapshot");
    if (backend.last_submitted_ >= 0 &&
        (pose.time_ns - backend.last_submitted_) * 1e-9 < backend.options_.keyframe_interval_s)
        return false;
    if (backend.queue_.size() >= backend.options_.queue_capacity) {
        ++backend.dropped_;
        return false;
    }
    // Submit is single-sequence: while preparing this job only the consumer can
    // change queue occupancy, and it can only free space.
    lock.unlock();
    Job job;
    if (!gravity_world.allFinite())
        throw std::runtime_error("nonfinite gravity direction");
    job.gravity_world = gravity_world;
    job.pose = pose;
    if (backend.last_submitted_ >= 0) {
        job.odom_delta = RelativeGlobalPose(backend.last_admitted_pose_, pose);
        job.odom_delta.time_ns = pose.time_ns;
    }
    // Spatial distribution is inherited from the frontend. Uniform index sampling
    // caps ownership and does not change the frontend's own point budget.
    const auto count = std::min(frame.tracks.size(), backend.options_.max_features);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& track = frame.tracks[i * frame.tracks.size() / count];
        if (track.left.allFinite() && track.right.allFinite() &&
            (!track.has_stereo || (track.point_in_left.allFinite() && track.point_in_left.z() > 0)))
            job.tracks.push_back(track);
    }
    // remap writes a fresh current image, independent of the caller's buffer.
    backend.rectifier_.RectifyLeft(image, &job.rectified_left);
    {
        cv::buildPyramid(job.rectified_left, job.query_pyramid, 2);
        std::set<std::uint64_t> seen;
        for (const auto& measurement : job.tracks) {
            if (!measurement.has_stereo || !seen.insert(measurement.id).second)
                continue;
            PatchLandmark landmark{measurement.id, measurement.point_in_left, {}};
            if (BuildGlobalPatchGroup(job.query_pyramid,
                    cv::Point2f(measurement.left.x(), measurement.left.y()), landmark.patches))
                job.patch_landmarks.push_back(std::move(landmark));
        }
    }
    if (backend.options_.retain_localization_snapshot && raw_right) {
        if (raw_right->type() != CV_8UC1 || raw_right->size() != image.size())
            throw std::runtime_error("invalid right image for localization mapping");
        job.raw_right = raw_right->clone();
    }
    if (!acquire(lock))
        return false;
    if (backend.error_)
        std::rethrow_exception(backend.error_);
    if (backend.stopping_)
        throw std::runtime_error("global backend stopped");
    backend.queue_.push_back(std::move(job));
    ++backend.admitted_;
    backend.last_submitted_ = pose.time_ns;
    backend.last_admitted_pose_ = pose;
    backend.queue_peak_ = std::max(backend.queue_peak_, backend.queue_.size());
    lock.unlock();
    // Drain waiters and the worker share this condition variable. notify_one could
    // wake an unrelated waiter instead of the consumer, stranding an admitted job.
    backend.ready_.notify_all();
    if (backend.options_.drain_after_submit)
        Drain();
    return true;
}

PoseSample GlobalBackend::Correct(const PoseSample& pose) {
    auto& backend = *impl_;
    std::lock_guard<std::mutex> lock(backend.correction_mutex_);
    return Compose(backend.correction_, pose);
}

GlobalBackendStats GlobalBackend::GetStats() const {
    auto& backend = *impl_;
    const std::scoped_lock lock(backend.queue_mutex_, backend.correction_mutex_);
    auto stats = backend.completed_;
    stats.admitted = backend.admitted_;
    stats.dropped = backend.dropped_;
    return stats;
}

std::shared_ptr<const GlobalLocalizationMap> GlobalBackend::GetLocalizationSnapshot() const {
    auto& backend = *impl_;
    std::lock_guard<std::mutex> lock(backend.correction_mutex_);
    return backend.localization_snapshot_;
}

std::vector<PoseSample> GlobalBackend::GetTrajectory(std::size_t maximum_poses) const {
    auto& backend = *impl_;
    std::lock_guard<std::mutex> lock(backend.correction_mutex_);
    const auto& poses = backend.completed_trajectory_;
    const auto count = maximum_poses == 0 ? poses.size() : std::min(poses.size(), maximum_poses);
    return {poses.end() - count, poses.end()};
}

void GlobalBackend::Stop() {
    auto& backend = *impl_;
    // Concurrent Stop callers must not race on joinable(), join(), or joined.
    std::lock_guard<std::mutex> stop_lock(backend.stop_mutex_);
    if (!backend.joined_) {
        {
            std::lock_guard<std::mutex> lock(backend.queue_mutex_);
            backend.stopping_ = true;
        }
        backend.ready_.notify_all();
        if (backend.worker_.joinable())
            backend.worker_.join();
        backend.joined_ = true;
    }
    if (backend.error_)
        std::rethrow_exception(backend.error_);
}
}  // namespace vio
