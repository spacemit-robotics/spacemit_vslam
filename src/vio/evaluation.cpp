/**
 * @file evaluation.cpp
 * @brief Associate, align and compare timestamped trajectories.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "vio/foundation.h"

namespace vio {
namespace {
void ValidateTrajectory(const std::vector<PoseSample>& poses) {
    TimeNs previous = -1;
    for (const auto& sample : poses) {
        if (sample.time_ns <= previous || !sample.position.allFinite() ||
            !sample.orientation.coeffs().allFinite() ||
            std::abs(sample.orientation.norm() - 1.0) > 1e-10)
            throw std::runtime_error("invalid, nonunit, or unordered trajectory");
        previous = sample.time_ns;
    }
}

TimeNs Distance(TimeNs first_ns, TimeNs second_ns) {
    return first_ns >= second_ns ? first_ns - second_ns : second_ns - first_ns;
}
}  // namespace

std::vector<PosePair> Associate(const std::vector<PoseSample>& reference,
    const std::vector<PoseSample>& estimate, TimeNs tolerance_ns) {
    if (tolerance_ns < 0)
        throw std::runtime_error("negative association tolerance");
    ValidateTrajectory(reference);
    ValidateTrajectory(estimate);
    std::vector<PosePair> pairs;
    std::size_t next = 0;
    for (const auto& estimated_pose : estimate) {
        if (next == reference.size())
            break;
        const auto first = reference.begin() + static_cast<std::ptrdiff_t>(next);
        const auto it = std::lower_bound(first, reference.end(), estimated_pose.time_ns,
            [](const PoseSample& sample, TimeNs time) { return sample.time_ns < time; });
        std::size_t best = it == reference.end() ? reference.size() - 1
                                                : static_cast<std::size_t>(it - reference.begin());
        if (it != first) {
            const auto before = static_cast<std::size_t>(it - reference.begin() - 1);
            if (Distance(reference[before].time_ns, estimated_pose.time_ns) <=
                Distance(reference[best].time_ns, estimated_pose.time_ns))
                best = before;
        }
        if (Distance(reference[best].time_ns, estimated_pose.time_ns) <= tolerance_ns) {
            pairs.push_back({reference[best], estimated_pose});
            next = best + 1;
        }
    }
    return pairs;
}

Alignment Align(const std::vector<PosePair>& pairs, bool estimate_scale) {
    if (pairs.size() < 3)
        throw std::runtime_error("at least three matched poses required");
    Eigen::Vector3d ref_mean = Eigen::Vector3d::Zero(), est_mean = ref_mean;
    for (const auto& pair : pairs) {
        if (!pair.reference.position.allFinite() || !pair.estimate.position.allFinite())
            throw std::runtime_error("nonfinite alignment positions");
        ref_mean += pair.reference.position;
        est_mean += pair.estimate.position;
    }
    const double count = static_cast<double>(pairs.size());
    ref_mean /= count;
    est_mean /= count;
    Eigen::Matrix3d cross = Eigen::Matrix3d::Zero();
    double variance = 0.0;
    for (const auto& pair : pairs) {
        const Eigen::Vector3d x = pair.estimate.position - est_mean;
        const Eigen::Vector3d y = pair.reference.position - ref_mean;
        cross += y * x.transpose() / count;
        variance += x.squaredNorm() / count;
    }
    if (!cross.allFinite() || !std::isfinite(variance))
        throw std::runtime_error("alignment overflow");
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(cross, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const auto singular = svd.singularValues();
    if (variance <= 0 || singular[0] <= 0 || singular[1] <= singular[0] * 1e-10)
        throw std::runtime_error("alignment degenerate: coincident or collinear trajectory");
    Eigen::Vector3d signs(
        1.0, 1.0, (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? -1.0 : 1.0);
    Alignment result;
    result.rotation = svd.matrixU() * signs.asDiagonal() * svd.matrixV().transpose();
    if (estimate_scale)
        result.scale = singular.dot(signs) / variance;
    result.translation = ref_mean - result.scale * result.rotation * est_mean;
    if (!std::isfinite(result.scale) || result.scale <= 0 || !result.translation.allFinite())
        throw std::runtime_error("invalid alignment scale/translation");
    return result;
}

Evaluation Evaluate(const std::vector<PoseSample>& reference,
    const std::vector<PoseSample>& estimate, TimeNs tolerance_ns, bool estimate_scale) {
    const auto pairs = Associate(reference, estimate, tolerance_ns);
    Evaluation result;
    result.reference_count = reference.size();
    result.estimate_count = estimate.size();
    result.matched_count = pairs.size();
    result.alignment = Align(pairs, estimate_scale);
    const auto& alignment = result.alignment;
    double ate_squared = 0, translation_squared = 0, rotation_squared = 0;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto& pair = pairs[i];
        const Eigen::Vector3d aligned =
            alignment.scale * alignment.rotation * pair.estimate.position + alignment.translation;
        ate_squared += (aligned - pair.reference.position).squaredNorm();
        if (i == 0)
            continue;
        const auto& before = pairs[i - 1];
        const auto ref_rotation = before.reference.orientation.toRotationMatrix();
        const auto est_rotation = before.estimate.orientation.toRotationMatrix();
        const Eigen::Vector3d ref_delta =
            ref_rotation.transpose() * (pair.reference.position - before.reference.position);
        const Eigen::Vector3d est_delta = alignment.scale * est_rotation.transpose() *
            (pair.estimate.position - before.estimate.position);
        translation_squared += (ref_delta - est_delta).squaredNorm();
        const Eigen::Matrix3d ref_relative =
            ref_rotation.transpose() * pair.reference.orientation.toRotationMatrix();
        const Eigen::Matrix3d est_relative =
            est_rotation.transpose() * pair.estimate.orientation.toRotationMatrix();
        const double angle = Eigen::AngleAxisd(ref_relative.transpose() * est_relative).angle();
        rotation_squared += angle * angle;
        result.reference_path_m += (pair.reference.position - before.reference.position).norm();
    }
    result.ate_rmse_m = std::sqrt(ate_squared / pairs.size());
    result.adjacent_rpe_translation_rmse_m = std::sqrt(translation_squared / (pairs.size() - 1));
    result.adjacent_rpe_rotation_rmse_rad = std::sqrt(rotation_squared / (pairs.size() - 1));
    if (!std::isfinite(result.ate_rmse_m) ||
        !std::isfinite(result.adjacent_rpe_translation_rmse_m) ||
        !std::isfinite(result.adjacent_rpe_rotation_rmse_rad) ||
        !std::isfinite(result.reference_path_m))
        throw std::runtime_error("evaluation overflow");
    return result;
}
}  // namespace vio
