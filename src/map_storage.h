/**
 * @file map_storage.h
 * @brief Persist calibrated keyframe views and search descriptors for relocalization.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef MAP_STORAGE_H
#define MAP_STORAGE_H

#include "spacemit_vslam.h"
#include "vio/global_backend.h"
#include "vio/stereo.h"

#include <opencv2/core.hpp>

#include <chrono>
#include <filesystem>  // NOLINT(build/c++17): This target requires C++17.
#include <optional>
#include <string>

namespace spacemit_vslam::localization {

struct MapCalibration {
    cv::Size image_size;
    vio::StereoIntrinsics intrinsics;
    Eigen::Isometry3d rig_from_camera;
};

void WriteMap(const std::filesystem::path& destination, const std::string& revision,
    const MapCalibration& calibration, const vio::GlobalLocalizationMap& views);

struct SearchOutcome {
    // Present only when one view reached a verified pose.
    std::optional<Eigen::Isometry3d> pose;
    // Empty on success; otherwise why the search stopped. Timeout, descriptor
    // shortage, profile rejection and pose conflict stay distinguishable.
    std::string error;
};
// Parsed map artifact: expensive once, cheap to re-query. A session keeps one alive
// so repeated relocalization does not pay the artifact parse again.
class MapArchive;
// Identity of one on-disk artifact; a changed key means the archive is stale.
std::string MapArchiveKey(const std::filesystem::path& source, const std::string& revision);
// True when the saved map stores learned descriptors, so a query must supply features
// in the same profile instead of deriving its own hand-crafted ones.
bool IsLearnedArchive(const std::shared_ptr<const MapArchive>& archive);
std::shared_ptr<const MapArchive> LoadMap(const std::filesystem::path& source,
    const std::string& revision, const MapCalibration& calibration);
SearchOutcome SearchArchive(const std::shared_ptr<const MapArchive>& archive,
    const cv::Mat& rectified, const LocalFeatureSet& features, const MapCalibration& calibration,
    const std::optional<Eigen::Isometry3d>& prior, const Eigen::Vector3d& half_extent,
    std::chrono::steady_clock::time_point deadline, const std::vector<char>* allowed = nullptr);

// Coarse place shortlist. Returns one flag per view (true = keep), or an empty vector
// when the archive has no usable embeddings and the caller must scan everything.
std::vector<char> ShortlistByEmbedding(const std::shared_ptr<const MapArchive>& archive,
    const std::vector<float>& query_embedding, std::size_t top_k);

SearchOutcome SearchMap(const std::filesystem::path& source, const std::string& revision,
    const MapCalibration& calibration, const cv::Mat& rectified, const LocalFeatureSet& features,
    const std::optional<Eigen::Isometry3d>& prior, const Eigen::Vector3d& half_extent,
    std::chrono::steady_clock::time_point deadline);

}  // namespace spacemit_vslam::localization
#endif
