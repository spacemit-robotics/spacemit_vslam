/**
 * @file map_storage_test.cpp
 * @brief Check descriptor selection and retryable publication of map snapshots.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "map_storage.h"
#include "vio/aliked_adapter.h"

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
namespace sl = spacemit_vslam::localization;

const sl::MapCalibration kCalibration{
    {640, 400}, {300, 300, 320, 200, 0.1}, Eigen::Isometry3d::Identity()};

void RequireRejected(const fs::path& destination, const vio::GlobalLocalizationMap& views) {
    try {
        sl::WriteMap(destination, "rejected", kCalibration, views);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("Unexpected map publication");
}

void CheckMapPublication(const fs::path& root) {
    vio::GlobalLocalizationView orb;
    orb.camera_points.assign(vio::kMinMapLandmarks, Eigen::Vector3f(1, 1, 2));
    orb.descriptors.resize(orb.camera_points.size());
    const auto legacy = root / "legacy";
    sl::WriteMap(legacy, "orb", kCalibration, {orb});
    if (!fs::exists(legacy / "map.yaml") || fs::exists(legacy / "map.bin") ||
        sl::IsLearnedArchive(sl::LoadMap(legacy, "orb", kCalibration)))
        throw std::runtime_error("ORB export changed descriptor family");

    // Missing stereo depths in early views must not switch an ALIKED map to ORB.
    auto empty = orb;
    empty.learned_profile = vio::AlikedAdapter::GetProfile();
    const auto path = root / "learned";
    RequireRejected(path, {empty});
    if (fs::exists(path))
        throw std::runtime_error("Empty ALIKED map reserved its destination");

    vio::GlobalLocalizationView learned;
    learned.learned_profile = empty.learned_profile;
    learned.learned_points.assign(vio::kMinMapLandmarks, Eigen::Vector3f(1, 1, 2));
    learned.learned_descriptors.resize(learned.learned_points.size() * 128);
    // The binary writer opens its staging file before checking place embeddings.
    learned.embedding = {1};
    RequireRejected(path, {learned});
    if (fs::exists(path))
        throw std::runtime_error("Failed binary write left a pending map");

    learned.embedding.assign(512, 0.0F);
    learned.embedding.front() = 1.0F;
    sl::WriteMap(path, "aliked", kCalibration, {orb, empty, learned});
    RequireRejected(path, {orb});
    if (fs::exists(path / "map.yaml") || fs::exists(path / ".pending.bin") ||
        !sl::IsLearnedArchive(sl::LoadMap(path, "aliked", kCalibration)))
        throw std::runtime_error("Later learned view was lost or replaced");

    const auto reserved = root / "reserved";
    fs::create_directory(reserved);
    RequireRejected(reserved, {learned});
    if (!fs::is_directory(reserved) || !fs::is_empty(reserved))
        throw std::runtime_error("Existing destination was modified");
}
}  // namespace

int main() {
    try {
        const auto root = fs::temp_directory_path() /
            ("map_storage_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        if (!fs::create_directory(root))
            throw std::runtime_error("Cannot reserve a map test directory");

        struct Cleanup {
            const fs::path& root;

            ~Cleanup() {
                std::error_code ignored;
                fs::remove_all(root, ignored);
            }
        } cleanup{root};

        CheckMapPublication(root);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
