/**
 * @file global_landmark_voxels.h
 * @brief Index global landmarks in spatial voxels for bounded neighborhood queries.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef GLOBAL_LANDMARK_VOXELS_H
#define GLOBAL_LANDMARK_VOXELS_H

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace vio::detail {
// Indices refer to the retained node array; erasure or graph updates require a rebuild.
class LandmarkVoxels {
public:
    static constexpr double kVoxelSizeM = 0.25;

    struct Entry {
        Eigen::Vector3d world;
        std::size_t source, observation;
    };

    using Key = std::array<std::int32_t, 3>;

    void Clear() {
        buckets_.clear();
    }

    void Insert(const Entry& entry) {
        Key key{};
        for (int i = 0; i < 3; ++i) {
            const auto coordinate = std::floor(entry.world[i] / kVoxelSizeM);
            if (!(coordinate >= std::numeric_limits<std::int32_t>::min() &&
                    coordinate <= std::numeric_limits<std::int32_t>::max()))
                return;
            key[i] = static_cast<std::int32_t>(coordinate);
        }
        buckets_[key].push_back(entry);
    }

    // Plane normals point into the camera frustum, in world coordinates.
    // Cube culling is conservative; the caller checks the projected pixel per entry.
    template <class Visit>
    void Query(const std::array<Eigen::Vector4d, 5>& planes, const Eigen::Vector3d& camera_origin,
        double max_distance_m, Visit visit) const {
        constexpr double kHalfVoxelSizeM = 0.5 * kVoxelSizeM;
        const double max_squared = max_distance_m * max_distance_m;
        std::array<double, 5> extent;
        for (std::size_t i = 0; i < planes.size(); ++i)
            extent[i] = planes[i].head<3>().cwiseAbs().sum() * kHalfVoxelSizeM;
        for (const auto& item : buckets_) {
            const auto& k = item.first;
            const Eigen::Vector3d center = kVoxelSizeM * Eigen::Vector3d(k[0], k[1], k[2]) +
                Eigen::Vector3d::Constant(kHalfVoxelSizeM);
            const auto nearest =
                ((center - camera_origin).array().abs() - kHalfVoxelSizeM).max(0.0);
            if (nearest.matrix().squaredNorm() > max_squared)
                continue;
            bool outside = false;
            for (std::size_t i = 0; i < planes.size(); ++i) {
                const auto& plane = planes[i];
                if (plane.head<3>().dot(center) + plane.w() + extent[i] < -1e-8) {
                    outside = true;
                    break;
                }
            }
            if (!outside)
                for (const auto& entry : item.second)
                    if ((entry.world - camera_origin).squaredNorm() <= max_squared)
                        visit(entry);
        }
    }

private:
    struct Hash {
        std::size_t operator()(const Key& key) const noexcept {
            std::size_t hash = 0;
            for (auto i : key)
                hash = (hash ^ static_cast<std::uint32_t>(i)) * 16777619u;
            return hash;
        }
    };

    std::unordered_map<Key, std::vector<Entry>, Hash> buckets_;
};
}  // namespace vio::detail
#endif  // GLOBAL_LANDMARK_VOXELS_H
