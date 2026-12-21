/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file global_map.cpp
 * @brief Strict bounded reader for persisted global geometry and graph snapshots.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <cmath>
#include <deque>
#include <istream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "vio/global_solver.h"

namespace vio {
namespace {
PoseSample ReadPose(std::istream& input) {
    PoseSample pose;
    double x, y, z, w;
    if (!(input >> pose.time_ns >> pose.position.x() >> pose.position.y() >> pose.position.z() >>
            x >> y >> z >> w))
        throw std::runtime_error("truncated global pose");
    pose.orientation = Eigen::Quaterniond(w, x, y, z);
    if (!pose.position.allFinite() || !pose.orientation.coeffs().allFinite() ||
        std::abs(pose.orientation.norm() - 1) > 1e-7)
        throw std::runtime_error("invalid persisted global pose");
    return pose;
}
}  // namespace

GlobalSubgraph SelectGlobalSubgraph(const GlobalProblem& input, std::size_t maximum_nodes) {
    const auto count = input.poses.size();
    if (count == 0 || maximum_nodes < 4 || maximum_nodes > 128)
        throw std::invalid_argument("invalid graph selection budget");
    std::vector<std::vector<std::size_t>> neighbors(count);
    for (const auto& edge : input.edges) {
        if (edge.first >= count || edge.second >= count || edge.first == edge.second)
            throw std::invalid_argument("invalid subgraph edge");
        neighbors[edge.first].push_back(edge.second);
        neighbors[edge.second].push_back(edge.first);
    }
    std::vector<bool> active(count), included(count), queued(count);
    std::deque<std::size_t> frontier;
    auto offer = [&](std::size_t node) {
        if (!queued[node]) {
            queued[node] = true;
            frontier.push_back(node);
        }
    };
    offer(count - 1);
    const auto last_loop = std::find_if(
        input.edges.rbegin(), input.edges.rend(), [](const GlobalEdge& edge) { return edge.loop; });
    if (last_loop != input.edges.rend()) {
        offer(last_loop->first);
        offer(last_loop->second);
    }
    const auto mandatory = frontier.size();
    std::size_t included_count = 0;
    std::size_t visited = 0;
    while (!frontier.empty()) {
        const auto node = frontier.front();
        frontier.pop_front();
        auto expanded = included;
        expanded[node] = true;
        for (auto neighbor : neighbors[node])
            expanded[neighbor] = true;
        const auto needed =
            static_cast<std::size_t>(std::count(expanded.begin(), expanded.end(), true));
        if (needed <= maximum_nodes) {
            active[node] = true;
            included.swap(expanded);
            included_count = needed;
            for (auto neighbor : neighbors[node])
                offer(neighbor);
        } else if (visited < mandatory) {
            return {};
        }
        ++visited;
    }
    if (!included_count)
        return {};
    GlobalSubgraph result;
    auto& problem = result.problem;
    std::vector<std::size_t> index(count, std::numeric_limits<std::size_t>::max());
    for (std::size_t node = 0; node < count; ++node)
        if (included[node]) {
            index[node] = problem.poses.size();
            result.original_indices.push_back(node);
            problem.poses.push_back(input.poses[node]);
            problem.fixed_poses.push_back(!active[node] || node == 0);
        }
    for (auto edge : input.edges)
        if (included[edge.first] && included[edge.second] &&
            (active[edge.first] || active[edge.second])) {
            edge.first = index[edge.first];
            edge.second = index[edge.second];
            problem.edges.push_back(edge);
        }
    if (std::find(problem.fixed_poses.begin(), problem.fixed_poses.end(), true) ==
        problem.fixed_poses.end())
        return {};
    return result;
}

GlobalProblem ReadGlobalMap(std::istream& input) {
    GlobalProblem problem;
    std::string marker;
    int version;
    std::size_t nodes, points, observations, edges;
    if (!(input >> marker >> version >> nodes >> points >> observations >> edges) ||
        marker != "VIO_GLOBAL_MAP" || version != 1 || nodes > 128 || points > 8192 ||
        observations > 131072 || edges > 4096)
        throw std::runtime_error("invalid global map header/budgets");
    for (int i = 0; i < 2; ++i) {
        WindowCamera camera;
        auto& intrinsics = camera.intrinsics;
        if (!(input >> intrinsics.fx >> intrinsics.fy >> intrinsics.cx >> intrinsics.cy >>
                intrinsics.baseline_m) ||
            !std::isfinite(intrinsics.fx + intrinsics.fy + intrinsics.cx + intrinsics.cy +
                intrinsics.baseline_m) ||
            intrinsics.fx <= 0 || intrinsics.fy <= 0 || intrinsics.baseline_m <= 0)
            throw std::runtime_error("invalid map calibration");
        const auto extrinsic = ReadPose(input);
        camera.extrinsics.body_from_camera = extrinsic.orientation;
        camera.extrinsics.camera_origin_in_body = extrinsic.position;
        problem.cameras.push_back(camera);
    }
    std::map<std::uint64_t, std::size_t> indices;
    TimeNs previous = -1;
    for (std::size_t i = 0; i < nodes; ++i) {
        std::uint64_t id;
        if (!(input >> id) || indices.count(id))
            throw std::runtime_error("invalid map node identifier");
        indices[id] = i;
        const auto odom = ReadPose(input);
        const auto pose = ReadPose(input);
        if (pose.time_ns != odom.time_ns || pose.time_ns <= previous)
            throw std::runtime_error("unordered global keyframes");
        previous = pose.time_ns;
        problem.poses.push_back(pose);
        std::size_t features;
        if (!(input >> features) || features > 576)
            throw std::runtime_error("invalid feature count");
        for (std::size_t f = 0; f < features; ++f) {
            std::uint64_t track;
            int stereo;
            if (!(input >> track >> stereo) || (stereo != 0 && stereo != 1))
                throw std::runtime_error("invalid map feature");
            for (int k = 0; k < 7; ++k) {
                double value;
                if (!(input >> value) || !std::isfinite(value))
                    throw std::runtime_error("invalid map feature coordinate");
            }
            for (int k = 0; k < 32; ++k) {
                int byte;
                if (!(input >> byte) || byte < 0 || byte > 255)
                    throw std::runtime_error("invalid map descriptor");
            }
        }
    }
    std::set<std::uint64_t> point_ids;
    for (std::size_t i = 0; i < points; ++i) {
        GlobalPoint point;
        if (!(input >> point.id >> point.position.x() >> point.position.y() >>
                point.position.z()) ||
            !point.position.allFinite() || !point_ids.insert(point.id).second)
            throw std::runtime_error("invalid persisted landmark");
        problem.points.push_back(point);
    }
    for (std::size_t i = 0; i < observations; ++i) {
        WindowObservation obs;
        if (!(input >> obs.state >> obs.point >> obs.camera >> obs.pixel.x() >> obs.pixel.y() >>
                obs.sigma) ||
            obs.state >= nodes || obs.point >= points || obs.camera >= 2 ||
            !obs.pixel.allFinite() || !std::isfinite(obs.sigma) || obs.sigma <= 0)
            throw std::runtime_error("invalid persisted observation");
        problem.observations.push_back(obs);
    }
    for (std::size_t i = 0; i < edges; ++i) {
        std::uint64_t first_id, second_id;
        int loop;
        GlobalEdge edge;
        if (!(input >> first_id >> second_id >> loop >> edge.translation_sigma >>
                edge.rotation_sigma) ||
            !indices.count(first_id) || !indices.count(second_id) || first_id == second_id ||
            (loop != 0 && loop != 1) ||
            !std::isfinite(edge.translation_sigma + edge.rotation_sigma) ||
            edge.translation_sigma <= 0 || edge.rotation_sigma <= 0)
            throw std::runtime_error("invalid persisted edge");
        edge.first = indices.at(first_id);
        edge.second = indices.at(second_id);
        edge.loop = loop;
        edge.first_from_second = ReadPose(input);
        problem.edges.push_back(edge);
    }
    if (!(input >> marker) || marker != "END")
        throw std::runtime_error("missing global map end marker");
    input >> std::ws;
    if (!input.eof())
        throw std::runtime_error("trailing global map data");
    return problem;
}
}  // namespace vio
