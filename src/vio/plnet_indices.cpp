/**
 * @file plnet_indices.cpp
 * @brief Validate PLNet junction indices and remove duplicate line candidates.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cmath>
#include <map>
#include <stdexcept>

#include "vio/plnet.h"

namespace vio {
PlNetIndexBridge BuildPlNetIndexBridge(const std::vector<float>& mask,
    const std::vector<float>& first, const std::vector<float>& second, std::size_t junctions) {
    if (mask.size() != first.size() || mask.size() != second.size() || mask.size() > 1000000 ||
        junctions > 1000)
        throw std::runtime_error("invalid PLNet bridge dimensions");
    std::map<std::pair<int, int>, int> unique;
    for (std::size_t i = 0; i < mask.size(); ++i) {
        if ((mask[i] != 0 && mask[i] != 1) || !std::isfinite(first[i]) ||
            !std::isfinite(second[i]) || first[i] != std::floor(first[i]) ||
            second[i] != std::floor(second[i]) || first[i] < 0 || second[i] < 0 ||
            first[i] >= junctions || second[i] >= junctions || first[i] > second[i])
            throw std::runtime_error("invalid PLNet mask/junction indices");
        if (mask[i] && first[i] != second[i])
            unique[{static_cast<int>(first[i]), static_cast<int>(second[i])}] = 0;
    }
    PlNetIndexBridge result;
    int index = 0;
    for (auto& entry : unique) {
        entry.second = index++;
        result.pairs.push_back(entry.first.first);
        result.pairs.push_back(entry.first.second);
    }
    for (std::size_t i = 0; i < mask.size(); ++i)
        if (mask[i] && first[i] != second[i]) {
            result.keep.push_back(static_cast<float>(i));
            result.inverse.push_back(static_cast<float>(
                unique.at({static_cast<int>(first[i]), static_cast<int>(second[i])})));
        }
    return result;
}
}  // namespace vio
