/**
 * @file patch_moments.cpp
 * @brief Compute integer patch moments for normalized correspondence scores.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/patch_moments.h"

#include <limits>
#include <stdexcept>

namespace vio {
void ValidatePatchMoments(const std::uint8_t* source, std::size_t source_stride,
    const std::uint8_t* target, std::size_t target_stride, int width, int height,
    std::size_t candidates, std::int64_t* covariance, std::int64_t* variance) {
    if (width < 1 || width > 31 || height < 1 || height > 31 || candidates > 1000000 ||
        source_stride < static_cast<std::size_t>(width) ||
        (candidates && target_stride < static_cast<std::size_t>(width) + candidates - 1) ||
        source_stride >
            std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(height) ||
        target_stride >
            std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(height) ||
        (candidates && (!source || !target || !covariance || !variance || covariance == variance)))
        throw std::runtime_error("invalid patch moment shape/buffer contract");
}

void PatchMomentsScalar(const std::uint8_t* source, std::size_t source_stride,
    const std::uint8_t* target, std::size_t target_stride, int width, int height,
    std::size_t candidates, std::int64_t* covariance, std::int64_t* variance) {
    ValidatePatchMoments(source, source_stride, target, target_stride, width, height, candidates,
        covariance, variance);
    if (!candidates)
        return;
    std::uint32_t sum_source = 0;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            sum_source += source[y * source_stride + x];
    const std::int64_t count = width * height;
    for (std::size_t i = 0; i < candidates; ++i) {
        std::uint32_t sum = 0, squared = 0, cross = 0;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const std::uint32_t b = target[y * target_stride + i + x];
                sum += b;
                squared += b * b;
                cross += b * source[y * source_stride + x];
            }
        covariance[i] = count * cross - static_cast<std::int64_t>(sum_source) * sum;
        variance[i] = count * squared - static_cast<std::int64_t>(sum) * sum;
    }
}
}  // namespace vio
