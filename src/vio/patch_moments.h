/**
 * @file patch_moments.h
 * @brief Compute integer patch moments for normalized correspondence scores.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef PATCH_MOMENTS_H
#define PATCH_MOMENTS_H
#include <cstddef>
#include <cstdint>

namespace vio {
// Unnormalized integer NCC terms; output arrays have `candidates` elements.
// All rows must contain at least width+candidates-1 accessible target bytes.
void PatchMomentsScalar(const std::uint8_t* source, std::size_t source_stride,
    const std::uint8_t* target, std::size_t target_stride, int width, int height,
    std::size_t candidates, std::int64_t* covariance, std::int64_t* target_variance);
void PatchMomentsRvv(const std::uint8_t* source, std::size_t source_stride,
    const std::uint8_t* target, std::size_t target_stride, int width, int height,
    std::size_t candidates, std::int64_t* covariance, std::int64_t* target_variance);
// Shared shape guard; not a proof of externally allocated buffer lengths.
void ValidatePatchMoments(const std::uint8_t* source, std::size_t source_stride,
    const std::uint8_t* target, std::size_t target_stride, int width, int height,
    std::size_t candidates, std::int64_t* covariance, std::int64_t* target_variance);
}  // namespace vio

#endif  // PATCH_MOMENTS_H
