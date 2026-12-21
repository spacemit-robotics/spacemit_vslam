/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file global_qr.h
 * @brief In-place column-pivoted QR over bounded column-major arrays.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef GLOBAL_QR_H
#define GLOBAL_QR_H
#include <cstddef>

namespace vio {
// Mutates matrix and rhs. Throws on nonfinite/rank-deficient input.
// Rows >= columns; all arrays belong to one caller. No fixed vector length.
void SolveGlobalQr(
    float* matrix, float* rhs, float* solution, std::size_t rows, std::size_t columns);
void SolveGlobalQr(
    double* matrix, double* rhs, double* solution, std::size_t rows, std::size_t columns);
}  // namespace vio
#endif  // GLOBAL_QR_H
