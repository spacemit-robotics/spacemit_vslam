/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file global_qr.cpp
 * @brief Self-written Householder CPQR with scalar/RVV dot and AXPY kernels.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/global_qr.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#ifdef VIO_GLOBAL_QR_RVV
#include <riscv_vector.h>
#endif
namespace vio {
namespace {
template <typename T>
T Dot(const T* a, const T* b, std::size_t n) {
    T sum = 0;
    for (std::size_t i = 0; i < n; ++i)
        sum += a[i] * b[i];
    return sum;
}

template <typename T>
void Axpy(T alpha, const T* x, T* y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        y[i] += alpha * x[i];
}
#ifdef VIO_GLOBAL_QR_RVV
template <>
float Dot(const float* a, const float* b, std::size_t n) {
    float sum = 0;
    while (n) {
        const auto vl = __riscv_vsetvl_e32m1(n);
        const auto product =
            __riscv_vfmul_vv_f32m1(__riscv_vle32_v_f32m1(a, vl), __riscv_vle32_v_f32m1(b, vl), vl);
        const auto reduced =
            __riscv_vfredosum_vs_f32m1_f32m1(product, __riscv_vfmv_v_f_f32m1(sum, 1), vl);
        sum = __riscv_vfmv_f_s_f32m1_f32(reduced);
        a += vl;
        b += vl;
        n -= vl;
    }
    return sum;
}

template <>
double Dot(const double* a, const double* b, std::size_t n) {
    double sum = 0;
    while (n) {
        const auto vl = __riscv_vsetvl_e64m1(n);
        const auto product =
            __riscv_vfmul_vv_f64m1(__riscv_vle64_v_f64m1(a, vl), __riscv_vle64_v_f64m1(b, vl), vl);
        const auto reduced =
            __riscv_vfredosum_vs_f64m1_f64m1(product, __riscv_vfmv_v_f_f64m1(sum, 1), vl);
        sum = __riscv_vfmv_f_s_f64m1_f64(reduced);
        a += vl;
        b += vl;
        n -= vl;
    }
    return sum;
}

template <>
void Axpy(float alpha, const float* x, float* y, std::size_t n) {
    while (n) {
        const auto vl = __riscv_vsetvl_e32m1(n);
        const auto result = __riscv_vfadd_vv_f32m1(__riscv_vle32_v_f32m1(y, vl),
            __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(x, vl), alpha, vl), vl);
        __riscv_vse32_v_f32m1(y, result, vl);
        x += vl;
        y += vl;
        n -= vl;
    }
}

template <>
void Axpy(double alpha, const double* x, double* y, std::size_t n) {
    while (n) {
        const auto vl = __riscv_vsetvl_e64m1(n);
        const auto result = __riscv_vfadd_vv_f64m1(__riscv_vle64_v_f64m1(y, vl),
            __riscv_vfmul_vf_f64m1(__riscv_vle64_v_f64m1(x, vl), alpha, vl), vl);
        __riscv_vse64_v_f64m1(y, result, vl);
        x += vl;
        y += vl;
        n -= vl;
    }
}
#endif
template <typename T>
void Solve(T* matrix, T* rhs, T* solution, std::size_t rows, std::size_t columns) {
    if (!matrix || !rhs || !solution || rows < columns || columns == 0 || rows > 300000 ||
        columns > 1530)
        throw std::runtime_error("invalid bounded global QR shape");
    std::vector<std::size_t> permutation(columns);
    std::iota(permutation.begin(), permutation.end(), 0);
    std::vector<T> householder(rows), back(columns);
    T largest = 0;
    for (std::size_t k = 0; k < columns; ++k) {
        std::size_t pivot = k;
        T squared = -1;
        for (std::size_t col = k; col < columns; ++col) {
            const T* values = matrix + col * rows + k;
            const T norm = Dot(values, values, rows - k);
            if (!std::isfinite(norm))
                throw std::runtime_error("nonfinite global QR column");
            if (norm > squared) {
                squared = norm;
                pivot = col;
            }
        }
        const T norm = std::sqrt(squared);
        largest = std::max(largest, norm);
        if (norm <= std::numeric_limits<T>::epsilon() * columns * largest || norm == 0)
            throw std::runtime_error("rank-deficient global QR");
        if (pivot != k) {
            for (std::size_t row = 0; row < rows; ++row)
                std::swap(matrix[k * rows + row], matrix[pivot * rows + row]);
            std::swap(permutation[k], permutation[pivot]);
        }
        T* column = matrix + k * rows + k;
        const T diagonal = -std::copysign(norm, column[0]);
        std::copy(column, column + rows - k, householder.begin());
        householder[0] -= diagonal;
        const T beta = T(2) / Dot(householder.data(), householder.data(), rows - k);
        for (std::size_t col = k + 1; col < columns; ++col) {
            T* values = matrix + col * rows + k;
            const T alpha = -beta * Dot(householder.data(), values, rows - k);
            Axpy(alpha, householder.data(), values, rows - k);
        }
        const T alpha = -beta * Dot(householder.data(), rhs + k, rows - k);
        Axpy(alpha, householder.data(), rhs + k, rows - k);
        column[0] = diagonal;
        std::fill(column + 1, column + rows - k, T(0));
    }
    for (std::size_t i = columns; i-- > 0;) {
        T value = rhs[i];
        for (std::size_t j = i + 1; j < columns; ++j)
            value -= matrix[j * rows + i] * back[j];
        back[i] = value / matrix[i * rows + i];
        if (!std::isfinite(back[i]))
            throw std::runtime_error("nonfinite global QR solution");
        solution[permutation[i]] = back[i];
    }
}
}  // namespace

void SolveGlobalQr(float* a, float* b, float* x, std::size_t m, std::size_t n) {
    Solve(a, b, x, m, n);
}

void SolveGlobalQr(double* a, double* b, double* x, std::size_t m, std::size_t n) {
    Solve(a, b, x, m, n);
}
}  // namespace vio
