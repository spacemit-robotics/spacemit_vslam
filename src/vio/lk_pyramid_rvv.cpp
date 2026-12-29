/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file lk_pyramid_rvv.cpp
 * @brief VIO pyramidal LK window kernels, RISC-V vector implementation.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Each kernel computes exactly the integer products the scalar version does
 * (same fixed-point weights, same descale, same sums); only the summation order
 * differs, and integer addition is associative, so the results are identical.
 */
#include <riscv_vector.h>

#include "vio/lk_pyramid.h"

namespace vio {
namespace {
constexpr int kWBits = 14;
constexpr int kWBits1 = 14;

// Zero-extended 8-bit window row sample at byte offset `offset`.
inline vuint32m1_t LoadPixel(const std::uint8_t* base, std::ptrdiff_t offset, std::size_t vl) {
    const auto bytes = __riscv_vle8_v_u8mf4(base + offset, vl);
    return __riscv_vzext_vf4_u32m1(bytes, vl);
}

// Signed 16-bit derivative lane (every other short, byte stride 4) widened to 32 bits.
inline vint32m1_t LoadDerivative(const short* base, std::ptrdiff_t offset, std::size_t vl) {
    const auto values = __riscv_vlse16_v_i16mf2(base + offset, 4, vl);
    return __riscv_vsext_vf2_i32m1(values, vl);
}

// Bilinear interpolation of the four neighbouring pixels, descaled like the scalar kernel.
inline vint32m1_t InterpolatePixel(
    const std::uint8_t* row, int step, int iw00, int iw01, int iw10, int iw11, std::size_t vl) {
    auto acc = __riscv_vmul_vx_u32m1(LoadPixel(row, 0, vl), iw00, vl);
    acc = __riscv_vmacc_vx_u32m1(acc, iw01, LoadPixel(row, 1, vl), vl);
    acc = __riscv_vmacc_vx_u32m1(acc, iw10, LoadPixel(row, step, vl), vl);
    acc = __riscv_vmacc_vx_u32m1(acc, iw11, LoadPixel(row, step + 1, vl), vl);
    const auto rounded = __riscv_vadd_vx_u32m1(acc, 1u << (kWBits1 - 5 - 1), vl);
    const auto shifted = __riscv_vsrl_vx_u32m1(rounded, kWBits1 - 5, vl);
    return __riscv_vreinterpret_v_u32m1_i32m1(shifted);
}

// The interpolated Scharr gradient pair of a window chunk, rounded to shorts.
inline void InterpolateGradient(const short* drow, int derivative_step, int x, int iw00, int iw01,
    int iw10, int iw11, std::size_t vl, vint32m1_t* ix, vint32m1_t* iy) {
    auto gx = __riscv_vmul_vx_i32m1(LoadDerivative(drow, 2 * x, vl), iw00, vl);
    gx = __riscv_vmacc_vx_i32m1(gx, iw01, LoadDerivative(drow, 2 * x + 2, vl), vl);
    gx = __riscv_vmacc_vx_i32m1(gx, iw10, LoadDerivative(drow, 2 * x + derivative_step, vl), vl);
    gx =
        __riscv_vmacc_vx_i32m1(gx, iw11, LoadDerivative(drow, 2 * x + derivative_step + 2, vl), vl);
    auto gy = __riscv_vmul_vx_i32m1(LoadDerivative(drow, 2 * x + 1, vl), iw00, vl);
    gy = __riscv_vmacc_vx_i32m1(gy, iw01, LoadDerivative(drow, 2 * x + 3, vl), vl);
    gy =
        __riscv_vmacc_vx_i32m1(gy, iw10, LoadDerivative(drow, 2 * x + derivative_step + 1, vl), vl);
    gy =
        __riscv_vmacc_vx_i32m1(gy, iw11, LoadDerivative(drow, 2 * x + derivative_step + 3, vl), vl);
    *ix = __riscv_vsra_vx_i32m1(__riscv_vadd_vx_i32m1(gx, 1 << (kWBits - 1), vl), kWBits, vl);
    *iy = __riscv_vsra_vx_i32m1(__riscv_vadd_vx_i32m1(gy, 1 << (kWBits - 1), vl), kWBits, vl);
}

// Mask selecting the first `vl` lanes of a full-width vector.
inline vbool32_t ActiveMask(std::size_t vl, std::size_t vlmax) {
    const auto index = __riscv_vid_v_u32m1(vlmax);
    return __riscv_vmsltu_vx_u32m1_b32(index, static_cast<std::uint32_t>(vl), vlmax);
}

// Accumulate `values` into the lanes of `accumulator` that ran, preserving the
// tail lanes of the last (partial) chunk.
inline void Accumulate(
    vint32m1_t* accumulator, vint32m1_t values, std::size_t vl, std::size_t vlmax) {
    *accumulator = __riscv_vadd_vv_i32m1_mu(
        ActiveMask(vl, vlmax), *accumulator, *accumulator, values, vlmax);
}

inline std::int64_t ReduceSigned(vint32m1_t values, std::size_t vlmax) {
    const auto wide = __riscv_vsext_vf2_i64m2(values, vlmax);
    const auto zero = __riscv_vmv_v_x_i64m1(0, vlmax);
    const auto sum = __riscv_vredsum_vs_i64m2_i64m1(wide, zero, vlmax);
    return __riscv_vmv_x_s_i64m1_i64(sum);
}
}  // namespace

void LkWindowPrepareRvv(const std::uint8_t* image, int image_step, const short* derivative,
    int derivative_step, int px, int py, int win, int iw00, int iw01, int iw10, int iw11,
    short* window, short* window_derivative, float* a11, float* a12, float* a22) {
    const std::size_t vlmax = __riscv_vsetvlmax_e32m1();
    auto iA11 = __riscv_vmv_v_x_i32m1(0, vlmax);
    auto iA12 = iA11;
    auto iA22 = iA11;
    for (int y = 0; y < win; ++y) {
        const std::uint8_t* row = image + static_cast<std::ptrdiff_t>(py + y) * image_step + px;
        const short* drow =
            derivative + static_cast<std::ptrdiff_t>(py + y) * derivative_step + px * 2;
        short* out_row = window + y * win;
        short* out_deriv = window_derivative + y * win * 2;
        for (int x = 0; x < win;) {
            const std::size_t vl = __riscv_vsetvl_e32m1(static_cast<std::size_t>(win - x));
            const auto ival = InterpolatePixel(row + x, image_step, iw00, iw01, iw10, iw11, vl);
            __riscv_vse16_v_i16mf2(out_row + x, __riscv_vncvt_x_x_w_i16mf2(ival, vl), vl);
            vint32m1_t ix, iy;
            InterpolateGradient(drow, derivative_step, x, iw00, iw01, iw10, iw11, vl, &ix, &iy);
            __riscv_vsse16_v_i16mf2(out_deriv + 2 * x, 4, __riscv_vncvt_x_x_w_i16mf2(ix, vl), vl);
            __riscv_vsse16_v_i16mf2(
                out_deriv + 2 * x + 1, 4, __riscv_vncvt_x_x_w_i16mf2(iy, vl), vl);
            Accumulate(&iA11, __riscv_vmul_vv_i32m1(ix, ix, vl), vl, vlmax);
            Accumulate(&iA12, __riscv_vmul_vv_i32m1(ix, iy, vl), vl, vlmax);
            Accumulate(&iA22, __riscv_vmul_vv_i32m1(iy, iy, vl), vl, vlmax);
            x += static_cast<int>(vl);
        }
    }
    *a11 = static_cast<float>(ReduceSigned(iA11, vlmax));
    *a12 = static_cast<float>(ReduceSigned(iA12, vlmax));
    *a22 = static_cast<float>(ReduceSigned(iA22, vlmax));
}

void LkWindowAccumulateRvv(const std::uint8_t* image, int image_step, int px, int py, int win,
    int iw00, int iw01, int iw10, int iw11, const short* window, const short* window_derivative,
    float* b1, float* b2) {
    const std::size_t vlmax = __riscv_vsetvlmax_e32m1();
    auto ib1 = __riscv_vmv_v_x_i32m1(0, vlmax);
    auto ib2 = ib1;
    for (int y = 0; y < win; ++y) {
        const std::uint8_t* row = image + static_cast<std::ptrdiff_t>(py + y) * image_step + px;
        const short* irow = window + y * win;
        const short* drow = window_derivative + y * win * 2;
        for (int x = 0; x < win;) {
            const std::size_t vl = __riscv_vsetvl_e32m1(static_cast<std::size_t>(win - x));
            const auto value = InterpolatePixel(row + x, image_step, iw00, iw01, iw10, iw11, vl);
            const auto stored = __riscv_vsext_vf2_i32m1(__riscv_vle16_v_i16mf2(irow + x, vl), vl);
            const auto diff = __riscv_vsub_vv_i32m1(value, stored, vl);
            Accumulate(
                &ib1, __riscv_vmul_vv_i32m1(diff, LoadDerivative(drow, 2 * x, vl), vl), vl, vlmax);
            Accumulate(&ib2, __riscv_vmul_vv_i32m1(diff, LoadDerivative(drow, 2 * x + 1, vl), vl),
                vl, vlmax);
            x += static_cast<int>(vl);
        }
    }
    *b1 = static_cast<float>(ReduceSigned(ib1, vlmax));
    *b2 = static_cast<float>(ReduceSigned(ib2, vlmax));
}

void LkWindowErrorRvv(const std::uint8_t* image, int image_step, int px, int py, int win, int iw00,
    int iw01, int iw10, int iw11, const short* window, float* error) {
    const std::size_t vlmax = __riscv_vsetvlmax_e32m1();
    auto total = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int y = 0; y < win; ++y) {
        const std::uint8_t* row = image + static_cast<std::ptrdiff_t>(py + y) * image_step + px;
        const short* irow = window + y * win;
        for (int x = 0; x < win;) {
            const std::size_t vl = __riscv_vsetvl_e32m1(static_cast<std::size_t>(win - x));
            const auto value = InterpolatePixel(row + x, image_step, iw00, iw01, iw10, iw11, vl);
            const auto stored = __riscv_vsext_vf2_i32m1(__riscv_vle16_v_i16mf2(irow + x, vl), vl);
            const auto diff = __riscv_vsub_vv_i32m1(value, stored, vl);
            Accumulate(
                &total, __riscv_vmax_vv_i32m1(diff, __riscv_vneg_v_i32m1(diff, vl), vl), vl, vlmax);
            x += static_cast<int>(vl);
        }
    }
    *error = static_cast<float>(ReduceSigned(total, vlmax));
}
}  // namespace vio
