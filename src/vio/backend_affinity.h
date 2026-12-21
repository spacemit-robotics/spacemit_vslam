/**
 * @file backend_affinity.h
 * @brief Optional CPU placement for VIO backend threads.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef BACKEND_AFFINITY_H
#define BACKEND_AFFINITY_H

namespace vio {
/**
 * @brief Pin the calling backend worker to VIO_BACKEND_CPU on Linux.
 * @param name Non-null worker name of up to 15 bytes for thread diagnostics.
 * @note Call once at thread entry. An unset, empty or unavailable CPU leaves
 *       the inherited affinity unchanged. Configure the environment before startup.
 */
void ConfigureBackendAffinity(const char* name) noexcept;
}  // namespace vio

#endif  // BACKEND_AFFINITY_H
