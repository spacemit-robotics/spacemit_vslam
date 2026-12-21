/**
 * @file numerical_runtime.cpp
 * @brief Fix Eigen cache hints before starting numerical workers.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <mutex>

#include "vio/foundation.h"

namespace vio {
NumericalExecutionProfile ConfigureNumericalExecution() {
    static std::once_flag configured;
    std::call_once(configured, [] {
        const NumericalExecutionProfile profile;
        Eigen::setCpuCacheSizes(profile.l1_bytes, profile.l2_bytes, profile.l3_bytes);
    });
    return {static_cast<int>(Eigen::l1CacheSize()), static_cast<int>(Eigen::l2CacheSize()),
        static_cast<int>(Eigen::l3CacheSize())};
}
}  // namespace vio
