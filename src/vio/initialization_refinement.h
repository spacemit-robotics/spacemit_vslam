/**
 * @file initialization_refinement.h
 * @brief Refine visual-inertial alignment with robust position and velocity residuals.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef INITIALIZATION_REFINEMENT_H
#define INITIALIZATION_REFINEMENT_H

#include "vio/initialization.h"

namespace vio {
// Columns of alignment are velocities, world gravity, and body-frame accelerometer bias.
InitializationResult RefineAlignment(const Eigen::MatrixXd& alignment, const Eigen::VectorXd& rhs,
    const InitializationOptions& options, InitializationResult seed);
}  // namespace vio
#endif
