/**
 * @file marginalization.h
 * @brief Condense prior constraints when removing states from the sliding window.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef MARGINALIZATION_H
#define MARGINALIZATION_H
#include <Eigen/Core>
#include <vector>

namespace vio {
struct QuadraticPrior {
    // 0.5 * ||jacobian*x + residual||^2 + constant.
    Eigen::MatrixXd jacobian;
    Eigen::VectorXd residual;
    double constant = 0.0;
    std::vector<int> retained_columns;
};

// Input objective: 0.5*x'Hx + g'x + constant. No LM damping is allowed here.
// Reject negative curvature or a gradient/cross block outside eliminated range.
QuadraticPrior MarginalizeQuadratic(const Eigen::MatrixXd& hessian, const Eigen::VectorXd& gradient,
    double constant, const std::vector<int>& eliminated_columns, double relative_threshold = 1e-10);
// Work directly with 0.5*||J*x+r||^2+constant, avoiding normal-equation
// Schur cancellation. Orthogonal elimination preserves bounded residuals.
QuadraticPrior MarginalizeLeastSquares(const Eigen::MatrixXd& jacobian,
    const Eigen::VectorXd& residual, double constant, const std::vector<int>& eliminated_columns);
}  // namespace vio

#endif  // MARGINALIZATION_H
