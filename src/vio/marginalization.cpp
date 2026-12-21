/**
 * @file marginalization.cpp
 * @brief Condense prior constraints when removing states from the sliding window.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/marginalization.h"

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "vio/foundation.h"
#ifdef VIO_USE_SPACEMIT_QR
// Vendor OpenBLAS exposes the LP64 LAPACK ABI. The public QR routine
// overwrites a column-major matrix with Householder vectors and upper R.
extern "C" void dgeqrf_(
    const int*, const int*, double*, const int*, double*, double*, const int*, int*);
#endif
namespace vio {
namespace {
Eigen::MatrixXd CompressSquareRoot(Eigen::MatrixXd augmented) {
#ifdef VIO_USE_SPACEMIT_QR
    if (augmented.rows() > std::numeric_limits<int>::max() ||
        augmented.cols() > std::numeric_limits<int>::max())
        throw std::runtime_error("vendor QR matrix exceeds LP64 limits");
    const int rows = static_cast<int>(augmented.rows());
    const int columns = static_cast<int>(augmented.cols());
    const int leading_dimension = rows;
    Eigen::VectorXd tau(std::min(rows, columns));
    double query = 0;
    int workspace_size = -1, info = 0;
    dgeqrf_(&rows, &columns, augmented.data(), &leading_dimension, tau.data(), &query,
        &workspace_size, &info);
    if (info != 0 || !std::isfinite(query) || query < 1 || query > std::numeric_limits<int>::max())
        throw std::runtime_error("invalid vendor QR workspace query");
    workspace_size = static_cast<int>(std::ceil(query));
    Eigen::VectorXd workspace(workspace_size);
    dgeqrf_(&rows, &columns, augmented.data(), &leading_dimension, tau.data(), workspace.data(),
        &workspace_size, &info);
    if (info != 0)
        throw std::runtime_error("vendor QR failed");
    return augmented.topRows(std::min(rows, columns)).triangularView<Eigen::Upper>();
#else
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(augmented);
    return qr.matrixQR()
        .topRows(std::min(augmented.rows(), augmented.cols()))
        .template triangularView<Eigen::Upper>();
#endif
}
}  // namespace

QuadraticPrior MarginalizeLeastSquares(const Eigen::MatrixXd& j, const Eigen::VectorXd& r,
    double constant, const std::vector<int>& eliminated) {
    ConfigureNumericalExecution();
    if (j.rows() == 0 || j.cols() == 0 || j.rows() != r.size() || !j.allFinite() ||
        !r.allFinite() || !std::isfinite(constant))
        throw std::runtime_error("invalid square-root marginalization");
    std::vector<bool> remove(j.cols(), false);
    for (int column : eliminated) {
        if (column < 0 || column >= j.cols() || remove[column])
            throw std::runtime_error("invalid eliminated square-root column");
        remove[column] = true;
    }
    QuadraticPrior prior;
    for (int i = 0; i < j.cols(); ++i)
        if (!remove[i])
            prior.retained_columns.push_back(i);
    if (prior.retained_columns.empty())
        throw std::runtime_error("square-root marginalization must retain variables");
    // Independent landmarks remove at most three columns from a wide system.
    // Find only their column space, then apply an implicit orthogonal transform
    // to the remaining columns. A preliminary QR of the whole wide [J r] and
    // an explicit rows-by-rows U carry no additional information here.
    if (!eliminated.empty() && eliminated.size() <= 3 && j.rows() <= j.cols() + 1) {
        Eigen::MatrixXd removed(j.rows(), eliminated.size());
        for (std::size_t i = 0; i < eliminated.size(); ++i) {
            removed.col(i) = j.col(eliminated[i]);
            const double norm = removed.col(i).norm();
            if (norm > 0)
                removed.col(i) /= norm;
        }
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(removed, Eigen::ComputeThinU);
        const auto& singular = svd.singularValues();
        const double cutoff = 32 * std::numeric_limits<double>::epsilon() *
            std::max(removed.rows(), removed.cols()) * std::max(1.0, singular[0]);
        int rank = 0;
        for (int i = 0; i < singular.size(); ++i)
            if (singular[i] > cutoff)
                ++rank;
        Eigen::MatrixXd retained(j.rows(), prior.retained_columns.size() + 1);
        for (std::size_t i = 0; i < prior.retained_columns.size(); ++i)
            retained.col(i) = j.col(prior.retained_columns[i]);
        retained.col(prior.retained_columns.size()) = r;
        if (rank) {
            const Eigen::MatrixXd basis = svd.matrixU().leftCols(rank);
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(basis);
            retained = (qr.householderQ().adjoint() * retained).eval();
        }
        const int rows = j.rows() - rank;
        prior.jacobian = retained.bottomRows(rows).leftCols(prior.retained_columns.size());
        prior.residual = retained.bottomRows(rows).col(prior.retained_columns.size());
        prior.constant = constant;
        if (!prior.jacobian.allFinite() || !prior.residual.allFinite())
            throw std::runtime_error("nonfinite square-root prior");
        return prior;
    }
    // First compress [J r] by orthogonal row transforms. Full U below is then
    // bounded by the number of variables, independent of observation count.
    Eigen::MatrixXd augmented(j.rows(), j.cols() + 1);
    augmented.leftCols(j.cols()) = j;
    augmented.col(j.cols()) = r;
    const int rows = std::min(augmented.rows(), augmented.cols());
    const Eigen::MatrixXd compressed = CompressSquareRoot(std::move(augmented));
    Eigen::MatrixXd retained(rows, prior.retained_columns.size() + 1),
        removed(rows, eliminated.size());
    for (std::size_t i = 0; i < prior.retained_columns.size(); ++i)
        retained.col(i) = compressed.col(prior.retained_columns[i]);
    retained.col(prior.retained_columns.size()) = compressed.col(j.cols());
    for (std::size_t i = 0; i < eliminated.size(); ++i) {
        removed.col(i) = compressed.col(eliminated[i]);
        const double norm = removed.col(i).norm();
        if (norm > 0)
            removed.col(i) /= norm;
    }
    Eigen::MatrixXd projected;
    if (!eliminated.empty()) {
        // Only the eliminated column space is needed. Constructing full U
        // updates a dense rows-by-rows matrix at every SVD rotation, especially
        // costly during the repeated 15-variable bootstrap window retirement.
        // QR of its thin basis supplies the same orthogonal complement without
        // materializing it. Keep the compressed row bound and rank threshold.
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(removed, Eigen::ComputeThinU);
        const auto singular = svd.singularValues();
        const double cutoff = 32 * std::numeric_limits<double>::epsilon() *
            std::max(removed.rows(), removed.cols()) * std::max(1.0, singular[0]);
        int rank = 0;
        for (int i = 0; i < singular.size(); ++i)
            if (singular[i] > cutoff)
                ++rank;
        if (rank) {
            const Eigen::MatrixXd basis = svd.matrixU().leftCols(rank);
            Eigen::HouseholderQR<Eigen::MatrixXd> basis_qr(basis);
            retained = (basis_qr.householderQ().adjoint() * retained).eval();
        }
        projected = retained.bottomRows(rows - rank);
    } else
        projected = retained;
    prior.jacobian = projected.leftCols(prior.retained_columns.size());
    prior.residual = projected.col(prior.retained_columns.size());
    prior.constant = constant;
    if (!prior.jacobian.allFinite() || !prior.residual.allFinite())
        throw std::runtime_error("nonfinite square-root prior");
    return prior;
}

namespace {
struct Spectrum {
    Eigen::VectorXd scaling;
    Eigen::VectorXd values;
    Eigen::MatrixXd vectors;
    double cutoff = 0;
};

Spectrum Decompose(const Eigen::MatrixXd& h, double threshold) {
    Spectrum spectrum;
    spectrum.scaling = h.diagonal().cwiseAbs().cwiseMax(1e-30).cwiseSqrt().cwiseInverse();
    const Eigen::MatrixXd normalized =
        spectrum.scaling.asDiagonal() * h * spectrum.scaling.asDiagonal();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
        0.5 * (normalized + normalized.transpose()));
    if (eigen.info() != Eigen::Success)
        throw std::runtime_error("marginalization eigensolver failed");
    spectrum.values = eigen.eigenvalues();
    spectrum.vectors = eigen.eigenvectors();
    spectrum.cutoff = threshold * std::max(1.0, spectrum.values.cwiseAbs().maxCoeff());
    if (spectrum.values.minCoeff() < -spectrum.cutoff)
        throw std::runtime_error("negative curvature in marginalization");
    return spectrum;
}
}  // namespace

QuadraticPrior MarginalizeQuadratic(const Eigen::MatrixXd& h, const Eigen::VectorXd& g,
    double constant, const std::vector<int>& eliminated, double threshold) {
    ConfigureNumericalExecution();
    const int n = h.rows();
    if (n == 0 || h.cols() != n || g.size() != n || !h.allFinite() || !g.allFinite() ||
        !std::isfinite(constant) || !std::isfinite(threshold) || threshold <= 0 || threshold >= 1 ||
        (h - h.transpose()).norm() > 1e-10 * (1 + h.norm()))
        throw std::runtime_error("invalid marginalization quadratic");
    std::vector<bool> remove(n, false);
    for (int index : eliminated) {
        if (index < 0 || index >= n || remove[index])
            throw std::runtime_error("invalid eliminated column");
        remove[index] = true;
    }
    QuadraticPrior prior;
    for (int i = 0; i < n; ++i)
        if (!remove[i])
            prior.retained_columns.push_back(i);
    const int na = eliminated.size(), nk = prior.retained_columns.size();
    if (nk == 0)
        throw std::runtime_error("marginalization must retain variables");
    Eigen::MatrixXd kk(nk, nk), ak(na, nk), aa(na, na);
    Eigen::VectorXd ga(na), gk(nk);
    for (int i = 0; i < nk; ++i) {
        gk[i] = g[prior.retained_columns[i]];
        for (int j = 0; j < nk; ++j)
            kk(i, j) = h(prior.retained_columns[i], prior.retained_columns[j]);
    }
    for (int i = 0; i < na; ++i) {
        ga[i] = g[eliminated[i]];
        for (int j = 0; j < na; ++j)
            aa(i, j) = h(eliminated[i], eliminated[j]);
        for (int j = 0; j < nk; ++j)
            ak(i, j) = h(eliminated[i], prior.retained_columns[j]);
    }
    if (na) {
        const auto spectrum = Decompose(aa, threshold);
        Eigen::MatrixXd rhs(na, nk + 1);
        rhs.leftCols(nk) = ak;
        rhs.col(nk) = ga;
        const Eigen::MatrixXd projected =
            spectrum.vectors.transpose() * spectrum.scaling.asDiagonal() * rhs;
        Eigen::MatrixXd solved = projected;
        for (int i = 0; i < na; ++i) {
            if (spectrum.values[i] > spectrum.cutoff)
                solved.row(i) /= spectrum.values[i];
            else {
                if (projected.row(i).norm() > 1e-7 * (1 + projected.norm()))
                    throw std::runtime_error("unbounded eliminated nullspace");
                solved.row(i).setZero();
            }
        }
        const Eigen::MatrixXd inverse_rhs =
            spectrum.scaling.asDiagonal() * spectrum.vectors * solved;
        kk -= ak.transpose() * inverse_rhs.leftCols(nk);
        gk -= ak.transpose() * inverse_rhs.col(nk);
        constant -= 0.5 * ga.dot(inverse_rhs.col(nk));
    }
    kk = (0.5 * (kk + kk.transpose())).eval();
    // Tiny cancellation in a null diagonal is removed relative to the original
    // variable scale, before normalization. No positive curvature is added.
    for (int i = 0; i < nk; ++i) {
        const double scale =
            std::max(1e-30, std::abs(h(prior.retained_columns[i], prior.retained_columns[i])));
        if (std::abs(kk(i, i)) < threshold * scale) {
            if (kk.row(i).norm() < threshold * std::max(1e-30, h.norm())) {
                kk.row(i).setZero();
                kk.col(i).setZero();
                if (std::abs(gk[i]) < threshold * std::max(1e-30, g.norm()))
                    gk[i] = 0;
            }
        }
    }
    const auto spectrum = Decompose(kk, threshold);
    const Eigen::VectorXd projected =
        spectrum.vectors.transpose() * spectrum.scaling.asDiagonal() * gk;
    prior.jacobian = Eigen::MatrixXd::Zero(nk, nk);
    prior.residual = Eigen::VectorXd::Zero(nk);
    // A rank cutoff used for inversion is not a proof of exact zero curvature.
    // For retained square roots, preserve a resolvable positive weak direction
    // when its gradient cannot be discarded. No damping/curvature is invented.
    const double resolution = 8 * std::numeric_limits<double>::epsilon() * nk *
        std::max(1.0, spectrum.values.cwiseAbs().maxCoeff());
    for (int i = 0; i < nk; ++i) {
        const bool significant_gradient = std::abs(projected[i]) > 1e-7 * (1 + projected.norm());
        if (spectrum.values[i] > spectrum.cutoff ||
            (significant_gradient && spectrum.values[i] > resolution)) {
            const double root = std::sqrt(spectrum.values[i]);
            prior.jacobian.row(i) = root * spectrum.vectors.col(i).transpose() *
                spectrum.scaling.cwiseInverse().asDiagonal();
            prior.residual[i] = projected[i] / root;
        } else if (std::abs(projected[i]) > 1e-7 * (1 + projected.norm())) {
            std::ostringstream message;
            message.precision(17);
            message << "retained gradient outside curvature range: eigenvalue="
                    << spectrum.values[i] << " cutoff=" << spectrum.cutoff
                    << " projected_gradient=" << projected[i]
                    << " projected_norm=" << projected.norm() << " quadratic_dimension=" << nk;
            throw std::runtime_error(message.str());
        }
    }
    prior.constant = constant - 0.5 * prior.residual.squaredNorm();
    if (!prior.jacobian.allFinite() || !prior.residual.allFinite() ||
        !std::isfinite(prior.constant))
        throw std::runtime_error("nonfinite marginal prior");
    return prior;
}
}  // namespace vio
