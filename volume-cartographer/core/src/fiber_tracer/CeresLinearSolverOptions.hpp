#pragma once

#include "vc/fiber_tracer/CeresLinearSolver.hpp"

#include <ceres/ceres.h>

namespace vc::fiber_tracer
{

// States the chosen linear solver in Ceres' own options. A Schur form needs
// an independent set of unknowns to eliminate; with no ordering given Ceres
// computes one from the problem itself.
inline void setCeresLinearSolver(const CeresLinearSolver solver, ceres::Solver::Options& options)
{
    switch (solver) {
        case CeresLinearSolver::SparseSchur:
            options.linear_solver_type = ceres::SPARSE_SCHUR;
            break;
        case CeresLinearSolver::IterativeSchur:
            options.linear_solver_type = ceres::ITERATIVE_SCHUR;
            options.preconditioner_type = ceres::SCHUR_JACOBI;
            break;
        case CeresLinearSolver::Cgnr:
            options.linear_solver_type = ceres::CGNR;
            options.preconditioner_type = ceres::JACOBI;
            break;
        case CeresLinearSolver::DenseNormalCholesky:
            options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
            break;
        case CeresLinearSolver::DenseQr:
            options.linear_solver_type = ceres::DENSE_QR;
            break;
        case CeresLinearSolver::DenseSchur:
            options.linear_solver_type = ceres::DENSE_SCHUR;
            break;
        case CeresLinearSolver::SparseNormalCholesky:
        default:
            options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
            break;
    }
    options.sparse_linear_algebra_library_type =
        ceres::IsSparseLinearAlgebraLibraryTypeAvailable(ceres::SUITE_SPARSE) ? ceres::SUITE_SPARSE : ceres::EIGEN_SPARSE;
}

} // namespace vc::fiber_tracer
