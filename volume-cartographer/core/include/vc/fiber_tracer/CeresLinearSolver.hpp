#pragma once

// The linear solver of a Ceres backend, as the fiber solvers name it. The
// sparse forms factorize the normal equations directly, the Schur forms
// eliminate an automatically chosen independent set of unknowns first, the
// dense forms ignore the sparsity (worth it only for small problems, such as
// a manual scaffold) and Cgnr is conjugate gradients on the normal equations.

#include <stdexcept>
#include <string>

namespace vc::fiber_tracer
{

enum class CeresLinearSolver {
    SparseNormalCholesky,
    SparseSchur,
    IterativeSchur,
    Cgnr,
    DenseNormalCholesky,
    DenseQr,
    DenseSchur
};

inline CeresLinearSolver parseCeresLinearSolver(const std::string& name)
{
    if (name == "sparse_normal_cholesky") return CeresLinearSolver::SparseNormalCholesky;
    if (name == "sparse_schur") return CeresLinearSolver::SparseSchur;
    if (name == "iterative_schur") return CeresLinearSolver::IterativeSchur;
    if (name == "cgnr") return CeresLinearSolver::Cgnr;
    if (name == "dense_normal_cholesky") return CeresLinearSolver::DenseNormalCholesky;
    if (name == "dense_qr") return CeresLinearSolver::DenseQr;
    if (name == "dense_schur") return CeresLinearSolver::DenseSchur;
    throw std::invalid_argument("unknown linear solver: " + name);
}

} // namespace vc::fiber_tracer
