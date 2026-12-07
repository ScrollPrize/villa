#pragma once
// The CUDA conjugate-gradient solve of one winding field level
// (geometry/WindingField.cpp states the system; this only solves it).
#include <cstdint>

namespace vc::geometry::winding_field {

constexpr int rowCorners = 8;

// One level's system on host arrays: smooth * Hessian energy on the active
// nodes plus the least-squares rows, each on the 8 corners of a cell
// (node = rowBase + cornerOffset[k]).
struct System {
    int64_t nodes = 0;
    int64_t stride[3] = {0, 0, 0};
    const uint8_t* active = nullptr;
    double smooth = 0;
    int64_t rows = 0;
    const int64_t* rowBase = nullptr;
    const double* rowCoefficient = nullptr;  // rows x rowCorners
    const double* rowWeight = nullptr;
    int64_t cornerOffset[rowCorners] = {};
    const double* diagonal = nullptr;        // of the whole operator, positive on active nodes
    const double* rightHandSide = nullptr;
};

struct SolveResult {
    int iterations = 0;
    double residual = 0;  // relative preconditioned residual at the end
};

// Jacobi-preconditioned conjugate gradients from the start in `x` (zero on
// inactive nodes), which receives the solution. Stops at `tolerance` relative
// to the right-hand side or after `iterations`.
SolveResult solveCuda(const System& system, double* x, int iterations, double tolerance, int device);

}
