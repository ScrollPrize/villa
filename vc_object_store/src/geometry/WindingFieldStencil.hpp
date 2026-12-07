#pragma once
// The Hessian-energy stencils of the winding field (geometry/WindingField.hpp),
// shared by the CPU and the CUDA solve. Nodes are indexed with strides sx, sy,
// sz; every active node has two inactive-or-active nodes on each side inside
// the array, so no stencil here leaves it.
#include <cstdint>

#ifdef __CUDACC__
#define VC_WINDING_FIELD_FN __host__ __device__ inline
#else
#define VC_WINDING_FIELD_FN inline
#endif

namespace vc::geometry::winding_field {

// A second difference along stride s exists at m where its three nodes are active.
VC_WINDING_FIELD_FN bool straight(const uint8_t* active, int64_t m, int64_t s)
{
    return active[m] && active[m-s] && active[m+s];
}
// A mixed difference exists on the face m, m+a, m+b, m+a+b where its four nodes are active.
VC_WINDING_FIELD_FN bool mixed(const uint8_t* active, int64_t m, int64_t a, int64_t b)
{
    return active[m] && active[m+a] && active[m+b] && active[m+a+b];
}

// Row n of (differences transposed) * (differences) applied to x: the squared
// second differences along the three axes plus twice the squared mixed ones.
VC_WINDING_FIELD_FN double hessianApply(const double* x, const uint8_t* active, int64_t n, int64_t sx, int64_t sy, int64_t sz)
{
    const int64_t s[3] = {sx, sy, sz};
    double acc = 0;
    for (int a = 0; a < 3; ++a) {
        const int64_t d = s[a];
        const double here = straight(active, n, d) ? x[n-d] - 2*x[n] + x[n+d] : 0.;
        const double before = active[n-d] && straight(active, n-d, d) ? x[n-2*d] - 2*x[n-d] + x[n] : 0.;
        const double after = active[n+d] && straight(active, n+d, d) ? x[n] - 2*x[n+d] + x[n+2*d] : 0.;
        acc += before - 2*here + after;
    }
    for (int a = 0; a < 3; ++a) for (int b = a + 1; b < 3; ++b) {
        const int64_t da = s[a], db = s[b];
        // The four faces around n in the plane of the two axes, signed by n's corner in each.
        for (int corner = 0; corner < 4; ++corner) {
            const int64_t m = n - (corner & 1 ? da : 0) - (corner & 2 ? db : 0);
            if (!mixed(active, m, da, db)) continue;
            const double q = x[m+da+db] - x[m+da] - x[m+db] + x[m];
            acc += (corner == 0 || corner == 3 ? 2. : -2.) * q;
        }
    }
    return acc;
}

// The diagonal entry of the same operator at n.
VC_WINDING_FIELD_FN double hessianDiagonal(const uint8_t* active, int64_t n, int64_t sx, int64_t sy, int64_t sz)
{
    const int64_t s[3] = {sx, sy, sz};
    double acc = 0;
    for (int a = 0; a < 3; ++a) {
        const int64_t d = s[a];
        acc += (active[n-d] && straight(active, n-d, d)) + 4*straight(active, n, d) + (active[n+d] && straight(active, n+d, d));
    }
    for (int a = 0; a < 3; ++a) for (int b = a + 1; b < 3; ++b) {
        const int64_t da = s[a], db = s[b];
        acc += 2 * (mixed(active, n, da, db) + mixed(active, n-da, da, db) + mixed(active, n-db, da, db) + mixed(active, n-da-db, da, db));
    }
    return acc;
}

}
