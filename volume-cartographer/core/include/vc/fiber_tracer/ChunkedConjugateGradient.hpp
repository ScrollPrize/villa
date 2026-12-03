#pragma once

// Preconditioned conjugate gradients over chunked, order-stable reductions:
// the linear solve the fiber solvers share (normal signs, fixed-winding UV).
// The operator and the preconditioner are the caller's; the iteration, its
// stopping rule and the reductions are stated once here.

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

#include <opencv2/core.hpp>

namespace vc::fiber_tracer::chunked
{

// Loops are split at a fixed granularity, so every reduction sums in the same
// order whatever the thread count: a solution does not depend on threads.
// Small enough that a few hundred thousand fibers still fill a worker pool.
inline constexpr std::size_t kChunk = 4096;
inline constexpr double kTiny = std::numeric_limits<double>::min();

template <typename Body>
void forChunks(const std::size_t count, const int threads, Body&& body)
{
    if (count == 0) return;
    const std::size_t chunks = (count + kChunk - 1) / kChunk;
    const auto run = [&](const std::size_t lo, const std::size_t hi) {
        for (std::size_t chunk = lo; chunk < hi; ++chunk)
            body(chunk * kChunk, std::min((chunk + 1) * kChunk, count));
    };
    if (threads <= 1 || chunks == 1) {
        run(0, chunks);
        return;
    }
    cv::parallel_for_(cv::Range(0, static_cast<int>(chunks)), [&](const cv::Range& range) {
        run(static_cast<std::size_t>(range.start), static_cast<std::size_t>(range.end));
    }, static_cast<double>(threads));
}

template <typename Body>
double chunkedSum(const std::size_t count, const int threads, Body&& body)
{
    if (count == 0) return 0.0;
    const std::size_t chunks = (count + kChunk - 1) / kChunk;
    std::vector<double> partial(chunks, 0.0);
    forChunks(count, threads, [&](const std::size_t lo, const std::size_t hi) {
        partial[lo / kChunk] = body(lo, hi);
    });
    double total = 0.0;
    for (const double value : partial) total += value;
    return total;
}

// Solves A x = rhs from the given x for a symmetric positive semidefinite A.
// apply(in, out) writes A in; precondition(residual, z) writes M^-1 residual.
// Stops when the preconditioned residual has fallen by `tolerance` relative
// to the first one (tested every tenth iteration and at the last), or after
// maxIterations. Returns the iterations taken.
template <typename Apply, typename Precondition>
int conjugateGradient(const std::size_t n, const int threads, Apply&& apply, Precondition&& precondition,
                      const std::vector<double>& rhs, std::vector<double>& x, const int maxIterations,
                      const double tolerance)
{
    std::vector<double> residual(n), z(n), direction(n), applied(n);
    const auto dot = [&](const std::vector<double>& u, const std::vector<double>& v) {
        return chunkedSum(n, threads, [&](const std::size_t lo, const std::size_t hi) {
            double sum = 0.0;
            for (std::size_t k = lo; k < hi; ++k) sum += u[k] * v[k];
            return sum;
        });
    };
    apply(x, applied);
    forChunks(n, threads, [&](const std::size_t lo, const std::size_t hi) {
        for (std::size_t v = lo; v < hi; ++v) residual[v] = rhs[v] - applied[v];
    });
    precondition(residual, z);
    direction = z;
    double rz = dot(residual, z);
    const double first = rz;
    int step = 0;
    for (step = 0; step < maxIterations; ++step) {
        apply(direction, applied);
        const double pap = dot(direction, applied);
        const double alpha = pap > kTiny ? rz / std::max(pap, kTiny) : 0.0;
        forChunks(n, threads, [&](const std::size_t lo, const std::size_t hi) {
            for (std::size_t v = lo; v < hi; ++v) {
                x[v] += alpha * direction[v];
                residual[v] -= alpha * applied[v];
            }
        });
        precondition(residual, z);
        const double nextRz = dot(residual, z);
        const double beta = rz > kTiny ? nextRz / std::max(rz, kTiny) : 0.0;
        forChunks(n, threads, [&](const std::size_t lo, const std::size_t hi) {
            for (std::size_t v = lo; v < hi; ++v) direction[v] = z[v] + beta * direction[v];
        });
        rz = nextRz;
        if (((step + 1) % 10 == 0 || step + 1 == maxIterations) && rz <= tolerance * tolerance * std::max(first, kTiny))
            break;
    }
    return step + 1;
}

} // namespace vc::fiber_tracer::chunked
