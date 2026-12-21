#include "common/projector_backend.hpp"
#include "each.hpp"

namespace vc_tomography::projection::kernel::cpu {
using vc_tomography::cpu::each;

void run(Dot f) { each(f.lanes, f); }
void run(Correlate f, std::size_t count) { each(count, f); }
void run(SliceGather f, std::size_t count) { each(count, f); }
void run(ResidualMean f, std::size_t count) { each(count, f); }
void run(Direction f, std::size_t count) { each(count, f); }
void run(WindowProducts f, std::size_t count) { each(count, f); }
void run(background::FilterX f, std::size_t count) { each(count, f); }
void run(background::FilterY f, std::size_t count) { each(count, f); }
void run(background::FilterZ f, std::size_t count) { each(count, f); }
void run(TransverseMean<false> f, std::size_t count) { each(count, f); }
void run(TransverseMean<true> f, std::size_t count) { each(count, f); }
void run(elementwise::WeightedRow f, std::size_t count) { each(count, f); }
void project(Forward f, std::size_t count) { each(count, f); }
void project(NormalProjection f, std::size_t count) { each(count, f); }
void differentiate(Differentiate f, std::size_t count) { each(count, f); }

float maximum_magnitude(const float* input, std::size_t count) {
    float maximum = 0;
#pragma omp parallel for reduction(max:maximum) schedule(static)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(count); ++i) {
        const float x = std::abs(input[i]);
        maximum = std::isfinite(x) ? std::max(x, maximum) : INFINITY;
    }
    return maximum;
}

void fixed_to_float(const Sum* sums, float* output, std::size_t n, double unit) {
    each(n, [&](std::size_t i) {
        output[i] = static_cast<float>(static_cast<double>(static_cast<long long>(sums[i])) * unit);
    });
}

void transpose(Adjoint f, std::size_t count, float* output, std::size_t voxels) {
    const auto size = f.elements(count);
    f.unit = scatter_unit(f.grid, size, maximum_magnitude(f.input, size));
    each(count, f);
    fixed_to_float(f.sums, output, voxels, f.unit);
}
}  // namespace vc_tomography::projection::kernel::cpu
