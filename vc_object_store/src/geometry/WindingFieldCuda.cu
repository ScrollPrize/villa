#include "geometry/WindingFieldCuda.hpp"
#include "geometry/CudaBackend.cuh"

namespace vc::geometry::winding_field {

void startCuda(int device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    check(cudaFree(nullptr), "CUDA start");
}

std::vector<double> solveLevelsCuda(const std::vector<LevelInput>& inputs, const SolveOptions& options,
                                    std::vector<LevelOutcome>& outcomes, int device)
{
    // The levels with few nodes cost more to run on the device than to solve on one thread.
    constexpr int64_t hostNodes = 200;
    size_t small = 0;
    while (small < inputs.size() && inputs[small].nodes <= hostNodes) ++small;
    HostBackend host{1};
    std::vector<std::unique_ptr<Rung<HostBackend>>> coarse;
    auto values = solveLevels(host, inputs, 0, small, options, outcomes, coarse);
    if (small == inputs.size()) return values;
    check(cudaSetDevice(device), "cudaSetDevice");
    CudaBackend backend;
    if (options.progress) options.progress("winding field: device set");
    std::vector<std::unique_ptr<Rung<CudaBackend>>> ladder;
    for (const auto& rung : coarse) ladder.push_back(uploadRung(backend, *rung));
    if (options.progress) options.progress("winding field: host levels on the device");
    values = solveLevels(backend, inputs, small, inputs.size(), options, outcomes, ladder);
    check(cudaGetLastError(), "winding field kernels");
    if (options.progress) options.progress("winding field: device levels solved");
    return values;
}

SurfaceFitOutcome fitSurfaceCuda(const FieldNodes& field, const SurfaceFit& fit, std::vector<double>& xyz, int device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    CudaBackend backend;
    // The layers' heights, where the lattice has them, on the device as the rest.
    FieldNodes there = field;
    const Lattice& lattice = field.lattice;
    Buffer<double> heights;
    if (lattice.heights) {
        heights = Buffer<double>(size_t(lattice.shape[2]));
        check(cudaMemcpy(heights.data(), lattice.heights, size_t(lattice.shape[2]) * sizeof(double), cudaMemcpyHostToDevice), "upload");
        there.lattice.heights = heights.data();
    }
    const auto outcome = fitSurface(backend, there, fit, xyz);
    check(cudaGetLastError(), "winding surface fit kernels");
    return outcome;
}

std::vector<double> flattenPlacesCuda(FlattenGrid grid, const std::vector<double>& xyz, const std::vector<uint8_t>& valid, double unit, int steps, double rate,
                                      FlattenOutcome& outcome, const std::function<void(const std::string&)>& tell, int device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    CudaBackend backend;
    auto places = flattenPlaces(backend, grid, xyz, valid, unit, steps, rate, outcome, tell);
    check(cudaGetLastError(), "winding flatten kernels");
    return places;
}

std::vector<SeamOutcome> fitSeamsCuda(const std::vector<SeamSurface>& surfaces, const std::vector<SeamStrip>& seams, const SeamOptions& options, int device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    std::vector<Buffer<float>> xyz;
    std::vector<Buffer<uint8_t>> valid;
    std::vector<SeamSamples> there;
    {
        CudaBackend backend;
        for (const auto& s : surfaces) {
            xyz.push_back(backend.upload(*s.xyz)); valid.push_back(backend.upload(*s.valid));
            there.push_back({s.grid, xyz.back().data(), valid.back().data()});
        }
    }
    // Several seams at a time, each from its own thread (its own stream).
    std::vector<SeamOutcome> out(seams.size());
    objects::parallelFor(seams.size(), 8, [&](size_t k) {
        check(cudaSetDevice(device), "cudaSetDevice");
        CudaBackend backend;
        out[k] = fitSeam(backend, there[k], there[k + 1], seams[k], options);
        check(cudaGetLastError(), "winding seam kernels");
    });
    return out;
}

}
