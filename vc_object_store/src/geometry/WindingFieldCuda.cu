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

struct StitchCuda::Held { std::vector<Buffer<float>> xyz; std::vector<Buffer<uint8_t>> valid; std::vector<SeamSamples> there; };

StitchCuda::StitchCuda(const std::vector<SeamSurface>& surfaces, int device) : held_(std::make_unique<Held>()), device_(device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    CudaBackend backend;
    for (const auto& s : surfaces) {
        held_->xyz.push_back(backend.upload(*s.xyz)); held_->valid.push_back(backend.upload(*s.valid));
        held_->there.push_back({s.grid, held_->xyz.back().data(), held_->valid.back().data()});
    }
}
StitchCuda::~StitchCuda() = default;

std::vector<SeamOutcome> StitchCuda::fit(const std::vector<SeamStrip>& seams, const SeamOptions& options, const std::vector<uint8_t>& only) const
{
    // Several seams at a time, each from its own thread (its own stream).
    if (held_->there.size() <= seams.size()) throw std::logic_error("StitchCuda::fit: the sections are gone (flatten)");
    std::vector<SeamOutcome> out(seams.size());
    objects::parallelFor(seams.size(), 8, [&](size_t k) {
        if (!only.empty() && !only[k]) return;
        check(cudaSetDevice(device_), "cudaSetDevice");
        CudaBackend backend;
        out[k] = fitSeam(backend, held_->there[k], held_->there[k + 1], seams[k], options);
        check(cudaGetLastError(), "winding seam kernels");
    });
    return out;
}

std::size_t cudaDeviceBytes(int device)
{
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties");
    return p.totalGlobalMem;
}

SeamGrid StitchCuda::flatten(std::vector<FlatSection> sections, const std::vector<std::vector<float>>& shift, const std::vector<std::vector<float>>& share,
                             const std::vector<std::vector<float>>& meet, const std::vector<std::vector<float>>& cut, const std::vector<std::vector<float>>& keep, SeamGrid flat, const FlatOptions& options, std::vector<FlatStage>& stages, std::vector<FlatMapChecked>& checked,
                             const std::function<void(const std::string&)>& tell, FlatPoints& xyz, FlatSources& valid,
                             const std::function<void(const FlatSamples&, int)>& cutSeam) const
{
    check(cudaSetDevice(device_), "cudaSetDevice");
    CudaBackend backend;
    backend.spillTo(options.spill);
    std::vector<Buffer<float>> seams;
    for (size_t k = 0; k < sections.size(); ++k) {
        sections[k].on = held_->there[k];
        if (k >= shift.size()) continue;
        seams.push_back(backend.upload(shift[k])); sections[k].shift.shift = seams.back().data();
        seams.push_back(backend.upload(share[k])); sections[k].share = seams.back().data();
        seams.push_back(backend.upload(meet[k])); sections[k].meet = seams.back().data();
        seams.push_back(backend.upload(cut[k])); sections[k].cut = seams.back().data();
        seams.push_back(backend.upload(keep[k])); sections[k].keep = seams.back().data();
    }
    std::function<void(const FlatSamples&, int)> cutHere;
    if (cutSeam) cutHere = [&](const FlatSamples& samples, int reason) {
        const float one = 1;
        for (const auto& [k, n] : samples) check(cudaMemcpy(const_cast<float*>(sections[size_t(k)].cut) + n, &one, sizeof one, cudaMemcpyHostToDevice), "cudaMemcpy");
        cutSeam(samples, reason);
    };
    auto there = backend.upload(sections);
    // The sections go once the stitched surface is read from them: the output's map has that alone.
    const SeamGrid out = flattenSections(backend, there.data(), sections, flat, options, stages, checked, tell, xyz, valid, [&] {
        seams.clear(); there = Buffer<FlatSection>();
        held_->there.clear(); held_->xyz.clear(); held_->valid.clear();
    }, cutHere);
    check(cudaGetLastError(), "winding flatten kernels");
    return out;
}

}
