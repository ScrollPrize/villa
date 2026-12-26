#include "geometry/WindingMapCuda.hpp"
#include "geometry/CudaBackend.cuh"

namespace vc::geometry::winding_field {

struct MapLevelsCuda::State {
    int device;
    CudaBackend backend;
    std::vector<std::unique_ptr<MapRung<CudaBackend>>> ladder;
};
MapLevelsCuda::MapLevelsCuda(int device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    state_ = std::make_unique<State>();
    state_->device = device;
}
MapLevelsCuda::~MapLevelsCuda()
{
    cudaSetDevice(state_->device);
    state_.reset();
}
MapOutcome MapLevelsCuda::solve(const MapLevelInput& input, const MapSolveOptions& options, std::vector<double>& values)
{
    check(cudaSetDevice(state_->device), "cudaSetDevice");
    const auto outcome = solveMapLevel(state_->backend, input, options, state_->ladder, values);
    check(cudaGetLastError(), "winding map kernels");
    return outcome;
}

}
