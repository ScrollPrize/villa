#pragma once
#include "geometry/WindingMapKernels.hpp"

#include <memory>

namespace vc::geometry::winding_field {

// The winding map's levels solved on a CUDA device, keeping its ladder between them.
class MapLevelsCuda {
public:
    explicit MapLevelsCuda(int device);
    ~MapLevelsCuda();
    MapOutcome solve(const MapLevelInput& input, const MapSolveOptions& options, std::vector<double>& values);
private:
    struct State;
    std::unique_ptr<State> state_;
};

}
