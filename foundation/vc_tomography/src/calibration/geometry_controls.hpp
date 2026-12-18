#pragma once
#include <map>
#include "vc_tomography/calibration/geometry_calibration.hpp"

namespace vc_tomography::calibration::geometry_calibration {
// A bounded projection fit shares the joint solver's parameter names and
// layout. Only terms of physical rays, with reference gauges fixed.
Parameters offset_parameters(const Acquisition&, const Parameters&, const std::map<std::string, double>& changes);
}
