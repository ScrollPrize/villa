#pragma once
#include "vc_object_store/geometry/SheetPairing.hpp"

namespace vc::geometry::sheet_pairing {

void solveCuda(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz, const std::vector<float>& normals,
               const std::vector<std::uint8_t>& valid, std::array<std::vector<float>, 2>& offsets, const SheetPairingOptions& options,
               SheetPairingReport* report, const std::vector<std::uint8_t>& noData);

}
