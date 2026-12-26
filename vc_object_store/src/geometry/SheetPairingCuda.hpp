#pragma once
#include "vc_object_store/geometry/SheetPairing.hpp"

namespace vc::geometry::sheet_pairing {

void solveCuda(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz, const std::vector<std::uint8_t>& surfaceValid,
               const std::vector<std::uint8_t>& valid, std::array<std::vector<float>, 2>& offsets, const SheetPairingOptions& options,
               SheetPairingReport* report, const std::vector<std::uint8_t>& noData);

SheetMeasure measureCuda(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz,
                         const std::vector<std::uint8_t>& valid, const std::vector<std::uint8_t>& surfaceValid,
                         const std::array<std::vector<float>, 2>& offsets, const std::vector<std::uint8_t>& crossed, const SheetMeasureOptions& options);
void blurHalfThicknessCuda(std::int64_t rows, std::int64_t cols, const std::array<std::vector<float>, 2>& h,
                           const std::array<std::vector<std::uint8_t>, 2>& used, const HalfThicknessBlurOptions& options,
                           std::vector<float>& T, std::vector<float>& Tfilled, std::vector<float>& rho, std::vector<float>& rhoFilled);

}
