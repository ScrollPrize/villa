#include "vc_object_store/geometry/SheetPairing.hpp"

#ifdef VC_OBJECT_STORE_HAS_CUDA
#include "geometry/SheetPairingCuda.hpp"
#endif

#include <stdexcept>

namespace vc::geometry {

void solveSheetPairing(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz, const std::vector<float>& normals,
                       const std::vector<std::uint8_t>& valid, std::array<std::vector<float>, 2>& offsets, const SheetPairingOptions& options,
                       SheetPairingReport* report, const std::vector<std::uint8_t>& noData)
{
    const auto n = std::size_t(rows * cols);
    if (rows < 2 || cols < 2) throw std::invalid_argument("sheet pairing: the grid needs at least 2 x 2 vertices");
    if (xyz.size() != 3 * n || normals.size() != 3 * n || valid.size() != n || offsets[0].size() != 2 * n || offsets[1].size() != 2 * n)
        throw std::invalid_argument("sheet pairing: arrays are not of the grid's size");
    if (options.levels < 1 || options.steps < 0) throw std::invalid_argument("sheet pairing: levels must be at least 1, steps not negative");
    if (options.device < 0) throw std::invalid_argument("sheet pairing runs on a CUDA device: set its device");
#ifdef VC_OBJECT_STORE_HAS_CUDA
    if (!noData.empty() && noData.size() != n) throw std::invalid_argument("sheet pairing: noData is not of the grid's size");
    sheet_pairing::solveCuda(rows, cols, xyz, normals, valid, offsets, options, report, noData);
#else
    (void)report; (void)noData;
    throw std::runtime_error("this build has no CUDA sheet pairing (VC_OBJECT_STORE_WITH_CUDA)");
#endif
}

}
