#include "vc_object_store/geometry/SheetPairing.hpp"

#ifdef VC_OBJECT_STORE_HAS_CUDA
#include "geometry/SheetPairingCuda.hpp"
#endif

#include <stdexcept>

namespace vc::geometry {

void solveSheetPairing(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz, const std::vector<std::uint8_t>& surfaceValid,
                       const std::vector<std::uint8_t>& valid, std::array<std::vector<float>, 2>& offsets, const SheetPairingOptions& options,
                       SheetPairingReport* report, const std::vector<std::uint8_t>& noData)
{
    const auto n = std::size_t(rows * cols);
    if (rows < 2 || cols < 2) throw std::invalid_argument("sheet pairing: the grid needs at least 2 x 2 vertices");
    if (xyz.size() != 3 * n || surfaceValid.size() != n || valid.size() != n || offsets[0].size() != 2 * n || offsets[1].size() != 2 * n)
        throw std::invalid_argument("sheet pairing: arrays are not of the grid's size");
    if (options.levels < 1 || options.steps < 0) throw std::invalid_argument("sheet pairing: levels must be at least 1, steps not negative");
    if (options.device < 0) throw std::invalid_argument("sheet pairing runs on a CUDA device: set its device");
#ifdef VC_OBJECT_STORE_HAS_CUDA
    if (!noData.empty() && noData.size() != n) throw std::invalid_argument("sheet pairing: noData is not of the grid's size");
    sheet_pairing::solveCuda(rows, cols, xyz, surfaceValid, valid, offsets, options, report, noData);
#else
    (void)report; (void)noData;
    throw std::runtime_error("this build has no CUDA sheet pairing (VC_OBJECT_STORE_WITH_CUDA)");
#endif
}

SheetMeasure measureSheetPairs(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz,
                               const std::vector<std::uint8_t>& valid, const std::vector<std::uint8_t>& surfaceValid,
                               const std::array<std::vector<float>, 2>& offsets, const std::vector<std::uint8_t>& crossed,
                               const SheetMeasureOptions& options)
{
    const auto n = std::size_t(rows * cols);
    if (rows < 2 || cols < 2) throw std::invalid_argument("sheet measure: the grid needs at least 2 x 2 vertices");
    if (xyz.size() != 3 * n || valid.size() != n || surfaceValid.size() != n || offsets[0].size() != 2 * n || offsets[1].size() != 2 * n)
        throw std::invalid_argument("sheet measure: arrays are not of the grid's size");
    if (!crossed.empty() && crossed.size() != n) throw std::invalid_argument("sheet measure: crossed is not of the grid's size");
    if (options.dilate < 0) throw std::invalid_argument("sheet measure: dilate must not be negative");
    if (!(options.sidewaysMax > 0)) throw std::invalid_argument("sheet measure: sidewaysMax must be positive");
    if (options.device < 0) throw std::invalid_argument("sheet measure runs on a CUDA device: set its device");
#ifdef VC_OBJECT_STORE_HAS_CUDA
    return sheet_pairing::measureCuda(rows, cols, xyz, valid, surfaceValid, offsets, crossed, options);
#else
    throw std::runtime_error("this build has no CUDA sheet pairing (VC_OBJECT_STORE_WITH_CUDA)");
#endif
}

void blurHalfThickness(std::int64_t rows, std::int64_t cols, const std::array<std::vector<float>, 2>& h,
                       const std::array<std::vector<std::uint8_t>, 2>& used, const HalfThicknessBlurOptions& options,
                       std::vector<float>& T, std::vector<float>& Tfilled, std::vector<float>& rho, std::vector<float>& rhoFilled)
{
    const auto n = std::size_t(rows * cols);
    if (rows < 1 || cols < 1) throw std::invalid_argument("half thickness: empty grid");
    if (h[0].size() != n || h[1].size() != n || used[0].size() != n || used[1].size() != n)
        throw std::invalid_argument("half thickness: arrays are not of the grid's size");
    if (options.inSide != 0 && options.inSide != 1) throw std::invalid_argument("half thickness: inSide must be 0 or 1");
    if (!(options.sigma >= 0)) throw std::invalid_argument("half thickness: sigma must not be negative");
    if (options.device < 0) throw std::invalid_argument("half thickness runs on a CUDA device: set its device");
#ifdef VC_OBJECT_STORE_HAS_CUDA
    sheet_pairing::blurHalfThicknessCuda(rows, cols, h, used, options, T, Tfilled, rho, rhoFilled);
#else
    (void)T; (void)Tfilled; (void)rho; (void)rhoFilled;
    throw std::runtime_error("this build has no CUDA sheet pairing (VC_OBJECT_STORE_WITH_CUDA)");
#endif
}

}
