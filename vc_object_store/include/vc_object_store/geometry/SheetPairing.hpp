#pragma once
// Pairing of a multi-turn grid surface with itself: for each vertex u and each side of its normal (+n, -n) a grid
// offset d(u) (columns, rows) such that u + d(u) is the partner on the neighbouring turn on that side.
//
// The offsets are solved on a CUDA device from start values (e.g. sparse ray hits, filled), as pyramid unknowns: d is
// the sum of every level's bilinear field (level l at 2^l grid cells), all levels optimised together (Adam). Terms,
// plain least squares:
//  - sideways: the part of Q - P perpendicular to the pair's mean normal (voxels^2), Q = S(u + d(u));
//  - normal:   1 - |n_P . n_Q|;
//  - smooth:   |d(u) - d(u')|^2 over grid edges between valid vertices (always on: carries d where there is no partner);
//  - fold:     max(0, floor - det(I + grad d))^2 per grid cell;
//  - inverse:  |d_s(u) + d_{-s}(u + d_s(u))|^2, the other side's map held fixed in each step.
// A pair counts (data terms on) where the partner's four grid corners are valid and it lies on its side of P.
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vc::geometry {

struct SheetPairingOptions {
    int device = -1;  // CUDA device; a build or a call without one throws
    int levels = 6;
    int steps = 2000;
    double rate = 0.5;  // Adam step, grid cells
    double side = 1, normal = 1000, smooth = 10, fold = 1000, foldFloor = 0.2, inverse = 10;
    int reportEvery = 100;
    std::function<void(const std::string&)> tell;
};

// Weighted means: side, normal, inverse per pair; smooth, fold per valid vertex.
struct SheetPairingStep {
    int step = 0;
    double side = 0, normal = 0, smooth = 0, fold = 0, inverse = 0;
    std::array<double, 2> paired{};  // share of valid vertices with a partner, per side
};

struct SheetPairingReport {
    std::vector<SheetPairingStep> steps;
    double seconds = 0;
};

// xyz, normals: rows * cols * 3 floats (normals unit); valid: rows * cols. offsets[s]: rows * cols * 2 floats
// (column, row) of side s (0: +n, 1: -n), start values in, solved values out. noData: empty, or rows * cols bits
// (bit s set: no data terms on side s there, the offsets come from the smoothness alone).
void solveSheetPairing(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz, const std::vector<float>& normals,
                       const std::vector<std::uint8_t>& valid, std::array<std::vector<float>, 2>& offsets, const SheetPairingOptions& options,
                       SheetPairingReport* report = nullptr, const std::vector<std::uint8_t>& noData = {});

}
