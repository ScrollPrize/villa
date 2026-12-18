#pragma once
// Pairing of a multi-turn grid surface with itself: for each vertex u and each side of its normal (+n, -n) a grid
// offset d(u) (columns, rows) such that u + d(u) is the partner on the neighbouring turn on that side.
//
// The offsets are solved on a CUDA device from start values (e.g. sparse ray hits, filled) at every `stride`-th vertex
// (partners still sampled on the whole surface; the result is bilinear back onto every vertex), as pyramid unknowns: d
// is the sum of every level's bilinear field (level l at 2^l unknown cells), all levels optimised together (Adam),
// until the sum of the term means improves by less than `tolerance` of it over `checkEvery` steps (or rises) (at most `steps`). Terms,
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
    int stride = 2;  // unknowns at every stride-th vertex in rows and columns
    int steps = 1000;  // at most
    double tolerance = 1e-3;
    int checkEvery = 50;
    double rate = 0.1;  // Adam step, surface-grid cells
    double side = 1. / 256, normal = 10, smooth = 1, fold = 100, foldFloor = 0.2, inverse = 1;
    std::size_t workers = 32;  // host threads around the device work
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
    int stoppedAt = 0;  // the last step
};

// xyz: rows * cols * 3 floats; surfaceValid: rows * cols, vertices with a position (the normals, GridNormals.hpp, are
// computed from them on the device); valid: rows * cols, vertices solved, each with a normal. offsets[s]: rows * cols * 2 floats
// (column, row) of side s (0: +n, 1: -n), start values in, solved values out. noData: empty, or rows * cols bits
// (bit s set: no data terms on side s there, the offsets come from the smoothness alone).
void solveSheetPairing(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz, const std::vector<std::uint8_t>& surfaceValid,
                       const std::vector<std::uint8_t>& valid, std::array<std::vector<float>, 2>& offsets, const SheetPairingOptions& options,
                       SheetPairingReport* report = nullptr, const std::vector<std::uint8_t>& noData = {});

// Measuring solved pairs (CUDA). Per side s and vertex: h = n_P . (Q - P) / 2 with Q the surface at u + d_s(u), and
// why bits: NoPartner (Q's cell not valid, or Q not on side s), else unreliable for Gap (2h below minGap voxels),
// Turn (column offset not of turn[s]'s sign or off it by more than turnShare of it), Inverse
// (|d_s(u) + d_-s(u + d_s(u))| above inverseTol cells), Fold (det(I + grad d_s) below foldFloor), Crossing (the
// sheets cross: P not on side -s of Q along Q's own normal, or `crossed` set at the vertex, both sides; `crossed` empty
// or one byte per vertex), Sideways (Q off P's normal line by more than sidewaysMax times 2h). dilated: any unreliable
// bit within `dilate` cells (square window).
enum SheetPairFlags : std::uint8_t { NoPartner = 1, Gap = 2, Turn = 4, Inverse = 8, Fold = 16, Crossing = 32, Sideways = 64 };
struct SheetMeasureOptions {
    int device = -1;
    double minGap = 4, inverseTol = 8, foldFloor = 0.2, turnShare = 0.25, sidewaysMax = 0.5;
    std::array<double, 2> turn{};  // per side: its overall column offset (one turn length, signed)
    int dilate = 4;
};
struct SheetMeasure {
    std::array<std::vector<float>, 2> h;
    std::array<std::vector<std::uint8_t>, 2> why, dilated;
};
// valid: vertices measured (position and normal); surfaceValid: vertices with a position (partner cells, normals).
SheetMeasure measureSheetPairs(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz,
                               const std::vector<std::uint8_t>& valid, const std::vector<std::uint8_t>& surfaceValid,
                               const std::array<std::vector<float>, 2>& offsets, const std::vector<std::uint8_t>& crossed,
                               const SheetMeasureOptions& options);

// Total gap T and split rho from the used half thicknesses, blurred (CUDA). Data: T where a side is used (both:
// their sum, one: twice its h), rho = h_in / T where both are. Each blurred (normalised Gaussian, sigma cells); where
// the blur holds more than 1 % of a full kernel's weight its normalised value and filled 1, elsewhere filled 0 (left
// to a fill). Local (the blur's radius): a grid can be done in overlapping tiles.
struct HalfThicknessBlurOptions {
    int device = -1;
    double sigma = 2;
    int inSide = 1;  // the side (0: +n, 1: -n) towards the umbilicus
    // T and rho push-pull filled on the device where filled < 1 (filled values blended in, as a host push-pull of
    // the filled weights would); the filled outputs are left empty. A global fill: not for tiles of a grid.
    bool fill = false;
};
void blurHalfThickness(std::int64_t rows, std::int64_t cols, const std::array<std::vector<float>, 2>& h,
                       const std::array<std::vector<std::uint8_t>, 2>& used, const HalfThicknessBlurOptions& options,
                       std::vector<float>& T, std::vector<float>& Tfilled, std::vector<float>& rho, std::vector<float>& rhoFilled);

}
