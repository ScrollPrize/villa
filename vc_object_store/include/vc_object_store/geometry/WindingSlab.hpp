#pragma once
// The winding field (WindingField.hpp) on a grid that follows the sheets.
//
// The base is a quad grid near the target sheet: first a section of a cylinder around the scroll axis fitted
// to the sheet's samples, then the sheet of the field solved on the slab over the base before. The slab is a stack
// of layers to either side of the base, each the one before moved a step along its own normals, taken over about
// two sheet spacings; where those run together on the inside of a bend the layer is rounded off, so the lines
// through the layers' nodes do not cross however thick the slab. Its coordinates are (column, row, height): the
// grid position times the node spacing, and the layer times the step between layers; between the nodes it is linear.
// The same field is then solved in these coordinates: its grid's two first axes run along the sheets and
// the third across them. Its nodes are those over the base where the sheet is taken to be (`valid`), as far to
// either side as the slab is thick, and the sheets lie flat in it; the samples elsewhere are left out.
#include "vc_object_store/geometry/WindingField.hpp"
#include <functional>

namespace vc::geometry {

struct WindingSlabOptions {
    double cell = 20;      // spacing of the base nodes, level-0 voxels
    int refine = 8;        // base nodes per cell of the start surface
    double thick = 0;      // the slab reaches this far to either side of the base, voxels; 0: as far as the samples do
    std::size_t workers = 32;
};

struct WindingSlab {
    int64_t rows = 0, columns = 0; // the base's nodes, the seed at its centre
    int64_t coarse = 1;           // base nodes per cell of the start surface
    double cell = 0;
    std::size_t workers = 1;      // threads of `surface`
    std::vector<double> xyz;      // the base: rows x columns x 3
    // The layers: 2*half + 1 of them, `rise` apart in height toward rising windings, the base the middle one.
    int64_t layers = 0, half = 0;
    double rise = 0;
    std::vector<double> stack;    // layers x rows x columns x 3
    // (layers - 1) x (rows - 1) x (columns - 1): the cells between two layers that could not be kept from
    // crossing; no point of the volume is in one
    std::vector<uint8_t> torn;
    // rows x columns: where the sheet is taken to be, between samples of winding 0 along a row or a column of the
    // base, or enclosed by such nodes
    std::vector<uint8_t> valid;
    WindingField field;           // in slab coordinates
    int64_t outside = 0;          // samples and bounds not in the slab, left out
    // The slab coordinates of p; false when p is not in the slab.
    bool locate(const Point& p, Point& slab) const;
    // The level-0 point at slab coordinates.
    Point place(const Point& slab) const;
    // The winding number and its level-0 gradient at p; false off the base or the field's nodes.
    bool sample(const Point& p, double& value, Point& gradient) const;
    // The sheet of winding `level` at the base nodes within `rowRadius` rows and `columnRadius` columns of the
    // centre: at the `valid` ones, or with `everywhere` at all the field reaches.
    WindingSurface surface(int64_t rowRadius, int64_t columnRadius, double level = 0, bool everywhere = false) const;
};

// A section of the circular cylinder around the scroll axis at the mean distance of `xyz`, points of one sheet, from it: a grid of
// 2*rowRadius + 1 rows along Z and 2*columnRadius + 1 columns around the axis (counter-clockwise seen along
// -Z), `step` apart, its centre at the angle and Z of `seed`. `relative` gives a point's X and Y from the axis at its Z.
WindingSurface cylinderSection(std::span<const double> xyz, const std::function<std::array<double,2>(const Point&)>& relative,
                               const Point& seed, double step, int64_t rowRadius, int64_t columnRadius);

// `start` with its points moved within it until its cells are squares of side `step`, as nearly as the sheet's
// shape lets them (the least symmetric Dirichlet energy). Its unplaced points are continued from the placed ones.
WindingSurface evenWindingSurface(const WindingSurface& start, double step, std::size_t workers);

// The field of solveWindingField through the same samples and bounds, on the slab over `start`: the target
// sheet placed roughly, a grid of `slab.cell * slab.refine` spacing whose normals point to rising windings.
WindingSlab solveWindingSlab(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                             std::span<const double> boundXyz, std::span<const double> boundLow,
                             std::span<const double> boundHigh, std::span<const double> boundWeight,
                             const WindingSurface& start, const WindingSlabOptions& slab, const WindingFieldOptions& options);

}
