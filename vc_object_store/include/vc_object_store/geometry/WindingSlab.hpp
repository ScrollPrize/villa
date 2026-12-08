#pragma once
// The winding field (WindingField.hpp) on a grid that follows the sheets.
//
// A field solved coarsely on the box grid places the target sheet roughly; its traced level set is the
// base, a quad grid. The slab's coordinates are (column, row, height): the base's grid position times
// its node spacing, and the distance from the base along its direction there, which is the base's normal
// taken over about two sheet spacings (a rough base's own normals would cross between the sheets).
// The same field is then solved in these coordinates: its grid's two first axes run along the sheets and
// the third across them, so it needs nodes only in a slab as thick as the windings wanted, and the sheets
// lie flat in it. The curvature of the field is measured in slab coordinates, which leaves out the
// base's own curvature: the slab is thin against it.
#include "vc_object_store/geometry/WindingField.hpp"

namespace vc::geometry {

struct WindingSlabOptions {
    double cell = 20;      // spacing of the base nodes, level-0 voxels
    int refine = 8;        // base nodes per cell of the start surface
    std::size_t workers = 32;
};

struct WindingSlab {
    int64_t side = 0;             // the base is side x side nodes, the seed at its centre
    int64_t coarse = 1;           // base nodes per cell of the start surface
    double cell = 0;
    std::vector<double> xyz;      // side x side x 3
    std::vector<double> normal;   // side x side x 3, toward rising windings: the direction of the height
    std::vector<uint8_t> valid;   // side x side: inside the start surface as it was traced
    WindingField field;           // in slab coordinates
    int64_t outside = 0;          // samples and bounds not over the base, left out
    // The slab coordinates of p; false when p is not over the base.
    bool locate(const Point& p, Point& slab) const;
    // The level-0 point at slab coordinates.
    Point place(const Point& slab) const;
    // The winding number and its level-0 gradient at p; false off the base or the field's nodes.
    bool sample(const Point& p, double& value, Point& gradient) const;
    // The sheet of winding `level` at the base nodes within `radius` nodes of the centre.
    WindingSurface surface(int64_t radius, double level = 0) const;
};

// The field of solveWindingField through the same samples and bounds, on the slab over `start`: the target
// sheet traced roughly, a square grid of `slab.cell * slab.refine` spacing.
WindingSlab solveWindingSlab(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                             std::span<const double> boundXyz, std::span<const double> boundLow,
                             std::span<const double> boundHigh, std::span<const double> boundWeight,
                             const WindingSurface& start, const WindingSlabOptions& slab, const WindingFieldOptions& options);

}
