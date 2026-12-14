// The local winding field and its traced sheet on synthetic sheets with a known field.
// An optional argument is the CUDA device to solve on; without it the solve runs on CPU threads.
#include "vc_object_store/geometry/WindingSlab.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>

using namespace vc::geometry;

namespace {

constexpr double pitch = 80, radius = 2000;

void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}

struct Sheets { std::vector<double> xyz, label, normal; };
// Points on the cylinders r = radius + pitch * label around the z axis inside a box, with their normals.
Sheets cylinders(unsigned seed, int count, const Point& low, const Point& high)
{
    std::mt19937_64 random(seed);
    std::uniform_int_distribution<int> half(-4, 4);
    std::uniform_real_distribution<double> y(low[1], high[1]), z(low[2], high[2]);
    Sheets out;
    while (int(out.label.size()) < count) {
        const double label = .5 * half(random), r = radius + pitch * label, py = y(random), px = std::sqrt(r*r - py*py);
        if (px <= low[0] || px >= high[0]) continue;
        out.xyz.insert(out.xyz.end(), {px, py, z(random)});
        out.label.push_back(label);
        out.normal.insert(out.normal.end(), {px / r, py / r, 0.});
    }
    return out;
}

void fieldAndSurface(int device)
{
    const Point low{radius - 400, -400, -400}, high{radius + 400, 400, 400};
    const Point inner{low[0] + 40, low[1] + 40, low[2] + 40}, outer{high[0] - 40, high[1] - 40, high[2] - 40};
    const auto data = cylinders(0, 6000, inner, outer);
    const std::vector<double> weight(data.label.size(), 1.);
    WindingFieldOptions options;
    options.cell = 20; options.spacing = pitch; options.maskRadius = 120; options.levels = 3; options.workers = 4; options.focus = 0;
    options.iterations = 2000; options.device = device;
    const auto field = solveWindingField(data.xyz, data.label, weight, {}, {}, {}, {}, data.xyz, data.normal, weight, low, high, options);
    for (const auto& level : field.levels) require(level.residual <= options.tolerance, "a level did not converge");

    // Between the samples the field is the sheet index, its gradient the sheet normal over the pitch.
    const Point probeLow{low[0] + 120, low[1] + 120, low[2] + 120}, probeHigh{high[0] - 120, high[1] - 120, high[2] - 120};
    const auto probe = cylinders(1, 2000, probeLow, probeHigh);
    int inside = 0, close = 0, aligned = 0;
    double slope = 0;
    for (size_t i = 0; i < probe.label.size(); ++i) {
        double value; Point gradient;
        if (!field.sample({probe.xyz[3*i], probe.xyz[3*i+1], probe.xyz[3*i+2]}, value, gradient)) continue;
        ++inside;
        close += std::abs(value - probe.label[i]) < .05;
        const double length = std::sqrt(gradient[0]*gradient[0] + gradient[1]*gradient[1] + gradient[2]*gradient[2]);
        aligned += (gradient[0]*probe.normal[3*i] + gradient[1]*probe.normal[3*i+1]) / length > .99;
        slope += length;
    }
    require(inside > 1900, "the field does not cover the probes");
    require(close > .95 * inside, "the field misses the sheets between samples");
    require(aligned > .95 * inside, "the field gradient is not the sheet normal");
    require(std::abs(slope / inside * pitch - 1) < .05, "the field slope is not one winding per pitch");

    WindingSurfaceOptions trace;
    trace.step = 20; trace.radius = 12;
    const auto surface = traceWindingSurface(field, {radius + 9, 0, 0}, {0, 0, 1}, trace);
    const int64_t side = 25;
    require(surface.rows == side && surface.columns == side, "surface shape");
    const auto at = [&](int64_t r, int64_t c) { return Point{surface.xyz[3*(r*side+c)], surface.xyz[3*(r*side+c)+1], surface.xyz[3*(r*side+c)+2]}; };
    const auto distance = [](const Point& a, const Point& b) { return std::sqrt((a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1]) + (a[2]-b[2])*(a[2]-b[2])); };
    for (int64_t r = 0; r < side; ++r) for (int64_t c = 0; c < side; ++c) {
        require(surface.valid[r*side + c], "a surface point was not placed");
        const auto p = at(r, c);
        require(std::abs(std::hypot(p[0], p[1]) - radius) < .05 * pitch, "a surface point is off the sheet");
        if (c + 1 < side) require(std::abs(distance(p, at(r, c + 1)) - 20) < 2, "uneven column spacing");
        if (r + 1 < side) require(std::abs(distance(p, at(r + 1, c)) - 20) < 2, "uneven row spacing");
    }
    require(std::abs(at(12, 13)[2] - at(12, 12)[2]) > 19, "columns do not run along z at the seed");
}

// The field on a slab over a start surface that is off the target cylinder by a smooth error; `graded` with
// layers half a cell apart at the base and farther apart away from it.
void fieldOnASlab(int device, bool graded)
{
    const Point low{radius - 400, -400, -400}, high{radius + 400, 400, 400};
    const auto data = cylinders(2, 12000, low, high);
    const std::vector<double> weight(data.label.size(), 1.);
    WindingSlabOptions slab;
    slab.cell = 20; slab.refine = 4; slab.workers = 4;
    // Columns run around the axis, rows along it; the start is up to 15 voxels off the cylinder.
    WindingSurface start;
    start.rows = start.columns = 11;
    const double step = slab.cell * slab.refine;
    for (int64_t r = 0; r < start.rows; ++r) for (int64_t c = 0; c < start.columns; ++c) {
        const double z = step * double(r - 5), angle = step * double(c - 5) / radius, at = radius + 15 * std::sin(z / 150) * std::cos(angle * radius / 200);
        start.xyz.insert(start.xyz.end(), {at * std::cos(angle), at * std::sin(angle), z});
        start.valid.push_back(1);
    }
    WindingFieldOptions options;
    options.cell = 20; options.spacing = pitch; options.maskRadius = 120; options.levels = 3; options.workers = 4; options.focus = 0;
    options.iterations = 2000; options.device = device;
    if (graded) options.grade = {0, 10, 1.2};
    const auto solved = solveWindingSlab(data.xyz, data.label, weight, {}, {}, {}, {}, start, slab, options);
    require(solved.rows == 41 && solved.columns == 41, "slab base shape");
    require(solved.field.heights.empty() != graded, "slab layers");
    for (const auto& level : solved.field.levels) require(level.residual <= options.tolerance, "a slab level did not converge");
    const Point probeLow{low[0] + 120, low[1] + 120, low[2] + 120}, probeHigh{high[0] - 120, high[1] - 120, high[2] - 120};
    const auto probe = cylinders(3, 2000, probeLow, probeHigh);
    int inside = 0, close = 0, aligned = 0;
    double slope = 0;
    for (size_t i = 0; i < probe.label.size(); ++i) {
        double value; Point gradient;
        if (!solved.sample({probe.xyz[3*i], probe.xyz[3*i+1], probe.xyz[3*i+2]}, value, gradient)) continue;
        ++inside;
        close += std::abs(value - probe.label[i]) < .05;
        const double length = std::sqrt(gradient[0]*gradient[0] + gradient[1]*gradient[1] + gradient[2]*gradient[2]);
        aligned += (gradient[0]*probe.normal[3*i] + gradient[1]*probe.normal[3*i+1]) / length > .99;
        slope += length;
    }
    require(inside > 1000, "the slab does not cover the probes");
    require(close > .95 * inside, "the slab field misses the sheets between samples");
    require(aligned > .95 * inside, "the slab field gradient is not the sheet normal");
    require(std::abs(slope / inside * pitch - 1) < .05, "the slab field slope is not one winding per pitch");
    const auto surface = solved.surface(12, 12);
    for (int64_t n = 0; n < surface.rows * surface.columns; ++n) {
        require(surface.valid[n], "a slab surface point was not placed");
        require(std::abs(std::hypot(surface.xyz[3*n], surface.xyz[3*n+1]) - radius) < .05 * pitch, "a slab surface point is off the sheet");
    }
}

// The field in a band around one surface carried through two stages: around a start that is off the target
// cylinder, then, at half the cell, around the surface fitted to the first field.
void fieldInABand(int device)
{
    const Point low{radius - 400, -400, -400}, high{radius + 400, 400, 400};
    const auto data = cylinders(4, 12000, low, high);
    const std::vector<double> weight(data.label.size(), 1.);
    // Columns run around the axis, rows along it; the start is up to 15 voxels off the cylinder.
    WindingSurface surface;
    surface.rows = surface.columns = 15;
    double step = 40;
    for (int64_t r = 0; r < surface.rows; ++r) for (int64_t c = 0; c < surface.columns; ++c) {
        const double z = step * double(r - 7), angle = step * double(c - 7) / radius, at = radius + 15 * std::sin(z / 150) * std::cos(angle * radius / 200);
        surface.xyz.insert(surface.xyz.end(), {at * std::cos(angle), at * std::sin(angle), z});
        surface.valid.push_back(1);
    }
    WindingField field;
    for (int stage = 0; stage < 2; ++stage) {
        WindingFieldOptions options;
        options.cell = stage ? 20 : 40; options.spacing = pitch; options.levels = 2; options.workers = 4; options.focus = 0;
        options.iterations = 2000; options.device = device; options.coarse = false;
        options.bendChange = 3e-4; options.twist = .1; options.tolerance = .1;
        options.start = &surface;
        if (!stage) options.band = 160; else options.bandCells = 4;
        const auto before = std::move(field);
        if (stage) options.before = &before;
        field = solveWindingField(data.xyz, data.label, weight, {}, {}, {}, {}, data.xyz, data.normal, weight, low, high, options);
        for (const auto& level : field.levels) require(level.residual <= options.tolerance, "a band level did not converge");
        if (!stage) { surface = refineWindingSurface(surface, 2); step /= 2; }
        std::vector<uint8_t> onSheet;
        surface = evenWindingSurface(surface, step, 4, &field, 0, pitch, .3, 1, 10, options.cell, {}, &onSheet, device);
        require(windingSurfaceSelfIntersections(surface, 4) == 0, "the band's surface passes through itself");
        // Where the field is: it does not reach the edge of the surface it is solved around.
        for (int64_t r = 8; r + 8 < surface.rows; ++r) for (int64_t c = 8; c + 8 < surface.columns; ++c) {
            const size_t n = size_t(r * surface.columns + c);
            require(surface.valid[n] && onSheet[n], "a band surface point is not on the field's sheet");
            require(std::abs(std::hypot(surface.xyz[3*n], surface.xyz[3*n+1]) - radius) < .05 * pitch, "a band surface point is off the sheet");
        }
    }
    // The field around the sheet: the windings of the sheets beside it.
    const Point probeLow{radius - 60, -200, -200}, probeHigh{radius + 60, 200, 200};
    const auto probe = cylinders(5, 2000, probeLow, probeHigh);
    int inside = 0, close = 0;
    for (size_t i = 0; i < probe.label.size(); ++i) {
        double value; Point gradient;
        if (!field.sample({probe.xyz[3*i], probe.xyz[3*i+1], probe.xyz[3*i+2]}, value, gradient)) continue;
        ++inside;
        close += std::abs(value - probe.label[i]) < .05;
    }
    require(inside > 1000, "the band does not cover the probes");
    require(close > .95 * inside, "the band's field misses the sheets between samples");
}

// A spiral in the winding direction (handedness +1): the radius grows by `pitch` per turn; fibers are
// short arcs of it. The seam is at angle 0, so arcs around a whole turn cross it.
void regionAcrossTheSeam()
{
    std::vector<double> xyz;
    std::vector<int64_t> offsets{0}, winding;
    for (const double strand : {3., 4., 5.})
        for (const double start : {-.20, -.08, .04}) {
            for (int k = 0; k < 30; ++k) {
                const double total = strand + start + .1 * k / 29., r = radius + pitch * total, angle = 2 * std::numbers::pi * total;
                xyz.insert(xyz.end(), {r * std::cos(angle), r * std::sin(angle), 10. * double(offsets.size())});
            }
            // The solved winding of a fiber is its first point's whole turns.
            winding.push_back(int64_t(std::floor(strand + start + 1e-9)));
            offsets.push_back(int64_t(xyz.size() / 3));
        }
    const std::vector<Point> axis{{0, 0, -1000}, {0, 0, 1000}};
    const WindingSeam seam(axis, 0., 1);
    const auto packed = packWindingGeometry(offsets, xyz, seam, 0, 2);
    const PackedFiberGeometry geometry(offsets, packed.arc.data(), packed.arc.size(), 1, xyz, packed.turns, seam);
    const std::vector<int64_t> family(winding.size(), 0);
    const std::vector<uint8_t> use(winding.size(), 1);
    WindingRegionOptions options;
    options.halfSize = 2 * radius; options.windings = 1.5; options.workers = 2;
    const int64_t seed = 4;  // the middle strand's arc that crosses the seam
    const auto region = windingRegion(geometry, winding, family, use, seed, offsets[seed] + 2, options);
    require(region.value.size() == xyz.size() / 3, "the region dropped samples");
    for (size_t i = 0; i < region.value.size(); ++i)
        require(region.value[i] == double(region.fiber[i] / 3 - 1), "a strand is not one sheet across the seam");
}


// A strip that runs through itself is found, a flat one is not.
void surfaceThroughItself()
{
    const double flat[8][2] = {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {8, 0}, {10, 0}, {12, 0}, {14, 0}};
    const double looped[8][2] = {{0, 0}, {2, 0}, {4, 0}, {4, 2}, {2, 2}, {1, 1}, {1, -1}, {1, -3}};
    for (const bool loop : {false, true}) {
        WindingSurface surface;
        surface.rows = 3; surface.columns = 8;
        for (int64_t r = 0; r < surface.rows; ++r) for (int64_t c = 0; c < surface.columns; ++c) {
            const auto& at = loop ? looped[c] : flat[c];
            surface.xyz.insert(surface.xyz.end(), {at[0], double(r) + .07 * double(c), at[1]});
            surface.valid.push_back(1);
        }
        require((windingSurfaceSelfIntersections(surface, 2) > 0) == loop, "self-intersections of a surface");
    }
}

}

// Two grids on one cylinder that share a part of it: the second one's grid is shifted, stretched and sheared against
// the first's, and it lies up to 3 off the cylinder in a patch of the shared part. Stitched, the points are the
// first's before the shared part and the second's after it, the shift is found, all points lie on the cylinder but
// near the patch, and the grid's edges keep their lengths.
void surfacesStitched(int device)
{
    const int64_t rows = 257, columns = 400, firstColumn = 240;
    const double step = 4, radius = 2000;
    const auto bump = [&](double u, double v) { const double d = std::hypot(u - 310 * step, v - 128 * step) / (20 * step); return d < 1 ? 3 * (1 - d * d) * (1 - d * d) : 0.; };
    const auto grid = [&](bool second) {
        WindingSection s;
        s.rows = rows; s.columns = columns;
        s.xyz.resize(size_t(3 * rows * columns)); s.valid.assign(size_t(rows * columns), 1);
        for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < columns; ++c) {
            // The place on the sheet (along the turn, along the axis): the second grid's (r, c) is the first's (r + 7 + 0.02 c, c + firstColumn - 5 + 0.03 r) but for the stretch.
            const double u = second ? (double(c) * 1.01 + double(firstColumn) - 5 + .03 * double(r)) * step : double(c) * step;
            const double v = second ? (double(r) - 7 - .02 * double(c)) * step : double(r) * step;
            const double far = radius + (second ? bump(u, v) : 0.);
            const size_t n = size_t(r * columns + c);
            s.xyz[3*n] = float(far * std::cos(u / radius)); s.xyz[3*n+1] = float(far * std::sin(u / radius)); s.xyz[3*n+2] = float(v);
        }
        return s;
    };
    const auto a = grid(false), b = grid(true);
    WindingStitchOptions options;
    options.pad = 32; options.device = device; options.workers = 4;
    WindingStitchReport report;
    const auto joined = stitchWindingSurfaces({&a, &b}, {firstColumn}, options, &report);
    const auto& seam = report.seams.at(0);
        require(std::llabs(seam.shift[0] - 9) <= 2 && std::llabs(seam.shift[1]) <= 3, "the stitched shift is not the grids'");
    require(seam.matched > .9 && seam.apart[0] < .05 && seam.apart[2] > 2.5 && seam.apart[2] < 3.2, "the surfaces are not as far apart as made");
    require(joined.columns == firstColumn - seam.shift[1] + columns, "the stitched surface is not of the two's columns");
    const int64_t top = seam.shift[0] > 0 ? seam.shift[0] : 0;
    int64_t placed = 0;
    for (int64_t r = 0; r < joined.rows; ++r) for (int64_t c = 0; c < joined.columns; ++c) {
        const size_t n = size_t(r * joined.columns + c);
        if (!joined.valid[n]) continue;
        ++placed;
        const double off = std::hypot(joined.xyz[3*n], joined.xyz[3*n+1]) - radius;
        require(off > -.05 && off < 3.05, "a stitched point is off the cylinder");
        if (c < firstColumn - 40 && r >= top && r < top + rows) require(joined.xyz[3*n] == double(a.xyz[3*size_t((r - top) * columns + c)]), "a stitched point before the seam is not the first surface's");
        if (c + 1 < joined.columns && joined.valid[n + 1]) {
            const double edge = std::sqrt(std::pow(joined.xyz[3*n+3] - joined.xyz[3*n], 2) + std::pow(joined.xyz[3*n+4] - joined.xyz[3*n+1], 2) + std::pow(joined.xyz[3*n+5] - joined.xyz[3*n+2], 2));
            require(edge > .8 * step && edge < 1.25 * step, "a stitched edge is not a step long");
        }
    }
    require(double(placed) > .9 * double(rows) * double(joined.columns), "the stitched surface is not placed");
}

// A part of a cylinder whose grid is uneven along the turn (its columns bunched and spread) and sheared: flattened, its
// points are a step apart along the rows and the columns, and they still lie on the cylinder.
void surfaceFlattened()
{
    const int64_t rows = 97, columns = 193;
    const double step = 4, radius = 300;
    WindingSurface s;
    s.rows = rows; s.columns = columns;
    s.xyz.resize(size_t(3 * rows * columns)); s.valid.assign(size_t(rows * columns), 1);
    for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < columns; ++c) {
        const size_t n = size_t(r * columns + c);
        const double arc = step * double(c) + 10 * std::sin(double(c) / 15) + .2 * step * double(r), height = step * double(r) + 6 * std::sin(double(c) / 30);
        s.xyz[3*n] = radius * std::cos(arc / radius); s.xyz[3*n+1] = radius * std::sin(arc / radius); s.xyz[3*n+2] = height;
    }
    WindingFlattenOptions options;
    options.coarse = 4; options.workers = 4;
    WindingFlattenReport report;
    const auto flat = flattenWindingSurface(s, step, options, &report);
    require(report.last < 1e-3 * report.first, "the flattening did not lower its energy");
    int64_t edges = 0, off = 0;
    for (int64_t r = 0; r + 1 < flat.rows; ++r) for (int64_t c = 0; c + 1 < flat.columns; ++c) {
        const size_t n = size_t(r * flat.columns + c);
        if (!flat.valid[n]) continue;
        require(std::abs(std::hypot(flat.xyz[3*n], flat.xyz[3*n+1]) - radius) < .05, "a flattened point is off the surface");
        for (const size_t m : {n + 1, n + size_t(flat.columns)}) if (flat.valid[m]) {
            const double length = std::sqrt((flat.xyz[3*n] - flat.xyz[3*m]) * (flat.xyz[3*n] - flat.xyz[3*m]) + (flat.xyz[3*n+1] - flat.xyz[3*m+1]) * (flat.xyz[3*n+1] - flat.xyz[3*m+1]) +
                                            (flat.xyz[3*n+2] - flat.xyz[3*m+2]) * (flat.xyz[3*n+2] - flat.xyz[3*m+2]));
            ++edges; off += std::abs(length - step) > .03 * step;
        }
    }
    require(edges > rows * columns && off * 100 < edges, "the flattened surface's points are not a step apart");
}

int main(int argc, char** argv)
{
    try {
        surfaceThroughItself();
        regionAcrossTheSeam();
        fieldAndSurface(argc > 1 ? std::atoi(argv[1]) : -1);
        for (const bool graded : {false, true}) fieldOnASlab(argc > 1 ? std::atoi(argv[1]) : -1, graded);
        surfacesStitched(argc > 1 ? std::atoi(argv[1]) : -1);
        surfaceFlattened();
        fieldInABand(argc > 1 ? std::atoi(argv[1]) : -1);
    } catch (const std::exception& error) {
        std::cerr << "test_winding_field: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
