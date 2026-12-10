// A local sheet surface straight from a winding solve, through a 3D winding field.
//
// Around a seed fiber sample, the solved fibers of the neighbouring windings
// are samples of a scalar field whose level sets are the sheets; the field is
// solved through them and their oriented strip normals, and the
// seed's sheet is traced as its level set 0
// (vc_object_store/geometry/WindingField.hpp has the method).
//
// Config (JSON):
//   samples        the volume's signed strip samples (its fibers and their normals)
//   winding_store  the volume's winding result store (families and solved windings)
//   winding_run    optional run UUID when the store holds several
//   umbilicus      umbilicus file, in the samples' voxels
//   handedness     +1 or -1, the scroll's winding direction around the umbilicus
//   fiber          UUID of the seed fiber
//   sample         index of the seed sample on the fiber (default 2)
//   half_size      half the surface size in voxels (default 2500)
//   half_around    half the surface size around the scroll axis in voxels, with the slab (default half_size)
//   margin         field box beyond the surface, voxels (default 300)
//   windings       windings used on each side of the seed's (default 2.5)
//   holdout        radius in voxels around the seed inside which the seed sheet's own samples are
//                  left out of the solve; their distance to the solved sheet is reported (default 0)
//   field          optional {cell, spacing, normal_weight, mask_radius, levels, iterations,
//                  tolerance, device, v_margin, v_weight, v_seed_weight, v_inner_weight, v_offset_weight, v_clearance, rounds, bend, stiff, min_gradient, focus, settle, barrier_reach, barrier_start, barrier_floor}; device is a CUDA device index, -1
//                  solves on CPU threads. H fibers fix the field at their winding; V fibers only
//                  bound it between their winding + v_margin and the next - v_margin (default 0)
//   slab           optional {start_cell, start_levels, refine, thick, tolerance, bend, bend_change, twist, stiff, straight, straight_reach, straight_smooth}: the field is solved on a grid that follows the sheets
//                  (vc_object_store/geometry/WindingSlab.hpp). Its first base is a section of the cylinder around the
//                  scroll axis fitted to the seed sheet's samples, `surface.step * refine` voxels between its points
//                  (default refine 8). A field of `start_levels` levels down to `start_cell` voxels (default 4 levels
//                  to 128) is solved over it and then over its own seed sheet, spread evenly; that one's seed sheet is
//                  the base of `field`, the solve in a slab reaching `thick` voxels (default 300) to either side. The
//                  surface is its seed sheet over the base nodes between the seed sheet's samples
//   band           optional {stages, levels, cells, border, tolerance, bend_change, twist, twist_free, pull, bend, fold, reach,
//                  shape, size_soft, size_firm, size_band}:
//                  instead of `slab`, the field is solved on the volume's own grid in a band around one surface
//                  that is carried from coarse to fine: a section of the cylinder around the scroll axis first,
//                  then, per stage, the field's own sheet. `stages` (default 4) stages, each with half the cell
//                  of the one before down to `field.cell`, of `levels` (2) levels; the band is `cells` (4) cells
//                  of each level around the surface, around the cylinder as far as the samples reach and
//                  `border` (300) voxels. `twist_free` > 0: the sheets' double bending (WindingFieldOptions::twistFree) past
//                  which `twist` costs no more, so ridges and domes the samples ask for stay. After each stage the surface gets twice the points and is fitted to
//                  the field's sheet (vc_object_store/geometry/WindingSlab.hpp, evenWindingSurface): its cells
//                  square (weight `shape`, 1), their size held softly (`size_soft` 0.2) up to `size_band` (0.1) of the step longer or
//                  shorter and firmly (`size_firm` 20) past it, `pull` (0.3) to the sheet, `bend` (1) against bending, `fold` (10) against
//                  quads folding onto each other; the pull lets go past `reach` (1) cells from the sheet. A
//                  crease takes its surface from the whole grid, not from quads stretched at it. A fitted surface that passes through itself is an error.
//   surface        optional {step, relax_sweeps}
//   render         optional {volume, cache_dir, level}: also writes render.tif, one page per layer
//                  (image editors show them as layers), at one pixel per voxel of pyramid level
//                  `level` (default 1) of the CT `volume`: "ct" sampled on the surface, "ct +N" / "ct -N" on
//                  the surface moved N level-0 voxels along its normal toward higher / lower windings (`offsets`,
//                  default -40 .. 40 in steps of 10), then the
//                  fibers of the seed's sheet drawn as lines over transparency: "h fibers" (the
//                  seed's own winding), "v fibers +0.5" and "v fibers -0.5" (the V fibers half a
//                  winding outside and inside)
//                  and profile_unrolled_column_NNN.tif for `unrolled_profiles` (default 5) evenly
//                  spaced surface columns: the column straightened out, x along it as in render.tif,
//                  y the distance from the surface along its normal, so the fit is the middle line.
//                  And profile.tif, the flat side view: the plane through the seed along the scroll
//                  axis and the sheet normal (it cuts across the H fibers), one pixel per level-0
//                  voxel, `profile_half_height` voxels to either side of the seed (default 400):
//                  "ct", the field's distance from the seed winding, its level sets, the seed's sheet, the H fibers as dots where they
//                  cross the plane and the V fibers within `profile_slab` voxels of it (default 40)
//   samples_table  true: also writes samples.txt, a line per sample: x y z, family (0 H, 1 V), its winding from
//                  the seed's, weight, whether the field reaches it, the field there and its slope per voxel;
//                  samples_fibers.txt, per sample its fiber's UUID and its index on the fiber (a `fiber` / `sample` seed); and
//                  surface_field.txt, a line per surface point: x y z, whether the field reaches it, the field there
//                  its slope per voxel and its gradient; and
//                  stages/stage_<cell>_{surface_before_fit,surface_after_fit,samples}.txt, the same of each band
//                  stage's field at its surface before and after the fit and at the samples (x y z, in the field,
//                  value, gradient)
//   workers        CPU threads (default 32)
//   output         directory: surface/ (tifxyz), report.json, render.tif, profile*.tif, and obj/:
//                  surface.obj (quads) and fibers_{h_seed,h_other,v_plus,v_minus,v_other}.obj
//                  (line segments), level-0 voxels; with `render` also ct+NNN_<output folder>_<id of its path>.obj / .mtl / .jpg: the
//                  surface moved NNN voxels along its normal, textured with the CT sampled there
#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"
#include "vc/fiber_tracer/FiberRibbonCrossings.hpp"

#include <vc_object_store/geometry/WindingField.hpp>
#include <vc_object_store/geometry/WindingSlab.hpp>
#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include <vc_object_store/objects/FiberGraphSolveExtension.hpp>
#include <vc_object_store/objects/ObjectCollection.hpp>
#include <vc_object_store/objects/UmbilicusFile.hpp>
#include <vc_reader/display.hpp>
#include <vc_reader/grid.hpp>
#include <vc_reader/image_write.hpp>
#include <vc_reader/tifxyz.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_object_store/ParallelFor.hpp>

#include <opencv2/imgproc.hpp>
#include <vc_object_store/geometry/TriangleDistance.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <future>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using vc::geometry::Point;

double seconds(const Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

Json readJson(const std::string& path)
{
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot read " + path);
    return Json::parse(stream);
}

Json percentiles(std::vector<double> values)
{
    Json out{{"count", values.size()}};
    if (values.empty()) return out;
    std::sort(values.begin(), values.end());
    const auto at = [&](double q) { return values[std::min(values.size() - 1, std::size_t(q * double(values.size())))]; };
    out["median"] = at(.5); out["p90"] = at(.9); out["p99"] = at(.99); out["max"] = values.back();
    return out;
}

// Grid position (column, row) of the surface point nearest to p: the nearest placed vertex, moved
// along the grid by p's offset from it measured in the vertex's own column and row steps.
// Also the distance from p to that vertex's tangent plane; false when no vertex is placed.
bool gridPosition(const vc::geometry::WindingSurface& surface, const Point& p, double& column, double& row, double& off)
{
    const auto at = [&](std::int64_t r, std::int64_t c) {
        const auto i = 3 * (r * surface.columns + c);
        return Point{surface.xyz[i], surface.xyz[i + 1], surface.xyz[i + 2]};
    };
    const auto valid = [&](std::int64_t r, std::int64_t c) {
        return r >= 0 && c >= 0 && r < surface.rows && c < surface.columns && surface.valid[r * surface.columns + c];
    };
    double best = std::numeric_limits<double>::infinity();
    std::int64_t bestRow = -1, bestColumn = -1;
    for (std::int64_t r = 0; r < surface.rows; ++r) for (std::int64_t c = 0; c < surface.columns; ++c) {
        if (!surface.valid[r * surface.columns + c]) continue;
        const auto v = at(r, c);
        const double d = (v[0]-p[0])*(v[0]-p[0]) + (v[1]-p[1])*(v[1]-p[1]) + (v[2]-p[2])*(v[2]-p[2]);
        if (d < best) { best = d; bestRow = r; bestColumn = c; }
    }
    if (bestRow < 0) return false;
    const auto v = at(bestRow, bestColumn);
    // The step to the next vertex along one grid axis, from whichever neighbours are placed.
    const auto step = [&](std::int64_t dr, std::int64_t dc, Point& out) {
        const bool next = valid(bestRow + dr, bestColumn + dc), previous = valid(bestRow - dr, bestColumn - dc);
        if (!next && !previous) return false;
        const auto a = previous ? at(bestRow - dr, bestColumn - dc) : v, b = next ? at(bestRow + dr, bestColumn + dc) : v;
        for (int k = 0; k < 3; ++k) out[k] = (b[k] - a[k]) / (next && previous ? 2. : 1.);
        return true;
    };
    Point alongColumn, alongRow;
    if (!step(0, 1, alongColumn) || !step(1, 0, alongRow)) return false;
    const Point d{p[0]-v[0], p[1]-v[1], p[2]-v[2]};
    const auto dot = [](const Point& a, const Point& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
    // d = a * alongColumn + b * alongRow + off * normal, solved in the tangent plane.
    const double cc = dot(alongColumn, alongColumn), rr = dot(alongRow, alongRow), cr = dot(alongColumn, alongRow);
    const double dc = dot(d, alongColumn), dr = dot(d, alongRow), det = cc*rr - cr*cr;
    if (!(det > 0)) return false;
    const double a = (dc*rr - dr*cr) / det, b = (dr*cc - dc*cr) / det;
    column = double(bestColumn) + a; row = double(bestRow) + b;
    Point rest;
    for (int k = 0; k < 3; ++k) rest[k] = d[k] - a*alongColumn[k] - b*alongRow[k];
    off = std::sqrt(dot(rest, rest));
    return true;
}

// The fraction of `values` not above `limit`.
double within(const std::vector<double>& values, double limit)
{
    return values.empty() ? 0. : double(std::count_if(values.begin(), values.end(), [&](double v) { return v <= limit; })) / double(values.size());
}

// The quads of the surface facing against the next one along their row or column: the surface folds over there.
// `first`, when given, takes the row and column of the first of them.
std::int64_t foldedQuads(const vc::geometry::WindingSurface& surface, std::array<std::int64_t,2>* first = nullptr)
{
    std::int64_t folded = 0;
    const std::int64_t quadRows = surface.rows - 1, quadColumns = surface.columns - 1;
    std::vector<Point> facing(std::size_t(quadRows * quadColumns), Point{0, 0, 0});
    for (std::int64_t r = 0; r < quadRows; ++r) for (std::int64_t c = 0; c < quadColumns; ++c) {
        const std::int64_t i = r*surface.columns + c;
        if (!surface.valid[i] || !surface.valid[i + 1] || !surface.valid[i + surface.columns] || !surface.valid[i + surface.columns + 1]) continue;
        Point a, b;
        for (int k = 0; k < 3; ++k) { a[k] = surface.xyz[3*(i + surface.columns + 1) + k] - surface.xyz[3*i + k]; b[k] = surface.xyz[3*(i + surface.columns) + k] - surface.xyz[3*(i + 1) + k]; }
        facing[r*quadColumns + c] = {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
    }
    const auto against = [&](std::int64_t i, std::int64_t j) { return facing[i][0]*facing[j][0] + facing[i][1]*facing[j][1] + facing[i][2]*facing[j][2] < 0; };
    for (std::int64_t r = 0; r < quadRows; ++r) for (std::int64_t c = 0; c < quadColumns; ++c) {
        if (!((c + 1 < quadColumns && against(r*quadColumns + c, r*quadColumns + c + 1)) || (r + 1 < quadRows && against(r*quadColumns + c, (r + 1)*quadColumns + c)))) continue;
        if (first && !folded) *first = {r, c};
        ++folded;
    }
    return folded;
}

// The surface's placed points and the quads between them, in level-0 voxels, for a mesh viewer.
void writeSurfaceObj(const std::filesystem::path& path, const vc::geometry::WindingSurface& surface)
{
    std::ofstream quads(path);
    quads.precision(9);
    std::vector<std::int64_t> number(surface.valid.size(), 0);
    std::int64_t vertices = 0;
    for (std::size_t i = 0; i < surface.valid.size(); ++i) {
        if (!surface.valid[i]) continue;
        number[i] = ++vertices;
        quads << "v " << surface.xyz[3*i] << ' ' << surface.xyz[3*i+1] << ' ' << surface.xyz[3*i+2] << '\n';
    }
    for (std::int64_t r = 0; r + 1 < surface.rows; ++r) for (std::int64_t c = 0; c + 1 < surface.columns; ++c) {
        const std::int64_t a = number[r*surface.columns + c], b = number[r*surface.columns + c + 1],
                           d = number[(r+1)*surface.columns + c], e = number[(r+1)*surface.columns + c + 1];
        if (a && b && d && e) quads << "f " << a << ' ' << b << ' ' << e << ' ' << d << '\n';
    }
    if (!quads.flush()) throw std::runtime_error("cannot write " + path.string());
}

int run(const std::string& configPath)
{
    const Json cfg = readJson(configPath);
    const auto workers = cfg.value("workers", std::size_t{32});
    Json timings = Json::object();

    // The volume: every fiber's strip samples (points and normals), packed.
    auto started = Clock::now();
    const auto file = vc::fiber_tracer::readFiberStripSampleFile(cfg.at("samples").get<std::string>());
    std::vector<vc::objects::FiberGraphUuid> ids;
    std::vector<std::int64_t> offsets{0};
    std::vector<std::size_t> fileIndex;
    std::vector<double> xyz, normals;
    for (std::size_t f = 0; f < file.ids.size(); ++f) {
        if (file.samples[f].size() < 2) continue;
        ids.push_back(file.ids[f]); fileIndex.push_back(f);
        for (const auto& sample : file.samples[f])
            for (int a = 0; a < 3; ++a) { xyz.push_back(sample.point[a]); normals.push_back(sample.normal[a]); }
        offsets.push_back(std::int64_t(xyz.size() / 3));
    }
    const std::size_t fibers = ids.size();
    timings["read_samples"] = seconds(started);

    // Its solve: family and winding per fiber; a fiber is used when the solve placed it in its largest component.
    started = Clock::now();
    std::vector<std::int64_t> winding(fibers, 0), family(fibers, 0);
    std::vector<std::uint8_t> use(fibers, 0);
    std::string windingRun;
    {
        vc::objects::OpenOptions storeOptions;
        storeOptions.readOnly = true;
        auto store = vc::objects::ObjectCollection::open(cfg.at("winding_store").get<std::string>(), storeOptions);
        const auto txn = store.read();
        windingRun = vc::objects::selectFiberGraphRun(store, txn, "winding",
            cfg.contains("winding_run") ? std::optional<std::string>(cfg.at("winding_run").get<std::string>()) : std::nullopt);
        const auto solved = vc::objects::readFiberGraphResultColumns(store, txn, windingRun);
        // Columns: family, enabled, normal_sign, selected_winding, component.
        std::map<vc::objects::FiberGraphUuid, std::size_t> rowOf;
        std::map<std::int64_t, std::int64_t> componentSize;
        for (std::size_t r = 0; r < solved.fiberUuids.size(); ++r) {
            rowOf[solved.fiberUuids[r]] = r;
            if (solved.valid[r][3] && solved.valid[r][4]) ++componentSize[solved.integers[r][4]];
        }
        if (componentSize.empty()) throw std::runtime_error("the winding run placed no fiber");
        const auto largest = std::max_element(componentSize.begin(), componentSize.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; })->first;
        for (std::size_t f = 0; f < fibers; ++f) {
            const auto found = rowOf.find(ids[f]);
            if (found == rowOf.end()) continue;
            const auto& values = solved.integers[found->second];
            const auto& valid = solved.valid[found->second];
            if (!(valid[0] && valid[1] && values[1] != 0 && (values[0] == 0 || values[0] == 1))) continue;
            if (!(valid[3] && valid[4] && values[4] == largest)) continue;
            family[f] = values[0]; winding[f] = values[3]; use[f] = 1;
        }
    }
    timings["read_solve"] = seconds(started);

    started = Clock::now();
    const auto umbilicus = vc::objects::readUmbilicusFile(cfg.at("umbilicus").get<std::string>());
    if (!umbilicus.metadataErrors.empty()) throw std::runtime_error("umbilicus metadata: " + umbilicus.metadataErrors.front());
    const vc::geometry::WindingSeam seam(umbilicus.points, -std::numbers::pi / 2, cfg.at("handedness").get<int>());
    const auto packed = vc::geometry::packWindingGeometry(offsets, xyz, seam, 0, workers);
    const vc::geometry::PackedFiberGeometry geometry(offsets, packed.arc.data(), packed.arc.size(), 1, xyz, packed.turns, seam);
    timings["pack"] = seconds(started);

    const auto seedId = vc::objects::fiberGraphUuid(cfg.at("fiber").get<std::string>());
    const auto seedAt = std::find(ids.begin(), ids.end(), seedId);
    if (seedAt == ids.end()) throw std::invalid_argument("the samples hold no fiber " + cfg.at("fiber").get<std::string>());
    const auto seedFiber = std::int64_t(seedAt - ids.begin());
    const auto seedSample = cfg.value("sample", std::int64_t{2});
    if (seedSample < 0 || seedSample >= offsets[seedFiber + 1] - offsets[seedFiber])
        throw std::invalid_argument("the seed fiber has no such sample");

    const double halfSize = cfg.value("half_size", 2500.), margin = cfg.value("margin", 300.), holdout = cfg.value("holdout", 0.);
    vc::geometry::WindingRegionOptions regionOptions;
    regionOptions.halfSize = halfSize + margin;
    regionOptions.windings = cfg.value("windings", regionOptions.windings);
    // Around the axis the region ends where the surface and its margin do, at the seed's distance from the axis.
    const double halfAround = cfg.value("half_around", halfSize);
    if (cfg.contains("half_around")) {
        if (!cfg.contains("slab") && !cfg.contains("band")) throw std::invalid_argument("half_around needs the slab or the band");
        const auto from = seam.relative(geometry.point(offsets[seedFiber] + seedSample));
        regionOptions.maxPhase = std::min(regionOptions.maxPhase, (halfAround + margin) / (2 * std::numbers::pi * std::hypot(from[0], from[1])));
    }
    regionOptions.workers = workers;
    started = Clock::now();
    const auto region = vc::geometry::windingRegion(geometry, winding, family, use, seedFiber, offsets[seedFiber] + seedSample, regionOptions);
    timings["region"] = seconds(started);
    const std::size_t samples = region.value.size();
    const auto distanceToSeed = [&](std::size_t i) {
        double squared = 0;
        for (int a = 0; a < 3; ++a) squared += (region.xyz[3*i + a] - region.center[a]) * (region.xyz[3*i + a] - region.center[a]);
        return std::sqrt(squared);
    };
    const Json fieldCfg = cfg.value("field", Json::object());
    // The device starts up while the samples are read.
    std::future<void> deviceStart;
    if (const int device = fieldCfg.value("device", -1); device >= 0)
        deviceStart = std::async(std::launch::async, [device] { vc::geometry::startWindingFieldDevice(device); });
    // The stored normals are signed inward; the windings rise outward, against them.
    const double rising = -1;
    // The samples solved with: all of the region but the held-out ones; each also gives its strip normal.
    std::vector<std::uint8_t> held(samples, 0);
    std::vector<double> solveXyz, solveValue, solveWeight, solveNormal, normalXyz, normalWeight;
    std::vector<double> boundXyz, boundLow, boundHigh, boundWeight;
    // V fibers stay this many windings clear of the two H layers they lie between.
    const double vMargin = fieldCfg.value("v_margin", 0.);
    if (!(vMargin >= 0 && vMargin < .5)) throw std::runtime_error("field.v_margin must be in [0, 0.5)");
    // The H layer under a V sample: with v_clearance 0 its value at the measured distance (weight factor
    // v_offset_weight); with v_clearance > 0 only kept that fraction of the measured distance away from the sample.
    const double vOffsetWeight = fieldCfg.value("v_offset_weight", 1.), vClearance = fieldCfg.value("v_clearance", 0.);
    // Factor on the weight of every V bound.
    const double vWeight = fieldCfg.value("v_weight", 1.);
    // The V fibers of the seed's own winding bound the seed sheet itself: their rows can weigh less than the others'.
    const double vSeedWeight = fieldCfg.value("v_seed_weight", 1.);
    // And those of the winding inside it, which bound the seed sheet from its other side.
    const double vInnerWeight = fieldCfg.value("v_inner_weight", 1.);
    if (!(vSeedWeight >= 0) || !(vInnerWeight >= 0)) throw std::runtime_error("field.v_seed_weight and field.v_inner_weight must be >= 0");
    if (!(vWeight >= 0) || !(vOffsetWeight >= 0) || !(vClearance >= 0 && vClearance <= 1)) throw std::runtime_error("field.v_offset_weight must be >= 0 and field.v_clearance in [0, 1]");
    if (family[seedFiber] != 0) throw std::runtime_error("the seed fiber is a V fiber: only H windings have a field value to trace");

    // Where the H layer of its own winding lies under each V sample: `lift` is the signed distance to it
    // along the sample's stored normal. Measured where H fibers of that winding cross the V fiber's ribbon
    // (the surface through the fiber along its normals), and between the crossings interpolated along
    // the fiber; beyond the last crossing its value. A V fiber without a crossing takes, at each sample,
    // the mean of the nearest V sample of its winding with a measured lift on either side of it in the sheet.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> lift(samples, nan);
    Json liftReport;
    {
        started = Clock::now();
        std::vector<std::int64_t> local(fibers, -1), regionFibers;
        for (const auto f : region.fiber) if (local[f] < 0) { local[f] = std::int64_t(regionFibers.size()); regionFibers.push_back(f); }
        std::vector<std::vector<vc::fiber_tracer::FiberStripSample>> strips;
        for (const auto f : regionFibers) strips.push_back(file.samples[fileIndex[f]]);
        std::vector<double> label(xyz.size() / 3, nan);
        for (std::size_t i = 0; i < samples; ++i) label[region.point[i]] = region.value[i];
        vc::fiber_tracer::FiberRibbonOptions ribbon;
        ribbon.halfHeight = fieldCfg.value("spacing", vc::geometry::WindingFieldOptions{}.spacing);
        ribbon.threads = unsigned(workers);
        const auto crossings = vc::fiber_tracer::fiberRibbonCrossings(strips, ribbon);
        // The packed point of a region fiber nearest to an arc on it.
        const auto nearest = [&](std::int64_t fiber, double arc) {
            const auto& strip = strips[fiber];
            std::size_t at = std::size_t(std::lower_bound(strip.begin(), strip.end(), arc, [](const auto& s, double v) { return s.arc < v; }) - strip.begin());
            if (at == strip.size() || (at > 0 && arc - strip[at-1].arc < strip[at].arc - arc)) --at;
            return offsets[regionFibers[fiber]] + std::int64_t(at);
        };
        std::vector<std::vector<std::pair<double,double>>> knots(regionFibers.size());
        std::vector<double> above, below;
        for (const auto& crossing : crossings) {
            if (family[regionFibers[crossing.ribbon]] != 1 || family[regionFibers[crossing.fiber]] != 0) continue;
            // Only the H fibers of the V fiber's own winding: the layer it lies on. Those of the next winding are only measured.
            const double own = label[nearest(crossing.ribbon, crossing.ribbonArc)] - regionOptions.perpendicularOffset, other = label[nearest(crossing.fiber, crossing.fiberArc)];
            if (own + 1 == other) below.push_back(rising * crossing.height);
            if (!(own == other)) continue;
            knots[crossing.ribbon].push_back({crossing.ribbonArc, crossing.height});
            above.push_back(-rising * crossing.height);
        }
        std::size_t with = 0, without = 0, interpolated = 0, borrowed = 0;
        for (std::size_t l = 0; l < knots.size(); ++l) {
            std::sort(knots[l].begin(), knots[l].end());
            if (family[regionFibers[l]] == 1) ++(knots[l].empty() ? without : with);
        }
        std::vector<std::size_t> open, measured;
        for (std::size_t i = 0; i < samples; ++i) {
            const auto f = region.fiber[i];
            if (family[f] != 1) continue;
            const auto& knot = knots[local[f]];
            if (knot.empty()) { open.push_back(i); continue; }
            const double arc = strips[local[f]][region.point[i] - offsets[f]].arc;
            const auto after = std::lower_bound(knot.begin(), knot.end(), arc, [](const auto& k, double v) { return k.first < v; });
            if (after == knot.begin()) lift[i] = knot.front().second;
            else if (after == knot.end()) lift[i] = knot.back().second;
            else {
                const auto before = after - 1;
                lift[i] = before->second + (after->second - before->second) * (arc - before->first) / (after->first - before->first);
            }
            measured.push_back(i); ++interpolated;
        }
        vc::objects::parallelFor(open.size(), workers, [&](std::size_t k) {
            const std::size_t i = open[k];
            const auto f = region.fiber[i];
            const std::int64_t point = region.point[i], before = std::max(offsets[f], point - 1), after = std::min(offsets[f+1] - 1, point + 1);
            // Across the fiber within the sheet: normal x tangent.
            const double n[3] = {normals[3*point], normals[3*point+1], normals[3*point+2]};
            const double t[3] = {xyz[3*after] - xyz[3*before], xyz[3*after+1] - xyz[3*before+1], xyz[3*after+2] - xyz[3*before+2]};
            const double across[3] = {n[1]*t[2] - n[2]*t[1], n[2]*t[0] - n[0]*t[2], n[0]*t[1] - n[1]*t[0]};
            double best[2] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()}, value[2] = {nan, nan};
            for (const std::size_t j : measured) {
                if (region.value[j] != region.value[i]) continue;
                double squared = 0, side = 0;
                for (int a = 0; a < 3; ++a) {
                    const double d = region.xyz[3*j + a] - region.xyz[3*i + a];
                    squared += d * d; side += d * across[a];
                }
                const int s = side > 0;
                if (squared < best[s]) { best[s] = squared; value[s] = lift[j]; }
            }
            const int found = std::isfinite(value[0]) + std::isfinite(value[1]);
            if (found) lift[i] = ((std::isfinite(value[0]) ? value[0] : 0.) + (std::isfinite(value[1]) ? value[1] : 0.)) / found;
        });
        for (const std::size_t i : open) borrowed += std::isfinite(lift[i]);
        liftReport = Json{{"crossings", above.size()}, {"v_fibers_with_crossing", with}, {"v_fibers_without_crossing", without},
                          {"v_samples_interpolated", interpolated}, {"v_samples_from_neighbour_fibers", borrowed},
                          {"v_samples_without", open.size() - borrowed}, {"v_above_h_voxels", percentiles(above)},
                          {"v_below_next_h_voxels", percentiles(below)}};
        // Counts per 10 voxels from -80 to 80.
        const auto histogram = [](const std::vector<double>& values) {
            std::vector<std::size_t> bins(16, 0);
            for (const double v : values) ++bins[std::size_t(std::clamp(std::floor(v / 10) + 8, 0., 15.))];
            return bins;
        };
        liftReport["v_above_h_voxels"]["per_10_voxels_from_minus_80"] = histogram(above);
        liftReport["v_below_next_h_voxels"]["per_10_voxels_from_minus_80"] = histogram(below);
        std::sort(above.begin(), above.end());
        if (!above.empty()) { liftReport["v_above_h_voxels"]["p10"] = above[above.size() / 10]; liftReport["v_above_h_voxels"]["min"] = above.front(); }
        timings["v_offsets"] = seconds(started);
    }
    std::size_t liftedOutside = 0;
    for (std::size_t i = 0; i < samples; ++i) {
        held[i] = holdout > 0 && region.value[i] == 0 && distanceToSeed(i) <= holdout;
        if (held[i]) continue;
        normalXyz.insert(normalXyz.end(), region.xyz.begin() + 3*i, region.xyz.begin() + 3*i + 3);
        normalWeight.push_back(region.weight[i]);
        if (family[region.fiber[i]] == 0) {
            solveXyz.insert(solveXyz.end(), region.xyz.begin() + 3*i, region.xyz.begin() + 3*i + 3);
            solveValue.push_back(region.value[i]); solveWeight.push_back(region.weight[i]);
        } else {
            // A V fiber has no value of its own: it lies between its winding and the next one.
            boundXyz.insert(boundXyz.end(), region.xyz.begin() + 3*i, region.xyz.begin() + 3*i + 3);
            boundLow.push_back(region.value[i] - regionOptions.perpendicularOffset + vMargin);
            boundHigh.push_back(region.value[i] - regionOptions.perpendicularOffset + 1 - vMargin);
            const double ownWeight = (region.value[i] == regionOptions.perpendicularOffset ? vSeedWeight : region.value[i] == regionOptions.perpendicularOffset - 1 ? vInnerWeight : 1.) * vWeight * region.weight[i];
            boundWeight.push_back(ownWeight);
            // And where its H layer lies under it, that layer's value.
            if (std::isfinite(lift[i])) {
                double at[3]; bool inside = true;
                for (int a = 0; a < 3; ++a) {
                    at[a] = region.xyz[3*i + a] + (vClearance > 0 ? vClearance : 1.) * lift[i] * normals[3*region.point[i] + a];
                    inside &= std::abs(at[a] - region.center[a]) < regionOptions.halfSize;
                }
                if (!inside) ++liftedOutside;
                else if (vClearance > 0) {
                    boundXyz.insert(boundXyz.end(), at, at + 3);
                    boundLow.push_back(boundLow.back()); boundHigh.push_back(boundHigh.back());
                    boundWeight.push_back(ownWeight);
                } else if (vOffsetWeight > 0) {
                    solveXyz.insert(solveXyz.end(), at, at + 3);
                    solveValue.push_back(region.value[i] - regionOptions.perpendicularOffset); solveWeight.push_back(vOffsetWeight * region.weight[i]);
                }
            }
        }
        for (int a = 0; a < 3; ++a) solveNormal.push_back(rising * normals[3*region.point[i] + a]);
    }

    vc::geometry::WindingFieldOptions fieldOptions;
    fieldOptions.cell = fieldCfg.value("cell", fieldOptions.cell);
    fieldOptions.spacing = fieldCfg.value("spacing", fieldOptions.spacing);
    fieldOptions.normalWeight = fieldCfg.value("normal_weight", fieldOptions.normalWeight);
    fieldOptions.maskRadius = fieldCfg.value("mask_radius", fieldOptions.maskRadius);
    fieldOptions.levels = fieldCfg.value("levels", fieldOptions.levels);
    fieldOptions.iterations = fieldCfg.value("iterations", fieldOptions.iterations);
    fieldOptions.tolerance = fieldCfg.value("tolerance", fieldOptions.tolerance);
    fieldOptions.device = fieldCfg.value("device", fieldOptions.device);
    fieldOptions.coarse = fieldCfg.value("coarse", fieldOptions.coarse);
    if (fieldCfg.contains("grade")) {
        // Graded layers across the sheets, around the slab's base.
        if (!cfg.contains("slab")) throw std::invalid_argument("field.grade needs the slab");
        const auto& grade = fieldCfg.at("grade");
        fieldOptions.grade.step = grade.at("step").get<double>(); fieldOptions.grade.growth = grade.at("growth").get<double>();
    }
    fieldOptions.progress = [](const std::string& where) {
        std::cerr << std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()) << " " << where << std::endl;
    };
    fieldOptions.rounds = fieldCfg.value("rounds", fieldOptions.rounds);
    fieldOptions.bend = fieldCfg.value("bend", fieldOptions.bend);
    fieldOptions.stiff = fieldCfg.value("stiff", fieldOptions.stiff);
    fieldOptions.minGradient = fieldCfg.value("min_gradient", fieldOptions.minGradient);
    fieldOptions.focus = fieldCfg.value("focus", fieldOptions.focus);
    fieldOptions.barrierFloor = fieldCfg.value("barrier_floor", fieldOptions.barrierFloor);
    fieldOptions.settle = fieldCfg.value("settle", fieldOptions.settle);
    fieldOptions.barrierReach = fieldCfg.value("barrier_reach", fieldOptions.barrierReach);
    fieldOptions.barrierStart = fieldCfg.value("barrier_start", fieldOptions.barrierStart);
    fieldOptions.workers = workers;
    Point low, high;
    for (int a = 0; a < 3; ++a) { low[a] = region.center[a] - regionOptions.halfSize; high[a] = region.center[a] + regionOptions.halfSize; }
    if (deviceStart.valid()) deviceStart.get();
    vc::geometry::WindingSurfaceOptions surfaceOptions;
    const Json surfaceCfg = cfg.value("surface", Json::object());
    surfaceOptions.step = surfaceCfg.value("step", surfaceOptions.step);
    surfaceOptions.relaxSweeps = surfaceCfg.value("relax_sweeps", surfaceOptions.relaxSweeps);
    surfaceOptions.radius = std::int64_t(std::llround(halfSize / surfaceOptions.step));
    // Columns run around the scroll (across the axis and the seed's radius), rows along its axis.
    const auto radial = seam.relative(region.center);
    const Point along{-radial[1], radial[0], 0};
    vc::geometry::WindingField field;
    std::optional<vc::geometry::WindingSlab> slab;
    Json bandStages = Json::array();
    vc::geometry::WindingSurface surface;
    if (cfg.contains("slab")) {
        const Json slabCfg = cfg.at("slab");
        vc::geometry::WindingSlabOptions slabOptions;
        slabOptions.cell = surfaceOptions.step;
        slabOptions.refine = slabCfg.value("refine", slabOptions.refine);
        slabOptions.thick = slabCfg.value("thick", 300.);
        slabOptions.workers = workers;
        // The seed sheet placed roughly, by a coarse field.
        started = Clock::now();
        auto startField = fieldOptions;
        startField.cell = slabCfg.value("start_cell", 128.);
        startField.levels = slabCfg.value("start_levels", 4);
        startField.grade = {};
        // The field on the slab starts near its solution and its Newton steps are cut short at the limits: a
        // looser solve of each costs it nothing. The coarse fields before it only place its base.
        auto slabField = fieldOptions;
        slabField.tolerance = slabCfg.value("tolerance", .1);
        startField.tolerance = slabField.tolerance;
        // In the slab the axes are around the scroll axis, along it and across the sheets.
        slabField.stiff = slabCfg.value("stiff", fieldOptions.stiff);
        slabField.bend = slabCfg.value("bend", fieldOptions.bend);
        // Lines of samples crease a field held by its curvature alone; the change of the curvature spreads the bending out.
        slabField.bendChange = slabCfg.value("bend_change", 3e-4);
        slabField.twist = slabCfg.value("twist", .1);
        slabField.straight = slabCfg.value("straight", 0.);
        slabField.straightReach = slabCfg.value("straight_reach", slabField.straightReach);
        slabField.straightSmooth = slabCfg.value("straight_smooth", slabField.straightSmooth);
        // The first base: the cylinder around the scroll axis through the seed sheet's samples. The sheet of the
        // field solved coarsely over it is the base of the slab proper.
        std::vector<double> sheetXyz;
        for (std::size_t i = 0; i < solveValue.size(); ++i)
            if (solveValue[i] == 0) sheetXyz.insert(sheetXyz.end(), solveXyz.begin() + 3*i, solveXyz.begin() + 3*i + 3);
        auto startOptions = slabOptions;
        startOptions.cell = surfaceOptions.step * slabOptions.refine;
        startOptions.refine = 1;
        startOptions.thick = 0;
        const auto startRows = std::int64_t(std::ceil((halfSize + margin) / startOptions.cell)), startColumns = std::int64_t(std::ceil((halfAround + margin) / startOptions.cell));
        const auto cylinder = vc::geometry::cylinderSection(sheetXyz, [&](const Point& p) { return seam.relative(p); }, region.center, startOptions.cell, startRows, startColumns);
        // Twice: over the cylinder, then over the sheet that gave. The grid of each is stretched where the sheet
        // leans against its base, so its points are spread evenly again.
        auto start = cylinder;
        vc::geometry::WindingSlab rough;
        vc::geometry::WindingSurface read;
        for (int round = 0; round < 2; ++round) {
            // Over its own sheet the field starts close: the two coarsest levels have nothing left to place.
            // And the sheet is within a cell or two of the base: the slab over it is that thin.
            if (round) { startField.levels = std::max(1, startField.levels - 2); startOptions.thick = 2 * startOptions.cell; }
            rough = vc::geometry::solveWindingSlab(solveXyz, solveValue, solveWeight, boundXyz, boundLow, boundHigh, boundWeight, start, startOptions, startField);
            read = rough.surface(startRows, startColumns, 0, true);
            start = vc::geometry::evenWindingSurface(read, startOptions.cell, workers);
        }
        timings["start_field"] = seconds(started);
        started = Clock::now();
        timings["start_surface"] = seconds(started);
        started = Clock::now();
        slab = vc::geometry::solveWindingSlab(solveXyz, solveValue, solveWeight, boundXyz, boundLow, boundHigh, boundWeight, start, slabOptions, slabField);
        timings["field"] = seconds(started);
        started = Clock::now();
        surface = slab->surface(surfaceOptions.radius, std::int64_t(std::llround(halfAround / surfaceOptions.step)));
        timings["surface"] = seconds(started);
    } else if (cfg.contains("band")) {
        // The field on the volume's own grid, over the nodes within `distance` of a reference surface that is carried
        // from scale to scale: the cylinder around the scroll axis through the seed sheet's samples first; then, per
        // stage, the field is solved around it, the sheet is read off it, refined twofold and its grid evened.
        const Json bandCfg = cfg.at("band");
        const int stages = bandCfg.value("stages", 4);
        if (stages < 1) throw std::invalid_argument("band.stages must be at least 1");
        started = Clock::now();
        std::vector<double> sheetXyz;
        for (std::size_t i = 0; i < solveValue.size(); ++i)
            if (solveValue[i] == 0) sheetXyz.insert(sheetXyz.end(), solveXyz.begin() + 3*i, solveXyz.begin() + 3*i + 3);
        const double coarseStep = surfaceOptions.step * double(1 << (stages - 1));
        auto reference = vc::geometry::cylinderSection(sheetXyz, [&](const Point& p) { return seam.relative(p); }, region.center, coarseStep,
                                                       std::int64_t(std::ceil((halfSize + margin) / coarseStep)), std::int64_t(std::ceil((halfAround + margin) / coarseStep)));
        double solving = 0, reading = 0;
        // The first band, around the cylinder: as far as the samples and bounds reach from it toward rising and
        // toward falling windings, and a border.
        double farthest = 0, farthestUnder = 0;
        {
            std::vector<double> far(solveValue.size() + boundLow.size(), 0.);
            vc::objects::parallelFor(far.size(), workers, [&](std::size_t i) {
                const double* p = i < solveValue.size() ? &solveXyz[3*i] : &boundXyz[3*(i - solveValue.size())];
                double least = std::numeric_limits<double>::infinity();
                std::size_t at = 0;
                for (std::size_t k = 0; k < reference.valid.size(); ++k) {
                    const double dx = p[0] - reference.xyz[3*k], dy = p[1] - reference.xyz[3*k + 1], dz = p[2] - reference.xyz[3*k + 2];
                    if (dx*dx + dy*dy + dz*dz < least) { least = dx*dx + dy*dy + dz*dz; at = k; }
                }
                // The side: the cylinder's windings rise away from the scroll axis.
                const auto out = seam.relative(Point{reference.xyz[3*at], reference.xyz[3*at + 1], reference.xyz[3*at + 2]});
                const bool rising = (p[0] - reference.xyz[3*at]) * out[0] + (p[1] - reference.xyz[3*at + 1]) * out[1] > 0;
                far[i] = (rising ? 1. : -1.) * std::sqrt(least);
            });
            for (const double d : far) { farthest = std::max(farthest, d); farthestUnder = std::max(farthestUnder, -d); }
        }
        // The sheet is as far from the cylinder as its samples: the first field is over a section that much larger,
        // so that it is over all of the sheet.
        const double beside = margin + std::max(farthest, farthestUnder);
        const auto wide = vc::geometry::cylinderSection(sheetXyz, [&](const Point& p) { return seam.relative(p); }, region.center, coarseStep,
                                                        std::int64_t(std::ceil((halfSize + beside) / coarseStep)), std::int64_t(std::ceil((halfAround + beside) / coarseStep)));
        // The points of the surface that are on the field's sheet: one where the field ends before the sheet is not.
        std::vector<std::uint8_t> onSheet;
        std::vector<int> schedule;
        for (int stage = stages - 1; stage >= 0; --stage) schedule.push_back(stage);
        for (std::size_t turn = 0; turn < schedule.size(); ++turn) {
            const int stage = schedule[turn], next = turn + 1 < schedule.size() ? schedule[turn + 1] : -1;
            auto options = fieldOptions;
            options.cell = fieldOptions.cell * double(1 << stage);
            options.levels = bandCfg.value("levels", 2);
            // The terms of the slab's field: the change of the curvature and the double bending of the sheets.
            options.bendChange = bandCfg.value("bend_change", 3e-4);
            options.twist = bandCfg.value("twist", .1);
            options.twistFree = bandCfg.value("twist_free", 0.);
            options.tolerance = bandCfg.value("tolerance", .1);
            options.start = turn ? &reference : &wide;
            // Around the cylinder the band holds all the samples; around a sheet of the field it is a few cells of each level.
            if (!turn) { options.band = farthest + bandCfg.value("border", 300.); options.bandUnder = farthestUnder + bandCfg.value("border", 300.); }
            else options.bandCells = bandCfg.value("cells", 4.);
            const auto solveStarted = Clock::now();
            const auto before = std::move(field);
            if (turn) options.before = &before;
            field = vc::geometry::solveWindingField(solveXyz, solveValue, solveWeight, boundXyz, boundLow, boundHigh, boundWeight,
                                                    normalXyz, solveNormal, normalWeight, low, high, options);
            const double solved = seconds(solveStarted);
            const auto readStarted = Clock::now();
            Json levelsNow = Json::array();
            for (const auto& level : field.levels) levelsNow.push_back({{"cell", level.cell}, {"solved_nodes", level.solvedNodes}, {"rounds", level.rounds}, {"iterations", level.iterations}, {"solve_seconds", level.solveSeconds}});
            // The surface for the stage after: with twice the points when that is a finer one; its grid evened and
            // its points on the field's sheet, both at once.
            const double stepAfter = surfaceOptions.step * double(1 << std::max(next, 0));
            // A surface that folds over or passes through itself is an error at the step that made it.
            // (`must` not: the refined surface is the fit's start only, and swings through itself past a sharp crease.)
            const auto whole = [&](const vc::geometry::WindingSurface& made, const char* step, bool must) {
                std::array<std::int64_t,2> first{0, 0};
                const auto folded = foldedQuads(made, &first);
                const auto through = vc::geometry::windingSurfaceSelfIntersections(made, workers);
                // How even and how smooth it is: its edges against the step, and the turn from quad to quad.
                std::vector<double> edges, turns;
                {
                    const auto at = [&](std::int64_t r, std::int64_t c) { const std::size_t i = std::size_t(r*made.columns + c); return Point{made.xyz[3*i], made.xyz[3*i + 1], made.xyz[3*i + 2]}; };
                    const auto in = [&](std::int64_t r, std::int64_t c) { return r >= 0 && c >= 0 && r < made.rows && c < made.columns && made.valid[std::size_t(r*made.columns + c)]; };
                    const auto minus = [](const Point& a, const Point& b) { return Point{a[0]-b[0], a[1]-b[1], a[2]-b[2]}; };
                    const auto length = [](const Point& a) { return std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]); };
                    const auto quad = [&](std::int64_t r, std::int64_t c, Point& normal) {
                        if (!in(r, c) || !in(r, c + 1) || !in(r + 1, c) || !in(r + 1, c + 1)) return false;
                        const Point a = minus(at(r + 1, c + 1), at(r, c)), b = minus(at(r + 1, c), at(r, c + 1));
                        normal = {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
                        const double size = length(normal);
                        if (!(size > 0)) return false;
                        for (auto& v : normal) v /= size;
                        return true;
                    };
                    for (std::int64_t r = 0; r < made.rows; ++r) for (std::int64_t c = 0; c < made.columns; ++c) {
                        if (in(r, c) && in(r, c + 1)) edges.push_back(length(minus(at(r, c + 1), at(r, c))));
                        if (in(r, c) && in(r + 1, c)) edges.push_back(length(minus(at(r + 1, c), at(r, c))));
                        Point here, beside;
                        if (!quad(r, c, here)) continue;
                        for (const auto [dr, dc] : {std::pair{0, 1}, std::pair{1, 0}})
                            if (quad(r + dr, c + dc, beside)) turns.push_back(std::acos(std::clamp(here[0]*beside[0] + here[1]*beside[1] + here[2]*beside[2], -1., 1.)) * 180 / std::numbers::pi);
                    }
                    std::sort(edges.begin(), edges.end()); std::sort(turns.begin(), turns.end());
                }
                std::cerr << "band stage, " << options.cell << "-voxel cell, surface " << step << ": " << made.rows << " x " << made.columns << " points, " << folded
                          << " folded quads, " << through << " pairs of triangles through each other";
                if (!edges.empty() && !turns.empty())
                    std::cerr << "; edges min/median/max " << edges.front() << " / " << edges[edges.size() / 2] << " / " << edges.back() << " voxels; turn between quads beside each other median/p99/max "
                              << turns[turns.size() / 2] << " / " << turns[turns.size() * 99 / 100] << " / " << turns.back() << " degrees";
                std::cerr << std::endl;
                {
                    std::string name = "stage_" + std::to_string(int(options.cell)) + "_" + step + ".obj";
                    std::replace(name.begin(), name.end(), ' ', '_');
                    const auto folder = std::filesystem::path(cfg.at("output").get<std::string>()) / "obj";
                    std::filesystem::create_directories(folder);
                    writeSurfaceObj(folder / name, made);
                }
                // A sheet with a sharp crease turns more than 90 degrees from one quad to the next without being broken:
                // those are reported, as for the surface at the end. A surface through itself is an error.
                if (!through || !must) return;
                const std::filesystem::path broken = std::filesystem::path(cfg.at("output").get<std::string>()) / "obj" / "broken_surface.obj";
                std::filesystem::create_directories(broken.parent_path());
                writeSurfaceObj(broken, made);
                    throw std::runtime_error(std::string("the band's surface is broken ") + step + " of the " + std::to_string(options.cell) + "-voxel stage: " + std::to_string(folded) +
                                             " folded quads (the first at row " + std::to_string(first[0]) + ", column " + std::to_string(first[1]) + " of " + std::to_string(made.rows) + " x " +
                                             std::to_string(made.columns) + "), " + std::to_string(through) + " pairs of triangles through each other; written to " + broken.string());
            };
            if (next >= 0 && next != stage) { reference = vc::geometry::refineWindingSurface(reference, 2); whole(reference, "after its refinement", false); }
            // With `samples_table`: this stage's field at the surface's points before and after the fit and at the samples.
            const auto fieldAt = [&](const char* name, const std::vector<double>& xyz) {
                if (!cfg.value("samples_table", false)) return;
                const std::filesystem::path folder = std::filesystem::path(cfg.at("output").get<std::string>()) / "stages";
                std::filesystem::create_directories(folder);
                std::ofstream out(folder / ("stage_" + std::to_string(int(options.cell)) + "_" + name + ".txt"));
                out.precision(9);
                for (std::size_t i = 0; 3*i < xyz.size(); ++i) {
                    double value = 0; Point gradient{};
                    const bool inside = field.sample({xyz[3*i], xyz[3*i+1], xyz[3*i+2]}, value, gradient);
                    out << xyz[3*i] << ' ' << xyz[3*i+1] << ' ' << xyz[3*i+2] << ' ' << inside << ' ' << (inside ? value : 0.) << ' ' << (inside ? gradient[0] : 0.) << ' '
                        << (inside ? gradient[1] : 0.) << ' ' << (inside ? gradient[2] : 0.) << '\n';
                }
            };
            fieldAt("surface_before_fit", reference.xyz);
            fieldAt("samples", region.xyz);
            const vc::geometry::WindingSurfaceCells cellDefaults;
            reference = vc::geometry::evenWindingSurface(reference, stepAfter, workers, &field, 0, fieldOptions.spacing, bandCfg.value("pull", .3), bandCfg.value("bend", 1.), bandCfg.value("fold", 10.), bandCfg.value("reach", 1.) * options.cell,
                                                           vc::geometry::WindingSurfaceCells{bandCfg.value("shape", cellDefaults.shape), bandCfg.value("size_soft", cellDefaults.soft), bandCfg.value("size_firm", cellDefaults.firm), bandCfg.value("size_band", cellDefaults.band)}, &onSheet, fieldOptions.device);
            std::cerr << "band stage, " << options.cell << "-voxel cell: " << std::count(onSheet.begin(), onSheet.end(), 1) << " of the surface's " << onSheet.size() << " points are on the sheet, "
                      << std::count(reference.valid.begin(), reference.valid.end(), 1) << " in the field" << std::endl;
            fieldAt("surface_after_fit", reference.xyz);
            whole(reference, "after its fit to the field", true);
            // How even its grid is and how far from the sheet its points are.
            std::vector<double> edges, off;
            for (std::int64_t r = 0; r < reference.rows; ++r) for (std::int64_t c = 0; c < reference.columns; ++c) {
                const std::size_t i = std::size_t(r * reference.columns + c);
                const auto at = [&](std::size_t k) { return Point{reference.xyz[3*k], reference.xyz[3*k + 1], reference.xyz[3*k + 2]}; };
                const auto apart = [&](const Point& a, const Point& b) { return std::sqrt((a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1]) + (a[2]-b[2])*(a[2]-b[2])); };
                double value; Point gradient;
                if (field.sample(at(i), value, gradient)) off.push_back(std::abs(value));
                if (c + 1 < reference.columns) edges.push_back(apart(at(i), at(i + 1)));
                if (r + 1 < reference.rows) edges.push_back(apart(at(i), at(i + std::size_t(reference.columns))));
            }
            const auto quantiles = [](std::vector<double>& of) {
                if (of.empty()) return Json::array();
                std::sort(of.begin(), of.end());
                return Json::array({of[of.size() / 100], of[of.size() / 2], of[of.size() * 99 / 100], of.back()});
            };
            bandStages.push_back({{"cell", options.cell}, {"band_voxels", options.band}, {"band_under_voxels", options.bandUnder}, {"band_cells", options.bandCells}, {"solve_seconds", solved}, {"refine_even_seconds", seconds(readStarted)}, {"surface_step_after", stepAfter},
                                  {"surface_rows", reference.rows}, {"surface_columns", reference.columns}, {"surface_points_in_field", std::int64_t(off.size())}, {"surface_points_within_half_a_step_of_the_sheet", std::int64_t(std::count(onSheet.begin(), onSheet.end(), 1))},
                                  {"surface_edge_voxels_p1_median_p99_max", quantiles(edges)}, {"surface_off_sheet_windings_abs_p1_median_p99_max", quantiles(off)},
                                  {"levels", levelsNow}});
            solving += solved; reading += seconds(readStarted);
        }
        timings["field"] = solving; timings["surface"] = reading;
        // The part asked for, around the centre.
        const std::int64_t rowRadius = surfaceOptions.radius, columnRadius = std::int64_t(std::llround(halfAround / surfaceOptions.step));
        const std::int64_t centreRow = (reference.rows - 1) / 2, centreColumn = (reference.columns - 1) / 2;
        if (rowRadius > centreRow || columnRadius > centreColumn) throw std::runtime_error("the band's reference surface does not reach as far as the surface asked for");
        surface.rows = 2 * rowRadius + 1; surface.columns = 2 * columnRadius + 1;
        surface.xyz.resize(std::size_t(surface.rows * surface.columns * 3)); surface.valid.resize(std::size_t(surface.rows * surface.columns));
        for (std::int64_t r = 0; r < surface.rows; ++r) for (std::int64_t c = 0; c < surface.columns; ++c) {
            const std::size_t from = std::size_t((centreRow - rowRadius + r) * reference.columns + centreColumn - columnRadius + c), to = std::size_t(r * surface.columns + c);
            std::copy(reference.xyz.begin() + 3*from, reference.xyz.begin() + 3*from + 3, surface.xyz.begin() + 3*to);
            // A point off the sheet stays: its distance is an error of the fit.
            surface.valid[to] = reference.valid[from];
        }
        surface.rejected = reference.rejected;
    } else {
        started = Clock::now();
        field = vc::geometry::solveWindingField(solveXyz, solveValue, solveWeight, boundXyz, boundLow, boundHigh, boundWeight,
                                                normalXyz, solveNormal, normalWeight, low, high, fieldOptions);
        timings["field"] = seconds(started);
        started = Clock::now();
        surface = vc::geometry::traceWindingSurface(field, region.center, along, surfaceOptions);
        timings["surface"] = seconds(started);
    }
    // The winding number and its gradient at a level-0 point.
    const auto windingAt = [&](const Point& p, double& value, Point& gradient) {
        return slab ? slab->sample(p, value, gradient) : field.sample(p, value, gradient);
    };
    const auto& fieldLevels = slab ? slab->field.levels : field.levels;

    // Field value against the solve's label at the samples, per family, and the left-out samples'
    // distance to the solved sheet (to first order: value over slope).
    std::vector<double> residual[2], spacing, holdoutDistance, sheetDistance;
    // Samples of the other sheets within the surface's extent, by label: how many there are and how many
    // the solved seed sheet passes on the wrong side of (the field's sign there is not the label's).
    std::map<double, std::array<std::int64_t, 2>> sides;
    std::int64_t reversed = 0, measured = 0;
    std::int64_t holdoutMissed = 0, heldCount = 0;
    std::ostringstream table;
    table.precision(9);
    const bool tabled = cfg.value("samples_table", false);
    for (std::size_t i = 0; i < samples; ++i) {
        double value; Point gradient;
        const bool inside = windingAt({region.xyz[3*i], region.xyz[3*i+1], region.xyz[3*i+2]}, value, gradient);
        const double slope = inside ? std::sqrt(gradient[0]*gradient[0] + gradient[1]*gradient[1] + gradient[2]*gradient[2]) : 0.;
        if (tabled) table << region.xyz[3*i] << ' ' << region.xyz[3*i+1] << ' ' << region.xyz[3*i+2] << ' ' << family[region.fiber[i]] << ' ' << region.value[i] << ' '
                          << region.weight[i] << ' ' << inside << ' ' << (inside ? value : 0.) << ' ' << slope << '\n';
        if (held[i]) {
            ++heldCount;
            if (inside && slope > 0) holdoutDistance.push_back(std::abs(value) / slope); else ++holdoutMissed;
            continue;
        }
        if (!inside) continue;
        {
            // Samples at which the field falls along the oriented normal.
            const double along = normals[3*region.point[i]] * gradient[0] + normals[3*region.point[i]+1] * gradient[1] +
                                 normals[3*region.point[i]+2] * gradient[2];
            ++measured; reversed += along * rising <= 0;
        }
        // The seed sheet's own samples within the surface's extent: how far the solved sheet is from them.
        if (region.value[i] == 0 && slope > 0 && distanceToSeed(i) <= halfSize) sheetDistance.push_back(std::abs(value) / slope);
        if (region.value[i] != 0 && distanceToSeed(i) <= halfSize) {
            auto& side = sides[region.value[i]];
            ++side[0];
            side[1] += (value > 0) != (region.value[i] > 0);
        }
        residual[family[region.fiber[i]]].push_back(std::abs(value - region.value[i]));
        if (slope > 0) spacing.push_back(1 / slope);
    }
    std::vector<double> edges, bends;
    // How far a grid point lies from the middle of its two neighbours along a row or a column: the wobble of the surface.
    const auto bendAt = [&](std::int64_t a, std::int64_t b, std::int64_t c) {
        if (!surface.valid[a] || !surface.valid[b] || !surface.valid[c]) return;
        double squared = 0;
        for (int k = 0; k < 3; ++k) {
            const double off = surface.xyz[3*b + k] - .5 * (surface.xyz[3*a + k] + surface.xyz[3*c + k]);
            squared += off * off;
        }
        bends.push_back(std::sqrt(squared));
    };
    for (std::int64_t r = 0; r < surface.rows; ++r) for (std::int64_t c = 0; c < surface.columns; ++c) {
        if (c + 2 < surface.columns) bendAt(r*surface.columns + c, r*surface.columns + c + 1, r*surface.columns + c + 2);
        if (r + 2 < surface.rows) bendAt(r*surface.columns + c, (r+1)*surface.columns + c, (r+2)*surface.columns + c);
    }
    // The bending of the surface itself at a grid point with all its neighbours: its two principal curvatures, each
    // as the distance of the point from the middle of two points a grid step away on either side along that
    // direction. Paper bends along one direction and stays straight along the other.
    // `wide`: the same over 4 grid steps to either side, the bending over that distance.
    std::vector<double> flattest, steepest, wideFlattest, wideSteepest;
    // The first and second fundamental form of the surface at grid point (r, c), from the points q grid steps
    // around it; false where they are not all placed.
    struct Forms { double u[3], v[3], n[3], E, F, G, L, M, N, area; };
    const auto dot3 = [](const double* a, const double* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
    const auto forms = [&](const vc::geometry::WindingSurface& surface, std::int64_t r, std::int64_t c, std::int64_t q, Forms& f) {
        if (r < q || c < q || r + q >= surface.rows || c + q >= surface.columns) return false;
        for (std::int64_t dr = -1; dr <= 1; ++dr) for (std::int64_t dc = -1; dc <= 1; ++dc)
            if (!surface.valid[(r+q*dr)*surface.columns + c + q*dc]) return false;
        const auto at = [&](std::int64_t dr, std::int64_t dc, int k) { return surface.xyz[3*((r+q*dr)*surface.columns + c + q*dc) + k]; };
        double uu[3], vv[3], uv[3];
        for (int k = 0; k < 3; ++k) {
            f.u[k] = .5 * (at(0, 1, k) - at(0, -1, k)); f.v[k] = .5 * (at(1, 0, k) - at(-1, 0, k));
            uu[k] = at(0, 1, k) - 2 * at(0, 0, k) + at(0, -1, k); vv[k] = at(1, 0, k) - 2 * at(0, 0, k) + at(-1, 0, k);
            uv[k] = .25 * (at(1, 1, k) - at(1, -1, k) - at(-1, 1, k) + at(-1, -1, k));
        }
        f.n[0] = f.u[1]*f.v[2] - f.u[2]*f.v[1]; f.n[1] = f.u[2]*f.v[0] - f.u[0]*f.v[2]; f.n[2] = f.u[0]*f.v[1] - f.u[1]*f.v[0];
        f.area = std::sqrt(dot3(f.n, f.n));
        if (!(f.area > 0)) return false;
        f.E = dot3(f.u, f.u); f.F = dot3(f.u, f.v); f.G = dot3(f.v, f.v);
        f.L = dot3(uu, f.n) / f.area; f.M = dot3(uv, f.n) / f.area; f.N = dot3(vv, f.n) / f.area;
        return true;
    };
    // The two principal bendings of every point of `surface`, over 1 and over 4 grid steps.
    const auto principal = [&](const vc::geometry::WindingSurface& surface, std::vector<double>& flattest, std::vector<double>& steepest,
                               std::vector<double>& wideFlattest, std::vector<double>& wideSteepest) {
    for (const std::int64_t q : {std::int64_t(1), std::int64_t(4)})
    for (std::int64_t r = q; r + q < surface.rows; ++r) for (std::int64_t c = q; c + q < surface.columns; ++c) {
        Forms f;
        if (!forms(surface, r, c, q, f)) continue;
        const double mean = (f.E*f.N - 2*f.F*f.M + f.G*f.L) / (2 * f.area * f.area), gauss = (f.L*f.N - f.M*f.M) / (f.area * f.area);
        const double spread = std::sqrt(std::max(0., mean*mean - gauss)), sag = .5 * surfaceOptions.step * surfaceOptions.step * double(q * q);
        const double one = std::abs(mean + spread) * sag, other = std::abs(mean - spread) * sag;
        (q == 1 ? flattest : wideFlattest).push_back(std::min(one, other));
        (q == 1 ? steepest : wideSteepest).push_back(std::max(one, other));
    }
    };
    principal(surface, flattest, steepest, wideFlattest, wideSteepest);
    // The same of the slab's base, which the field is smooth against.
    std::vector<double> baseFlattest, baseSteepest, baseWideFlattest, baseWideSteepest;
    if (slab) {
        vc::geometry::WindingSurface base;
        base.rows = slab->rows; base.columns = slab->columns; base.xyz = slab->xyz; base.valid = slab->valid;
        principal(base, baseFlattest, baseSteepest, baseWideFlattest, baseWideSteepest);
    }
    // The bending of the surface where the seed sheet's H fibers lie on it, at the grid point nearest to each of
    // their samples (within a grid step): along the fiber and across it in the surface, as above over one grid
    // step. A surface that the fibers pull and push bends across them, not along. `signed`: across, toward the
    // side of the grid's normal (columns x rows) positive.
    std::vector<double> alongFiber, acrossFiber, acrossSigned;
    // And how far those samples are from the surface: from the nearest of its triangles (each quad is two, split
    // from its first point). `sheetOff`: the samples past the surface's edge, which are not measured: their nearest
    // grid point is on its border, or none is within 6 grid steps.
    std::vector<double> sheetToSurface;
    std::int64_t sheetOff = 0;
    {
        const double box = 2 * surfaceOptions.step;
        const auto key = [&](const double* p, int dx, int dy, int dz) {
            const auto part = [&](double v, int d) { return (std::int64_t(std::floor(v / box)) + d) & 0x1fffff; };
            return part(p[0], dx) << 42 | part(p[1], dy) << 21 | part(p[2], dz);
        };
        std::unordered_map<std::int64_t, std::vector<std::int64_t>> boxes;
        for (std::int64_t n = 0; n < surface.rows * surface.columns; ++n) if (surface.valid[n]) boxes[key(&surface.xyz[3*n], 0, 0, 0)].push_back(n);
        // The surface's point nearest to p among those within `reach`, in the boxes up to `ring` from p's.
        const auto nearestPoint = [&](const double* p, int ring, double reach) {
            std::int64_t nearest = -1; double best = reach * reach;
            for (int dz = -ring; dz <= ring; ++dz) for (int dy = -ring; dy <= ring; ++dy) for (int dx = -ring; dx <= ring; ++dx) {
                const auto found = boxes.find(key(p, dx, dy, dz));
                if (found == boxes.end()) continue;
                for (const auto n : found->second) {
                    const double* v = &surface.xyz[3*n];
                    const double d = (v[0]-p[0])*(v[0]-p[0]) + (v[1]-p[1])*(v[1]-p[1]) + (v[2]-p[2])*(v[2]-p[2]);
                    if (d < best) { best = d; nearest = n; }
                }
            }
            return nearest;
        };
        for (std::size_t i = 0; i < samples; ++i) {
            if (region.value[i] != 0 || family[region.fiber[i]] != 0 || held[i] || distanceToSeed(i) > halfSize) continue;
            const double* p = &region.xyz[3*i];
            std::int64_t nearest = nearestPoint(p, 1, 2 * surfaceOptions.step);
            if (nearest < 0) nearest = nearestPoint(p, 3, 6 * surfaceOptions.step);
            const std::int64_t r0 = nearest < 0 ? 0 : nearest / surface.columns, c0 = nearest < 0 ? 0 : nearest % surface.columns;
            if (nearest < 0 || r0 == 0 || c0 == 0 || r0 + 1 == surface.rows || c0 + 1 == surface.columns) { ++sheetOff; continue; }
            const auto at = [&](std::int64_t n) { return cv::Vec3d(surface.xyz[3*n], surface.xyz[3*n + 1], surface.xyz[3*n + 2]); };
            const cv::Vec3d from(p[0], p[1], p[2]);
            const cv::Vec3d off = from - at(nearest);
            double least = off.dot(off);
            for (std::int64_t r = r0 - 1; r <= r0; ++r) for (std::int64_t c = c0 - 1; c <= c0; ++c) {
                const std::int64_t q = r*surface.columns + c, right = q + 1, below = q + surface.columns, across = below + 1;
                if (!surface.valid[q] || !surface.valid[right] || !surface.valid[below] || !surface.valid[across]) continue;
                least = std::min({least, vc::objects::detail::closestPointOnTriangle(from, at(q), at(right), at(across)).distSq,
                                  vc::objects::detail::closestPointOnTriangle(from, at(q), at(across), at(below)).distSq});
            }
            sheetToSurface.push_back(std::sqrt(least));
        }
        for (std::size_t i = 1; i + 1 < samples; ++i) {
            if (region.value[i] != 0 || family[region.fiber[i]] != 0) continue;
            if (region.fiber[i-1] != region.fiber[i] || region.fiber[i+1] != region.fiber[i] || region.point[i-1] + 1 != region.point[i] || region.point[i+1] != region.point[i] + 1) continue;
            const double* p = &region.xyz[3*i];
            const std::int64_t nearest = nearestPoint(p, 1, surfaceOptions.step);
            Forms f;
            if (nearest < 0 || !forms(surface, nearest / surface.columns, nearest % surface.columns, 1, f)) continue;
            double t[3];
            for (int k = 0; k < 3; ++k) t[k] = region.xyz[3*(i+1) + k] - region.xyz[3*(i-1) + k];
            // The normal curvature along d = a u + b v.
            const double det = f.E*f.G - f.F*f.F;
            const auto bend = [&](const double* d, double& sag) {
                const double du = dot3(d, f.u), dv = dot3(d, f.v), a = (du*f.G - dv*f.F) / det, b = (dv*f.E - du*f.F) / det;
                const double length = f.E*a*a + 2*f.F*a*b + f.G*b*b;
                if (!(length > 0)) return false;
                sag = (f.L*a*a + 2*f.M*a*b + f.N*b*b) / length * .5 * surfaceOptions.step * surfaceOptions.step;
                return true;
            };
            const double across[3] = {f.n[1]*t[2] - f.n[2]*t[1], f.n[2]*t[0] - f.n[0]*t[2], f.n[0]*t[1] - f.n[1]*t[0]};
            double one, other;
            if (!bend(t, one) || !bend(across, other)) continue;
            alongFiber.push_back(std::abs(one)); acrossFiber.push_back(std::abs(other)); acrossSigned.push_back(other);
        }
    }
    std::int64_t placed = 0;
    const auto edge = [&](std::int64_t a, std::int64_t b) {
        if (!surface.valid[a] || !surface.valid[b]) return;
        double squared = 0;
        for (int k = 0; k < 3; ++k) squared += (surface.xyz[3*a + k] - surface.xyz[3*b + k]) * (surface.xyz[3*a + k] - surface.xyz[3*b + k]);
        edges.push_back(std::sqrt(squared));
    };
    for (std::int64_t r = 0; r < surface.rows; ++r) for (std::int64_t c = 0; c < surface.columns; ++c) {
        placed += surface.valid[r*surface.columns + c];
        if (c + 1 < surface.columns) edge(r*surface.columns + c, r*surface.columns + c + 1);
        if (r + 1 < surface.rows) edge(r*surface.columns + c, (r + 1)*surface.columns + c);
    }
    const std::int64_t folded = foldedQuads(surface);
    const auto throughItself = vc::geometry::windingSurfaceSelfIntersections(surface, workers);
    Json wrongSide = Json::array();
    for (const auto& [label, side] : sides)
        wrongSide.push_back(Json{{"label", label}, {"samples", side[0]}, {"wrong", side[1]},
                                 {"percent", 100. * double(side[1]) / double(side[0])}});
    Json levels = Json::array();
    for (const auto& level : fieldLevels)
        levels.push_back(Json{{"cell", level.cell}, {"nodes", level.nodes}, {"active_nodes", level.activeNodes}, {"solved_nodes", level.solvedNodes},
                              {"value_rows", level.valueRows}, {"normal_rows", level.normalRows},
                              {"bound_rows", level.boundRows}, {"rounds", level.rounds}, {"converged", level.converged}, {"left_of_first_step", level.left},
                              {"setup_seconds", level.setupSeconds}, {"start_seconds", level.startSeconds}, {"solve_seconds", level.solveSeconds},
                              {"nodes_with_reduced_least_rise", level.narrowNodes}, {"nodes_at_a_limit", level.tightNodes},
                              {"min_rise_along_guide", level.minRise},
                              {"iterations", level.iterations}, {"residual", level.residual}});
    Json report{
        {"fiber", cfg.at("fiber")}, {"sample", seedSample}, {"winding_run", windingRun},
        {"center", region.center}, {"target", region.target},
        {"fibers", fibers}, {"samples", samples}, {"held_out", heldCount}, {"v_offsets", liftReport},
        {"v_samples_lifted_outside_box", liftedOutside},
        {"slab_base", {{"bend_flattest_direction_voxels", percentiles(baseFlattest)}, {"bend_steepest_direction_voxels", percentiles(baseSteepest)},
                       {"bend_wide_flattest_direction_voxels", percentiles(baseWideFlattest)}, {"bend_wide_steepest_direction_voxels", percentiles(baseWideSteepest)}}},
        {"levels", levels}, {"samples_not_over_the_slab_base", slab ? slab->outside : 0}, {"band_stages", bandStages}, {"seconds", timings},
        {"residual_windings", {{"h", percentiles(residual[0])}, {"v", percentiles(residual[1])}}},
        {"spacing_voxels", percentiles(spacing)},
        {"wrong_side", wrongSide},
        {"reversed_gradient", {{"samples", measured}, {"reversed", reversed}}},
        // The seed sheet's H samples against the surface itself; then the field's own estimate at them (its value by
        // its slope: too far where the field is flat).
        {"seed_sheet_distance_voxels", percentiles(sheetToSurface)},
        {"seed_sheet_within_voxels", {{"5", within(sheetToSurface, 5)}, {"10", within(sheetToSurface, 10)}, {"20", within(sheetToSurface, 20)}, {"35", within(sheetToSurface, 35)}}},
        {"seed_sheet_samples_past_the_surface_edge", sheetOff},
        {"seed_sheet_field_estimate_voxels", percentiles(sheetDistance)},
        {"surface", {{"points", placed}, {"of", surface.rows * surface.columns},
                     {"rejected", {{"left_the_field", surface.rejected[0]}, {"not_on_level_set", surface.rejected[1]}, {"stretched", surface.rejected[2]}, {"no_slab_base", surface.rejected[3]}}}, {"step", surfaceOptions.step}, {"folded_quads", folded}, {"self_intersecting_triangle_pairs", throughItself},
                     {"edge_length_voxels", percentiles(edges)}, {"off_neighbour_middle_voxels", percentiles(bends)},
                     {"bend_flattest_direction_voxels", percentiles(flattest)}, {"bend_steepest_direction_voxels", percentiles(steepest)},
                     {"bend_wide_flattest_direction_voxels", percentiles(wideFlattest)}, {"bend_wide_steepest_direction_voxels", percentiles(wideSteepest)},
                     {"bend_along_h_fibers_voxels", percentiles(alongFiber)}, {"bend_across_h_fibers_voxels", percentiles(acrossFiber)},
                     {"bend_across_h_fibers_signed_voxels", percentiles(acrossSigned)}}}};
    if (holdout > 0) {
        report["holdout_distance_voxels"] = percentiles(holdoutDistance);
        report["holdout_missed"] = holdoutMissed;
    }

    const std::filesystem::path output = cfg.at("output").get<std::string>();
    std::filesystem::create_directories(output);
    // The fiber groups shown apart: 0 H of the seed winding, 1 other H, 2 V half a winding above the
    // seed's (+0.5), 3 V half a winding below (-0.5), 4 other V.
    const auto group = [&](std::size_t i) {
        const double value = region.value[i];
        if (family[region.fiber[i]] == 0) return value == 0 ? 0 : 1;
        return value == .5 ? 2 : value == -.5 ? 3 : 4;
    };
    // Sample i + 1 is the next sample of the same fiber.
    const auto follows = [&](std::size_t i) {
        return i + 1 < samples && region.fiber[i + 1] == region.fiber[i] && region.point[i + 1] == region.point[i] + 1;
    };
    // The surface as quads and each fiber group as line segments, in level-0 voxels, for a mesh viewer.
    {
        std::filesystem::create_directories(output / "obj");
        writeSurfaceObj(output / "obj" / "surface.obj", surface);
        const char* names[] = {"fibers_h_seed", "fibers_h_other", "fibers_v_plus", "fibers_v_minus", "fibers_v_other"};
        for (int g = 0; g < 5; ++g) {
            std::ofstream lines(output / "obj" / (std::string(names[g]) + ".obj"));
            lines.precision(9);
            std::int64_t count = 0;
            for (std::size_t i = 0; i < samples; ++i) {
                if (group(i) != g) continue;
                lines << "v " << region.xyz[3*i] << ' ' << region.xyz[3*i+1] << ' ' << region.xyz[3*i+2] << '\n';
                ++count;
                if (i > 0 && follows(i - 1) && group(i - 1) == g) lines << "l " << count - 1 << ' ' << count << '\n';
            }
            if (!lines.flush()) throw std::runtime_error(std::string("cannot write obj/") + names[g] + ".obj");
        }
    }
    if (cfg.contains("render")) {
        started = Clock::now();
        const Json render = cfg.at("render");
        vcr::zarr::OpenOptions openOptions;
        if (render.contains("cache_dir")) openOptions.cacheDirs = {render.at("cache_dir").get<std::string>()};
        auto ct = vcr::zarr::openPyramidLevel(render.at("volume").get<std::string>(), render.value("level", 1), openOptions);
        // One pixel per voxel of the level; the surface grid has one vertex per `step` level-0 voxels.
        const double pixel = ct.placement.scale[2], perPixel = pixel / surfaceOptions.step;
        const std::vector<float> vertices(surface.xyz.begin(), surface.xyz.end());
        const vcr::grid::Surface grid({vertices.data(), int(surface.rows), int(surface.columns), std::size_t(surface.columns) * 3,
                                       nullptr, surface.valid.data()});
        const vcr::grid::Raster raster{0, 0, perPixel, perPixel, int(std::floor(double(surface.columns - 1) / perPixel)) + 1,
                                       int(std::floor(double(surface.rows - 1) / perPixel)) + 1};
        const std::size_t pixels = std::size_t(raster.width) * raster.height;
        // The CT on the surface and on copies of it moved along its normal; + is toward higher windings.
        const auto shifts = render.value("offsets", std::vector<double>{-40, -30, -20, -10, 10, 20, 30, 40});
        double outward = 0;
        // The surface's vertices and normals as the sampling has them.
        const std::size_t corners = std::size_t(surface.rows) * surface.columns;
        std::vector<float> at(corners * 3), along(corners * 3);
        grid.resample(vcr::grid::Raster{0, 0, 1, 1, int(surface.columns), int(surface.rows)}, at.data(), along.data());
        for (std::size_t i = 0; i < corners && !outward; i += 97) {
            if (!std::isfinite(at[3*i]) || !std::isfinite(along[3*i])) continue;
            double value; vc::geometry::Point rise;
            if (!windingAt({at[3*i], at[3*i+1], at[3*i+2]}, value, rise)) continue;
            const double along_ = rise[0] * along[3*i] + rise[1] * along[3*i+1] + rise[2] * along[3*i+2];
            if (along_ != 0) outward = along_ > 0 ? 1 : -1;
        }
        if (!outward) throw std::runtime_error("the render found no side of the surface with higher windings");
        // The surface moved `shift` along its normals as quads with the CT sampled on it as texture.
        const auto textured = [&](const std::string& name, double shift, const std::vector<std::uint8_t>& texture) {
            const auto folder = output / "obj";
            vcr::sources::writeImage(folder / (name + ".jpg"), {texture.data(), "|u1", raster.height, raster.width, 1});
            std::ofstream material(folder / (name + ".mtl"));
            material << "newmtl " << name << "\nKa 1 1 1\nKd 1 1 1\nmap_Kd " << name << ".jpg\n";
            std::ofstream quads(folder / (name + ".obj"));
            quads.precision(9);
            quads << "mtllib " << name << ".mtl\nusemtl " << name << "\n";
            std::vector<std::int64_t> number(corners, 0);
            std::int64_t count = 0;
            for (std::size_t i = 0; i < corners; ++i) {
                if (!surface.valid[i] || !std::isfinite(along[3*i])) continue;
                number[i] = ++count;
                quads << "v " << at[3*i] + outward * shift * along[3*i] << ' ' << at[3*i+1] + outward * shift * along[3*i+1] << ' '
                      << at[3*i+2] + outward * shift * along[3*i+2] << '\n';
                quads << "vt " << (double(i % surface.columns) / perPixel + .5) / raster.width << ' '
                      << 1 - (double(i / surface.columns) / perPixel + .5) / raster.height << '\n';
            }
            for (std::int64_t r = 0; r + 1 < surface.rows; ++r) for (std::int64_t c = 0; c + 1 < surface.columns; ++c) {
                const std::int64_t a = number[r*surface.columns + c], b = number[r*surface.columns + c + 1],
                                   d = number[(r+1)*surface.columns + c], e = number[(r+1)*surface.columns + c + 1];
                if (a && b && d && e) quads << "f " << a << '/' << a << ' ' << b << '/' << b << ' ' << e << '/' << e << ' ' << d << '/' << d << '\n';
            }
            if (!quads.flush() || !material.flush()) throw std::runtime_error("cannot write obj/" + name + ".obj");
        };
        vcr::grid::Request request;
        request.levels = {vcr::zarr::gridLevel(ct)};
        for (const double shift : shifts) request.offsets.push_back(float(outward * shift));
        const auto sampled = vcr::grid::sample(grid, raster, request);
        std::vector<std::uint8_t> gray(pixels), covered(pixels);
        cv::Mat_<cv::Vec4b> page(raster.height, raster.width);
        vcr::sources::TiffOptions tiffOptions;
        tiffOptions.compression = "lzw"; tiffOptions.pages = 4 + shifts.size(); tiffOptions.alpha = true;
        vcr::sources::TiffWriter writer(output / "render.tif", "|u1", raster.height, raster.width, 4, tiffOptions);
        // The textured files are named after the output folder and an id of its whole path: a viewer may take a
        // texture of the same name from another folder (MeshLab looks in its working directory before the mesh's own).
        std::string run;
        {
            const auto whole = std::filesystem::absolute(output).lexically_normal();
            std::uint32_t hash = 2166136261u;
            for (const char c : whole.string()) hash = (hash ^ std::uint8_t(c)) * 16777619u;
            char id[8];
            std::snprintf(id, sizeof id, "%06x", unsigned(hash & 0xffffffu));
            run = "_" + (whole.has_filename() ? whole.filename() : whole.parent_path().filename()).string() + "_" + id;
        }
        for (std::size_t layer = 0; layer <= shifts.size(); ++layer) {
            vcr::display::toUint8(sampled.values.data() + layer * pixels, pixels, gray.data(), covered.data());
            for (std::size_t i = 0; i < pixels; ++i) page(int(i / raster.width), int(i % raster.width)) = {gray[i], gray[i], gray[i], std::uint8_t(covered[i] ? 255 : 0)};
            char name[32];
            std::snprintf(name, sizeof name, "ct %+g", layer ? shifts[layer - 1] : 0.);
            writer.writePage(page.data, layer ? name : "ct");
            std::snprintf(name, sizeof name, "ct%+04d", int(std::lround(layer ? shifts[layer - 1] : 0.)));
            textured(name + run, layer ? shifts[layer - 1] : 0., gray);
        }

        // Every sample's place on the surface, in pixels, and its distance from it.
        struct Drawn { double x = 0, y = 0, off = 0; bool on = false; };
        std::vector<Drawn> drawn(samples);
        vc::objects::parallelFor((samples + 255) / 256, workers, [&](std::size_t block) {
            for (std::size_t i = block * 256; i < std::min(samples, (block + 1) * 256); ++i) {
                double column, row;
                drawn[i].on = gridPosition(surface, {region.xyz[3*i], region.xyz[3*i+1], region.xyz[3*i+2]}, column, row, drawn[i].off);
                drawn[i].x = column / perPixel; drawn[i].y = row / perPixel;
            }
        });
        struct Layer { const char* name; double value; cv::Scalar color; };
        Json layers = Json::object();
        for (const Layer& layer : {Layer{"h fibers", 0., {255, 60, 60, 255}}, Layer{"v fibers +0.5", .5, {60, 255, 60, 255}},
                                   Layer{"v fibers -0.5", -.5, {80, 140, 255, 255}}}) {
            page.setTo(cv::Vec4b{0, 0, 0, 0});
            std::vector<double> offs;
            std::int64_t segments = 0;
            for (std::size_t i = 0; i < samples; ++i) {
                if (region.value[i] != layer.value || !drawn[i].on) continue;
                offs.push_back(drawn[i].off);
                // The next sample of the same fiber is the next packed point.
                if (i + 1 >= samples || region.fiber[i + 1] != region.fiber[i] || region.point[i + 1] != region.point[i] + 1 ||
                    region.value[i + 1] != layer.value || !drawn[i + 1].on) continue;
                cv::line(page, cv::Point2d(drawn[i].x, drawn[i].y), cv::Point2d(drawn[i + 1].x, drawn[i + 1].y), layer.color, 2, cv::LINE_AA);
                ++segments;
            }
            writer.writePage(page.data, layer.name);
            layers[layer.name] = Json{{"segments", segments}, {"distance_to_surface_voxels", percentiles(offs)}};
        }
        writer.finish();

        // The side profile: the plane through the seed spanned by the scroll-axis direction of the
        // sheet (image x) and the sheet normal (image y, toward higher windings), so it cuts across
        // the H fibers. One pixel per level-0 voxel.
        auto full = vcr::zarr::openPyramidLevel(render.at("volume").get<std::string>(), 0, openOptions);
        vcr::grid::Request fullRequest;
        fullRequest.levels = {vcr::zarr::gridLevel(full)};
        const std::int64_t middle = (surface.rows - 1) / 2, side = surface.columns;
        const auto vertex = [&](std::int64_t r, std::int64_t c) {
            const auto i = 3 * (r * side + c);
            return Point{surface.xyz[i], surface.xyz[i + 1], surface.xyz[i + 2]};
        };
        const auto dot = [](const Point& a, const Point& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
        const auto unit = [&](Point a) { const double n = std::sqrt(dot(a, a)); for (auto& v : a) v /= n; return a; };
        const int halfHeight = render.value("profile_half_height", 400);
        const double slab = render.value("profile_slab", 40.);
        // Where a sample is in a profile: pixel x, y and its distance from the cut in voxels.
        struct Placed { double x = 0, y = 0, out = 0; bool on = false; };
        // One profile: `ct` is the CT at its pixels, `pointOf` a pixel's point in space, `place` a sample's place.
        const auto writeProfile = [&](const std::string& name, int width, int height, const float* ct,
                                      const auto& pointOf, const auto& place) {
            const std::size_t count = std::size_t(width) * height;
            std::vector<std::uint8_t> sliceGray(count), sliceCovered(count);
            vcr::display::toUint8(ct, count, sliceGray.data(), sliceCovered.data());
            cv::Mat_<cv::Vec4b> image(height, width);
            for (std::size_t i = 0; i < count; ++i)
                image(int(i / width), int(i % width)) = {sliceGray[i], sliceGray[i], sliceGray[i], std::uint8_t(sliceCovered[i] ? 255 : 0)};
            vcr::sources::TiffOptions profileOptions;
            profileOptions.compression = "lzw"; profileOptions.pages = 9; profileOptions.alpha = true;
            vcr::sources::TiffWriter profile(output / name, "|u1", height, width, 4, profileOptions);
            profile.writePage(image.data, "ct");

            // The field in the plane, in half windings: its level sets are where the whole part changes.
            std::vector<float> halves(count, std::numeric_limits<float>::quiet_NaN());
            vc::objects::parallelFor(std::size_t(height), workers, [&](std::size_t y) {
                for (int x = 0; x < width; ++x) {
                    double value; Point gradient, at;
                    if (pointOf(x, int(y), at) && windingAt(at, value, gradient)) halves[y * width + x] = float(2 * value);
                }
            });
            // How far the field is from the seed's winding: 0 on it, 255 one winding away or more.
            for (std::size_t i = 0; i < count; ++i) {
                const bool known = std::isfinite(halves[i]);
                const auto gray = std::uint8_t(known ? std::lround(255 * std::min(1.f, std::abs(halves[i]) / 2)) : 0);
                image(int(i / width), int(i % width)) = {gray, gray, gray, std::uint8_t(known ? 255 : 0)};
            }
            profile.writePage(image.data, "windings from the seed winding: 0 black, 1 or more white");
            // Level sets between this pixel and its right and lower neighbour; `seed` picks the seed's sheet or all others.
            const auto levels = [&](bool seed, cv::Vec4b whole, cv::Vec4b half) {
                image.setTo(cv::Vec4b{0, 0, 0, 0});
                for (int y = 0; y + 1 < height; ++y) for (int x = 0; x + 1 < width; ++x) {
                    const float here = halves[std::size_t(y) * width + x];
                    for (const float there : {halves[std::size_t(y) * width + x + 1], halves[std::size_t(y + 1) * width + x]}) {
                        if (!std::isfinite(here) || !std::isfinite(there) || std::floor(here) == std::floor(there)) continue;
                        const int level = int(std::max(std::floor(here), std::floor(there)));
                        if ((level == 0) != seed) continue;
                        const auto color = level % 2 == 0 ? whole : half;
                        image(y, x) = color;
                        if (seed) { image(y + 1, x) = color; if (y > 0) image(y - 1, x) = color; }
                    }
                }
            };
            levels(false, {255, 255, 255, 255}, {150, 150, 150, 255});
            profile.writePage(image.data, "field levels: whole windings white, half windings grey");
            levels(true, {255, 255, 0, 255}, {255, 255, 0, 255});
            profile.writePage(image.data, "fit: the seed's sheet");

            // The fibers: H fibers cross the cut (a dot where a segment passes through it), V fibers
            // run along it (their segments within `slab` voxels of the cut).
            std::vector<Placed> placed(samples);
            vc::objects::parallelFor((samples + 255) / 256, workers, [&](std::size_t block) {
                for (std::size_t i = block * 256; i < std::min(samples, (block + 1) * 256); ++i) placed[i] = place(i);
            });
            struct Kind { const char* name; int group; cv::Scalar color; };
            for (const Kind& kind : {Kind{"h fibers of the seed winding", 0, {255, 40, 40, 255}}, Kind{"h fibers of other windings", 1, {255, 150, 0, 255}},
                                     Kind{"v fibers +0.5", 2, {60, 255, 60, 255}}, Kind{"v fibers -0.5", 3, {80, 140, 255, 255}},
                                     Kind{"v fibers of other windings", 4, {200, 80, 255, 255}}}) {
                image.setTo(cv::Vec4b{0, 0, 0, 0});
                for (std::size_t i = 0; i + 1 < samples; ++i) {
                    if (!follows(i) || group(i) != kind.group || !placed[i].on || !placed[i + 1].on) continue;
                    const auto& p0 = placed[i]; const auto& p1 = placed[i + 1];
                    if (kind.group < 2) {
                        if ((p0.out < 0) == (p1.out < 0)) continue;
                        const double t = p0.out / (p0.out - p1.out);
                        cv::circle(image, cv::Point2d(p0.x + t * (p1.x - p0.x), p0.y + t * (p1.y - p0.y)), 4, kind.color, cv::FILLED, cv::LINE_AA);
                    } else if (std::abs(p0.out) <= slab && std::abs(p1.out) <= slab) {
                        cv::line(image, cv::Point2d(p0.x, p0.y), cv::Point2d(p1.x, p1.y), kind.color, 2, cv::LINE_AA);
                    }
                }
                profile.writePage(image.data, kind.name);
            }
            profile.finish();
        };

        // The flat profile: the plane through the middle of column `column`, spanned by the scroll-axis
        // direction of the sheet there (image x) and the sheet normal (image y, toward higher windings).
        const auto flatProfile = [&](std::int64_t column, const std::string& name) {
            const std::int64_t after = std::min(column + 1, side - 1), before = std::max<std::int64_t>(column - 1, 0);
            if (!surface.valid[middle * side + column] || !surface.valid[middle * side + after] || !surface.valid[middle * side + before])
                throw std::runtime_error("the surface has no column step in its middle row at column " + std::to_string(column));
            const Point origin = vertex(middle, column), next = vertex(middle, after), previous = vertex(middle, before);
            double seedValue; Point normal;
            if (!windingAt(origin, seedValue, normal)) throw std::runtime_error("the seed is outside the field");
            normal = unit(normal);
            Point across{next[0] - previous[0], next[1] - previous[1], next[2] - previous[2]};  // along the H fibers
            const double tilt = dot(across, normal);
            for (int k = 0; k < 3; ++k) across[k] -= tilt * normal[k];
            across = unit(across);
            const Point along = {normal[1]*across[2] - normal[2]*across[1], normal[2]*across[0] - normal[0]*across[2],
                                 normal[0]*across[1] - normal[1]*across[0]};
            const int width = 2 * int(halfSize) + 1, height = 2 * halfHeight + 1;
            const auto pointOf = [&](int x, int y, Point& p) {
                for (int k = 0; k < 3; ++k) p[k] = origin[k] + (x - width / 2) * along[k] + (y - height / 2) * normal[k];
                return true;
            };
            Point corner;
            pointOf(0, 0, corner);
            const auto slice = vcr::grid::sample(vcr::grid::Plane{{float(corner[0]), float(corner[1]), float(corner[2])},
                {float(along[0]), float(along[1]), float(along[2])}, {float(normal[0]), float(normal[1]), float(normal[2])},
                {float(across[0]), float(across[1]), float(across[2])}, width, height}, fullRequest);
            writeProfile(name, width, height, slice.values.data(), pointOf, [&](std::size_t i) {
                const Point d{region.xyz[3*i] - origin[0], region.xyz[3*i+1] - origin[1], region.xyz[3*i+2] - origin[2]};
                return Placed{dot(d, along) + width / 2, dot(d, normal) + height / 2, dot(d, across), true};
            });
        };
        flatProfile((side - 1) / 2, "profile.tif");

        // The unrolled profile: column `column` of the surface straightened out. Image x is the position
        // along the column (the render's y, in level-0 voxels), image y the distance from the surface
        // along its normal there (toward higher windings), so the fit is the middle line and every
        // fiber under that render column is in it. Not a planar cut of the CT.
        const auto unrolledProfile = [&](std::int64_t column, const std::string& name) {
            const int width = int(std::lround(double(surface.rows - 1) * surfaceOptions.step)) + 1, height = 2 * halfHeight + 1;
            // The column's vertices and the unit field gradient at each.
            std::vector<Point> base(surface.rows), normal(surface.rows);
            std::vector<std::uint8_t> known(surface.rows, 0);
            for (std::int64_t r = 0; r < surface.rows; ++r) {
                if (!surface.valid[r * side + column]) continue;
                base[r] = vertex(r, column);
                double value;
                if (!windingAt(base[r], value, normal[r])) continue;
                normal[r] = unit(normal[r]);
                known[r] = 1;
            }
            std::vector<float> xyz(std::size_t(width) * height * 3, std::numeric_limits<float>::quiet_NaN());
            const auto pointOf = [&](int x, int y, Point& p) {
                const double at = x / surfaceOptions.step;
                const auto r = std::min<std::int64_t>(std::int64_t(at), surface.rows - 2);
                if (!known[r] || !known[r + 1]) return false;
                const double f = at - double(r);
                Point n;
                for (int k = 0; k < 3; ++k) n[k] = (1 - f) * normal[r][k] + f * normal[r + 1][k];
                n = unit(n);
                for (int k = 0; k < 3; ++k) p[k] = (1 - f) * base[r][k] + f * base[r + 1][k] + (y - height / 2) * n[k];
                return true;
            };
            vc::objects::parallelFor(std::size_t(height), workers, [&](std::size_t y) {
                for (int x = 0; x < width; ++x) {
                    Point p;
                    if (!pointOf(x, int(y), p)) continue;
                    for (int k = 0; k < 3; ++k) xyz[(y * width + x) * 3 + k] = float(p[k]);
                }
            });
            const auto slice = vcr::grid::sample(vcr::grid::Points{xyz.data(), nullptr, width, height}, fullRequest);
            writeProfile(name, width, height, slice.values.data(), pointOf, [&](std::size_t i) {
                Placed out;
                double value; Point gradient;
                if (!drawn[i].on || !windingAt({region.xyz[3*i], region.xyz[3*i+1], region.xyz[3*i+2]}, value, gradient)) return out;
                // The side of the surface a sample is on is the sign of the field there.
                out = {drawn[i].y * perPixel * surfaceOptions.step, height / 2 + (value < 0 ? -drawn[i].off : drawn[i].off),
                       (drawn[i].x * perPixel - double(column)) * surfaceOptions.step, true};
                return out;
            });
        };
        const int unrolled = render.value("unrolled_profiles", 5);
        for (int k = 0; k < unrolled; ++k) {
            const auto column = unrolled > 1 ? std::int64_t(std::llround(double(k) * double(side - 1) / (unrolled - 1))) : (side - 1) / 2;
            char name[64];
            std::snprintf(name, sizeof name, "profile_unrolled_column_%03d.tif", int(column));
            unrolledProfile(column, name);
        }
        timings["render"] = seconds(started);
        report["seconds"] = timings;
        report["render"] = Json{{"width", raster.width}, {"height", raster.height}, {"voxels_per_pixel", pixel}, {"layers", layers}};
    }
    vcr::tifxyz::Metadata metadata;
    metadata.scale = {1 / surfaceOptions.step, 1 / surfaceOptions.step};
    vcr::tifxyz::Surface grid(surface.rows, surface.columns, std::vector<float>(surface.xyz.begin(), surface.xyz.end()),
                              surface.valid, metadata);
    vcr::tifxyz::WriteOptions writeOptions;
    writeOptions.overwrite = true;
    vcr::tifxyz::write(output / "surface", grid, writeOptions);
    if (tabled) std::ofstream(output / "samples.txt") << table.str();
    if (tabled) {
        std::ofstream which(output / "samples_fibers.txt");
        for (std::size_t i = 0; i < samples; ++i)
            which << vc::objects::fiberGraphUuid(ids[region.fiber[i]]) << ' ' << region.point[i] - offsets[region.fiber[i]] << '\n';
    }
    if (tabled) {
        std::ofstream points(output / "surface_field.txt");
        points.precision(9);
        for (std::int64_t n = 0; n < surface.rows * surface.columns; ++n) {
            double value = 0; Point gradient{};
            const bool inside = surface.valid[n] && windingAt({surface.xyz[3*n], surface.xyz[3*n+1], surface.xyz[3*n+2]}, value, gradient);
            points << surface.xyz[3*n] << ' ' << surface.xyz[3*n+1] << ' ' << surface.xyz[3*n+2] << ' ' << inside << ' ' << (inside ? value : 0.) << ' '
                   << (inside ? std::sqrt(gradient[0]*gradient[0] + gradient[1]*gradient[1] + gradient[2]*gradient[2]) : 0.) << ' '
                   << (inside ? gradient[0] : 0.) << ' ' << (inside ? gradient[1] : 0.) << ' ' << (inside ? gradient[2] : 0.) << '\n';
        }
    }
    std::ofstream(output / "report.json") << report.dump(1) << '\n';
    std::cout << report.dump(1) << '\n';
    // Everything is written for looking at it; the surface is not one to use.
    if (throughItself) throw std::runtime_error("the surface passes through itself: " + std::to_string(throughItself) + " pairs of its triangles");
    return 0;
}

}  // namespace

int main(const int argc, const char* const* argv)
{
    if (argc != 2) {
        std::cerr << "usage: vc_winding_surface <config.json>\n";
        return 2;
    }
    try {
        return run(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << "vc_winding_surface: " << error.what() << '\n';
        return 1;
    }
}
