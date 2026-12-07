// A local sheet surface straight from a winding solve, through a 3D winding field.
//
// Around a seed fiber sample, the solved fibers of the neighbouring windings
// are samples of a scalar field whose level sets are the sheets; the field is
// the 3D thin-plate spline through them and their strip normals, and the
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
//   margin         field box beyond the surface, voxels (default 300)
//   windings       windings used on each side of the seed's (default 2.5)
//   holdout        radius in voxels around the seed inside which the seed sheet's own samples are
//                  left out of the solve; their distance to the solved sheet is reported (default 0)
//   field          optional {cell, spacing, smooth, normal_weight, mask_radius, levels, iterations,
//                  tolerance, device}; device is a CUDA device index, -1 solves on CPU threads
//   surface        optional {step, relax_sweeps}
//   render         optional {volume, cache_dir, level}: also writes render.tif, one page per layer
//                  (image editors show them as layers), at one pixel per voxel of pyramid level
//                  `level` (default 1) of the CT `volume`: "ct" sampled on the surface, then the
//                  fibers of the seed's sheet drawn as lines over transparency: "h fibers" (the
//                  seed's own winding), "v fibers +0.5" and "v fibers -0.5" (the V fibers half a
//                  winding outside and inside)
//                  and profile.tif, the side view: the plane through the seed along the scroll
//                  axis and the sheet normal (it cuts across the H fibers), one pixel per level-0
//                  voxel, `profile_half_height` voxels to either side of the seed (default 400):
//                  "ct", the field's level sets, the seed's sheet, the H fibers as dots where they
//                  cross the plane and the V fibers within `profile_slab` voxels of it (default 40)
//   workers        CPU threads (default 32)
//   output         directory: surface/ (tifxyz), report.json, render.tif, profile.tif
#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"

#include <vc_object_store/geometry/WindingField.hpp>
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

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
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
    std::vector<double> xyz, normals;
    for (std::size_t f = 0; f < file.ids.size(); ++f) {
        if (file.samples[f].size() < 2) continue;
        ids.push_back(file.ids[f]);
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
    // The samples solved with: all of the region but the held-out ones; each also gives its strip normal.
    std::vector<std::uint8_t> held(samples, 0);
    std::vector<double> solveXyz, solveValue, solveWeight, solveNormal;
    for (std::size_t i = 0; i < samples; ++i) {
        held[i] = holdout > 0 && region.value[i] == 0 && distanceToSeed(i) <= holdout;
        if (held[i]) continue;
        solveXyz.insert(solveXyz.end(), region.xyz.begin() + 3*i, region.xyz.begin() + 3*i + 3);
        solveValue.push_back(region.value[i]); solveWeight.push_back(region.weight[i]);
        solveNormal.insert(solveNormal.end(), normals.begin() + 3*region.point[i], normals.begin() + 3*region.point[i] + 3);
    }

    vc::geometry::WindingFieldOptions fieldOptions;
    const Json fieldCfg = cfg.value("field", Json::object());
    fieldOptions.cell = fieldCfg.value("cell", fieldOptions.cell);
    fieldOptions.spacing = fieldCfg.value("spacing", fieldOptions.spacing);
    fieldOptions.smooth = fieldCfg.value("smooth", fieldOptions.smooth);
    fieldOptions.normalWeight = fieldCfg.value("normal_weight", fieldOptions.normalWeight);
    fieldOptions.maskRadius = fieldCfg.value("mask_radius", fieldOptions.maskRadius);
    fieldOptions.levels = fieldCfg.value("levels", fieldOptions.levels);
    fieldOptions.iterations = fieldCfg.value("iterations", fieldOptions.iterations);
    fieldOptions.tolerance = fieldCfg.value("tolerance", fieldOptions.tolerance);
    fieldOptions.device = fieldCfg.value("device", fieldOptions.device);
    fieldOptions.workers = workers;
    Point low, high;
    for (int a = 0; a < 3; ++a) { low[a] = region.center[a] - regionOptions.halfSize; high[a] = region.center[a] + regionOptions.halfSize; }
    started = Clock::now();
    const auto field = vc::geometry::solveWindingField(solveXyz, solveValue, solveWeight, solveXyz, solveNormal, solveWeight,
                                                       low, high, fieldOptions);
    timings["field"] = seconds(started);

    vc::geometry::WindingSurfaceOptions surfaceOptions;
    const Json surfaceCfg = cfg.value("surface", Json::object());
    surfaceOptions.step = surfaceCfg.value("step", surfaceOptions.step);
    surfaceOptions.relaxSweeps = surfaceCfg.value("relax_sweeps", surfaceOptions.relaxSweeps);
    surfaceOptions.radius = std::int64_t(std::llround(halfSize / surfaceOptions.step));
    started = Clock::now();
    // Columns run around the scroll (across the axis and the seed's radius), rows along its axis.
    const auto radial = seam.relative(region.center);
    auto surface = vc::geometry::traceWindingSurface(field, region.center, Point{-radial[1], radial[0], 0}, surfaceOptions);
    timings["surface"] = seconds(started);

    // Field value against the solve's label at the samples, per family, and the left-out samples'
    // distance to the solved sheet (to first order: value over slope).
    std::vector<double> residual[2], spacing, holdoutDistance, sheetDistance;
    // Samples of the other sheets within the surface's extent, by label: how many there are and how many
    // the solved seed sheet passes on the wrong side of (the field's sign there is not the label's).
    std::map<double, std::array<std::int64_t, 2>> sides;
    std::int64_t holdoutMissed = 0, heldCount = 0;
    for (std::size_t i = 0; i < samples; ++i) {
        double value; Point gradient;
        const bool inside = field.sample({region.xyz[3*i], region.xyz[3*i+1], region.xyz[3*i+2]}, value, gradient);
        const double slope = inside ? std::sqrt(gradient[0]*gradient[0] + gradient[1]*gradient[1] + gradient[2]*gradient[2]) : 0.;
        if (held[i]) {
            ++heldCount;
            if (inside && slope > 0) holdoutDistance.push_back(std::abs(value) / slope); else ++holdoutMissed;
            continue;
        }
        if (!inside) continue;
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
    std::vector<double> edges;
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
    Json wrongSide = Json::array();
    for (const auto& [label, side] : sides)
        wrongSide.push_back(Json{{"label", label}, {"samples", side[0]}, {"wrong", side[1]},
                                 {"percent", 100. * double(side[1]) / double(side[0])}});
    Json levels = Json::array();
    for (const auto& level : field.levels)
        levels.push_back(Json{{"cell", level.cell}, {"nodes", level.nodes}, {"active_nodes", level.activeNodes},
                              {"value_rows", level.valueRows}, {"normal_rows", level.normalRows},
                              {"iterations", level.iterations}, {"residual", level.residual}});
    Json report{
        {"fiber", cfg.at("fiber")}, {"sample", seedSample}, {"winding_run", windingRun},
        {"center", region.center}, {"target", region.target},
        {"fibers", fibers}, {"samples", samples}, {"held_out", heldCount},
        {"levels", levels}, {"seconds", timings},
        {"residual_windings", {{"h", percentiles(residual[0])}, {"v", percentiles(residual[1])}}},
        {"spacing_voxels", percentiles(spacing)},
        {"wrong_side", wrongSide},
        {"seed_sheet_distance_voxels", percentiles(sheetDistance)},
        {"seed_sheet_within_voxels", {{"5", within(sheetDistance, 5)}, {"10", within(sheetDistance, 10)}, {"20", within(sheetDistance, 20)}, {"35", within(sheetDistance, 35)}}},
        {"surface", {{"points", placed}, {"of", surface.rows * surface.columns}, {"step", surfaceOptions.step},
                     {"edge_length_voxels", percentiles(edges)}}}};
    if (holdout > 0) {
        report["holdout_distance_voxels"] = percentiles(holdoutDistance);
        report["holdout_missed"] = holdoutMissed;
    }

    const std::filesystem::path output = cfg.at("output").get<std::string>();
    std::filesystem::create_directories(output);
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
        vcr::grid::Request request;
        request.levels = {vcr::zarr::gridLevel(ct)};
        const auto sampled = vcr::grid::sample(grid, raster, request);
        const std::size_t pixels = std::size_t(raster.width) * raster.height;
        std::vector<std::uint8_t> gray(pixels), covered(pixels);
        vcr::display::toUint8(sampled.values.data(), pixels, gray.data(), covered.data());
        cv::Mat_<cv::Vec4b> page(raster.height, raster.width);
        for (std::size_t i = 0; i < pixels; ++i) page(int(i / raster.width), int(i % raster.width)) = {gray[i], gray[i], gray[i], std::uint8_t(covered[i] ? 255 : 0)};
        vcr::sources::TiffOptions tiffOptions;
        tiffOptions.compression = "lzw"; tiffOptions.pages = 4; tiffOptions.alpha = true;
        vcr::sources::TiffWriter writer(output / "render.tif", "|u1", raster.height, raster.width, 4, tiffOptions);
        writer.writePage(page.data, "ct");

        // Every sample of the seed's sheet and of the V fibers half a winding to either side, in pixels.
        struct Drawn { double x = 0, y = 0, off = 0; bool on = false; };
        std::vector<Drawn> drawn(samples);
        vc::objects::parallelFor((samples + 255) / 256, workers, [&](std::size_t block) {
            for (std::size_t i = block * 256; i < std::min(samples, (block + 1) * 256); ++i) {
                if (std::abs(region.value[i]) > .5) continue;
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
        {
            const std::int64_t middle = surfaceOptions.radius, side = surface.columns;
            const auto vertex = [&](std::int64_t r, std::int64_t c) {
                const auto i = 3 * (r * side + c);
                return Point{surface.xyz[i], surface.xyz[i + 1], surface.xyz[i + 2]};
            };
            if (!surface.valid[middle * side + middle + 1] || !surface.valid[middle * side + middle - 1])
                throw std::runtime_error("the surface has no column step at the seed");
            const Point origin = vertex(middle, middle), next = vertex(middle, middle + 1), previous = vertex(middle, middle - 1);
            const auto dot = [](const Point& a, const Point& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
            const auto unit = [&](Point a) { const double n = std::sqrt(dot(a, a)); for (auto& v : a) v /= n; return a; };
            double seedValue; Point normal;
            if (!field.sample(origin, seedValue, normal)) throw std::runtime_error("the seed is outside the field");
            normal = unit(normal);
            Point across{next[0] - previous[0], next[1] - previous[1], next[2] - previous[2]};  // along the H fibers
            const double tilt = dot(across, normal);
            for (int k = 0; k < 3; ++k) across[k] -= tilt * normal[k];
            across = unit(across);
            const Point along = {normal[1]*across[2] - normal[2]*across[1], normal[2]*across[0] - normal[0]*across[2],
                                 normal[0]*across[1] - normal[1]*across[0]};
            const int width = 2 * int(halfSize) + 1, height = 2 * render.value("profile_half_height", 400) + 1;
            const auto pixelOf = [&](const Point& p, double& x, double& y, double& out) {
                const Point d{p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]};
                x = dot(d, along) + width / 2; y = dot(d, normal) + height / 2; out = dot(d, across);
            };
            const auto pointOf = [&](int x, int y) {
                Point p;
                for (int k = 0; k < 3; ++k) p[k] = origin[k] + (x - width / 2) * along[k] + (y - height / 2) * normal[k];
                return p;
            };
            auto full = vcr::zarr::openPyramidLevel(render.at("volume").get<std::string>(), 0, openOptions);
            const Point corner = pointOf(0, 0);
            vcr::grid::Request planeRequest;
            planeRequest.levels = {vcr::zarr::gridLevel(full)};
            const auto slice = vcr::grid::sample(vcr::grid::Plane{{float(corner[0]), float(corner[1]), float(corner[2])},
                {float(along[0]), float(along[1]), float(along[2])}, {float(normal[0]), float(normal[1]), float(normal[2])},
                {float(across[0]), float(across[1]), float(across[2])}, width, height}, planeRequest);
            const std::size_t count = std::size_t(width) * height;
            std::vector<std::uint8_t> sliceGray(count), sliceCovered(count);
            vcr::display::toUint8(slice.values.data(), count, sliceGray.data(), sliceCovered.data());
            cv::Mat_<cv::Vec4b> image(height, width);
            for (std::size_t i = 0; i < count; ++i)
                image(int(i / width), int(i % width)) = {sliceGray[i], sliceGray[i], sliceGray[i], std::uint8_t(sliceCovered[i] ? 255 : 0)};
            vcr::sources::TiffOptions profileOptions;
            profileOptions.compression = "lzw"; profileOptions.pages = 8; profileOptions.alpha = true;
            vcr::sources::TiffWriter profile(output / "profile.tif", "|u1", height, width, 4, profileOptions);
            profile.writePage(image.data, "ct");

            // The field in the plane, in half windings: its level sets are where the whole part changes.
            std::vector<float> halves(count, std::numeric_limits<float>::quiet_NaN());
            vc::objects::parallelFor(std::size_t(height), workers, [&](std::size_t y) {
                for (int x = 0; x < width; ++x) {
                    double value; Point gradient;
                    if (field.sample(pointOf(x, int(y)), value, gradient)) halves[y * width + x] = float(2 * value);
                }
            });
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

            // The fibers: H fibers cross the plane (a dot where a segment passes through it), V fibers
            // run along it (their segments within `slab` voxels of the plane).
            const double slab = render.value("profile_slab", 40.);
            struct Kind { const char* name; int family; int which; cv::Scalar color; };  // which: 0 seed value, 1 other
            const double seedV[2] = {.5, -.5};
            for (const Kind& kind : {Kind{"h fibers of the seed winding", 0, 0, {255, 40, 40, 255}}, Kind{"h fibers of other windings", 0, 1, {255, 150, 0, 255}},
                                     Kind{"v fibers +0.5", 1, 0, {60, 255, 60, 255}}, Kind{"v fibers -0.5", 1, 1, {80, 140, 255, 255}},
                                     Kind{"v fibers of other windings", 1, 2, {200, 80, 255, 255}}}) {
                image.setTo(cv::Vec4b{0, 0, 0, 0});
                for (std::size_t i = 0; i + 1 < samples; ++i) {
                    if (region.fiber[i + 1] != region.fiber[i] || region.point[i + 1] != region.point[i] + 1) continue;
                    if (family[region.fiber[i]] != kind.family) continue;
                    const double value = region.value[i];
                    const int which = kind.family == 0 ? (value == 0 ? 0 : 1) : value == seedV[0] ? 0 : value == seedV[1] ? 1 : 2;
                    if (which != kind.which) continue;
                    double x0, y0, o0, x1, y1, o1;
                    pixelOf({region.xyz[3*i], region.xyz[3*i+1], region.xyz[3*i+2]}, x0, y0, o0);
                    pixelOf({region.xyz[3*i+3], region.xyz[3*i+4], region.xyz[3*i+5]}, x1, y1, o1);
                    if (kind.family == 0) {
                        if ((o0 < 0) == (o1 < 0)) continue;
                        const double t = o0 / (o0 - o1);
                        cv::circle(image, cv::Point2d(x0 + t * (x1 - x0), y0 + t * (y1 - y0)), 4, kind.color, cv::FILLED, cv::LINE_AA);
                    } else if (std::abs(o0) <= slab && std::abs(o1) <= slab) {
                        cv::line(image, cv::Point2d(x0, y0), cv::Point2d(x1, y1), kind.color, 2, cv::LINE_AA);
                    }
                }
                profile.writePage(image.data, kind.name);
            }
            profile.finish();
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
    std::ofstream(output / "report.json") << report.dump(1) << '\n';
    std::cout << report.dump(1) << '\n';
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
