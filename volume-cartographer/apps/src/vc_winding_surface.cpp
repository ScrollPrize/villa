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
//   workers        CPU threads (default 32)
//   output         directory: surface/ (tifxyz), report.json
#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"

#include <vc_object_store/geometry/WindingField.hpp>
#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include <vc_object_store/objects/FiberGraphSolveExtension.hpp>
#include <vc_object_store/objects/ObjectCollection.hpp>
#include <vc_object_store/objects/UmbilicusFile.hpp>
#include <vc_reader/tifxyz.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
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
    // Columns along the scroll axis.
    auto surface = vc::geometry::traceWindingSurface(field, region.center, Point{0, 0, 1}, surfaceOptions);
    timings["surface"] = seconds(started);

    // Field value against the solve's label at the samples, per family, and the left-out samples'
    // distance to the solved sheet (to first order: value over slope).
    std::vector<double> residual[2], spacing, holdoutDistance;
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
        {"surface", {{"points", placed}, {"of", surface.rows * surface.columns}, {"step", surfaceOptions.step},
                     {"edge_length_voxels", percentiles(edges)}}}};
    if (holdout > 0) {
        report["holdout_distance_voxels"] = percentiles(holdoutDistance);
        report["holdout_missed"] = holdoutMissed;
    }

    const std::filesystem::path output = cfg.at("output").get<std::string>();
    std::filesystem::create_directories(output);
    vcr::tifxyz::Metadata metadata;
    metadata.scale = {1 / surfaceOptions.step, 1 / surfaceOptions.step};
    vcr::tifxyz::Surface grid(surface.rows, surface.columns, std::vector<float>(surface.xyz.begin(), surface.xyz.end()),
                              std::move(surface.valid), metadata);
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
