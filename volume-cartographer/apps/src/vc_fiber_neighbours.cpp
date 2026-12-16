// vc_fiber_neighbours: the neighbours stage of the winding chain. Infers every
// signed fiber's normal along its strip samples from the signed strip samples
// of OTHER fibers nearby (vc::fiber_tracer::FiberNeighbourField) and stores
// them as the strip samples of a new `neighbours` run (vc_object_store
// objects/FiberStripSamples.hpp), which a later extraction reads as
// `neighbour_normals`.
//
// Config:
//   database        input store: a sign stage's output (its normal-sign run,
//                   and through its references the extraction's strip samples
//                   and constraints)
//   result_store    new output store
//   sign_run, extraction_run   select runs when the store holds several
//   variant         {falloff, frame, scales, parallel_scales, radius, first_sigma, fiber_cap};
//                   default the PHerc0332 setting: gaussian, fiber frame, scales
//                   128/32/128, parallel scales 192/192/64, radius 384
//   batch_fibers    query fibers per region batch (default 20000)
//   cell_size       cell size of the output's spatial index (default: the input's)
//   workers         default 32
//   folds           {path, dilate, cell}: a fold-detection uint8 array (p = v / 255) on a grid of `cell` voxels
//                   (default 32), max-dilated by `dilate` cells (default 1); each neighbour sample's weight times
//                   1 - p of the largest value on the segment from the query sample to it (across a fold: less)
//
// Every signed fiber is a query; it leaves out its strict crossing partners
// (perpendicular, both normals valid, |dot| > cos 30 deg, |winding distance| < 1,
// both signed), so a strict-crossing check stays independent of the result.
// Queries run in batches of nearby fibers (Morton order of their first cell);
// a batch loads only the fibers with samples within the radius of its query
// samples, which is exactly what the field would gather.
#include "vc/fiber_tracer/FiberGapFalloff.hpp"
#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"
#include "vc/fiber_tracer/FiberStripStore.hpp"
#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include <vc_object_store/objects/FiberGraphRegion.hpp>
#include <vc_object_store/objects/FiberGraphSolveExtension.hpp>
#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_object_store/objects/FiberStripSamples.hpp>
#include <vc_object_store/objects/ObjectCollection.hpp>
#include <vc_object_store/objects/ObjectStore.hpp>
#include <vc_object_store/Uuid.hpp>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <unordered_map>

namespace {
using Json = nlohmann::json;
namespace vo = vc::objects;
using vc::fiber_tracer::FiberNeighbourFrame;
using vc::fiber_tracer::FiberNeighbourVariant;
using Clock = std::chrono::steady_clock;

FiberNeighbourVariant parseVariant(const Json& v)
{
    const auto frameName = v.value("frame", std::string("fiber"));
    const FiberNeighbourFrame frame = frameName == "isotropic" ? FiberNeighbourFrame::Isotropic : frameName == "own" ? FiberNeighbourFrame::Own
        : frameName == "prediction" ? FiberNeighbourFrame::Prediction : frameName == "two_pass" ? FiberNeighbourFrame::TwoPass
        : frameName == "fiber" ? FiberNeighbourFrame::Fiber
        : throw std::invalid_argument("variant: frame must be isotropic, own, prediction, two_pass or fiber");
    const auto three = [&](const char* key, std::array<double, 3> fallback) {
        if (!v.contains(key)) return fallback;
        const auto s = v.at(key).get<std::vector<double>>();
        if (s.size() != 3) throw std::invalid_argument(std::string("variant: ") + key + " are (tangent, side, normal)");
        return std::array<double, 3>{s[0], s[1], s[2]};
    };
    FiberNeighbourVariant variant;
    variant.falloff = parseGapFalloff(v.value("falloff", std::string("gaussian")));
    variant.frame = frame;
    variant.scales = three("scales", {128., 32., 128.});
    variant.parallelScales = three("parallel_scales", {192., 192., 64.});
    variant.radius = v.value("radius", 384.);
    variant.firstSigma = v.value("first_sigma", 64.);
    variant.fiberCap = v.value("fiber_cap", false);
    for (const auto x : {variant.radius, variant.firstSigma, variant.scales[0], variant.scales[1], variant.scales[2],
                         variant.parallelScales[0], variant.parallelScales[1], variant.parallelScales[2]})
        if (!(x > 0.)) throw std::invalid_argument("variant: positive radius, scales and first_sigma required");
    return variant;
}

// The uint8 fold grid over [lo, hi) (xyz voxels) plus `margin` cells, nearest samples of the array's cells.
std::pair<std::vector<uint8_t>, vo::FiberUint8Grid> readFoldGrid(const std::string& path, const std::array<double, 3>& lo,
                                                                 const std::array<double, 3>& hi, const double cell, const int margin)
{
    auto opened = vcr::zarr::openArray(path, {});
    if (opened.meta.shape.size() != 3 || opened.meta.dtype != "|u1") throw std::invalid_argument("folds must be a 3D uint8 array");
    std::array<int64_t, 3> first{}, count{};  // zyx cells
    for (int a = 0; a < 3; ++a) {
        const int axis = 2 - a;  // zyx index a <-> xyz axis
        first[a] = std::max<int64_t>(0, int64_t(std::floor(lo[axis] / cell)) - margin);
        const int64_t end = std::min<int64_t>(int64_t(opened.meta.shape[a]), int64_t(std::ceil(hi[axis] / cell)) + margin);
        count[a] = std::max<int64_t>(0, end - first[a]);
    }
    const size_t plane = size_t(count[1] * count[2]);
    std::vector<uint8_t> values(size_t(count[0]) * plane, 0);
    std::vector<double> zyx(3 * plane);
    for (int64_t z = 0; z < count[0]; ++z) {
        size_t k = 0;
        for (int64_t y = 0; y < count[1]; ++y)
            for (int64_t x = 0; x < count[2]; ++x, k += 3) {
                zyx[k] = double(first[0] + z);
                zyx[k + 1] = double(first[1] + y);
                zyx[k + 2] = double(first[2] + x);
            }
        opened.array->sample_nearest(zyx.data(), plane, values.data() + size_t(z) * plane);
    }
    vo::FiberUint8Grid grid{{}, count, {double(first[2]) * cell, double(first[1]) * cell, double(first[0]) * cell}, cell};
    return {std::move(values), grid};
}

Json run(const Json& cfg)
{
    const auto started = Clock::now();
    const size_t workers = cfg.value("workers", size_t{32});
    const size_t batchFibers = cfg.value("batch_fibers", size_t{20000});
    if (!workers || !batchFibers) throw std::invalid_argument("workers and batch_fibers must be positive");
    // The loops hand out fine stripes; the pool's size bounds the workers.
    cv::setNumThreads(int(workers));
    const auto variant = parseVariant(cfg.value("variant", Json::object()));
    const std::filesystem::path input = cfg.at("database").get<std::string>(), output = cfg.at("result_store").get<std::string>();
    if (std::filesystem::exists(output)) throw std::invalid_argument("result_store exists: " + output.string());

    vo::OpenOptions readOnly;
    readOnly.readOnly = true;
    auto store = vo::ObjectCollection::open(input, readOnly);
    const auto txn = store.read();
    const auto optionalRun = [&](const char* key) {
        return cfg.contains(key) ? std::optional<std::string>(cfg.at(key).get<std::string>()) : std::nullopt;
    };
    const auto signRun = vo::selectFiberGraphRun(store, txn, "normal_sign", optionalRun("sign_run"));
    const auto stripRun = vo::selectFiberGraphRun(store, txn, "constraint_extraction", optionalRun("extraction_run"));
    vo::StripSampleReader reader(store, txn, stripRun);
    reader.preload();
    const auto& fibers = reader.fibers();
    const size_t n = fibers.size();

    // Signs of the sign run, by strip ordinal (0: unsigned, no source and no query).
    std::vector<int> sign(n, 0);
    {
        const auto columns = vo::readFiberGraphResultColumns(store, txn, signRun);
        for (size_t i = 0; i < columns.fiberUuids.size(); ++i)
            if (columns.valid[i][2])
                if (const auto o = reader.ordinal(columns.fiberUuids[i])) sign[*o] = int(columns.integers[i][2]);
    }
    // Strict crossing partners to leave out.
    std::vector<std::vector<uint32_t>> excluded(n);
    size_t strict = 0;
    {
        const double cos30 = std::cos(M_PI / 6.);
        // Only constraints between two signed fibers matter: a filtered read of their graph.
        std::vector<vo::FiberGraphUuid> signedFibers;
        for (size_t o = 0; o < n; ++o)
            if (sign[o]) signedFibers.push_back(fibers[o]);
        std::sort(signedFibers.begin(), signedFibers.end());
        for (const auto& c : vo::readCompactFiberConstraintGraph(store, txn, workers, {}, &signedFibers)) {
            if (c.parallel || !c.validA || !c.validB || !std::isfinite(c.windingDistance) || !(std::abs(c.windingDistance) < 1.)) continue;
            const double dot = c.normalA[0] * c.normalB[0] + c.normalA[1] * c.normalB[1] + c.normalA[2] * c.normalB[2];
            if (!(std::abs(dot) > cos30)) continue;
            const auto a = reader.ordinal(c.a), b = reader.ordinal(c.b);
            if (!a || !b || !sign[*a] || !sign[*b]) continue;
            excluded[*a].push_back(*b);
            excluded[*b].push_back(*a);
            ++strict;
        }
        for (auto& e : excluded) {
            std::sort(e.begin(), e.end());
            e.erase(std::unique(e.begin(), e.end()), e.end());
        }
    }
    // Query order: each signed fiber at its first cell in cell-key (Morton) order.
    std::vector<uint32_t> queries;
    {
        std::vector<int64_t> keys;
        for (const auto& [key, ordinals] : reader.cells()) keys.push_back(key);
        std::sort(keys.begin(), keys.end());
        std::vector<char> placed(n, 0);
        for (const auto key : keys)
            for (const auto o : reader.cells().at(key))
                if (!placed[o] && sign[o]) { placed[o] = 1; queries.push_back(o); }
    }

    // folds: the fold grid around the query fibers' samples (plus the radius).
    std::vector<uint8_t> foldValues;
    std::optional<vo::FiberDilatedGrid> fold;
    Json foldReport;
    if (cfg.contains("folds")) {
        const auto& f = cfg.at("folds");
        const double cell = f.value("cell", 32.);
        const int dilate = f.value("dilate", 1);
        std::array<double, 3> lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
        for (const auto o : queries)
            if (const auto s = reader.samples(o))
                for (const auto& x : s->samples)
                    for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], x.point[a]); hi[a] = std::max(hi[a], x.point[a]); }
        const auto foldStarted = Clock::now();
        auto [values, grid] = readFoldGrid(f.at("path").get<std::string>(), lo, hi, cell, dilate + 1 + int(std::ceil(variant.radius / cell)));
        foldValues = std::move(values);
        grid.values = foldValues;
        fold.emplace(grid, dilate, workers);
        foldReport = Json{{"path", f.at("path")}, {"dilate_cells", dilate}, {"cell_voxels", cell},
                          {"grid_zyx", grid.shape}, {"seconds", std::chrono::duration<double>(Clock::now() - foldStarted).count()}};
        std::cout << Json{{"stage", "neighbour_folds"}, {"folds", foldReport}}.dump() << std::endl;
    }

    std::vector<vo::StripFiberSamples> inferred;
    std::atomic<size_t> querySamples{0}, inferredSamples{0}, frameFallbacks{0};
    size_t loadedFibers = 0, batches = 0;
    double loadSeconds = 0., inferSeconds = 0.;
    for (size_t begin = 0; begin < queries.size(); begin += batchFibers, ++batches) {
        const auto batch = std::span(queries).subspan(begin, std::min(batchFibers, queries.size() - begin));
        auto t = Clock::now();
        // The batch's query samples, then every fiber within the radius of them. The
        // run is preloaded, so the fibers decode from memory on all workers; stripes
        // are a few fibers each, because a fiber's cost varies with its length.
        const auto each = [&](size_t n, const auto& fn) {
            cv::parallel_for_(cv::Range(0, int(n)), [&](const cv::Range& r) {
                for (int i = r.start; i < r.end; ++i) fn(size_t(i));
            }, std::max(1., double(n) / 8.));
        };
        std::vector<vo::StripFiberSamples> batchSamples(batch.size());
        std::atomic<bool> missing{false};
        each(batch.size(), [&](size_t i) {
            auto s = reader.samples(batch[i]);
            if (!s) { missing = true; return; }
            batchSamples[i] = std::move(*s);
        });
        if (missing) throw std::runtime_error("neighbours: fiber listed without samples");
        std::vector<std::array<double, 3>> points;
        for (const auto& s : batchSamples)
            for (const auto& x : s.samples) points.push_back(x.point);
        // Candidates in ordinal order: the batch itself and the signed fibers near it.
        std::vector<uint32_t> candidates(batch.begin(), batch.end());
        for (const auto o : reader.fibersNear(points, variant.radius))
            if (sign[o]) candidates.push_back(o);
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        std::vector<std::pair<uint32_t, uint32_t>> batchIndex(batch.size());  // ordinal, position in the batch
        for (size_t i = 0; i < batch.size(); ++i) batchIndex[i] = {batch[i], uint32_t(i)};
        std::sort(batchIndex.begin(), batchIndex.end());
        std::vector<std::vector<vc::fiber_tracer::FiberStripSample>> candidateSamples(candidates.size());
        std::vector<uint8_t> present(candidates.size(), 0);
        each(candidates.size(), [&](size_t m) {
            const auto o = candidates[m];
            std::optional<vo::StripFiberSamples> decoded;
            const vo::StripFiberSamples* s = nullptr;
            const auto mine = std::lower_bound(batchIndex.begin(), batchIndex.end(), std::pair<uint32_t, uint32_t>{o, 0});
            if (mine != batchIndex.end() && mine->first == o) {
                s = &batchSamples[mine->second];
            } else {
                decoded = reader.samples(o);
                if (!decoded) return;
                s = &*decoded;
            }
            candidateSamples[m].reserve(s->samples.size());
            for (const auto& x : s->samples) candidateSamples[m].push_back(vc::fiber_tracer::toFiberStripSample(x));
            present[m] = 1;
        });
        std::vector<uint32_t> members;
        std::vector<std::vector<vc::fiber_tracer::FiberStripSample>> fieldSamples;
        std::vector<int> fieldSigns;
        for (size_t m = 0; m < candidates.size(); ++m)
            if (present[m]) {
                members.push_back(candidates[m]);
                fieldSamples.push_back(std::move(candidateSamples[m]));
                fieldSigns.push_back(sign[candidates[m]]);
            }
        const size_t loadedCount = members.size();
        loadedFibers += loadedCount;
        const auto position = [&](uint32_t o) { return uint32_t(std::lower_bound(members.begin(), members.end(), o) - members.begin()); };
        loadSeconds += std::chrono::duration<double>(Clock::now() - t).count();
        t = Clock::now();
        const vc::fiber_tracer::FiberNeighbourField field(std::move(fieldSamples), std::move(fieldSigns), variant.radius);
        std::vector<vo::StripFiberSamples> out(batch.size());
        const std::array<FiberNeighbourVariant, 1> variants{variant};
        cv::parallel_for_(cv::Range(0, int(batch.size())), [&](const cv::Range& r) {
            for (int qi = r.start; qi < r.end; ++qi) {
                const auto o = batch[size_t(qi)];
                const auto self = position(o);
                std::set<uint32_t> skip;
                for (const auto e : excluded[o])
                    if (std::binary_search(members.begin(), members.end(), e)) skip.insert(position(e));
                const auto& own = field.fiber(self);
                vc::fiber_tracer::FiberNeighbourCounts counts;
                const auto estimates = field.infer(own, variants, int64_t(self), &skip, &counts, fold ? &*fold : nullptr);
                auto& result = out[size_t(qi)];
                result.fiber = fibers[o];
                result.spacing = batchSamples[size_t(qi)].spacing;
                for (size_t s = 0; s < own.size(); ++s) {
                    const auto& e = estimates[s];
                    if (!(e.count > 0.)) continue;
                    result.samples.push_back({own[s].arc, {own[s].point[0], own[s].point[1], own[s].point[2]},
                                              {e.axis[0], e.axis[1], e.axis[2]},
                                              {own[s].prediction[0], own[s].prediction[1], own[s].prediction[2]}});
                    result.weights.push_back(float(e.weight));
                }
                querySamples += own.size();
                inferredSamples += result.samples.size();
                frameFallbacks += counts.frameFallbacks;
            }
        }, std::max(1., double(batch.size()) / 8.));
        for (auto& r : out)
            if (!r.samples.empty()) inferred.push_back(std::move(r));
        inferSeconds += std::chrono::duration<double>(Clock::now() - t).count();
        std::cout << Json{{"event", "neighbours_progress"}, {"queries", begin + batch.size()}, {"total", queries.size()},
                          {"batch_fibers_loaded", loadedCount},
                          {"elapsed_seconds", std::chrono::duration<double>(Clock::now() - started).count()}}.dump()
                  << std::endl;
    }

    // Output store: the neighbours run, its inputs and its strip samples.
    const auto runUuid = vo::util::newUuid();
    const auto status = store.provisioning(txn);
    const vo::ExtensionSource source{store.uuid(txn), status.generation, status.commitSequence};
    const double cellSize = cfg.value("cell_size", reader.cellSize());
    const std::map<std::string, vo::FiberGraphSetting> settings{
        {"radius", variant.radius}, {"scale_tangent", variant.scales[0]}, {"scale_side", variant.scales[1]},
        {"scale_normal", variant.scales[2]}, {"parallel_scale_tangent", variant.parallelScales[0]},
        {"parallel_scale_side", variant.parallelScales[1]}, {"parallel_scale_normal", variant.parallelScales[2]},
        {"first_sigma", variant.firstSigma}, {"fiber_cap", variant.fiberCap}, {"cell_size", cellSize},
        {"frame", int64_t(variant.frame)}, {"falloff", int64_t(variant.falloff)}};
    {
        vo::OpenOptions create;
        create.author = "vc_fiber_neighbours";
        auto result = vo::ObjectStore::create(output, create);
        auto write = result.write();
        for (auto kind : {vo::FiberGraphTable::Runs, vo::FiberGraphTable::Inputs, vo::FiberGraphTable::Strips,
                          vo::FiberGraphTable::StripFibers}) {
            auto table = vo::fiberGraphSolveTable(kind);
            table.basedOn = {source};
            result.createExtensionTable(write, table);
        }
        const auto append = [&](const vo::InitialExtensionRow& row) {
            result.appendExtensionRows(write, row.table, std::span(&row.values, 1));
        };
        append(vo::fiberGraphRunRow(runUuid, "neighbours", "native", settings));
        append(vo::fiberGraphInputRow(runUuid, "signs", source, signRun));
        append(vo::fiberGraphInputRow(runUuid, "strip_samples", source, stripRun));
        const auto rows = vo::stripRows(runUuid, cellSize, inferred);
        result.appendExtensionRows(write, vo::fiberGraphSolveTable(vo::FiberGraphTable::Strips).name, rows.strips);
        result.appendExtensionRows(write, vo::fiberGraphSolveTable(vo::FiberGraphTable::StripFibers).name, rows.fibers);
        write.commit();
    }
    return {{"run_uuid", runUuid}, {"folds", foldReport}, {"sign_run", signRun}, {"extraction_run", stripRun}, {"fibers", n},
            {"signed_fibers", queries.size()}, {"fibers_with_inferred_normals", inferred.size()},
            {"query_samples", querySamples.load()}, {"inferred_samples", inferredSamples.load()},
            {"strict_crossings_left_out", strict}, {"frame_fallbacks", frameFallbacks.load()}, {"batches", batches},
            {"fibers_loaded", loadedFibers}, {"load_seconds", loadSeconds}, {"infer_seconds", inferSeconds},
            {"seconds", std::chrono::duration<double>(Clock::now() - started).count()}};
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "usage: vc_fiber_neighbours config.json\n";
        return 2;
    }
    try {
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error(std::string("cannot read ") + argv[1]);
        const auto summary = run(Json::parse(in));
        std::cout << "NEIGHBOURS_COMPLETE " << summary.dump() << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vc_fiber_neighbours: " << e.what() << "\n";
        return 1;
    }
}
