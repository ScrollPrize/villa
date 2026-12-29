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
//   cell_size       cell size of the output's spatial index (default: the input's)
//   workers         default 32
//   volume_locator  with folds: the CT volume, whose grid the fold grid must cover (FiberPipelineVolume.hpp)
//   folds           {path, dilate, cell, step}: a fold-detection uint8 array (p = v / 255) on a grid of `cell` voxels
//                   (default 32), max-dilated by `dilate` cells (default 1); each neighbour sample's weight times
//                   1 - p of the largest value on the segment between the fold cells of the query sample and of it
//                   (across a fold: less; once per cell pair),
//                   sampled every `step` voxels (default: one cell)
//
// Every signed fiber is a query; it leaves out its strict crossing partners
// (perpendicular, both normals valid, |dot| > cos 30 deg, |winding distance| < 1,
// both signed), so a strict-crossing check stays independent of the result.
// The run is read once (in parallel), the signed fibers form one field, and the
// queries (Morton order of their first cell, for locality) go through one work
// queue on all workers.
#include "FiberPipelineVolume.hpp"
#include "vc/fiber_tracer/FiberGapFalloff.hpp"
#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"
#include "vc/fiber_tracer/FiberStripStore.hpp"
#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include <vc_object_store/objects/FiberGraphRegion.hpp>
#include <vc_object_store/objects/FiberGraphSolveExtension.hpp>
#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_object_store/objects/FiberStripSamples.hpp>
#include <vc_object_store/objects/InitialImport.hpp>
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
#include <limits>
#include <optional>
#include <set>
#include <thread>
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

// The uint8 fold grid over [lo, hi) (xyz voxels) plus `margin` cells: one region read of the array.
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
    std::vector<uint8_t> values(size_t(count[0] * count[1] * count[2]), 0);
    if (!values.empty())
        opened.array->read_many({{first[0], first[1], first[2]}}, {{count[0], count[1], count[2]}}, {values.data()});
    vo::FiberUint8Grid grid{{}, count, {double(first[2]) * cell, double(first[1]) * cell, double(first[0]) * cell}, cell};
    return {std::move(values), grid};
}

Json run(const Json& cfg)
{
    const auto started = Clock::now();
    const size_t workers = cfg.value("workers", size_t{32});
    if (!workers) throw std::invalid_argument("workers must be positive");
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
    Json timing;
    auto stepStarted = Clock::now();
    const auto lap = [&](const char* name) {
        const auto now = Clock::now();
        timing[name] = std::chrono::duration<double>(now - stepStarted).count();
        std::cout << Json{{"stage", "neighbours_setup"}, {"step", name}, {"seconds", timing[name]}}.dump() << std::endl;
        stepStarted = now;
    };
    const auto index = reader.index(workers);
    const auto& fibers = reader.fibers();
    const size_t n = fibers.size();
    lap("fiber_index");

    // Signs of the sign run, by strip ordinal (0: unsigned, no source and no query).
    std::vector<int> sign(n, 0);
    {
        const auto columns = vo::readFiberGraphResultColumns(store, txn, signRun);
        for (size_t i = 0; i < columns.fiberUuids.size(); ++i)
            if (columns.valid[i][2])
                if (const auto o = reader.ordinal(columns.fiberUuids[i])) sign[*o] = int(columns.integers[i][2]);
    }
    lap("signs");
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
    lap("strict_partners");
    // The field: every signed fiber with samples, in ordinal order, in one array; each is also a query.
    std::vector<uint32_t> members;
    std::vector<int64_t> memberOf(n, -1);
    std::vector<size_t> begin{0};
    std::vector<int> fieldSigns;
    std::vector<double> spacing;
    for (uint32_t o = 0; o < n; ++o)
        if (sign[o] && index[o].count) {
            memberOf[o] = int64_t(members.size());
            members.push_back(o);
            begin.push_back(begin.back() + index[o].count);
            fieldSigns.push_back(sign[o]);
            spacing.push_back(index[o].spacing);
        }
    std::vector<vc::fiber_tracer::FiberStripSample> fieldSamples(begin.back());
    lap("field_alloc");
    {
        // Every stretch of the run, decoded on all workers straight into its place.
        std::vector<std::atomic<uint32_t>> written(members.size());
        std::atomic<bool> bad{false};
        reader.forEachStretch(workers, [&](uint32_t o, uint32_t first, std::span<const vo::StripSample> samples, std::span<const float>) {
            if (o >= n || memberOf[o] < 0) return;
            const auto m = size_t(memberOf[o]);
            if (first + samples.size() > begin[m + 1] - begin[m]) { bad = true; return; }
            auto* to = fieldSamples.data() + begin[m] + first;
            for (size_t i = 0; i < samples.size(); ++i) to[i] = vc::fiber_tracer::toFiberStripSample(samples[i]);
            written[m] += uint32_t(samples.size());
        });
        for (size_t m = 0; m < members.size() && !bad; ++m) bad = written[m] != begin[m + 1] - begin[m];
        if (bad) throw std::runtime_error("neighbours: a signed fiber's stretches do not tile it");
    }
    lap("read_run");
    const auto position = [&](uint32_t o) { return uint32_t(std::lower_bound(members.begin(), members.end(), o) - members.begin()); };
    // Query order: Morton key of each member's first sample cell, ties by ordinal (locality only; no effect on results).
    std::vector<uint32_t> queries(members.size());
    {
        std::vector<int64_t> key(members.size(), std::numeric_limits<int64_t>::max());
        cv::parallel_for_(cv::Range(0, int(members.size())), [&](const cv::Range& r) {
            for (int m = r.start; m < r.end; ++m) {
                queries[size_t(m)] = uint32_t(m);
                for (size_t i = begin[size_t(m)]; i < begin[size_t(m) + 1]; ++i) {
                    const auto& x = fieldSamples[i].point;
                    key[size_t(m)] = std::min(key[size_t(m)], vo::stripCellKey({x[0], x[1], x[2]}, reader.cellSize()));
                }
            }
        });
        std::stable_sort(queries.begin(), queries.end(), [&](uint32_t x, uint32_t y) { return key[x] < key[y]; });
    }
    lap("field_samples");

    // folds: the fold grid around the query fibers' samples (plus the radius).
    std::vector<uint8_t> foldValues;
    std::optional<vo::FiberDilatedGrid> fold;
    double foldStep = 0.;
    Json foldReport;
    if (cfg.contains("folds")) {
        const auto& f = cfg.at("folds");
        const double cell = f.value("cell", 32.);
        const int dilate = f.value("dilate", 1);
        foldStep = f.value("step", cell);
        if (!(foldStep > 0.)) throw std::invalid_argument("folds: step must be positive");
        // The fold grid must be the volume's: one cell per `cell` voxels over the volume's own grid.
        fiber_pipeline::requireVolumeCellGrid(fiber_pipeline::volumeShapeZYX(cfg.at("volume_locator").get<std::string>()),
                                              f.at("path").get<std::string>(), cell, "The fold grid");
        std::array<double, 3> lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
        for (const auto& x : fieldSamples)
            for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], x.point[a]); hi[a] = std::max(hi[a], x.point[a]); }
        const auto foldStarted = Clock::now();
        auto [values, grid] = readFoldGrid(f.at("path").get<std::string>(), lo, hi, cell, dilate + 1 + int(std::ceil(variant.radius / cell)));
        foldValues = std::move(values);
        grid.values = foldValues;
        fold.emplace(grid, dilate, workers);
        foldReport = Json{{"path", f.at("path")}, {"dilate_cells", dilate}, {"cell_voxels", cell}, {"step_voxels", foldStep},
                          {"grid_zyx", grid.shape}, {"seconds", std::chrono::duration<double>(Clock::now() - foldStarted).count()}};
        std::cout << Json{{"stage", "neighbour_folds"}, {"folds", foldReport}}.dump() << std::endl;
    }
    lap("folds");

    const vc::fiber_tracer::FiberNeighbourField field(std::move(fieldSamples), std::move(begin), std::move(fieldSigns), variant.radius);
    lap("field_index");

    // One work queue over the queries on all workers.
    std::vector<vo::StripFiberSamples> out(queries.size());
    std::atomic<size_t> next{0}, done{0}, querySamples{0}, inferredSamples{0}, frameFallbacks{0};
    const std::array<FiberNeighbourVariant, 1> variants{variant};
    const auto inferStarted = Clock::now();
    const auto work = [&] {
        for (size_t qi; (qi = next++) < queries.size();) {
            const auto self = queries[qi];
            const auto o = members[self];
            std::set<uint32_t> skip;
            for (const auto e : excluded[o])
                if (std::binary_search(members.begin(), members.end(), e)) skip.insert(position(e));
            const auto own = field.fiber(self);
            vc::fiber_tracer::FiberNeighbourCounts counts;
            const auto estimates = field.infer(own, variants, int64_t(self), &skip, &counts, fold ? &*fold : nullptr, foldStep);
            auto& result = out[qi];
            result.fiber = fibers[o];
            result.spacing = spacing[self];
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
            const size_t finished = ++done, step = std::max<size_t>(1, queries.size() / 20);
            if (finished % step == 0 || finished == queries.size())
                std::cout << Json{{"event", "neighbours_progress"}, {"queries", finished}, {"total", queries.size()},
                                  {"elapsed_seconds", std::chrono::duration<double>(Clock::now() - started).count()}}.dump()
                          << std::endl;
        }
    };
    {
        std::vector<std::thread> pool;
        for (size_t t = 1; t < workers; ++t) pool.emplace_back(work);
        work();
        for (auto& thread : pool) thread.join();
    }
    const double inferSeconds = std::chrono::duration<double>(Clock::now() - inferStarted).count();
    std::vector<vo::StripFiberSamples> inferred;
    inferred.reserve(out.size());
    for (auto& r : out)
        if (!r.samples.empty()) inferred.push_back(std::move(r));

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
    // Written in parallel: the strip rows in `workers` shards of cell-key ranges (one writer each), built on all
    // workers; shard 0 also holds the run, its inputs and the fiber rows. One packed file.
    Json writeTiming;
    {
        auto t = Clock::now();
        auto rows = vo::stripShardRows(runUuid, cellSize, inferred, workers, workers);
        std::vector<vo::StripFiberSamples>().swap(inferred);
        writeTiming["rows_seconds"] = std::chrono::duration<double>(Clock::now() - t).count();
        vo::InitialImportOptions options;
        options.store.author = "vc_fiber_neighbours";
        options.shards.resize(workers);
        const auto stride = INT64_MAX / int64_t(workers);
        for (size_t i = 0; i < workers; ++i) options.shards[i].objectIds = {1 + int64_t(i) * stride, int64_t(i + 1) * stride};
        for (auto kind : {vo::FiberGraphTable::Runs, vo::FiberGraphTable::Inputs, vo::FiberGraphTable::Strips,
                          vo::FiberGraphTable::StripFibers}) {
            auto table = vo::fiberGraphSolveTable(kind);
            table.basedOn = {source};
            options.extensions.push_back(std::move(table));
        }
        options.packed = vo::PackedStoreOptions{};
        options.packed->exportWorkers = workers;
        const auto strips = vo::fiberGraphSolveTable(vo::FiberGraphTable::Strips).name;
        t = Clock::now();
        const auto result = vo::importInitialCollection(output, options, [&](size_t shard, vo::InitialShardImport& writer) {
            if (shard == 0) {
                for (const auto& row : {vo::fiberGraphRunRow(runUuid, "neighbours", "native", settings),
                                        vo::fiberGraphInputRow(runUuid, "signs", source, signRun),
                                        vo::fiberGraphInputRow(runUuid, "strip_samples", source, stripRun)})
                    writer.appendExtensionRows(row.table, std::span(&row.values, 1));
                writer.appendExtensionRows(vo::fiberGraphSolveTable(vo::FiberGraphTable::StripFibers).name, rows.fibers);
            }
            writer.appendExtensionRows(strips, rows.strips[shard]);
            std::vector<vo::ExtensionRow>().swap(rows.strips[shard]);
        });
        writeTiming["import_seconds"] = std::chrono::duration<double>(Clock::now() - t).count();
        writeTiming["ingestion_seconds"] = result.ingestionSeconds;
        writeTiming["persistence_seconds"] = result.persistenceSeconds;
        std::cout << Json{{"stage", "neighbours_write"}, {"write", writeTiming}}.dump() << std::endl;
    }
    return {{"run_uuid", runUuid}, {"folds", foldReport}, {"setup_seconds", timing}, {"write", writeTiming}, {"sign_run", signRun}, {"extraction_run", stripRun}, {"fibers", n},
            {"signed_fibers", queries.size()}, {"fibers_with_inferred_normals", inferred.size()},
            {"query_samples", querySamples.load()}, {"inferred_samples", inferredSamples.load()},
            {"strict_crossings_left_out", strict}, {"frame_fallbacks", frameFallbacks.load()},
            {"field_samples", field.sampleCount()}, {"infer_seconds", inferSeconds},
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
