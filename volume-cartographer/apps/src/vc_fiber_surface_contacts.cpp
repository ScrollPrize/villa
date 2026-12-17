// vc_fiber_surface_contacts: where fibers lie in front of or behind stored surfaces, and where
// surfaces overlap, as the measurements the winding solve turns into surface constraints
// (vc_object_store/geometry/SurfaceWinding.hpp).
//
// Contacts. Every `sample_step` voxels of arc a fiber's signed strip sample asks the surface index
// for the nearest point of every surface within `radius`. A hit counts when the connector from the
// fiber point to it runs along the fiber's signed normal (|cos| >= `min_cosine`): its side is +1
// when the surface lies outward of the fiber (against the signed normal, which points inward), -1
// inward, and its winding distance is the Lasagna winding density integrated along the connector,
// as the crossings measure theirs. As in the crossing extraction, a contact farther than
// `maximum_winding_distance` windings is dropped.
//
// Overlaps. For every `same-surface` edge between two stored surfaces, valid vertices of the first
// every `overlap_spacing` grid steps are located on the second within `overlap_tolerance` voxels;
// each located vertex is one shared point.
//
// Config:
//   sign_store         the volume's sign store: its extraction run's strip samples,
//                      signed by its normal-sign run (`sign_run` selects one of several)
//   surfaces           the surface store
//   surface_tag        only the surfaces with this tag (default: every surface)
//   volume             volume the surfaces are read in (default: the extraction's volume)
//   winding.manifest   Lasagna dataset with the grad_mag winding density
//   caches             memory_bytes (the process memory cache; remote data under the global VC3D cache root)
//   sample_step        voxels of arc between asked samples (default 64; a multiple of the samples' spacing)
//   radius             search radius in voxels (default 128, the extraction's maximum distance)
//   min_cosine         default 0.1 (the crossings' signed-order minimum)
//   distance_step      integration step of the winding distance in voxels (default 8, as the extraction)
//   maximum_winding_distance  default 1.5 (as the extraction)
//   overlap_spacing    grid steps between probed overlap vertices (default 2)
//   overlap_tolerance  voxels (default 4)
//   workers            default 32
//   output             contacts, 12 doubles per row: fiber (samples file order), arc, surface,
//                      grid column, grid row, hit x, y, z, side, winding distance, cosine,
//                      connector length; `<output>.overlaps`: 9 doubles per row: first surface,
//                      second surface, first column, first row, second column, second row, x, y, z;
//                      `<output>.json`: fiber and surface UUIDs, the samples' statement, the
//                      settings and counts.
#include "vc/core/util/RemoteCacheSettings.hpp"
#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"
#include "vc/fiber_tracer/FiberStripStore.hpp"
#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/LasagnaNormalSampler.hpp"
#include <vc_object_store/ParallelFor.hpp>
#include <vc_object_store/geometry/SurfaceGrid.hpp>
#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include <vc_object_store/objects/ObjectStore.hpp>
#include <vc_object_store/objects/StoreReader.hpp>
#include <vc_object_store/objects/SurfaceGrid.hpp>
#include <vc_reader/cache.hpp>
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
double seconds(const Clock::time_point since)
{
    return std::chrono::duration<double>(Clock::now() - since).count();
}
void writeRows(const std::string& path, const std::vector<double>& rows)
{
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(double)));
    if (!file) throw std::runtime_error("cannot write " + path);
}

struct Contact {
    std::int64_t fiber = 0, surface = 0;
    double arc = 0;
    cv::Vec2f grid{};
    cv::Vec3d point{}, hit{};
    int side = 0;
    double cosine = 0, length = 0;
};

int run(const std::string& configPath)
{
    const auto started = Clock::now();
    std::ifstream configFile(configPath);
    if (!configFile) throw std::invalid_argument("cannot read " + configPath);
    const Json cfg = Json::parse(configFile);
    const std::string signStore = cfg.at("sign_store").get<std::string>();
    const auto signRun =
        cfg.contains("sign_run") ? std::optional<std::string>(cfg.at("sign_run").get<std::string>()) : std::nullopt;
    const auto runs = vc::fiber_tracer::signedStripRuns(signStore, signRun);
    const std::string volume = cfg.value("volume", runs.volume);
    const double sampleStep = cfg.value("sample_step", 64.);
    const double radius = cfg.value("radius", 128.);
    const double minCosine = cfg.value("min_cosine", .1);
    const double maximumWindingDistance = cfg.value("maximum_winding_distance", 1.5);
    const double distanceStep = cfg.value("distance_step", 8.);
    const int overlapSpacing = cfg.value("overlap_spacing", 2);
    const double overlapTolerance = cfg.value("overlap_tolerance", 4.);
    const int workers = cfg.value("workers", 32);
    const std::string output = cfg.at("output").get<std::string>();
    if (!(sampleStep > 0) || !(radius > 0) || !(minCosine >= 0 && minCosine <= 1) || !(distanceStep > 0) ||
        overlapSpacing < 1 || !(overlapTolerance > 0) || workers < 1)
        throw std::invalid_argument("invalid sample_step, radius, min_cosine, distance_step, overlap or workers setting");
    {
        const auto section = cfg.value("caches", Json::object());
        vcr::cache::ProcessCacheSettings settings;
        if (section.contains("memory_bytes")) settings.memoryBytes = section.at("memory_bytes").get<std::size_t>();
        if (section.contains("remote_cache")) vc::settings::rejectCacheRootSetting("caches.remote_cache");
        vcr::cache::configureProcessCaches(settings);
    }

    // Surfaces, in the volume's voxels.
    auto phase = Clock::now();
    vc::objects::OpenOptions storeOptions;
    storeOptions.readOnly = true;
    auto store = vc::objects::ObjectStore::open(cfg.at("surfaces").get<std::string>(), storeOptions);
    const auto txn = store.read();
    const vc::objects::LocalStoreReader reader(store, txn);
    vc::objects::ObjectSelection selection;
    selection.kind = "surface";
    if (cfg.contains("surface_tag")) selection.tag = cfg.at("surface_tag").get<std::string>();
    std::vector<std::string> surfaceUuids;
    for (const auto& record : store.selectObjects(txn, selection)) surfaceUuids.push_back(record.uuid);
    std::vector<std::shared_ptr<vc::object_links::SurfaceGrid>> grids(surfaceUuids.size());
    std::map<const vc::object_links::SurfaceGrid*, std::int64_t> surfaceIndex;
    for (std::size_t s = 0; s < surfaceUuids.size(); ++s) {
        const auto grid = vc::objects::readSurfaceGrid(reader, surfaceUuids[s], volume);
        cv::Mat_<cv::Vec3f> points(int(grid.rows), int(grid.columns));
        std::memcpy(points.data, grid.points.data(), grid.points.size() * sizeof(float));
        grids[s] = std::make_shared<vc::object_links::SurfaceGrid>(
            points, cv::Vec2f(float(grid.scale[0]), float(grid.scale[1])), grid.valid);
        surfaceIndex[grids[s].get()] = std::int64_t(s);
    }
    vc::object_links::SurfaceIndex index;
    index.rebuild(grids);
    const double surfaceSeconds = seconds(phase);
    std::cerr << "surfaces " << grids.size() << " read and indexed in " << surfaceSeconds << " s\n";

    // The volume's signed strips near the surfaces only: a contact lies within `radius`
    // of a surface point.
    phase = Clock::now();
    std::vector<double> surfacePoints;
    for (const auto& grid : grids) {
        const auto& p = grid->rawPoints();
        for (int r = 0; r < p.rows; ++r)
            for (int c = 0; c < p.cols; ++c)
                if (grid->valid(r, c)) surfacePoints.insert(surfacePoints.end(), {double(p(r, c)[0]), double(p(r, c)[1]), double(p(r, c)[2])});
    }
    const auto region = vc::fiber_tracer::stripRegion(surfacePoints, radius);
    surfacePoints.clear();
    const auto file = vc::fiber_tracer::readSignedStripField(signStore, runs.signRun, runs.stripRun, &region);
    const Json statement{{"sign_run", file.signRun}, {"strip_run", file.stripRun},
                         {"sign_store", file.source.storeUuid}, {"coordinate_space", file.coordinateSpace},
                         {"volume_uuid", file.volume}, {"fibers", file.fibers.size()}, {"samples", file.sampleCount}};
    std::cerr << "signed strips of " << file.fibers.size() << " fibers near the surfaces read in " << seconds(phase)
              << " s\n";

    // Contacts.
    phase = Clock::now();
    const auto fibers = file.fibers.size();
    std::vector<std::vector<Contact>> perFiber(fibers);
    std::int64_t asked = 0, hits = 0, offAxis = 0;
    std::mutex tally;
    vc::objects::parallelFor(fibers, std::size_t(workers), [&](std::size_t f) {
        std::int64_t localAsked = 0, localHits = 0, localOffAxis = 0;
        double next = -1;
        for (const auto& sample : file.samples[f]) {
            if (sample.arc < next) continue;
            next = sample.arc + sampleStep;
            ++localAsked;
            const cv::Vec3f point(float(sample.point[0]), float(sample.point[1]), float(sample.point[2]));
            const double norm = cv::norm(sample.normal);
            if (!(norm > 0)) continue;
            const cv::Vec3d inward = sample.normal / norm;
            for (const auto& found : index.locateAll({point, float(radius), {}})) {
                ++localHits;
                const auto& p = found.surface->rawPoints();
                const auto col = found.grid[0], row = found.grid[1];
                const int c0 = std::clamp(int(std::floor(col)), 0, p.cols - 2);
                const int r0 = std::clamp(int(std::floor(row)), 0, p.rows - 2);
                const float fc = col - float(c0), fr = row - float(r0);
                const auto at = [&](int r, int c) { return cv::Vec3d(p(r, c)[0], p(r, c)[1], p(r, c)[2]); };
                const cv::Vec3d hit = (1 - fr) * ((1 - fc) * at(r0, c0) + fc * at(r0, c0 + 1)) +
                                      fr * ((1 - fc) * at(r0 + 1, c0) + fc * at(r0 + 1, c0 + 1));
                const cv::Vec3d connector = hit - sample.point;
                const double length = cv::norm(connector);
                if (!(length > 0)) continue;
                const double cosine = connector.dot(inward) / length;
                if (std::abs(cosine) < minCosine) { ++localOffAxis; continue; }
                perFiber[f].push_back(Contact{std::int64_t(f), surfaceIndex.at(found.surface.get()), sample.arc,
                                              found.grid, sample.point, hit, cosine < 0 ? 1 : -1, cosine, length});
            }
        }
        const std::lock_guard<std::mutex> guard(tally);
        asked += localAsked; hits += localHits; offAxis += localOffAxis;
    });
    std::vector<Contact> contacts;
    for (auto& list : perFiber) contacts.insert(contacts.end(), list.begin(), list.end());
    perFiber.clear();
    const double contactSeconds = seconds(phase);
    std::cerr << "contacts " << contacts.size() << " from " << asked << " samples in " << contactSeconds << " s\n";

    phase = Clock::now();
    const auto section = cfg.at("winding");
    vc::lasagna::LasagnaDatasetOpenOptions open;
    open.workingToBaseScale = 1.;
    vc::lasagna::LasagnaNormalSamplerOptions samplerOptions;
    samplerOptions.readerThreads = section.value("reader_threads", std::size_t{0});
    auto dataset = vc::lasagna::LasagnaDataset::openLocation(section.at("manifest"), open);
    vc::lasagna::LasagnaNormalSampler sampler(dataset, samplerOptions);
    if (!sampler.hasWindingDensity())
        throw std::invalid_argument("winding.manifest states no grad_mag winding density");
    std::vector<std::pair<cv::Vec3d, cv::Vec3d>> connectors;
    connectors.reserve(contacts.size());
    for (const auto& contact : contacts) connectors.emplace_back(contact.point, contact.hit);
    const auto distances = sampler.normalAlignedWindingDistancesBatch(connectors, distanceStep, workers);
    std::vector<double> rows;
    rows.reserve(contacts.size() * 12);
    std::int64_t withoutDistance = 0, beyondMaximum = 0;
    for (std::size_t i = 0; i < contacts.size(); ++i) {
        const auto& c = contacts[i];
        if (!std::isfinite(distances[i])) { ++withoutDistance; continue; }
        if (distances[i] > maximumWindingDistance) { ++beyondMaximum; continue; }
        rows.insert(rows.end(), {double(c.fiber), c.arc, double(c.surface), double(c.grid[0]), double(c.grid[1]),
                                 c.hit[0], c.hit[1], c.hit[2], double(c.side), distances[i], c.cosine, c.length});
    }
    writeRows(output, rows);
    const double distanceSeconds = seconds(phase);

    // Overlaps.
    phase = Clock::now();
    vc::objects::EdgeSelection edges;
    edges.kind = "same-surface";
    std::map<std::string, std::int64_t> surfaceOf;
    for (std::size_t s = 0; s < surfaceUuids.size(); ++s) surfaceOf[surfaceUuids[s]] = std::int64_t(s);
    std::vector<std::pair<std::int64_t, std::int64_t>> pairs;
    for (const auto& edge : store.selectEdges(txn, edges)) {
        const auto a = surfaceOf.find(edge.aUuid), b = surfaceOf.find(edge.bUuid);
        if (a == surfaceOf.end() || b == surfaceOf.end()) continue;
        pairs.emplace_back(a->second, b->second);
    }
    std::vector<std::vector<double>> perPair(pairs.size());
    vc::objects::parallelFor(pairs.size(), std::size_t(workers), [&](std::size_t k) {
        const auto [first, second] = pairs[k];
        const auto& grid = *grids[std::size_t(first)];
        const auto& points = grid.rawPoints();
        vc::object_links::SurfaceIndex::SurfaceFilter only;
        only.only = grids[std::size_t(second)].get();
        for (int r = 0; r < points.rows; r += overlapSpacing)
            for (int c = 0; c < points.cols; c += overlapSpacing) {
                if (!grid.valid(r, c)) continue;
                const auto found = index.locate({points(r, c), float(overlapTolerance), only});
                if (!found) continue;
                const auto& p = points(r, c);
                perPair[k].insert(perPair[k].end(), {double(first), double(second), double(c), double(r),
                                                     double(found->grid[0]), double(found->grid[1]),
                                                     double(p[0]), double(p[1]), double(p[2])});
            }
    });
    std::vector<double> overlapRows;
    std::int64_t pairsWithoutPoint = 0;
    for (const auto& list : perPair) {
        if (list.empty()) ++pairsWithoutPoint;
        overlapRows.insert(overlapRows.end(), list.begin(), list.end());
    }
    writeRows(output + ".overlaps", overlapRows);
    const double overlapSeconds = seconds(phase);

    Json fiberIds = Json::array();
    for (const auto& id : file.fibers) fiberIds.push_back(vc::objects::fiberGraphUuid(id));
    Json counts{{"fibers", std::int64_t(fibers)}, {"surfaces", std::int64_t(grids.size())},
                {"asked_samples", asked}, {"hits", hits}, {"off_axis", offAxis},
                {"without_distance", withoutDistance}, {"beyond_maximum_winding_distance", beyondMaximum},
                {"contacts", std::int64_t(rows.size() / 12)},
                {"overlap_edges", std::int64_t(pairs.size())}, {"overlap_edges_without_point", pairsWithoutPoint},
                {"overlap_points", std::int64_t(overlapRows.size() / 9)}};
    Json summary{{"sign_store", signStore}, {"statement", statement}, {"surfaces_store", cfg.at("surfaces")},
                 {"volume", volume}, {"winding_manifest", section.at("manifest")},
                 {"settings", {{"sample_step", sampleStep}, {"radius", radius}, {"min_cosine", minCosine},
                               {"maximum_winding_distance", maximumWindingDistance},
                               {"distance_step", distanceStep}, {"overlap_spacing", overlapSpacing},
                               {"overlap_tolerance", overlapTolerance}}},
                 {"counts", counts}, {"contact_columns", 12}, {"overlap_columns", 9},
                 {"seconds", {{"surfaces", surfaceSeconds}, {"contacts", contactSeconds},
                              {"distances", distanceSeconds}, {"overlaps", overlapSeconds},
                              {"total", seconds(started)}}}};
    std::cout << summary.dump() << std::endl;
    summary["fibers"] = fiberIds;
    summary["surface_uuids"] = surfaceUuids;
    std::ofstream(output + ".json") << summary.dump() << "\n";
    return 0;
}
}

int main(const int argc, const char* const* argv)
{
    if (argc != 2) {
        std::cerr << "usage: vc_fiber_surface_contacts config.json\n";
        return 2;
    }
    try {
        return run(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << "vc_fiber_surface_contacts: " << e.what() << "\n";
        return 1;
    }
}
