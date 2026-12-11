#pragma once

#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"

#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include <vc_object_store/objects/FiberGraphSolveExtension.hpp>
#include <vc_object_store/objects/FiberStripSamples.hpp>
#include <vc_object_store/objects/ObjectCollection.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <span>
#include <filesystem>
#include <stdexcept>
#include <optional>
#include <string>
#include <vector>

// Strip samples of a stored run (vc_object_store objects/FiberStripSamples.hpp)
// as the fiber tracer's FiberStripSample lists. Header-only: callers link the
// object store themselves.
namespace vc::fiber_tracer
{

// The stored run a consumer read, for its own provenance (an `_inputs` row).
struct StoredStripRun {
    std::string run;
    vc::objects::ExtensionSource source;
};

inline FiberStripSample toFiberStripSample(const vc::objects::StripSample& s)
{
    return {s.arc, {s.point[0], s.point[1], s.point[2]}, {s.normal[0], s.normal[1], s.normal[2]},
            {s.prediction[0], s.prediction[1], s.prediction[2]}};
}

// The samples of the one `stage` run of `store` (or `run`) for every fiber of
// `ids`, in that order (empty where the run has none); `unknownFibers` counts the
// run's fibers that `ids` does not list.
inline std::vector<std::vector<FiberStripSample>> readStoredStripSamples(const std::filesystem::path& store,
    const std::string& stage, const std::optional<std::string>& run, const std::vector<std::string>& ids,
    std::size_t& unknownFibers, StoredStripRun* used = nullptr)
{
    vc::objects::OpenOptions options;
    options.readOnly = true;
    auto collection = vc::objects::ObjectCollection::open(store, options);
    const auto txn = collection.read();
    const auto selected = vc::objects::selectFiberGraphRun(collection, txn, stage, run);
    vc::objects::StripSampleReader reader(collection, txn, selected);
    reader.preload();
    std::vector<std::vector<FiberStripSample>> out(ids.size());
    std::size_t matched = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto samples = reader.samples(vc::objects::fiberGraphUuid(ids[i]));
        if (!samples) continue;
        ++matched;
        out[i].reserve(samples->samples.size());
        for (const auto& s : samples->samples) out[i].push_back(toFiberStripSample(s));
    }
    unknownFibers = reader.fibers().size() - matched;
    if (used) {
        const auto status = collection.provisioning(txn);
        *used = {selected, {collection.uuid(txn), status.generation, status.commitSequence}};
    }
    return out;
}

// The volume's signed strip normals, as consumers outside the stage chain use
// them (the scaffold solve's neighbour normals, surface contacts): the strip
// samples of a sign store's extraction run with every normal multiplied by its
// fiber's whole-fiber sign of the store's normal-sign run; unsigned fibers are
// left out. The coordinate space is the extraction's measurement frame.
// Which runs and frame a sign store's signed strips are: what a consumer keys
// its caches on, known without reading a sample.
struct SignedStripRuns {
    std::string signRun, stripRun, coordinateSpace, volume;
};
inline SignedStripRuns signedStripRuns(const vc::objects::ObjectCollection& collection,
    const vc::objects::CollectionTxn& txn, const std::optional<std::string>& signRun = std::nullopt,
    const std::optional<std::string>& extractionRun = std::nullopt)
{
    SignedStripRuns out;
    out.signRun = vc::objects::selectFiberGraphRun(collection, txn, "normal_sign", signRun);
    out.stripRun = vc::objects::selectFiberGraphRun(collection, txn, "constraint_extraction", extractionRun);
    for (const auto& table : collection.extensionTables(txn))
        if (table.name == vc::objects::kFiberConstraintTable) {
            const auto provisioning = nlohmann::json::parse(table.provisioning);
            out.coordinateSpace = provisioning.value("coordinate_space", std::string{});
            break;
        }
    const auto slash = out.coordinateSpace.rfind('/');
    out.volume = slash == std::string::npos ? std::string{} : out.coordinateSpace.substr(slash + 1);
    if (out.volume.empty()) throw std::runtime_error("signed strips: the extraction states no coordinate space");
    return out;
}
inline SignedStripRuns signedStripRuns(const std::filesystem::path& signStore,
    const std::optional<std::string>& signRun = std::nullopt, const std::optional<std::string>& extractionRun = std::nullopt)
{
    vc::objects::OpenOptions options;
    options.readOnly = true;
    auto collection = vc::objects::ObjectCollection::open(signStore, options);
    const auto txn = collection.read();
    return signedStripRuns(collection, txn, signRun, extractionRun);
}

struct SignedStripField : SignedStripRuns {
    // Per fiber, or per piece of a fiber for a region read (a fiber leaving the
    // region and coming back is two pieces: no segment joins them).
    std::vector<vc::objects::StripFiberUuid> fibers;
    std::vector<std::vector<FiberStripSample>> samples;  // normals signed
    vc::objects::ExtensionSource source;
    std::size_t sampleCount = 0;
};

// The part of the volume a sparse consumer works on: the samples within `radius`
// of `points` (a cell-level superset of it).
struct StripRegion {
    std::vector<std::array<double, 3>> points;
    double radius = 0.;
};
// The region around polylines given as packed XYZ triples.
inline StripRegion stripRegion(std::span<const double> xyz, double radius)
{
    StripRegion region;
    region.radius = radius;
    region.points.reserve(xyz.size() / 3);
    for (std::size_t i = 0; i + 2 < xyz.size(); i += 3) region.points.push_back({xyz[i], xyz[i + 1], xyz[i + 2]});
    return region;
}
// A region read reaches one sample spacing (at most this) beyond the radius, so a
// sample within the radius keeps its neighbours, which its tangent is taken from.
inline constexpr double kStripRegionMargin = 64.;

// `region` set: only the samples in the region's cells (key-range scans, split across `workers` read-only
// connections); unset: the whole volume in one scan.
inline SignedStripField readSignedStripField(const std::filesystem::path& signStore,
    const std::optional<std::string>& signRun = std::nullopt, const std::optional<std::string>& extractionRun = std::nullopt,
    const StripRegion* region = nullptr, std::size_t workers = 1)
{
    vc::objects::OpenOptions options;
    options.readOnly = true;
    auto collection = vc::objects::ObjectCollection::open(signStore, options);
    const auto txn = collection.read();
    SignedStripField out;
    static_cast<SignedStripRuns&>(out) = signedStripRuns(collection, txn, signRun, extractionRun);
    vc::objects::StripSampleReader reader(collection, txn, out.stripRun);
    const auto add = [&](const vc::objects::StripFiberUuid& fiber, const std::vector<vc::objects::StripSample>& samples,
                         double sign) {
        if (samples.empty()) return;
        std::vector<FiberStripSample> signedSamples;
        signedSamples.reserve(samples.size());
        for (const auto& s : samples) {
            auto sample = toFiberStripSample(s);
            sample.normal *= sign;
            signedSamples.push_back(sample);
        }
        out.sampleCount += signedSamples.size();
        out.fibers.push_back(fiber);
        out.samples.push_back(std::move(signedSamples));
    };
    if (region) {
        const auto pieces = reader.region(region->points, region->radius + kStripRegionMargin, signStore, workers);
        std::vector<vc::objects::StripFiberUuid> fibers;
        for (const auto& piece : pieces)
            if (fibers.empty() || fibers.back() != piece.samples.fiber) fibers.push_back(piece.samples.fiber);
        const auto columns = vc::objects::readFiberGraphResultColumns(collection, txn, out.signRun, fibers);
        for (const auto& piece : pieces) {
            const auto at = std::lower_bound(columns.fiberUuids.begin(), columns.fiberUuids.end(), piece.samples.fiber);
            if (at == columns.fiberUuids.end() || *at != piece.samples.fiber) continue;
            const auto row = std::size_t(at - columns.fiberUuids.begin());
            if (!columns.valid[row][2]) continue;
            add(piece.samples.fiber, piece.samples.samples, double(columns.integers[row][2]));
        }
    } else {
        reader.preload();
        const auto columns = vc::objects::readFiberGraphResultColumns(collection, txn, out.signRun);
        for (std::size_t i = 0; i < columns.fiberUuids.size(); ++i) {
            if (!columns.valid[i][2]) continue;
            const auto o = reader.ordinal(columns.fiberUuids[i]);
            if (!o) continue;
            if (const auto samples = reader.samples(*o)) add(columns.fiberUuids[i], samples->samples, double(columns.integers[i][2]));
        }
    }
    const auto status = collection.provisioning(txn);
    out.source = {collection.uuid(txn), status.generation, status.commitSequence};
    return out;
}

}  // namespace vc::fiber_tracer
