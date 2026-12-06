#pragma once

#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"

#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include <vc_object_store/objects/FiberGraphSolveExtension.hpp>
#include <vc_object_store/objects/FiberStripSamples.hpp>
#include <vc_object_store/objects/ObjectCollection.hpp>

#include <nlohmann/json.hpp>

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
struct SignedStripField {
    std::vector<vc::objects::StripFiberUuid> fibers;
    std::vector<std::vector<FiberStripSample>> samples;  // per fiber, normals signed
    std::string signRun, stripRun, coordinateSpace, volume;
    vc::objects::ExtensionSource source;
    std::size_t sampleCount = 0;
};

inline SignedStripField readSignedStripField(const std::filesystem::path& signStore,
    const std::optional<std::string>& signRun = std::nullopt, const std::optional<std::string>& extractionRun = std::nullopt)
{
    vc::objects::OpenOptions options;
    options.readOnly = true;
    auto collection = vc::objects::ObjectCollection::open(signStore, options);
    const auto txn = collection.read();
    SignedStripField out;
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
    vc::objects::StripSampleReader reader(collection, txn, out.stripRun);
    reader.preload();
    const auto columns = vc::objects::readFiberGraphResultColumns(collection, txn, out.signRun);
    for (std::size_t i = 0; i < columns.fiberUuids.size(); ++i) {
        if (!columns.valid[i][2]) continue;
        const double sign = double(columns.integers[i][2]);
        const auto samples = reader.samples(columns.fiberUuids[i]);
        if (!samples || samples->samples.empty()) continue;
        std::vector<FiberStripSample> signedSamples;
        signedSamples.reserve(samples->samples.size());
        for (const auto& s : samples->samples) {
            auto sample = toFiberStripSample(s);
            sample.normal *= sign;
            signedSamples.push_back(sample);
        }
        out.sampleCount += signedSamples.size();
        out.fibers.push_back(columns.fiberUuids[i]);
        out.samples.push_back(std::move(signedSamples));
    }
    const auto status = collection.provisioning(txn);
    out.source = {collection.uuid(txn), status.generation, status.commitSequence};
    return out;
}

}  // namespace vc::fiber_tracer
