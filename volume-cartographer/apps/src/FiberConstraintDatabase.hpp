#pragma once
#include "vc/fiber_tracer/FiberRibbonCrossings.hpp"
#include "vc/fiber_tracer/FiberTraceConstraints.hpp"
#include "vc/lasagna/LasagnaNormalSampler.hpp"
#include "vc/core/util/Umbilicus.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <string>
#include <vector>
#include <stop_token>
#include <span>
#include <unordered_map>
#include <vc_reader/affine.hpp>
#include <vc_object_store/objects/PackedStore.hpp>
#include <vc_object_store/objects/Extensions.hpp>
#include <optional>
#include <utility>
namespace vc::objects { class InitialShardImport; }

struct FiberConstraintNormalSamples {
    // Two final attachment normals per constraint, in source endpoint order.
    // Regular along-fiber samples are transient and never retained here.
    std::vector<cv::Vec3d> endpoints;
    std::vector<unsigned char> valid;
    std::unordered_map<std::size_t,std::string> invalidReasons;
    std::vector<double> outwardAgreement,validArcWeight;
    nlohmann::json statistics;
};

struct FiberNormalBatchOptions {
    double regionBaseVoxels=4096.;
    std::size_t maximumPoints=262144;
};

FiberConstraintNormalSamples sampleFiberConstraintNormals(
    const std::vector<std::string>& sourceIds,
    const std::vector<vc::fiber_tracer::FiberletCropTraceLine>& lines,
    const vc::fiber_tracer::FiberTraceConstraintReport& report,
    const vc::lasagna::LasagnaNormalSampler& normals,int threads,double sampleSpacing,
    const vc::core::util::Umbilicus* umbilicus = nullptr,
    const FiberNormalBatchOptions& batching = {});

void writeFiberConstraintOutwardPriors(const std::filesystem::path& output,
    const std::vector<std::string>& sourceIds,const FiberConstraintNormalSamples& samples,
    const nlohmann::json& sourceSnapshot,const nlohmann::json& provenance);

struct FiberConstraintDatabaseOptions {
    int workers=32;
    int preparationWorkers=32;
    std::size_t preparationBatchRows=4096;
    std::size_t sqliteCacheBytes=128*1024*1024;
    vc::objects::PackedStoreOptions packedOptions=[] {
        vc::objects::PackedStoreOptions o;o.disposableBulk=true;o.memoryFirst=true;
        o.backgroundFlush=false;o.residentBytes=std::size_t{64}*1024*1024*1024;
        o.exportWorkers=8;return o;
    }();
    bool packed=true;
    // Borrowed for the duration of a materialized import. When supplied,
    // encoding consumes these values and does not resample endpoints.
    const FiberConstraintNormalSamples* normalSamples=nullptr;
    // Synchronous push producer: borrowed normals for this worker's current
    // batch, indexed from zero. Never reread completed chunk samples.
    std::function<const FiberConstraintNormalSamples*(std::size_t)> batchNormalSamples;
    // The fitted strip normals of every source fiber at a regular arc spacing,
    // borrowed. When supplied, each perpendicular crossing is followed
    // through its two fibers' normal surfaces (vc/fiber_tracer/
    // FiberRibbonCrossings.hpp) and what is found is stored with its row, for
    // every later stage's filter (vc_object_store geometry/FiberCrossingFilter.hpp).
    const std::vector<std::vector<vc::fiber_tracer::FiberStripSample>>* crossingSamples=nullptr;
    vc::fiber_tracer::FiberRibbonOptions crossingSurface=[] {
        vc::fiber_tracer::FiberRibbonOptions o;o.halfHeight=512.;o.maxTangentCosine=1.;return o;
    }();
    vc::fiber_tracer::FiberCrossingFilterOptions crossingFilter;
    // The same samples, borrowed, written as the extraction run's strip samples
    // (vc_object_store objects/FiberStripSamples.hpp) with a spatial cell index of
    // stripCellSize; null writes none. Samples without a valid normal are absent.
    const std::vector<std::vector<vc::fiber_tracer::FiberStripSample>>* stripSamples=nullptr;
    double stripSpacing=16.,stripCellSize=128.;
    // The neighbours run (and its store) whose inferred normals the strip solve
    // used, recorded as the extraction run's `neighbour_normals` input.
    std::optional<std::pair<std::string,vc::objects::ExtensionSource>> neighbourInput;
    double crossingEncounterArcGap=3000.;
    // Transfer transient measurements after local-frame reconciliation. Native
    // edges are inserted immediately; only corrected standard-v2 measurements
    // are persisted. The callback runs on each existing shard writer.
    std::function<int64_t(std::size_t,vc::objects::InitialShardImport&)> finalizeMeasurements;
    // One inverse volume mapping per source fiber. Empty explicitly declares
    // identity. Core anchors use stored geometry coordinates; measured points
    // remain in base XYZ for the unchanged scientific calculations.
    std::vector<vcr::catalog::Affine> baseToStored;
};
FiberConstraintDatabaseOptions fiberConstraintDatabaseOptions(const nlohmann::json& config);
// Whether the crossings' normal-surface findings are computed: cfg crossing_findings, by default on with a strip
// normal source (normal_source geometry or fused), which they need.
bool crossingFindingsEnabled(const nlohmann::json& cfg);
// A normals-only pass over `input` with (`findings`) or without recomputed findings is valid: the overlay keeps
// `input`'s table definition, so findings are required when `input` stores them and impossible when it does not.
void requireRenormalFindings(const std::filesystem::path& input,bool findings);
// The crossings' normal-surface findings (crossing_findings) from `samples` (borrowed) with cfg's crossing_* settings.
void configureCrossingFindings(const nlohmann::json& cfg,FiberConstraintDatabaseOptions& options,
    const std::vector<std::vector<vc::fiber_tracer::FiberStripSample>>* samples);

// Ordered source cursor: calls are serialized only to claim coarse batches
// and assign stable event IDs. Sampling/encoding runs on parallel import workers.
// Empty means successful end of stream;
// failures must throw. Blocking sources must honor cancellation on writer failure.
using FiberConstraintBatchSource = std::function<
    std::vector<vc::fiber_tracer::FiberTraceConstraint>(std::stop_token)>;

// Source workers call the consumer directly after scoring. Worker indices are
// exclusive per concurrent caller; event IDs are deterministic source ordinals,
// not completion-order counters. The producer joins its workers before returning.
using FiberConstraintBatchConsumer = std::function<void(std::size_t worker,
    std::size_t firstEvent,std::span<const vc::fiber_tracer::FiberTraceConstraint>)>;
using FiberConstraintBatchProducer = std::function<void(const FiberConstraintBatchConsumer&)>;

nlohmann::json streamFiberConstraintDatabase(
    const std::filesystem::path& output, const std::vector<std::string>& sourceIds,
    std::span<const vc::fiber_tracer::FiberTraceConstraintPiece> pieces,
    const FiberConstraintBatchSource& source,
    const vc::lasagna::LasagnaNormalSampler& normals, int threads,
    const nlohmann::json& metadata,
    const vc::fiber_tracer::FiberTraceConstraintProgressCallback& progress = {},
    const FiberConstraintDatabaseOptions& options = {}, std::size_t expectedEvents = 0,
    const FiberConstraintBatchProducer& producer = {}, std::size_t producerWorkers = 0);

nlohmann::json writeFiberConstraintDatabase(
    const std::filesystem::path& output, const std::vector<std::string>& sourceIds,
    const vc::fiber_tracer::FiberTraceConstraintReport& report,
    const vc::lasagna::LasagnaNormalSampler& normals, int threads,
    const nlohmann::json& metadata,
    const vc::fiber_tracer::FiberTraceConstraintProgressCallback& progress = {},
    const FiberConstraintDatabaseOptions& options = {});

void verifyFiberConstraintDatabaseMeasurements(const std::filesystem::path& path,
    const vc::fiber_tracer::FiberTraceConstraintReport& report,const std::vector<std::string>& sourceIds);

// Normals-only pass over an existing extraction (`input`): the constraints whose two fibers are both loaded get
// new normal_a/normal_b, swept along each whole fiber as the extraction does, from `strips` (normal_source
// geometry/fused) or the sampler (lasagna/fiber); written to `output` as rows over `input` (same keys, crossings
// and arcs), with the outward priors of the new normals at `priorOutput`, pinned to `output`. With `findings`
// (its crossingSamples: the new strip samples) every perpendicular crossing's normal-surface findings are computed
// again from the new normals and replace the row's. The overlay keeps `input`'s table definition, so `findings` is
// required when `input` stores findings and rejected when it does not.
nlohmann::json renormalFiberConstraintDatabase(const std::filesystem::path& input,const std::filesystem::path& output,
    const std::filesystem::path& priorOutput,const std::vector<std::string>& sourceIds,
    const std::vector<vc::fiber_tracer::FiberletCropTraceLine>& lines,const vc::lasagna::LasagnaNormalSampler& normals,
    const std::vector<std::vector<cv::Vec3d>>* strips,int threads,double sampleSpacing,const nlohmann::json& provenance,
    const vc::core::util::Umbilicus& umbilicus,const FiberConstraintDatabaseOptions* findings=nullptr);

nlohmann::json orientFiberConstraintDatabase(
    const std::filesystem::path& input, const std::filesystem::path& output,
    const std::vector<std::string>& sourceIds,
    const std::vector<vc::fiber_tracer::FiberletCropTraceLine>& lines,
    const vc::lasagna::LasagnaNormalSampler& normals, int threads,
    double sampleSpacing, const nlohmann::json& provenance,
    const vc::core::util::Umbilicus* priorUmbilicus = nullptr,
    bool exportNormalCurves = false, bool selectedNormalCurves = false);
