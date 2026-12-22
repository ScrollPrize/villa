#include "vc/fiber_tracer/FiberTraceConstraints.hpp"

#include "vc/fiber_tracer/LasagnaNormalAlignment.hpp"

#include "vc/core/io/PolylineObj.hpp"
#include "vc/fiber_tracer/PolylineGeometry.hpp"
#include "vc/core/util/SpatialBatches.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <nlohmann/json.hpp>

#include <boost/geometry.hpp>
#include <boost/geometry/index/rtree.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bg = boost::geometry;
namespace bgi = boost::geometry::index;

namespace vc::fiber_tracer
{
namespace
{

constexpr double kEpsilon = 1.0e-12;
using Point3 = bg::model::point<double, 3, bg::cs::cartesian>;
using Box3 = bg::model::box<Point3>;

struct SampleRecord {
    std::size_t piece = 0;
    std::size_t sample = 0;
};

using RTreeValue = std::pair<Point3, std::size_t>;
using PointTree = bgi::rtree<RTreeValue, bgi::quadratic<32>>;

struct PiecePair {
    std::size_t a = 0;
    std::size_t b = 0;

    friend bool operator<(const PiecePair& left, const PiecePair& right)
    {
        return std::tie(left.a, left.b) < std::tie(right.a, right.b);
    }
};

struct PairCandidate {
    PiecePair pieces;
    std::size_t sampleA = 0;
    std::size_t sampleB = 0;
    std::size_t globalSampleA = 0;
    std::size_t globalSampleB = 0;
    double distance = std::numeric_limits<double>::infinity();
    double arcA = -1.0, arcB = -1.0;
};

bool localCandidateLess(const PairCandidate& a,const PairCandidate& b) {
    return std::tie(a.pieces.a,a.pieces.b,a.sampleA,a.sampleB)<
        std::tie(b.pieces.a,b.pieces.b,b.sampleA,b.sampleB);
}
void sortLocalCandidates(std::vector<PairCandidate>& candidates, std::size_t requestedThreads)
{
    // Initial keys are unique; the total order is independent of worker count.
    vc::core::util::parallelSort(candidates,localCandidateLess,int(requestedThreads),16384);
}

enum class RejectReason { None, Tangent, Winding, WindingCutoff, Consistency };

// Optional diagnostic: worker-local counters only, never a per-candidate
// allocation, shared lock or change to geometry/projection decisions.
constexpr std::array<double,14> projectionBins{0.,1.,4.,8.,16.,32.,64.,128.,256.,512.,768.,1024.,2048.,4096.};
struct ProjectionHistogram {
    std::array<std::uint64_t,projectionBins.size()+1> counts{};
    double maximum=0.;
    void add(double value) {
        ++counts[std::lower_bound(projectionBins.begin(),projectionBins.end(),value)-projectionBins.begin()];
        maximum=std::max(maximum,value);
    }
    void merge(const ProjectionHistogram& other) {
        for(std::size_t i=0;i<counts.size();++i)counts[i]+=other.counts[i];
        maximum=std::max(maximum,other.maximum);
    }
};
struct ProjectionMotion {
    ProjectionHistogram finalArc,maximumArc,originalArc,originalXYZ,queriedOriginalArc;
    std::uint64_t count=0;
    void merge(const ProjectionMotion& other) {
        count+=other.count;finalArc.merge(other.finalArc);maximumArc.merge(other.maximumArc);
        originalArc.merge(other.originalArc);originalXYZ.merge(other.originalXYZ);
        queriedOriginalArc.merge(other.queriedOriginalArc);
    }
};
struct ProjectionProfile {std::array<ProjectionMotion,4> groups;};

void printProjectionProfiles(std::span<const ProjectionProfile> workers,bool refined) {
    ProjectionProfile total;
    for(const auto& worker:workers)for(std::size_t i=0;i<total.groups.size();++i)
        total.groups[i].merge(worker.groups[i]);
    const auto histogram=[](const ProjectionHistogram& h) {
        return nlohmann::json{{"counts",h.counts},{"maximum",h.maximum}};
    };
    nlohmann::json rows=nlohmann::json::array();
    for(std::size_t i=0;i<total.groups.size();++i) {
        const auto& h=total.groups[i];
        rows.push_back({{"perpendicular",i>=2},{"geometry_accepted",i%2==0},{"count",h.count},
            {"final_arc_from_evaluation_seed",histogram(h.finalArc)},
            {"maximum_arc_excursion_from_evaluation_seed",histogram(h.maximumArc)},
            {"final_arc_from_original_sample",histogram(h.originalArc)},
            {"final_xyz_linf_from_original_sample",histogram(h.originalXYZ)},
            {"projection_window_arc_from_original_sample",histogram(h.queriedOriginalArc)}});
    }
    std::cerr<<"PROJECTION_PROFILE "<<nlohmann::json{{"refined",refined},{"bin_upper_bounds",projectionBins},
        {"last_bin","above_last_bound"},{"groups",std::move(rows)}}.dump()<<'\n';
}

struct ScoredCandidate {
    using Connectors=std::pmr::vector<std::pair<cv::Vec3d,cv::Vec3d>>;
    FiberTraceConstraint* constraint=nullptr;
    Connectors parallelConnectors;
    RejectReason rejection = RejectReason::None;
    PairCandidate candidate;
    std::size_t legacyConnectorCount = 0;
    const char* failureCheck = nullptr;
    bool perpendicularReciprocalEvaluated = false;
    bool perpendicularReciprocalWindowFailure = false;
    bool perpendicularReciprocalEndpointFailure = false;
    int initialLocalRelation = 0;
    explicit ScoredCandidate(std::pmr::memory_resource* storage=std::pmr::get_default_resource()) noexcept
        :parallelConnectors(storage){}
    ScoredCandidate(FiberTraceConstraint* c,Connectors&& connectors,RejectReason reason) noexcept
        :constraint(c),parallelConnectors(std::move(connectors)),rejection(reason){}
    ScoredCandidate(ScoredCandidate&&) noexcept=default;
    ScoredCandidate& operator=(ScoredCandidate&& other) noexcept {
        // Move construction carries the arena with the buffer; PMR vector move
        // assignment alone would instead copy into the destination allocator.
        if(this!=&other){std::destroy_at(this);std::construct_at(this,std::move(other));}
        return *this;
    }
};

template<class T>
FiberTraceConstraint* storeConstraint(std::pmr::memory_resource& storage,T&& value) {
    // Arenas outlive every score/reference and release these plain records in
    // bulk after output assembly; there are no per-record heap operations.
    static_assert(std::is_trivially_destructible_v<FiberTraceConstraint>);
    auto* p=static_cast<FiberTraceConstraint*>(storage.allocate(sizeof(FiberTraceConstraint),alignof(FiberTraceConstraint)));
    return std::construct_at(p,std::forward<T>(value));
}

// A copy of an accepted score whose constraint and connectors live in `storage`,
// so that the arena it was scored into can be released.
ScoredCandidate retainScore(const ScoredCandidate& s,std::pmr::memory_resource& storage) {
    ScoredCandidate out(&storage);
    out.constraint=storeConstraint(storage,*s.constraint);
    out.parallelConnectors.assign(s.parallelConnectors.begin(),s.parallelConnectors.end());
    out.rejection=s.rejection;out.candidate=s.candidate;out.legacyConnectorCount=s.legacyConnectorCount;
    out.failureCheck=s.failureCheck;out.perpendicularReciprocalEvaluated=s.perpendicularReciprocalEvaluated;
    out.perpendicularReciprocalWindowFailure=s.perpendicularReciprocalWindowFailure;
    out.perpendicularReciprocalEndpointFailure=s.perpendicularReciprocalEndpointFailure;
    out.initialLocalRelation=s.initialLocalRelation;
    return out;
}

// Dense canonical storage with parallel first-touch and teardown. Ordinary
// vector growth constructs these large records serially before workers start.
class ScoredCandidates {
    struct Destroy {
        std::size_t count=0;int workers=1;
        void operator()(ScoredCandidate* p)const noexcept {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers) if(workers>1&&count>=16384)
#endif
            for(std::ptrdiff_t i=0;i<static_cast<std::ptrdiff_t>(count);++i)std::destroy_at(p+i);
            std::allocator<ScoredCandidate>{}.deallocate(p,count);
        }
    };
    std::unique_ptr<ScoredCandidate[],Destroy> values_{nullptr,Destroy{}};
    std::size_t count_=0;
public:
    ScoredCandidates()=default;
    ScoredCandidates(std::size_t count,int workers)
        :values_(count?std::allocator<ScoredCandidate>{}.allocate(count):nullptr,Destroy{count,workers}),count_(count) {
        static_assert(std::is_nothrow_default_constructible_v<ScoredCandidate>);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers) if(workers>1&&count>=16384)
#endif
        for(std::ptrdiff_t i=0;i<static_cast<std::ptrdiff_t>(count);++i)std::construct_at(values_.get()+i);
    }
    ScoredCandidates(ScoredCandidates&&)=default;
    ScoredCandidates& operator=(ScoredCandidates&&)=default;
    std::size_t size()const{return count_;}
    ScoredCandidate* data(){return values_.get();}
    const ScoredCandidate* data()const{return values_.get();}
    ScoredCandidate* begin(){return data();}
    const ScoredCandidate* begin()const{return data();}
    ScoredCandidate* end(){return count_?data()+count_:data();}
    const ScoredCandidate* end()const{return count_?data()+count_:data();}
    ScoredCandidate& operator[](std::size_t i){return values_[i];}
    const ScoredCandidate& operator[](std::size_t i)const{return values_[i];}
};

const char* localRelationName(int kind)
{
    return kind==1 ? "parallel" : kind==2 ? "perpendicular" : "unclassified";
}

struct SignedWindingSample {
    double value = 0.0;
    double absoluteAlignment = 0.0;
    std::size_t component = 0;
};

double length(const cv::Vec3d& value)
{
    return std::sqrt(std::max(0.0, value.dot(value)));
}

cv::Vec3d normalizedOrZero(const cv::Vec3d& value)
{
    const double magnitude = length(value);
    if (!(magnitude > kEpsilon) || !std::isfinite(magnitude))
        return {0.0, 0.0, 0.0};
    return value * (1.0 / magnitude);
}

double median(std::vector<double> values)
{
    if (values.empty())
        return std::numeric_limits<double>::quiet_NaN();
    std::sort(values.begin(), values.end());
    const std::size_t upper = values.size() / 2;
    if (values.size() % 2 != 0)
        return values[upper];
    return 0.5 * (values[upper - 1] + values[upper]);
}

std::optional<SignedWindingSample> signedWindingSample(
    const std::pair<cv::Vec3d, cv::Vec3d>& connector,
    double windingDistance,
    const LasagnaNormalAlignmentField& alignedNormals)
{
    if (!std::isfinite(windingDistance))
        return std::nullopt;
    const cv::Vec3d delta = connector.second - connector.first;
    const double connectorLength = cv::norm(delta);
    if (!(connectorLength > kEpsilon) || !std::isfinite(connectorLength))
        return std::nullopt;
    const cv::Vec3d midpoint = 0.5 * (connector.first + connector.second);
    const auto atA = alignedNormals.nearest(connector.first);
    const auto atMidpoint = alignedNormals.nearest(midpoint);
    const auto atB = alignedNormals.nearest(connector.second);
    if (!atA || !atMidpoint || !atB ||
        atA->component != atMidpoint->component ||
        atB->component != atMidpoint->component) {
        return std::nullopt;
    }
    const double signedAlignment =
        (delta / connectorLength).dot(cv::Vec3d{
            atMidpoint->normal[0],
            atMidpoint->normal[1],
            atMidpoint->normal[2],
        });
    if (!std::isfinite(signedAlignment) ||
        std::abs(signedAlignment) <= kEpsilon) {
        return std::nullopt;
    }
    return SignedWindingSample{
        std::copysign(windingDistance, signedAlignment),
        std::clamp(std::abs(signedAlignment), 0.0, 1.0),
        atMidpoint->component,
    };
}

Point3 point3(const cv::Vec3d& point)
{
    return {point[0], point[1], point[2]};
}

Box3 queryBox(const cv::Vec3d& point, double radius)
{
    const cv::Vec3d delta{radius, radius, radius};
    return {point3(point - delta), point3(point + delta)};
}

void validateConfig(const FiberTraceConstraintConfig& config)
{
    const bool valid =
        std::isfinite(config.resampleSpacingBaseVoxels) &&
        config.resampleSpacingBaseVoxels > 0.0 &&
        std::isfinite(config.targetPieceLengthBaseVoxels) &&
        config.targetPieceLengthBaseVoxels > 0.0 &&
        std::isfinite(config.pieceOverlapBaseVoxels) &&
        config.pieceOverlapBaseVoxels >= 0.0 &&
        config.pieceOverlapBaseVoxels < config.targetPieceLengthBaseVoxels &&
        std::isfinite(config.maximumDistanceBaseVoxels) &&
        config.maximumDistanceBaseVoxels >= 0.0 &&
        std::isfinite(config.tangentWindowBaseVoxels) &&
        config.tangentWindowBaseVoxels > 0.0 &&
        std::isfinite(config.phaseRefinementStepFraction) &&
        config.phaseRefinementStepFraction > 0.0 &&
        std::isfinite(config.phaseRefinementLimitFraction) &&
        config.phaseRefinementLimitFraction >=
            config.phaseRefinementStepFraction &&
        std::isfinite(config.correspondenceGridStepFraction) &&
        config.correspondenceGridStepFraction > 0.0 &&
        std::isfinite(config.correspondenceGridLimitFraction) &&
        config.correspondenceGridLimitFraction >=
            config.correspondenceGridStepFraction &&
        config.correspondenceGridLimitFraction < 1.0 &&
        std::isfinite(config.correspondenceGridStepWeight) &&
        config.correspondenceGridStepWeight >= 0.0 &&
        std::isfinite(config.correspondenceGridPerpendicularWeight) &&
        config.correspondenceGridPerpendicularWeight >= 0.0 &&
        std::isfinite(config.correspondenceGridDirectionWeight) &&
        config.correspondenceGridDirectionWeight >= 0.0 &&
        std::isfinite(config.correspondenceGridLengthWeight) &&
        config.correspondenceGridLengthWeight >= 0.0 &&
        config.correspondenceGridStepWeight +
                config.correspondenceGridPerpendicularWeight +
                config.correspondenceGridDirectionWeight +
                config.correspondenceGridLengthWeight >
            0.0 &&
        std::isfinite(config.windingIntegrationStepBaseVoxels) &&
        config.windingIntegrationStepBaseVoxels > 0.0 &&
        std::isfinite(config.maximumWindingDistance) &&
        config.maximumWindingDistance > 0.0;
    if (!valid)
        throw std::invalid_argument("Fiber trace constraint configuration is invalid");
    if (config.localKeepWholeFibers && (!config.localEvents ||
        config.preserveInputLinesAsPieces || config.localOverlapPieces ||
        config.localOnePerPair || config.localReplicateOverlap ||
        !config.extraPieceCutsBaseVoxels.empty()))
        throw std::invalid_argument("Unsplit local events require ordinary local certification and no ownership overrides");
    if(!std::isfinite(config.orthogonalProbeSpan) || config.orthogonalProbeSpan<0. ||
       !std::isfinite(config.orthogonalProbeBlend) || config.orthogonalProbeBlend<0. || config.orthogonalProbeBlend>1. ||
       (config.orthogonalProbeSpan>0. && (config.localEvents || config.localScorerOnly)))
        throw std::invalid_argument("Invalid orthogonal probe adaptation");
    if(config.legacyFinePieces && (config.localEvents || config.localScorerOnly ||
        config.preserveInputLinesAsPieces || !config.extraPieceCutsBaseVoxels.empty() ||
        !config.localIncludeParallel || !std::isfinite(config.localMinimumPieceLengthBaseVoxels) ||
        config.localMinimumPieceLengthBaseVoxels<0.))
        throw std::invalid_argument("Legacy fine port requires ordinary extraction and valid minimum length");
    if((config.localOverlapPieces || config.localOnePerPair || config.localReplicateOverlap) && !config.localEvents)
        throw std::invalid_argument("Local ownership options require local events");
    if(config.localReplicateOverlap && (!config.localOverlapPieces || config.localOnePerPair))
        throw std::invalid_argument("Overlap replication requires overlapping layout and all events");
    if ((config.localEvents || config.localScorerOnly) &&
        (!(config.localMinimumPieceLengthBaseVoxels >= 0.) || !std::isfinite(config.localMinimumPieceLengthBaseVoxels) ||
         !(config.localSpacingBaseVoxels > 0.) || !std::isfinite(config.localSpacingBaseVoxels) ||
         !(config.localTangentSpanBaseVoxels > 0.) || !std::isfinite(config.localTangentSpanBaseVoxels) ||
         !(config.localParallelSpanBaseVoxels >= 2.*config.localTangentSpanBaseVoxels) || !std::isfinite(config.localParallelSpanBaseVoxels) ||
         !(config.localReciprocalToleranceBaseVoxels > 0.) || !std::isfinite(config.localReciprocalToleranceBaseVoxels) ||
         !(config.localAngularToleranceDegrees > 0. && config.localAngularToleranceDegrees <= 45.) ||
         !(config.localParallelSpacingBaseVoxels >= 0.) || !std::isfinite(config.localParallelSpacingBaseVoxels) ||
         !(config.localDistanceTolerance > 0.) || !std::isfinite(config.localDistanceTolerance) ||
         config.localRefinementRounds > 4 || config.localPerpendicularProjectionIterations<1 ||
         config.localPerpendicularProjectionIterations>256 || !config.extraPieceCutsBaseVoxels.empty()))
        throw std::invalid_argument("Invalid local constraint event configuration");
}

std::optional<cv::Vec3d> centeredTangent(
    const PolylineArcGeometry& geometry,
    double arc,
    double window)
{
    const double center = std::clamp(arc, 0.0, geometry.length());
    const double before = std::max(0.0, center - 0.5 * window);
    const double after = std::min(geometry.length(), center + 0.5 * window);
    if (!(after > before + kEpsilon))
        return std::nullopt;
    const auto tangent = normalizedOrZero(
        samplePolylineArc(geometry, after).point -
        samplePolylineArc(geometry, before).point);
    if (length(tangent) <= kEpsilon)
        return std::nullopt;
    return tangent;
}

std::vector<std::pair<double, double>> pieceIntervals(
    double lineLength,
    const FiberTraceConstraintConfig& config)
{
    if (!(lineLength > kEpsilon))
        return {};
    std::size_t count = 1;
    if (lineLength > config.targetPieceLengthBaseVoxels + kEpsilon) {
        const double stride = config.targetPieceLengthBaseVoxels -
            config.pieceOverlapBaseVoxels;
        count = static_cast<std::size_t>(std::ceil(
            (lineLength - config.pieceOverlapBaseVoxels) / stride));
        count = std::max<std::size_t>(1, count);
    }
    const double span = (lineLength +
        static_cast<double>(count - 1) * config.pieceOverlapBaseVoxels) /
        static_cast<double>(count);
    const double stride = span - config.pieceOverlapBaseVoxels;
    std::vector<std::pair<double, double>> result;
    result.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const double begin = static_cast<double>(index) * stride;
        const double end = index + 1 == count ? lineLength : begin + span;
        result.emplace_back(begin, end);
    }
    return result;
}

FiberTraceConstraintPiece makePiece(
    std::size_t traceIndex,
    std::size_t pieceIndex,
    const PolylineArcGeometry& geometry,
    double begin,
    double end,
    double spacing)
{
    FiberTraceConstraintPiece piece;
    piece.traceIndex = traceIndex;
    piece.pieceIndex = pieceIndex;
    piece.beginArcBaseVoxels = begin;
    piece.endArcBaseVoxels = end;
    for (double arc = begin; arc < end - kEpsilon; arc += spacing) {
        piece.sampleArcsBaseVoxels.push_back(arc);
        piece.samplePointsBaseXYZ.push_back(samplePolylineArc(geometry, arc).point);
    }
    if (piece.sampleArcsBaseVoxels.empty() ||
        end - piece.sampleArcsBaseVoxels.back() > kEpsilon) {
        piece.sampleArcsBaseVoxels.push_back(end);
        piece.samplePointsBaseXYZ.push_back(samplePolylineArc(geometry, end).point);
    }
    return piece;
}

bool betterCandidate(const PairCandidate& candidate, const PairCandidate& current)
{
    if (candidate.distance < current.distance - kEpsilon)
        return true;
    if (std::abs(candidate.distance - current.distance) > kEpsilon)
        return false;
    return std::tie(candidate.globalSampleA, candidate.globalSampleB) <
        std::tie(current.globalSampleA, current.globalSampleB);
}

struct RefinedCorrespondence {
    double arcA = 0.0;
    double arcB = 0.0;
    cv::Vec3d pointA{0.0, 0.0, 0.0};
    cv::Vec3d pointB{0.0, 0.0, 0.0};
    cv::Vec3d tangentA{0.0, 0.0, 0.0};
    cv::Vec3d tangentB{0.0, 0.0, 0.0};
    double energy = std::numeric_limits<double>::infinity();
    double stepResidual = std::numeric_limits<double>::infinity();
    double offsetMagnitude = std::numeric_limits<double>::infinity();
    double offsetA = 0.0;
    double offsetB = 0.0;
};

bool betterCorrespondence(
    const RefinedCorrespondence& candidate,
    const RefinedCorrespondence& current)
{
    if (candidate.energy < current.energy - kEpsilon)
        return true;
    if (std::abs(candidate.energy - current.energy) > kEpsilon)
        return false;
    if (candidate.stepResidual < current.stepResidual - kEpsilon)
        return true;
    if (std::abs(candidate.stepResidual - current.stepResidual) > kEpsilon)
        return false;
    if (candidate.offsetMagnitude < current.offsetMagnitude - kEpsilon)
        return true;
    if (std::abs(candidate.offsetMagnitude - current.offsetMagnitude) > kEpsilon)
        return false;
    return std::tie(candidate.offsetA, candidate.offsetB) <
        std::tie(current.offsetA, current.offsetB);
}

std::optional<std::pair<double, double>> refinedDistanceArcs(
    const FiberTraceConstraintPiece& pieceA,
    const FiberTraceConstraintPiece& pieceB,
    const PolylineArcGeometry& geometryA,
    const PolylineArcGeometry& geometryB,
    double nominalA,
    double nominalB,
    int walkDirection,
    int orientation,
    double currentPhase,
    double refinementStep,
    double refinementLimit,
    double& selectedPhase)
{
    std::array<double, 4> phases{
        currentPhase,
        std::clamp(currentPhase + refinementStep, -refinementLimit, refinementLimit),
        std::clamp(currentPhase - refinementStep, -refinementLimit, refinementLimit),
        0.0,
    };
    double bestDistance = std::numeric_limits<double>::infinity();
    std::optional<std::pair<double, double>> best;
    for (std::size_t index = 0; index < phases.size(); ++index) {
        const double phase = phases[index];
        if (std::find(phases.begin(), phases.begin() + static_cast<std::ptrdiff_t>(index), phase) !=
            phases.begin() + static_cast<std::ptrdiff_t>(index)) {
            continue;
        }
        const double arcA = nominalA + static_cast<double>(walkDirection) * phase;
        const double arcB = nominalB -
            static_cast<double>(orientation * walkDirection) * phase;
        if (arcA < pieceA.beginArcBaseVoxels - kEpsilon ||
            arcA > pieceA.endArcBaseVoxels + kEpsilon ||
            arcB < pieceB.beginArcBaseVoxels - kEpsilon ||
            arcB > pieceB.endArcBaseVoxels + kEpsilon) {
            continue;
        }
        const double distance = length(
            samplePolylineArc(geometryA, arcA).point -
            samplePolylineArc(geometryB, arcB).point);
        if (!best.has_value() || distance < bestDistance - kEpsilon) {
            best = std::pair{arcA, arcB};
            bestDistance = distance;
            selectedPhase = phase;
        }
    }
    return best;
}

std::optional<RefinedCorrespondence> refinedCorrespondence(
    const FiberTraceConstraintPiece& pieceA,
    const FiberTraceConstraintPiece& pieceB,
    const PolylineArcGeometry& geometryA,
    const PolylineArcGeometry& geometryB,
    double previousA,
    double previousB,
    int walkDirection,
    int orientation,
    double targetStep,
    double gridStep,
    double gridLimit,
    double tangentWindow,
    double stepWeight,
    double perpendicularWeight,
    double directionWeight,
    double lengthWeight)
{
    const int gridRadius = static_cast<int>(std::floor(
        gridLimit / gridStep + kEpsilon));
    std::optional<RefinedCorrespondence> best;
    const cv::Vec3d previousConnector =
        samplePolylineArc(geometryB, previousB).point -
        samplePolylineArc(geometryA, previousA).point;
    const double previousConnectorLength = length(previousConnector);
    const cv::Vec3d previousConnectorDirection =
        normalizedOrZero(previousConnector);
    for (int indexA = -gridRadius; indexA <= gridRadius; ++indexA) {
        const double offsetA = static_cast<double>(indexA) * gridStep;
        const double advanceA = targetStep + offsetA;
        if (!(advanceA > kEpsilon))
            continue;
        const double candidateArcA = previousA +
            static_cast<double>(walkDirection) * advanceA;
        if (candidateArcA < pieceA.beginArcBaseVoxels - kEpsilon ||
            candidateArcA > pieceA.endArcBaseVoxels + kEpsilon) {
            continue;
        }
        const auto tangentA = centeredTangent(
            geometryA, candidateArcA, tangentWindow);
        if (!tangentA.has_value())
            continue;
        const cv::Vec3d pointA =
            samplePolylineArc(geometryA, candidateArcA).point;

        for (int indexB = -gridRadius; indexB <= gridRadius; ++indexB) {
            const double offsetB = static_cast<double>(indexB) * gridStep;
            const double advanceB = targetStep + offsetB;
            if (!(advanceB > kEpsilon))
                continue;
            const double candidateArcB = previousB +
                static_cast<double>(orientation * walkDirection) * advanceB;
            if (candidateArcB < pieceB.beginArcBaseVoxels - kEpsilon ||
                candidateArcB > pieceB.endArcBaseVoxels + kEpsilon) {
                continue;
            }
            const auto tangentB = centeredTangent(
                geometryB, candidateArcB, tangentWindow);
            if (!tangentB.has_value())
                continue;
            const cv::Vec3d pointB =
                samplePolylineArc(geometryB, candidateArcB).point;
            const cv::Vec3d connector = pointB - pointA;
            const double connectorLength = length(connector);
            if (!(connectorLength > kEpsilon))
                continue;
            const cv::Vec3d connectorDirection = connector / connectorLength;
            const double normalizedOffsetA = offsetA / targetStep;
            const double normalizedOffsetB = offsetB / targetStep;
            const double stepResidual =
                normalizedOffsetA * normalizedOffsetA +
                normalizedOffsetB * normalizedOffsetB;
            const double perpendicularA = connectorDirection.dot(*tangentA);
            const double perpendicularB = connectorDirection.dot(*tangentB);
            const double directionChange =
                length(previousConnectorDirection) > kEpsilon
                ? 1.0 - std::clamp(
                      previousConnectorDirection.dot(connectorDirection),
                      -1.0,
                      1.0)
                : 0.0;
            const double normalizedLengthChange =
                (connectorLength - previousConnectorLength) / targetStep;

            RefinedCorrespondence candidate;
            candidate.arcA = candidateArcA;
            candidate.arcB = candidateArcB;
            candidate.pointA = pointA;
            candidate.pointB = pointB;
            candidate.tangentA = *tangentA;
            candidate.tangentB = *tangentB;
            candidate.stepResidual = stepResidual;
            candidate.energy = stepWeight * stepResidual +
                perpendicularWeight * (
                    perpendicularA * perpendicularA +
                    perpendicularB * perpendicularB) +
                directionWeight * directionChange +
                lengthWeight * normalizedLengthChange * normalizedLengthChange;
            candidate.offsetMagnitude =
                std::abs(offsetA) + std::abs(offsetB);
            candidate.offsetA = offsetA;
            candidate.offsetB = offsetB;
            if (!best.has_value() || betterCorrespondence(candidate, *best))
                best = candidate;
        }
    }
    return best;
}

std::pair<cv::Vec3d,cv::Vec3d> orthogonalProbeConnector(
    const PolylineArcGeometry& a,const PolylineArcGeometry& b,
    double arcA,double arcB)
{
    return {samplePolylineArc(a,arcA).point,samplePolylineArc(b,arcB).point};
}

ScoredCandidate scoreLocalCandidate(
    PairCandidate candidate,
    const std::vector<FiberTraceConstraintPiece>& pieces,
    const std::vector<std::optional<PolylineArcGeometry>>& geometries,
    const FiberTraceConstraintConfig& config,std::pmr::memory_resource& storage,
    ProjectionProfile* projectionProfile=nullptr)
{
    const auto& pa = pieces[candidate.pieces.a];
    const auto& pb = pieces[candidate.pieces.b];
    const auto& ga = *geometries[pa.traceIndex];
    const auto& gb = *geometries[pb.traceIndex];
    double a = candidate.arcA >= 0. ? candidate.arcA : pa.sampleArcsBaseVoxels[candidate.sampleA];
    double b = candidate.arcB >= 0. ? candidate.arcB : pb.sampleArcsBaseVoxels[candidate.sampleB];
    const double evaluationA=a,evaluationB=b;
    const double originalA=pa.sampleArcsBaseVoxels[candidate.sampleA];
    const double originalB=pb.sampleArcsBaseVoxels[candidate.sampleB];
    double maximumExcursion=0.,queriedOriginal=0.;
    const double h = config.localTangentSpanBaseVoxels;
    const double reach = config.localParallelSpanBaseVoxels;
    const double cosine = std::cos(config.localAngularToleranceDegrees * std::acos(-1.) / 180.);
    const double sine = std::sin(config.localAngularToleranceDegrees * std::acos(-1.) / 180.);
    bool perpendicularReciprocalEvaluated=false,perpendicularReciprocalWindowFailure=false,perpendicularReciprocalEndpointFailure=false;
    int kind=0;
    const auto recordProjection=[&](bool accepted) {
        if(!projectionProfile || !kind)return;
        auto& profile=projectionProfile->groups[(kind==2?2:0)+(accepted?0:1)];
        ++profile.count;
        profile.finalArc.add(std::max(std::abs(a-evaluationA),std::abs(b-evaluationB)));
        profile.maximumArc.add(maximumExcursion);
        profile.originalArc.add(std::max(std::abs(a-originalA),std::abs(b-originalB)));
        profile.queriedOriginalArc.add(queriedOriginal);
        const auto da=samplePolylineArc(ga,a).point-samplePolylineArc(ga,originalA).point;
        const auto db=samplePolylineArc(gb,b).point-samplePolylineArc(gb,originalB).point;
        double displacement=0.;
        for(int axis=0;axis<3;++axis)displacement=std::max({displacement,std::abs(da[axis]),std::abs(db[axis])});
        profile.originalXYZ.add(displacement);
    };
    auto failure = [&](const char* check) {
        recordProjection(false);
        ScoredCandidate result;
        result.rejection = RejectReason::Consistency;
        result.candidate = candidate;
        result.candidate.arcA = a;
        result.candidate.arcB = b;
        result.failureCheck = check;
        result.initialLocalRelation=kind;
        result.perpendicularReciprocalEvaluated=perpendicularReciprocalEvaluated;
        result.perpendicularReciprocalWindowFailure=perpendicularReciprocalWindowFailure;
        result.perpendicularReciprocalEndpointFailure=perpendicularReciprocalEndpointFailure;
        return result;
    };
    const auto tangent = [&](const auto& g, double arc, int side) -> std::optional<cv::Vec3d> {
        if (arc < 0. || arc > g.length() || (side<0 ? arc-h<0. : arc+h>g.length())) return std::nullopt;
        const auto p = samplePolylineArc(g, arc).point;
        auto t = normalizedOrZero(side < 0 ? p-samplePolylineArc(g, arc-h).point : samplePolylineArc(g, arc+h).point-p);
        if (length(t) <= kEpsilon) return std::nullopt;
        return t;
    };
    bool missingTangent=false;
    const auto relation = [&](double aa, double bb) {
        missingTangent=false;
        bool parallel = true, orthogonal = true;
        int valid=0;
        // Each side's tangent is identical in both comparisons. Cache lazily
        // so endpoint failures keep their original evaluation/return order.
        std::array<std::optional<cv::Vec3d>,2> bTangents;
        std::array<bool,2> bReady{};
        for (int sa : {-1,1}) {
            const auto ta=tangent(ga,aa,sa);
            for (int sb : {-1,1}) {
                const auto slot=sb>0?1:0;
                if(!bReady[slot]) {bTangents[slot]=tangent(gb,bb,sb);bReady[slot]=true;}
                const auto& tb=bTangents[slot];
                if (!ta || !tb) {
                    missingTangent=true;
                    if(config.preserveInputLinesAsPieces) continue;
                    return 0;
                }
                ++valid;
                const double dot = std::abs(ta->dot(*tb));
                parallel = parallel && dot >= cosine;
                orthogonal = orthogonal && dot <= sine;
            }
        }
        return valid==0 ? 0 : parallel ? 1 : orthogonal ? 2 : 0;
    };
    kind = relation(a,b);
    if (kind == 0) return failure(missingTangent?"seed_tangent_support":"seed_orientation");
    const double seedA = a, seedB = b;
    double windowA = seedA, windowB = seedB;
    // Alternating bounded projection refines orthogonal encounters. Parallel
    // events keep their A arc: sliding both points would erase repeated samples.
    const auto iterations=kind==2 ? config.localPerpendicularProjectionIterations : 4;
    for (std::size_t i=0; i<iterations; ++i) {
        if (kind == 2 && config.localMovingProjectionWindows) {
            windowA = a;
            windowB = b;
        }
        if(projectionProfile) {
            queriedOriginal=std::max({queriedOriginal,
                std::abs(std::max(0.,windowB-reach)-originalB),
                std::abs(std::min(gb.length(),windowB+reach)-originalB)});
            if(kind==2)queriedOriginal=std::max({queriedOriginal,
                std::abs(std::max(0.,windowA-reach)-originalA),
                std::abs(std::min(ga.length(),windowA+reach)-originalA)});
        }
        b = projectPointToPolylineArc(gb, samplePolylineArc(ga,a).point,
            std::max(0.,windowB-reach), std::min(gb.length(),windowB+reach)).arc;
        if (kind == 2)
            a = projectPointToPolylineArc(ga, samplePolylineArc(gb,b).point,
                std::max(0.,windowA-reach), std::min(ga.length(),windowA+reach)).arc;
        if(projectionProfile)maximumExcursion=std::max({maximumExcursion,std::abs(a-evaluationA),std::abs(b-evaluationB)});
    }
    if (relation(a,b) != kind) return failure(missingTangent?"refined_tangent_support":"refined_orientation");
    if(config.localScorerOnly && (a<pa.beginArcBaseVoxels || a>pa.endArcBaseVoxels ||
                                 b<pb.beginArcBaseVoxels || b>pb.endArcBaseVoxels))return failure("piece_bounds");
    const auto pointA=samplePolylineArc(ga,a).point, pointB=samplePolylineArc(gb,b).point;
    if (length(pointB-pointA) > config.maximumDistanceBaseVoxels) return failure("central_distance");
    if(kind==2 || config.localParallelReciprocal) {
        perpendicularReciprocalEvaluated=kind==2;
        if(projectionProfile)queriedOriginal=std::max({queriedOriginal,
            std::abs(std::max(0.,a-reach)-originalA),std::abs(std::min(ga.length(),a+reach)-originalA)});
        const auto reciprocal = projectPointToPolylineArc(ga, pointB,
            std::max(0.,a-reach), std::min(ga.length(),a+reach));
        if (std::abs(reciprocal.arc-a) > config.localReciprocalToleranceBaseVoxels) {
            const auto atBound=[](double x,double low,double high){return std::min(std::abs(x-low),std::abs(x-high))<1e-6;};
            perpendicularReciprocalWindowFailure=kind==2 &&
                (atBound(a,windowA-reach,windowA+reach) || atBound(b,windowB-reach,windowB+reach));
            perpendicularReciprocalEndpointFailure=kind==2 && (atBound(a,0.,ga.length()) || atBound(b,0.,gb.length()));
            return failure("central_reciprocal");
        }
    }
    auto ta=tangent(ga,a,1);if(!ta)ta=tangent(ga,a,-1);
    auto tb=tangent(gb,b,1);if(!tb)tb=tangent(gb,b,-1);
    const int orientation = ta->dot(*tb) < 0. ? -1 : 1;
    const auto centred=[&](const auto& g,double arc) {
        return normalizedOrZero(samplePolylineArc(g,std::min(g.length(),arc+h)).point-samplePolylineArc(g,std::max(0.,arc-h)).point);
    };
    FiberTraceConstraint c;
    c.crossingAngleDegrees=std::acos(std::clamp(std::abs(centred(ga,a).dot(centred(gb,b))),0.,1.))*180./std::acos(-1.);
    c.pieceA=candidate.pieces.a; c.pieceB=candidate.pieces.b;
    c.arcABaseVoxels=a; c.arcBBaseVoxels=b;
    c.pointABaseXYZ=pointA; c.pointBBaseXYZ=pointB;
    c.closestDistanceBaseVoxels=length(pointB-pointA);
    c.parallelScore=kind==1 ? 1. : 0.; c.perpendicularScore=1.-c.parallelScore;
    c.localEvent=true; c.localOrientation=orientation;
    c.supportABegin=std::max(0.,a-h); c.supportAEnd=std::min(ga.length(),a+h);
    c.supportBBegin=std::max(0.,b-h); c.supportBEnd=std::min(gb.length(),b+h);
    ScoredCandidate result(&storage);
    result.perpendicularReciprocalEvaluated=perpendicularReciprocalEvaluated;
    result.initialLocalRelation=kind;
    result.parallelConnectors.reserve(kind==1?5:9); // central + two probes per side/fiber
    result.parallelConnectors.emplace_back(pointA,pointB);
    // Both halves independently certify the same base-point relationship.
    // Orthogonal connectors use shorter probes, parallel connectors longer walks.
    const double span = kind==1 ? reach : h;
    int certifiedA=0, certifiedB=0;
    for (int side : {-1,1}) {
        const bool fitsA=a+side*span-h>=0. && a+side*span+h<=ga.length();
        const bool fitsB=b+orientation*side*span-h>=0. && b+orientation*side*span+h<=gb.length();
        if(!fitsA || !fitsB) {
            if(!config.preserveInputLinesAsPieces) return failure("probe_endpoint_support");
            if(kind==1 || (!fitsA && !fitsB))continue;
        }
        double previousB=b;
        for (double distance : {span*.5, span}) {
            const double aa=a+side*distance;
            const double nominalB=b+orientation*side*distance;
            double bb=nominalB;
            if (kind==1) {
                if(projectionProfile)queriedOriginal=std::max({queriedOriginal,
                    std::abs(std::max(0.,nominalB-h)-originalB),std::abs(std::min(gb.length(),nominalB+h)-originalB)});
                bb=projectPointToPolylineArc(gb,samplePolylineArc(ga,aa).point,
                    std::max(0.,nominalB-h),std::min(gb.length(),nominalB+h)).arc;
                if (orientation*side*(bb-previousB)<=0.) return failure("parallel_monotonicity");
                if (relation(aa,bb)!=1) return failure(missingTangent?"probe_tangent_support":"probe_orientation");
                if(config.localParallelReciprocal) {
                    if(projectionProfile)queriedOriginal=std::max({queriedOriginal,
                        std::abs(std::max(0.,aa-h)-originalA),std::abs(std::min(ga.length(),aa+h)-originalA)});
                    const auto back=projectPointToPolylineArc(ga,samplePolylineArc(gb,bb).point,
                        std::max(0.,aa-h),std::min(ga.length(),aa+h));
                    if (std::abs(back.arc-aa)>config.localReciprocalToleranceBaseVoxels) return failure("probe_reciprocal");
                }
                previousB=bb;
            } else {
                // Probe each trace independently around a localized crossing;
                // moving both does not define parallel correspondence here.
                bb=b;
                if ((fitsA && relation(aa,b)!=2) || (fitsB && relation(a,nominalB)!=2)) return failure(missingTangent?"probe_tangent_support":"probe_orientation");
            }
            if(fitsA) {
                const auto qa=samplePolylineArc(ga,aa).point, qb=samplePolylineArc(gb,bb).point;
                if (length(qb-qa)>config.maximumDistanceBaseVoxels) return failure("probe_distance");
                result.parallelConnectors.emplace_back(qa,qb);
                c.supportABegin=std::min(c.supportABegin,aa-h); c.supportAEnd=std::max(c.supportAEnd,aa+h);
                c.supportBBegin=std::min(c.supportBBegin,std::max(0.,bb-h)); c.supportBEnd=std::max(c.supportBEnd,std::min(gb.length(),bb+h));
            }
            if(kind==2 && fitsB) {
                const auto probe=orthogonalProbeConnector(ga,gb,a,nominalB);
                if(length(probe.second-probe.first)>config.maximumDistanceBaseVoxels) return failure("probe_distance");
                result.parallelConnectors.push_back(probe);
                c.supportBBegin=std::min(c.supportBBegin,nominalB-h); c.supportBEnd=std::max(c.supportBEnd,nominalB+h);
            }
        }
        certifiedA+=fitsA; certifiedB+=fitsB;
    }
    if(!certifiedA || !certifiedB)return failure("probe_endpoint_support");
    c.parallelCorrespondenceSamples=result.parallelConnectors.size();
    result.constraint=storeConstraint(storage,c);
    result.candidate=candidate; result.candidate.arcA=a; result.candidate.arcB=b;
    recordProjection(true);
    return result;
}

ScoredCandidate scoreCandidate(
    const PairCandidate& candidate,
    const std::vector<FiberTraceConstraintPiece>& pieces,
    const std::vector<std::optional<PolylineArcGeometry>>& geometries,
    const FiberTraceConstraintConfig& config,std::pmr::memory_resource& storage,
    ProjectionProfile* projectionProfile=nullptr)
{
    if (config.localEvents || config.localScorerOnly)
        return scoreLocalCandidate(candidate,pieces,geometries,config,storage,projectionProfile);
    const auto& pieceA = pieces[candidate.pieces.a];
    const auto& pieceB = pieces[candidate.pieces.b];
    const auto& geometryA = *geometries[pieceA.traceIndex];
    const auto& geometryB = *geometries[pieceB.traceIndex];
    const double arcA = pieceA.sampleArcsBaseVoxels[candidate.sampleA];
    const double arcB = pieceB.sampleArcsBaseVoxels[candidate.sampleB];
    const auto initialA = centeredTangent(
        geometryA, arcA, config.tangentWindowBaseVoxels);
    const auto initialB = centeredTangent(
        geometryB, arcB, config.tangentWindowBaseVoxels);
    if (!initialA.has_value() || !initialB.has_value())
        return {nullptr, {}, RejectReason::Tangent};

    const double initialDot = std::clamp(initialA->dot(*initialB), -1.0, 1.0);
    const int orientation = initialDot < 0.0 ? -1 : 1;
    double parallelSum = std::clamp(
        initialA->dot(*initialB * static_cast<double>(orientation)), -1.0, 1.0);
    std::size_t parallelCount = 1;
    ScoredCandidate::Connectors parallelConnectors(&storage);
    parallelConnectors.emplace_back(
        pieceA.samplePointsBaseXYZ[candidate.sampleA],
        pieceB.samplePointsBaseXYZ[candidate.sampleB]);
    double advanceResidualSum = 0.0;
    double perpendicularResidualSum = 0.0;
    double lengthChangeSum = 0.0;
    double directionChangeSum = 0.0;
    std::size_t diagnosticSteps = 0;
    std::size_t perpendicularSamples = 0;
    std::size_t limitHits = 0;
    const auto recordPerpendicular = [&](
                                         const cv::Vec3d& connector,
                                         const cv::Vec3d& tangentA,
                                         const cv::Vec3d& tangentB) {
        const cv::Vec3d direction = normalizedOrZero(connector);
        if (length(direction) <= kEpsilon)
            return;
        perpendicularResidualSum += 0.5 * (
            std::abs(direction.dot(tangentA)) +
            std::abs(direction.dot(tangentB)));
        ++perpendicularSamples;
    };
    if (config.collectParallelCorrespondenceDiagnostics) {
        recordPerpendicular(
            parallelConnectors.front().second - parallelConnectors.front().first,
            *initialA,
            *initialB);
    }
    const auto recordStep = [&](
                                double previousA,
                                double previousB,
                                double nextA,
                                double nextB,
                                const cv::Vec3d& tangentA,
                                const cv::Vec3d& tangentB,
                                const std::pair<cv::Vec3d, cv::Vec3d>& previous,
                                const std::pair<cv::Vec3d, cv::Vec3d>& next,
                                bool hitLimit) {
        const double target = config.resampleSpacingBaseVoxels;
        advanceResidualSum += 0.5 * (
            std::abs(std::abs(nextA - previousA) - target) +
            std::abs(std::abs(nextB - previousB) - target)) / target;
        const cv::Vec3d previousConnector = previous.second - previous.first;
        const cv::Vec3d nextConnector = next.second - next.first;
        const double previousLength = length(previousConnector);
        const double nextLength = length(nextConnector);
        lengthChangeSum += std::abs(nextLength - previousLength) / target;
        const cv::Vec3d previousDirection = normalizedOrZero(previousConnector);
        const cv::Vec3d nextDirection = normalizedOrZero(nextConnector);
        if (length(previousDirection) > kEpsilon &&
            length(nextDirection) > kEpsilon) {
            directionChangeSum += 1.0 - std::clamp(
                previousDirection.dot(nextDirection), -1.0, 1.0);
        }
        recordPerpendicular(nextConnector, tangentA, tangentB);
        limitHits += hitLimit;
        ++diagnosticSteps;
    };
    const double refinementStep = config.resampleSpacingBaseVoxels *
        config.phaseRefinementStepFraction;
    const double refinementLimit = config.resampleSpacingBaseVoxels *
        config.phaseRefinementLimitFraction;
    const double gridStep = config.resampleSpacingBaseVoxels *
        config.correspondenceGridStepFraction;
    const double gridLimit = config.resampleSpacingBaseVoxels *
        config.correspondenceGridLimitFraction;

    for (const int walkDirection : {-1, 1}) {
        if (config.parallelCorrespondence ==
            FiberTraceParallelCorrespondence::Distance) {
            double phase = 0.0;
            double previousA = arcA;
            double previousB = arcB;
            auto previousConnector = parallelConnectors.front();
            for (std::size_t step = 1;; ++step) {
                const double distance = static_cast<double>(step) *
                    config.resampleSpacingBaseVoxels;
                const double nominalA = arcA +
                    static_cast<double>(walkDirection) * distance;
                const double nominalB = arcB +
                    static_cast<double>(orientation * walkDirection) * distance;
                if (nominalA < pieceA.beginArcBaseVoxels - kEpsilon ||
                    nominalA > pieceA.endArcBaseVoxels + kEpsilon ||
                    nominalB < pieceB.beginArcBaseVoxels - kEpsilon ||
                    nominalB > pieceB.endArcBaseVoxels + kEpsilon) {
                    break;
                }
                double selectedPhase = phase;
                const auto arcs = refinedDistanceArcs(
                    pieceA,
                    pieceB,
                    geometryA,
                    geometryB,
                    nominalA,
                    nominalB,
                    walkDirection,
                    orientation,
                    phase,
                    refinementStep,
                    refinementLimit,
                    selectedPhase);
                if (!arcs.has_value())
                    break;
                phase = selectedPhase;
                const auto tangentA = centeredTangent(
                    geometryA, arcs->first, config.tangentWindowBaseVoxels);
                const auto tangentB = centeredTangent(
                    geometryB, arcs->second, config.tangentWindowBaseVoxels);
                if (!tangentA.has_value() || !tangentB.has_value())
                    continue;
                parallelSum += std::clamp(
                    tangentA->dot(*tangentB * static_cast<double>(orientation)),
                    -1.0,
                    1.0);
                const std::pair connector{
                    samplePolylineArc(geometryA, arcs->first).point,
                    samplePolylineArc(geometryB, arcs->second).point};
                if (config.collectParallelCorrespondenceDiagnostics) {
                    recordStep(
                        previousA,
                        previousB,
                        arcs->first,
                        arcs->second,
                        *tangentA,
                        *tangentB,
                        previousConnector,
                        connector,
                        std::abs(selectedPhase) >= refinementLimit - kEpsilon);
                }
                previousA = arcs->first;
                previousB = arcs->second;
                previousConnector = connector;
                parallelConnectors.push_back(connector);
                ++parallelCount;
            }
        } else {
            double previousA = arcA;
            double previousB = arcB;
            auto previousConnector = parallelConnectors.front();
            for (;;) {
                const auto correspondence = refinedCorrespondence(
                    pieceA,
                    pieceB,
                    geometryA,
                    geometryB,
                    previousA,
                    previousB,
                    walkDirection,
                    orientation,
                    config.resampleSpacingBaseVoxels,
                    gridStep,
                    gridLimit,
                    config.tangentWindowBaseVoxels,
                    config.correspondenceGridStepWeight,
                    config.correspondenceGridPerpendicularWeight,
                    config.correspondenceGridDirectionWeight,
                    config.correspondenceGridLengthWeight);
                if (!correspondence.has_value())
                    break;
                parallelSum += std::clamp(
                    correspondence->tangentA.dot(
                        correspondence->tangentB * static_cast<double>(orientation)),
                    -1.0,
                    1.0);
                const std::pair connector{
                    correspondence->pointA,
                    correspondence->pointB};
                if (config.collectParallelCorrespondenceDiagnostics) {
                    recordStep(
                        previousA,
                        previousB,
                        correspondence->arcA,
                        correspondence->arcB,
                        correspondence->tangentA,
                        correspondence->tangentB,
                        previousConnector,
                        connector,
                        std::abs(correspondence->offsetA) >= gridLimit - kEpsilon ||
                            std::abs(correspondence->offsetB) >= gridLimit - kEpsilon);
                }
                ++parallelCount;
                previousA = correspondence->arcA;
                previousB = correspondence->arcB;
                previousConnector = connector;
                parallelConnectors.push_back(connector);
            }
        }
    }

    const double rawParallel = std::clamp(
        parallelSum / static_cast<double>(parallelCount), 0.0, 1.0);
    const double rawPerpendicular = 1.0 - std::abs(initialDot);
    const double evidence = rawParallel + rawPerpendicular;
    if (!(evidence > kEpsilon) || !std::isfinite(evidence))
        return {nullptr, {}, RejectReason::Tangent};

    const cv::Vec3d pointA = pieceA.samplePointsBaseXYZ[candidate.sampleA];
    const cv::Vec3d pointB = pieceB.samplePointsBaseXYZ[candidate.sampleB];
    FiberTraceConstraint constraint;
    constraint.pieceA = candidate.pieces.a;
    constraint.pieceB = candidate.pieces.b;
    constraint.arcABaseVoxels = arcA;
    constraint.arcBBaseVoxels = arcB;
    constraint.pointABaseXYZ = pointA;
    constraint.pointBBaseXYZ = pointB;
    constraint.closestDistanceBaseVoxels = candidate.distance;
    constraint.parallelScore = rawParallel / evidence;
    constraint.perpendicularScore = rawPerpendicular / evidence;
    constraint.windingDistance = 0.0;
    constraint.parallelCorrespondenceSamples =
        config.collectParallelCorrespondenceDiagnostics ? parallelCount : 0;
    if (diagnosticSteps != 0) {
        const double inverse = 1.0 / static_cast<double>(diagnosticSteps);
        constraint.parallelMeanAdvanceResidualFraction =
            advanceResidualSum * inverse;
        constraint.parallelMeanConnectorLengthChangeFraction =
            lengthChangeSum * inverse;
        constraint.parallelMeanConnectorDirectionChange =
            directionChangeSum * inverse;
        constraint.parallelLimitHitFraction =
            static_cast<double>(limitHits) * inverse;
    }
    if (perpendicularSamples != 0) {
        constraint.parallelMeanConnectorTangentAbsDot =
            perpendicularResidualSum /
            static_cast<double>(perpendicularSamples);
    }
    if (constraint.parallelScore <= constraint.perpendicularScore)
        parallelConnectors.resize(1);
    return {
        storeConstraint(storage,std::move(constraint)),
        std::move(parallelConnectors),
        RejectReason::None,
    };
}

std::size_t deduplicateLocalEvents(std::span<ScoredCandidate> scored, FiberTraceConstraintReport& report,
    const FiberTraceConstraintProgressCallback& progress = {})
{
    // Projection can discover the same encounter from several nearby seeds.
    // Quantization is ONLY an index: test actual arc distances in adjacent bins.
    using Key = std::tuple<std::size_t,std::size_t,long long,long long>;
    struct Hash {
        std::size_t operator()(const Key& key)const {
            auto value=std::get<0>(key);
            const auto mix=[&](auto v){value^=std::hash<decltype(v)>{}(v)+0x9e3779b9u+(value<<6)+(value>>2);};
            mix(std::get<1>(key));mix(std::get<2>(key));mix(std::get<3>(key));return value;
        }
    };
    // This index is lookup-only; retention order is the unchanged input order.
    std::pmr::monotonic_buffer_resource cellStorage;
    std::pmr::unordered_map<Key,std::pmr::vector<std::size_t>,Hash> cells{&cellStorage};
    constexpr double tolerance=8.;
    std::size_t unique=0;
    std::size_t processed=0;
    if(progress)progress({"deduplicate",0,scored.size(),scored.size()});
    for (std::size_t index=0;index<scored.size();++index) {
        auto& s=scored[index];
        const auto keep=[&]{if(unique!=index)scored[unique]=std::move(s);++unique;};
        if(progress && ++processed%65536==0)
            progress({"deduplicate",processed,scored.size(),unique});
        if (!s.constraint) { keep(); continue; }
        const auto& c=*s.constraint;
        const auto a=static_cast<long long>(std::floor(c.arcABaseVoxels/tolerance));
        const auto b=static_cast<long long>(std::floor(c.arcBBaseVoxels/tolerance));
        bool duplicate=false;
        for (int da=-1;da<=1;++da) for(int db=-1;db<=1;++db) {
            auto it=cells.find({c.pieceA,c.pieceB,a+da,b+db});
            if(it==cells.end()) continue;
            for(auto i:it->second) {
                const auto& other=*scored[i].constraint;
                if(c.parallelScore==other.parallelScore &&
                   std::abs(c.arcABaseVoxels-other.arcABaseVoxels)<=(c.parallelScore>.5?1e-4:tolerance) &&
                   std::abs(c.arcBBaseVoxels-other.arcBBaseVoxels)<=tolerance) duplicate=true;
            }
        }
        if(duplicate) {
            ++report.localOutcomesByRelation[localRelationName(s.initialLocalRelation)]["deduplicated"];
            s=ScoredCandidate{};
            continue;
        }
        cells[{c.pieceA,c.pieceB,a,b}].push_back(unique);
        keep();
    }
    if(progress)progress({"deduplicate",scored.size(),scored.size(),unique});
    return unique;
}

// One parallel event per `spacing` of arc along A per piece pair, kept in arc
// order from the pair's first event, so every pair keeps at least one. The
// dropped ones are rejected as "parallel_spacing" (counted with the outcomes).
void thinLocalParallelEvents(std::span<ScoredCandidate> scored,double spacing)
{
    if(!(spacing>0.))return;
    std::vector<std::size_t> ids;
    for(std::size_t i=0;i<scored.size();++i)
        if(scored[i].constraint && scored[i].constraint->parallelScore>.5)ids.push_back(i);
    std::sort(ids.begin(),ids.end(),[&](auto x,auto y) {
        const auto& a=*scored[x].constraint;const auto& b=*scored[y].constraint;
        return std::tie(a.pieceA,a.pieceB,a.arcABaseVoxels,a.arcBBaseVoxels,x)<std::tie(b.pieceA,b.pieceB,b.arcABaseVoxels,b.arcBBaseVoxels,y);
    });
    const FiberTraceConstraint* last=nullptr;
    for(auto i:ids) {
        const auto& c=*scored[i].constraint;
        if(last && last->pieceA==c.pieceA && last->pieceB==c.pieceB && c.arcABaseVoxels-last->arcABaseVoxels<spacing) {
            scored[i].constraint=nullptr;scored[i].rejection=RejectReason::Consistency;scored[i].failureCheck="parallel_spacing";
            continue;
        }
        last=&c;
    }
}

void appendContinuity(FiberTraceConstraintReport& report,
    const std::vector<std::vector<std::size_t>>& piecesByTrace,
    const std::vector<std::optional<PolylineArcGeometry>>& geometries)
{
    for (const auto& tracePieces : piecesByTrace) {
        for (std::size_t index = 1; index < tracePieces.size(); ++index) {
            const std::size_t pieceA = tracePieces[index - 1];
            const std::size_t pieceB = tracePieces[index];
            const auto& a = report.pieces[pieceA];
            const auto& b = report.pieces[pieceB];
            const double arc = 0.5 * (a.endArcBaseVoxels + b.beginArcBaseVoxels);
            const auto point = samplePolylineArc(
                *geometries[a.traceIndex], arc).point;
            report.constraints.push_back({
                pieceA,
                pieceB,
                arc,
                arc,
                point,
                point,
                0.0,
                1.0,
                0.0,
                0.0,
                true,
            });
            ++report.hardConstraints;
        }
    }
}

template<class Scores>
void measureCandidates(
    Scores& scored, const FiberTraceConstraintConfig& config,
    const FiberTraceWindingDistance& windingDistance,
    const FiberTraceWindingDistanceBatch& windingDistanceBatch,
    const LasagnaNormalAlignmentField* alignedNormals, int workers,
    FiberTraceConstraintReport* audit)
{
    std::vector<std::size_t> acceptedIndices;
    std::vector<std::size_t> connectorOffsets;
    std::vector<std::pair<cv::Vec3d, cv::Vec3d>> connectors;
    acceptedIndices.reserve(scored.size());
    connectorOffsets.reserve(scored.size() + 1);
    std::size_t connectorCount=0;
    for (std::size_t index = 0; index < scored.size(); ++index) {
        if (!scored[index].constraint)
            continue;
        if (scored[index].parallelConnectors.empty()) {
            throw std::logic_error(
                "Scored fiber trace constraint has no parallel connectors");
        }
        acceptedIndices.push_back(index);
        connectorOffsets.push_back(connectorCount);
        connectorCount+=scored[index].parallelConnectors.size();
    }
    connectorOffsets.push_back(connectorCount);
    connectors.reserve(connectorCount);
    for(auto index:acceptedIndices)connectors.insert(connectors.end(),
        scored[index].parallelConnectors.begin(),scored[index].parallelConnectors.end());
    std::vector<double> windings;
    if (!config.measureWindingDistances) {
        windings.assign(connectors.size(), std::numeric_limits<double>::quiet_NaN());
    } else if (!connectors.empty() && windingDistanceBatch) {
        windings = windingDistanceBatch(
            connectors,
            config.windingIntegrationStepBaseVoxels,
            workers);
        if (windings.size() != connectors.size()) {
            throw std::runtime_error(
                "Fiber trace constraint winding batch returned the wrong result count");
        }
    } else if (!connectors.empty()) {
        windings.resize(connectors.size());
        std::vector<std::exception_ptr> windingFailures(connectors.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(guided, 16) num_threads(workers)
#endif
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(connectors.size());
             ++index) {
            try {
                const auto& connector = connectors[static_cast<std::size_t>(index)];
                windings[static_cast<std::size_t>(index)] = windingDistance(
                    connector.first,
                    connector.second,
                    config.windingIntegrationStepBaseVoxels);
            } catch (...) {
                windingFailures[static_cast<std::size_t>(index)] =
                    std::current_exception();
            }
        }
        for (const auto& failure : windingFailures) {
            if (failure)
                std::rethrow_exception(failure);
        }
    }
    for (std::size_t index = 0; index < acceptedIndices.size(); ++index) {
        auto& result = scored[acceptedIndices[index]];
        const std::size_t begin = connectorOffsets[index];
        const std::size_t allEnd = connectorOffsets[index + 1];
        const std::size_t end = result.legacyConnectorCount ? begin+result.legacyConnectorCount : allEnd;
        const double closestWinding = windings[begin];
        if (!config.measureWindingDistances) {
            // Geometry-only evidence: no distance, no winding rejections.
            result.constraint->windingDistance = closestWinding;
            result.constraint->parallelWindingDistance = closestWinding;
            continue;
        }
        if (!std::isfinite(closestWinding)) {
            result.failureCheck="invalid_central_winding";
            result.constraint=nullptr;
            result.rejection = RejectReason::Winding;
            continue;
        }

        std::vector<double> parallelWindings;
        parallelWindings.reserve(end - begin);
        for (std::size_t sample = begin; sample < end; ++sample) {
            if (std::isfinite(windings[sample]))
                parallelWindings.push_back(windings[sample]);
        }
        if (config.certifyWinding==false && (config.localEvents || config.localScorerOnly) &&
            parallelWindings.size()!=end-begin) {
            result.failureCheck="winding_invalid_probe";
            result.constraint=nullptr;
            result.rejection=RejectReason::Winding;
            continue;
        }
        if (parallelWindings.empty()) {
            result.failureCheck="invalid_all_windings";
            result.constraint=nullptr;
            result.rejection = RejectReason::Winding;
            continue;
        }

        result.constraint->windingDistance = closestWinding;
        result.constraint->parallelWindingDistance = median(parallelWindings);
        if (alignedNormals != nullptr) {
            const auto closestSigned = signedWindingSample(
                connectors[begin], closestWinding, *alignedNormals);
            if (closestSigned) {
                result.constraint->signedWindingDelta = closestSigned->value;
                result.constraint->perpendicularNormalAlignment =
                    closestSigned->absoluteAlignment;
                result.constraint->windingNormalComponent =
                    closestSigned->component;
                std::vector<double> signedParallelWindings;
                std::vector<double> parallelAlignments;
                signedParallelWindings.reserve(end - begin);
                parallelAlignments.reserve(end - begin);
                for (std::size_t sample = begin; sample < end; ++sample) {
                    const auto signedSample = signedWindingSample(
                        connectors[sample], windings[sample], *alignedNormals);
                    if (signedSample &&
                        signedSample->component == closestSigned->component) {
                        signedParallelWindings.push_back(signedSample->value);
                        parallelAlignments.push_back(
                            signedSample->absoluteAlignment);
                    }
                }
                if (!signedParallelWindings.empty()) {
                    result.constraint->signedParallelWindingDelta =
                        median(signedParallelWindings);
                    result.constraint->parallelWindingDistance = std::abs(
                        *result.constraint->signedParallelWindingDelta);
                    result.constraint->parallelNormalAlignment =
                        median(parallelAlignments);
                }
            }
        }

        if (config.certifyWinding.value_or(config.localEvents || config.localScorerOnly)) {
            const auto& c = *result.constraint;
            const double step = c.parallelScore > c.perpendicularScore ? 1.0 : 0.5;
            bool consistent = true;
            unsigned failures=0;
            if(audit)++audit->localWindingChecksEvaluated;
            for (std::size_t sample = begin; sample < end; ++sample) {
                const bool invalid=!std::isfinite(windings[sample]);
                const bool tolerance=!invalid && std::abs(windings[sample]-closestWinding)>config.localDistanceTolerance;
                const auto roundable=[](double value) {
                    return value>static_cast<double>(std::numeric_limits<long long>::lowest()) &&
                        value<static_cast<double>(std::numeric_limits<long long>::max());
                };
                const bool categoryEvaluable=!invalid && roundable(windings[sample]/step) && roundable(closestWinding/step);
                // Diagnostics examine probes which the original tolerance test
                // short-circuited. Never round out-of-range callback values.
                if(!invalid && !categoryEvaluable && !tolerance)
                    throw std::invalid_argument("Winding category exceeds integer range");
                const bool category=categoryEvaluable && std::llround(windings[sample]/step)!=std::llround(closestWinding/step);
                failures|=(!invalid && !categoryEvaluable)?16:0;
                failures|=invalid?1:0; failures|=tolerance?2:0; failures|=category?4:0;
                if (invalid || tolerance || category) {
                    if(consistent)result.failureCheck=invalid?"winding_invalid_probe":tolerance?"winding_tolerance":"winding_category";
                    consistent = false;
                }
                if (!invalid && alignedNormals != nullptr && closestWinding > config.localDistanceTolerance) {
                    const auto value = signedWindingSample(connectors[sample], windings[sample], *alignedNormals);
                    if (!value || !c.signedWindingDelta ||
                        value->component != c.windingNormalComponent ||
                        std::signbit(value->value) != std::signbit(*c.signedWindingDelta)) {
                        failures|=8;
                        if(consistent)result.failureCheck="winding_sign";
                        consistent = false;
                    }
                }
            }
            if(audit) {
                const char* names[]={"invalid_probe","distance_tolerance","rounded_category","sign","category_not_evaluable"};
                for(unsigned bit=0;bit<5;++bit)if(failures&(1u<<bit))++audit->localWindingFailureOverlap[names[bit]];
            }
            if (!consistent) {
                result.constraint=nullptr;
                result.rejection = RejectReason::Consistency;
                continue;
            }
        }
        if (config.closestParallelEstimator.value_or(config.localEvents || config.localScorerOnly)) {
            const auto& c=*result.constraint;
            // Optional ablation: probes certify, closest connector sets distance.
            result.constraint->parallelWindingDistance = closestWinding;
            result.constraint->signedParallelWindingDelta = c.signedWindingDelta;
            result.constraint->parallelNormalAlignment = c.perpendicularNormalAlignment;
        }
        if (config.enforceMaximumWindingDistance &&
            (!(closestWinding < config.maximumWindingDistance) ||
             !(result.constraint->parallelWindingDistance <
               config.maximumWindingDistance))) {
            result.constraint=nullptr;
            result.rejection = RejectReason::WindingCutoff;
            result.failureCheck="winding_cutoff";
        }
        // Adapt only after old acceptance and all old parallel estimators.
        // Complete two-sided support is required; missing/invalid probes keep
        // the original, never discard an otherwise accepted observation.
        if(result.constraint && allEnd-end==4 && result.constraint->signedWindingDelta) {
            auto& c=*result.constraint;
            std::vector<double> values{*c.signedWindingDelta};
            for(std::size_t j=end;j<allEnd;++j) {
                if(!std::isfinite(windings[j]))break;
                const auto s=signedWindingSample(connectors[j],windings[j],*alignedNormals);
                if(!s || s->component!=c.windingNormalComponent)break;
                values.push_back(s->value);
            }
            const bool consensus=std::all_of(values.begin(),values.end(),[&](double x){return std::llround(2*x)==std::llround(2*values.front());});
            if(values.size()==5 && (!config.orthogonalProbeConsensus || consensus)) {
                const double target=(1.-config.orthogonalProbeBlend)*values.front()+config.orthogonalProbeBlend*median(values);
                c.signedWindingDelta=target;c.windingDistance=std::abs(target);
            }
        }
    }
}

// Evidence belongs to certified source-trace encounters, not their later
// segmentation. Partition repeated parallel evidence before remapping IDs.
template<class Constraints>
void normalizeLocalParallelEvidence(Constraints&& constraints,
    std::span<const FiberTraceConstraintPiece> pieces,
    const std::vector<std::optional<PolylineArcGeometry>>& geometries,
    const FiberTraceConstraintConfig& config)
{
    std::map<PiecePair,std::vector<std::size_t>> repeats;
    for(std::size_t i=0;i<constraints.size();++i)
        if(constraints[i].parallelScore>.5)
            repeats[{constraints[i].pieceA,constraints[i].pieceB}].push_back(i);
    for(auto& [pair,ids]:repeats) {
        std::stable_sort(ids.begin(),ids.end(),[&](auto a,auto b) {
            return constraints[a].arcABaseVoxels<constraints[b].arcABaseVoxels;
        });
        for(std::size_t first=0;first<ids.size();) {
            std::size_t endGroup=first+1;
            const double arc=constraints[ids[first]].arcABaseVoxels;
            while(endGroup<ids.size() && constraints[ids[endGroup]].arcABaseVoxels==arc)
                ++endGroup;
            for(std::size_t k=first;k<endGroup;++k) {
                auto& c=constraints[ids[k]];
                double begin=c.supportABegin,end=c.supportAEnd;
                if(!config.preserveInputLinesAsPieces) {
                    const double margin=config.localParallelSpanBaseVoxels+config.localTangentSpanBaseVoxels;
                    begin=std::max(begin,margin);
                    end=std::min(end,geometries[pieces[c.pieceA].traceIndex]->length()-margin);
                }
                if(first>0)begin=std::max(begin,.5*(constraints[ids[first-1]].arcABaseVoxels+arc));
                if(endGroup<ids.size())end=std::min(end,.5*(constraints[ids[endGroup]].arcABaseVoxels+arc));
                if(!(end>begin))
                    throw std::logic_error("Certified parallel event has no represented source support");
                c.evidenceWeight=(end-begin)/(128.*static_cast<double>(endGroup-first));
            }
            first=endGroup;
        }
    }
}

// All event identities still refer to whole source traces here. Derive cuts
// before optional parallel-factor removal so the ablation has identical pieces.
void splitLocalEvents(FiberTraceConstraintReport& report,
    const std::vector<std::optional<PolylineArcGeometry>>& geometries,
    const FiberTraceConstraintConfig& config)
{
    if(config.localNormalizeEvidence)normalizeLocalParallelEvidence(report.constraints,report.pieces,geometries,config);
    report.localCertifiedEvents=report.constraints.size();
    const bool rebuild=!config.preserveInputLinesAsPieces && !config.localKeepWholeFibers;
    std::vector<FiberTraceConstraintPiece> previousPieces;
    if(rebuild)previousPieces=report.pieces;
    const auto& originalPieces=rebuild?previousPieces:report.pieces;
    std::vector<std::vector<double>> orthogonal(rebuild?geometries.size():0), cuts(orthogonal.size());
    if(rebuild)for(std::size_t i=0;i<report.constraints.size();++i) {
        const auto& c=report.constraints[i];
        if(c.perpendicularScore>c.parallelScore) {
            orthogonal[originalPieces[c.pieceA].traceIndex].push_back(c.arcABaseVoxels);
            orthogonal[originalPieces[c.pieceB].traceIndex].push_back(c.arcBBaseVoxels);
        }
    }
    const auto sortUnique=[](auto& v) {
        std::sort(v.begin(),v.end());
        v.erase(std::unique(v.begin(),v.end(),[](double a,double b){return std::abs(a-b)<1e-4;}),v.end());
    };
    for(std::size_t t=0;t<orthogonal.size();++t) {
        auto& arcs=orthogonal[t]; sortUnique(arcs);
        for(std::size_t i=1;i<arcs.size();++i) {
            cuts[t].push_back(.5*(arcs[i-1]+arcs[i]));
        }
    }
    std::vector<std::vector<std::size_t>> piecesByTrace(geometries.size());
    if(rebuild) {
        report.pieces.clear(); report.resampledPoints=0;
        for(std::size_t t=0;t<geometries.size();++t) {
            if(!geometries[t]) continue;
            if(config.localOverlapPieces) {
                for(const auto& [begin,end]:pieceIntervals(geometries[t]->length(),config)) {
                    piecesByTrace[t].push_back(report.pieces.size());
                    report.pieces.push_back(makePiece(t,piecesByTrace[t].size()-1,*geometries[t],begin,end,config.resampleSpacingBaseVoxels));
                    report.resampledPoints+=report.pieces.back().samplePointsBaseXYZ.size();
                }
                continue;
            }
            auto& c=cuts[t]; sortUnique(c);
            c.erase(std::remove_if(c.begin(),c.end(),[&](double x){return x<=1e-4 || x>=geometries[t]->length()-1e-4;}),c.end());
            // Keep only orthogonal-event midpoint candidates with sufficient
            // room on both sides. Short whole source lines remain intact.
            double previous=0.;
            std::erase_if(c,[&](double x) {
                if(x-previous < config.localMinimumPieceLengthBaseVoxels ||
                   geometries[t]->length()-x < config.localMinimumPieceLengthBaseVoxels)
                    return true;
                previous=x;
                return false;
            });
            report.localMidpointCuts+=c.size();
            c.push_back(geometries[t]->length());
            double begin=0.;
            for(double end:c) {
                piecesByTrace[t].push_back(report.pieces.size());
                report.pieces.push_back(makePiece(t,piecesByTrace[t].size()-1,*geometries[t],begin,end,config.resampleSpacingBaseVoxels));
                report.resampledPoints+=report.pieces.back().samplePointsBaseXYZ.size();
                begin=end;
            }
        }
    } else {
        for(std::size_t i=0;i<report.pieces.size();++i)
            piecesByTrace[report.pieces[i].traceIndex].push_back(i);
        report.localMidpointCuts=report.localTransitionCuts=0;
    }
    const bool identity=!rebuild && std::all_of(piecesByTrace.begin(),piecesByTrace.end(),
        [](const auto& ids){return ids.size()<=1;});
    if(identity) {
        // Whole fibers already own their events. Preserve the remapper's bounds
        // validation, without copying geometry/events or building owner maps.
        for(const auto& c:report.constraints) {
            if(c.hardContinuity)throw std::invalid_argument("Cannot remap a continuation as a certified event");
            const auto& a=report.pieces.at(c.pieceA);const auto& b=report.pieces.at(c.pieceB);
            if(c.arcABaseVoxels<a.beginArcBaseVoxels || c.arcABaseVoxels>a.endArcBaseVoxels ||
               c.arcBBaseVoxels<b.beginArcBaseVoxels || c.arcBBaseVoxels>b.endArcBaseVoxels)
                throw std::logic_error("Full subdivision lost certified event owners");
        }
    } else {
        std::size_t missingOwners=0;
        report.constraints=remapCertifiedFiberTraceEvents(report.constraints,originalPieces,report.pieces,missingOwners,
            config.localReplicateOverlap);
        if(missingOwners)throw std::logic_error("Full subdivision lost certified event owners");
    }
    if(config.localOnePerPair) {
        std::map<PiecePair,FiberTraceConstraint> closest;
        for(const auto& c:report.constraints) {
            auto [it,inserted]=closest.try_emplace({c.pieceA,c.pieceB},c);
            if(!inserted && std::tie(c.closestDistanceBaseVoxels,c.arcABaseVoxels,c.arcBBaseVoxels)<
                std::tie(it->second.closestDistanceBaseVoxels,it->second.arcABaseVoxels,it->second.arcBBaseVoxels))it->second=c;
        }
        report.constraints.clear();
        for(auto& [key,c]:closest)report.constraints.push_back(std::move(c));
    }
    std::erase_if(report.constraints,[&](const auto& c) {
        if(config.localIncludeParallel || c.parallelScore<=.5)return false;
        ++report.localParallelOmitted; return true;
    });
    report.localRetainedCertifiedEvents=report.constraints.size();
    appendContinuity(report,piecesByTrace,geometries);
}

}  // namespace

std::vector<FiberTraceConstraint> remapCertifiedFiberTraceEvents(
    std::span<const FiberTraceConstraint> events,
    std::span<const FiberTraceConstraintPiece> sourcePieces,
    std::span<const FiberTraceConstraintPiece> targetPieces,
    std::size_t& missingOwners, bool replicateOverlap)
{
    std::map<std::size_t,std::vector<std::size_t>> byTrace;
    for(std::size_t i=0;i<targetPieces.size();++i)byTrace[targetPieces[i].traceIndex].push_back(i);
    for(auto& [trace,ids]:byTrace) {
        std::stable_sort(ids.begin(),ids.end(),[&](auto a,auto b) {
            return targetPieces[a].beginArcBaseVoxels<targetPieces[b].beginArcBaseVoxels;
        });
        for(std::size_t i=1;i<ids.size();++i)
            if(targetPieces[ids[i]].endArcBaseVoxels<targetPieces[ids[i-1]].endArcBaseVoxels)
                throw std::invalid_argument("Nested target intervals are not ordered fiber pieces");
    }
    const auto owner=[&](std::size_t source,double arc)->std::optional<std::size_t> {
        if(source>=sourcePieces.size())throw std::out_of_range("Certified event source piece");
        const auto found=byTrace.find(sourcePieces[source].traceIndex);
        if(found==byTrace.end())return std::nullopt;
        const auto& ids=found->second;
        auto it=std::upper_bound(ids.begin(),ids.end(),arc,[&](double x,std::size_t id) {
            return x<targetPieces[id].beginArcBaseVoxels;
        });
        if(it==ids.begin())return std::nullopt;
        const auto id=*std::prev(it);
        if(arc>targetPieces[id].endArcBaseVoxels)return std::nullopt;
        return id;
    };
    missingOwners=0;
    std::vector<FiberTraceConstraint> result;
    result.reserve(events.size());
    for(auto c:events) {
        if(c.hardContinuity)throw std::invalid_argument("Cannot remap a continuation as a certified event");
        const auto a=owner(c.pieceA,c.arcABaseVoxels),b=owner(c.pieceB,c.arcBBaseVoxels);
        if(!a||!b){++missingOwners;continue;}
        c.pieceA=*a; c.pieceB=*b;
        if(!replicateOverlap)result.push_back(std::move(c));
        else {
            std::vector<std::size_t> as,bs;
            for(auto id:byTrace.at(targetPieces[*a].traceIndex))
                if(targetPieces[id].beginArcBaseVoxels<=c.arcABaseVoxels &&
                   targetPieces[id].endArcBaseVoxels>=c.arcABaseVoxels)as.push_back(id);
            for(auto id:byTrace.at(targetPieces[*b].traceIndex))
                if(targetPieces[id].beginArcBaseVoxels<=c.arcBBaseVoxels &&
                   targetPieces[id].endArcBaseVoxels>=c.arcBBaseVoxels)bs.push_back(id);
            c.evidenceWeight/=double(as.size()*bs.size());
            for(auto aa:as)for(auto bb:bs) {c.pieceA=aa;c.pieceB=bb;result.push_back(c);}
        }
    }
    return result;
}

std::vector<double> partitionFiberTracePieceLengths(std::span<const FiberTraceConstraintPiece> pieces)
{
    std::vector<double> lengths(pieces.size(),0.);
    std::map<std::size_t,std::map<double,std::vector<std::pair<std::size_t,bool>>>> events;
    for(std::size_t i=0;i<pieces.size();++i) {
        const auto& p=pieces[i];
        if(!std::isfinite(p.beginArcBaseVoxels) || !std::isfinite(p.endArcBaseVoxels) || p.endArcBaseVoxels<p.beginArcBaseVoxels)
            throw std::invalid_argument("Invalid piece interval");
        if(p.endArcBaseVoxels==p.beginArcBaseVoxels)continue;
        events[p.traceIndex][p.beginArcBaseVoxels].push_back({i,true});
        events[p.traceIndex][p.endArcBaseVoxels].push_back({i,false});
    }
    for(const auto& [source,positions]:events) {
        std::set<std::size_t> active;
        double previous=positions.begin()->first;
        for(const auto& [arc,changes]:positions) {
            if(!active.empty())for(auto i:active)lengths[i]+=(arc-previous)/active.size();
            for(auto [i,add]:changes) {if(add)active.insert(i);else active.erase(i);}
            previous=arc;
        }
    }
    return lengths;
}

FiberTraceConstraintReport extractFiberTraceConstraints(
    const std::vector<FiberletCropTraceLine>& lines,
    const FiberTraceConstraintConfig& config,
    const FiberTraceWindingDistance& windingDistance,
    const FiberTraceWindingDistanceBatch& windingDistanceBatch,
    const FiberTraceConstraintTracePairFilter& tracePairFilter,
    const LasagnaNormalAlignmentField* alignedNormals,
    const FiberTraceConstraintProgressCallback& progress)
{
    return extractFiberTraceConstraints(lines,config,windingDistance,windingDistanceBatch,
        tracePairFilter,alignedNormals,progress,{});
}

FiberTraceConstraintReport extractFiberTraceConstraints(
    const std::vector<FiberletCropTraceLine>& lines,
    const FiberTraceConstraintConfig& config,
    const FiberTraceWindingDistance& windingDistance,
    const FiberTraceWindingDistanceBatch& windingDistanceBatch,
    const FiberTraceConstraintTracePairFilter& tracePairFilter,
    const LasagnaNormalAlignmentField* alignedNormals,
    const FiberTraceConstraintProgressCallback& progress,
    const FiberTraceConstraintStream& stream)
{
    validateConfig(config);
    if(config.pairOwnedGeometry&&!stream.geometryReady)
        throw std::invalid_argument("Pair-owned geometry requires the whole-fiber geometry handoff");
    if(stream.geometryReady && (stream.prepared || stream.batch || config.spatialWindow ||
        !config.localEvents || !config.localKeepWholeFibers || config.legacyFinePieces ||
        config.localOnePerPair || !config.localIncludeParallel || alignedNormals ||
        !config.extraPieceCutsBaseVoxels.empty()))
        throw std::invalid_argument("Geometry handoff requires unfiltered whole-fiber unsigned local events");
    if(config.spatialWindow) {
        const auto& w=*config.spatialWindow;
        if(!config.localEvents || !config.localKeepWholeFibers ||
           !(w.halo>=0.) || !std::isfinite(w.halo))
            throw std::invalid_argument("Spatial windows require whole-fiber local extraction and a finite halo");
        for(int k=0;k<3;++k)if(!std::isfinite(w.minimum[k]) || !std::isfinite(w.maximum[k]) ||
            !(w.maximum[k]>w.minimum[k]))throw std::invalid_argument("Invalid spatial core");
    }
    if((stream.prepared || stream.batch) &&
       (!stream.prepared || !stream.batch || !config.localEvents || !config.localKeepWholeFibers ||
        config.legacyFinePieces || config.localOnePerPair || !config.localIncludeParallel ||
        !config.extraPieceCutsBaseVoxels.empty() || alignedNormals))
        throw std::invalid_argument("Streaming requires unfiltered whole-fiber local events and unsigned normals");
    if(config.candidateBatchSize==0)throw std::invalid_argument("Candidate batch size must be positive");
    if(!std::isfinite(config.scoringRegionBaseVoxels)||config.scoringRegionBaseVoxels<0)
        throw std::invalid_argument("Scoring region size must be finite and nonnegative");
    FiberTraceConstraintReport report;
    report.inputTraces = lines.size();
    std::vector<std::optional<PolylineArcGeometry>> geometries(lines.size());
    std::vector<std::vector<std::size_t>> piecesByTrace(lines.size());
    const std::size_t requestedThreads = config.parallelThreads == 0
        ? std::max<std::size_t>(1, std::thread::hardware_concurrency())
        : config.parallelThreads;

    if (!config.extraPieceCutsBaseVoxels.empty() &&
        (config.extraPieceCutsBaseVoxels.size() != lines.size() || config.preserveInputLinesAsPieces))
        throw std::invalid_argument("Piece cut hints require one entry per trace and ordinary splitting");
    // Cancellation: the predicate is asked between blocks and its answer is
    // kept in one flag, so a phase stops within a block rather than running
    // to the end. OpenMP regions must not be left by an exception, so they
    // skip their remaining blocks and the throw happens after the region.
    std::atomic<bool> cancelRequested{false};
    const auto cancelled = [&]() {
        if (cancelRequested.load(std::memory_order_relaxed)) return true;
        if (config.cancelled && config.cancelled()) {
            cancelRequested.store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    };
    const auto throwIfCancelled = [&]() {
        if (cancelRequested.load(std::memory_order_relaxed)) throw FiberTraceCancelled();
    };
    const auto prepareStarted = std::chrono::steady_clock::now();
    if(progress)progress({"prepare",0,lines.size()});
    {
    std::vector<std::vector<FiberTraceConstraintPiece>> preparedPieces(lines.size());
    std::vector<std::exception_ptr> prepareFailures(lines.size());
    std::vector<unsigned char> skipped(lines.size());
    const int prepareWorkers=static_cast<int>(std::min(requestedThreads,std::max<std::size_t>(1,lines.size())));
#ifdef _OPENMP
#pragma omp parallel for schedule(guided,16) num_threads(prepareWorkers)
#endif
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(lines.size()); ++index) {
        const auto traceIndex=static_cast<std::size_t>(index);
        try {
        try {
            geometries[traceIndex] = makePolylineArcGeometry(
                lines[traceIndex].pointsBaseXYZ);
        } catch (const std::invalid_argument&) {
            skipped[traceIndex]=1;
            continue;
        }
        auto intervals = (config.preserveInputLinesAsPieces || config.localEvents) ? std::vector<std::pair<double, double>>{{0.0, geometries[traceIndex]->length()}}
                                                                 : pieceIntervals(
            geometries[traceIndex]->length(), config);
        if (!config.extraPieceCutsBaseVoxels.empty()) {
            intervals.clear();
            double begin = 0.0;
            auto cuts = config.extraPieceCutsBaseVoxels[traceIndex];
            for (double cut : cuts) {
                if (!std::isfinite(cut) || cut <= begin || cut >= geometries[traceIndex]->length())
                    throw std::invalid_argument("Piece cuts must be ordered interior arcs");
                begin = cut;
            }
            cuts.push_back(geometries[traceIndex]->length());
            begin = 0.0;
            for (double end : cuts) {
                for (const auto& interval : pieceIntervals(end - begin, config))
                    intervals.emplace_back(begin + interval.first, begin + interval.second);
                begin = end;
            }
        }
        auto& output=preparedPieces[traceIndex];
        output.reserve(intervals.size());
        for (std::size_t pieceIndex = 0; pieceIndex < intervals.size(); ++pieceIndex) {
            const auto [begin, end] = intervals[pieceIndex];
            output.push_back(makePiece(
                traceIndex,
                pieceIndex,
                *geometries[traceIndex],
                begin,
                end,
                config.localEvents ? config.localSpacingBaseVoxels : config.resampleSpacingBaseVoxels));
        }
        } catch(...) {prepareFailures[traceIndex]=std::current_exception();}
    }
    // IDs, sample order and failure precedence are independent of scheduling.
    for(const auto& failure:prepareFailures)if(failure)std::rethrow_exception(failure);
    std::size_t totalPieces=0;
    for(const auto& pieces:preparedPieces)totalPieces+=pieces.size();
    report.pieces.reserve(totalPieces);
    for(std::size_t traceIndex=0;traceIndex<lines.size();++traceIndex) {
        report.skippedDegenerateTraces+=skipped[traceIndex];
        auto& ids=piecesByTrace[traceIndex];
        ids.reserve(preparedPieces[traceIndex].size());
        for(auto& piece:preparedPieces[traceIndex]) {
            ids.push_back(report.pieces.size());
            report.resampledPoints+=piece.samplePointsBaseXYZ.size();
            report.pieces.push_back(std::move(piece));
        }
    }
    }

    appendContinuity(report, piecesByTrace, geometries);
    report.prepareSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - prepareStarted).count();
    if(progress)progress({"prepare",lines.size(),lines.size()});

    const auto searchStarted = std::chrono::steady_clock::now();
    if(progress)progress({"spatial_index",0,report.resampledPoints});
    std::vector<PairCandidate> candidates;
    std::vector<std::vector<PairCandidate>> candidateShards;
    // Local events stream: every candidate of a piece pair (A, B), A < B, comes
    // from querying A's own samples (samples are numbered piece by piece and a
    // pair is kept from its lower sample only). So a run of whole pieces is
    // queried, ordered, scored, deduplicated, refined and thinned on its own,
    // from a work queue, after the index is built; no volume-wide candidate
    // list exists. Same candidates per pair, same order, same results.
    const bool streamSearch=config.localEvents && !config.pairOwnedGeometry;
    std::vector<SampleRecord> samples;
    std::unique_ptr<PointTree> tree;
    struct SeedHit {std::size_t piece,sample,global;double distanceSquared;};
    struct alignas(64) QueryScratch {
        std::vector<RTreeValue> hits;
        std::vector<SeedHit> seeds;
        std::vector<PairCandidate> candidates;
        std::map<PiecePair,PairCandidate> best;
        std::size_t spatialHits=0;
        std::exception_ptr failure;
    };
    const double maximumDistanceSquared =
        config.maximumDistanceBaseVoxels * config.maximumDistanceBaseVoxels;
    // The candidates of one query sample (globalB > globalA), into local.
    const auto querySample=[&](std::size_t globalA,QueryScratch& local) {
        const auto& sampleA = samples[globalA];
        const auto& pieceA = report.pieces[sampleA.piece];
        if(config.crossQueryPrefix && pieceA.traceIndex>=config.crossQueryPrefix)return;
        const cv::Vec3d pointA = pieceA.samplePointsBaseXYZ[sampleA.sample];
        if(config.spatialWindow) {
            const auto& w=*config.spatialWindow;
            const cv::Vec3d h(w.halo,w.halo,w.halo);
            if(!pointInHalfOpenBox(pointA,w.minimum-h,w.maximum+h))return;
        }
        auto& hits=local.hits;
        hits.clear();
        tree->query(
            bgi::intersects(queryBox(
                pointA, config.maximumDistanceBaseVoxels)),
            std::back_inserter(hits));
        // localMinimumSeeds: per query sample and partner piece only the
        // partner samples at local distance minima along it seed.
        auto& seeds=local.seeds;
        seeds.clear();
        for (const auto& hit : hits) {
            const std::size_t globalB = hit.second;
            if (globalB <= globalA)
                continue;
            const auto& sampleB = samples[globalB];
            if (sampleA.piece == sampleB.piece)
                continue;
            const auto& pieceB = report.pieces[sampleB.piece];
            if(config.crossQueryPrefix && pieceB.traceIndex<config.crossQueryPrefix)continue;
            if (pieceA.traceIndex == pieceB.traceIndex)
                continue;
            if (tracePairFilter && !tracePairFilter(pieceA.traceIndex, pieceB.traceIndex)) {
                continue;
            }
            const cv::Vec3d pointB = pieceB.samplePointsBaseXYZ[sampleB.sample];
            const cv::Vec3d delta = pointA - pointB;
            const double distanceSquared = delta.dot(delta);
            if (!std::isfinite(distanceSquared) ||
                distanceSquared > maximumDistanceSquared + kEpsilon) {
                continue;
            }
            ++local.spatialHits;
            seeds.push_back({sampleB.piece,sampleB.sample,globalB,distanceSquared});
        }
        if (config.localMinimumSeeds) {
            std::sort(seeds.begin(),seeds.end(),[](const SeedHit& p,const SeedHit& q) {
                return std::tie(p.piece,p.sample)<std::tie(q.piece,q.sample);
            });
            std::size_t kept=0;
            for (std::size_t k=0;k<seeds.size();++k) {
                const bool hasPrevious=k>0&&seeds[k-1].piece==seeds[k].piece&&seeds[k-1].sample+1==seeds[k].sample;
                const bool hasNext=k+1<seeds.size()&&seeds[k+1].piece==seeds[k].piece&&seeds[k].sample+1==seeds[k+1].sample;
                if ((!hasPrevious||seeds[k].distanceSquared<seeds[k-1].distanceSquared) &&
                    (!hasNext||seeds[k].distanceSquared<=seeds[k+1].distanceSquared))
                    seeds[kept++]=seeds[k];
            }
            seeds.resize(kept);
        }
        for (const auto& seed : seeds) {
            const std::size_t globalB = seed.global;
            const auto& sampleB = samples[globalB];
            const double distanceSquared = seed.distanceSquared;
            PairCandidate candidate;
            if (sampleA.piece < sampleB.piece) {
                candidate.pieces = {sampleA.piece, sampleB.piece};
                candidate.sampleA = sampleA.sample;
                candidate.sampleB = sampleB.sample;
                candidate.globalSampleA = globalA;
                candidate.globalSampleB = globalB;
            } else {
                candidate.pieces = {sampleB.piece, sampleA.piece};
                candidate.sampleA = sampleB.sample;
                candidate.sampleB = sampleA.sample;
                candidate.globalSampleA = globalB;
                candidate.globalSampleB = globalA;
            }
            candidate.distance = std::sqrt(std::max(0.0, distanceSquared));
            if (config.localEvents) {
                local.candidates.push_back(candidate);
                continue;
            }
            const auto found = local.best.find(candidate.pieces);
            if (found == local.best.end())
                local.best.emplace(candidate.pieces, candidate);
            else if (betterCandidate(candidate, found->second))
                found->second = candidate;
        }
    };
    // The spatial index and query scratch of the global search are not needed by scoring.
    {
    samples.reserve(report.resampledPoints);
    std::vector<RTreeValue> values;
    values.reserve(report.resampledPoints);
    for (std::size_t pieceIndex = 0; pieceIndex < report.pieces.size(); ++pieceIndex) {
        const auto& piece = report.pieces[pieceIndex];
        for (std::size_t sampleIndex = 0;
             sampleIndex < piece.samplePointsBaseXYZ.size();
             ++sampleIndex) {
            if(config.spatialWindow) {
                const auto& w=*config.spatialWindow;
                const auto extent=w.halo+config.maximumDistanceBaseVoxels;
                const cv::Vec3d h(extent,extent,extent);
                if(!pointInHalfOpenBox(piece.samplePointsBaseXYZ[sampleIndex],w.minimum-h,w.maximum+h))continue;
            }
            const std::size_t globalIndex = samples.size();
            samples.push_back({pieceIndex, sampleIndex});
            values.emplace_back(
                point3(piece.samplePointsBaseXYZ[sampleIndex]), globalIndex);
        }
    }
    tree=std::make_unique<PointTree>(values.begin(), values.end());
    std::vector<RTreeValue>().swap(values);
    if(progress)progress({"spatial_index",report.resampledPoints,report.resampledPoints});
    // Local sample-pair keys are unique: globalB>globalA visits each pair once.
    // Use contiguous worker buffers rather than one tree allocation per pair.
    // Legacy nearest-pair reduction uses an epsilon comparator, so preserve its
    // serial visitation order. Arbitrary caller filters retain serial callbacks.
    const bool parallelFilter=!tracePairFilter||config.parallelPairFilter;
    const int queryWorkers=static_cast<int>(std::min<std::size_t>(
        config.localEvents && parallelFilter ? requestedThreads : 1,
        std::max<std::size_t>(1,samples.size())));
    std::vector<QueryScratch> scratch(streamSearch?0:queryWorkers);
    std::atomic<std::size_t> completedQueries{0},discovered{0};
    std::atomic<bool> queryFailed{false};
    if(!streamSearch && progress)progress({"search",0,samples.size()});
    constexpr std::size_t queryBlock=1024;
    const auto blocks=streamSearch?0:(samples.size()+queryBlock-1)/queryBlock;
#ifdef _OPENMP
#pragma omp parallel for schedule(guided, 1) num_threads(queryWorkers)
#endif
    for(std::ptrdiff_t block=0;block<static_cast<std::ptrdiff_t>(blocks);++block) {
#ifdef _OPENMP
        auto& local=scratch[omp_get_thread_num()];
#else
        auto& local=scratch[0];
#endif
        if(queryFailed.load(std::memory_order_relaxed))continue;
        if(cancelled())continue;
        const auto first=static_cast<std::size_t>(block)*queryBlock;
        const auto end=std::min(first+queryBlock,samples.size());
        const auto before=local.spatialHits;
        try {
        for(std::size_t globalA=first;globalA<end;++globalA)querySample(globalA,local);
        const auto count=discovered.fetch_add(local.spatialHits-before,std::memory_order_relaxed)+local.spatialHits-before;
        const auto done=completedQueries.fetch_add(end-first,std::memory_order_relaxed)+end-first;
        if(progress)progress({"search",done,samples.size(),count});
        } catch(...) {
            local.failure=std::current_exception();
            queryFailed.store(true,std::memory_order_relaxed);
        }
    }
    std::size_t count=0;
    for(const auto& local:scratch) {
        if(local.failure)std::rethrow_exception(local.failure);
        count+=local.candidates.size()+local.best.size();
        report.spatialHits+=local.spatialHits;
    }
    throwIfCancelled();
    if(!streamSearch) {
    if(progress)progress({"search",samples.size(),samples.size(),count});
    if(progress)progress({"candidate_order",0,count,count});
    if(config.pairOwnedGeometry) {
        // Fixed pair ownership, not spatial halos. Every seed for a pair goes
        // to one bucket; discovery threads scatter to disjoint prefix ranges.
        const std::size_t shardCount=std::max<std::size_t>(1,requestedThreads*8);
        const auto shardOf=[&](const PairCandidate& c) {
            uint64_t hash=uint64_t(c.pieces.a)*0x9e3779b97f4a7c15ULL ^
                          uint64_t(c.pieces.b)*0xc2b2ae3d27d4eb4fULL;
            hash^=hash>>33;return std::size_t(hash%shardCount);
        };
        std::vector<std::vector<std::size_t>> offsets(queryWorkers,std::vector<std::size_t>(shardCount));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(queryWorkers)
#endif
        for(int w=0;w<queryWorkers;++w)
            for(const auto& c:scratch[w].candidates)++offsets[w][shardOf(c)];
        std::vector<std::size_t> sizes(shardCount);
        for(std::size_t s=0;s<shardCount;++s)for(int w=0;w<queryWorkers;++w) {
            const auto n=offsets[w][s];offsets[w][s]=sizes[s];sizes[s]+=n;
        }
        candidateShards.resize(shardCount);
        std::vector<std::exception_ptr> allocationFailures(shardCount);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) num_threads(queryWorkers)
#endif
        for(std::ptrdiff_t s=0;s<std::ptrdiff_t(shardCount);++s)try {
            candidateShards[s].resize(sizes[s]);
        }catch(...){allocationFailures[s]=std::current_exception();}
        for(const auto& error:allocationFailures)if(error)std::rethrow_exception(error);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(queryWorkers)
#endif
        for(int w=0;w<queryWorkers;++w) {
            for(auto& c:scratch[w].candidates) {
                const auto s=shardOf(c);candidateShards[s][offsets[w][s]++]=std::move(c);
            }
            std::vector<PairCandidate>().swap(scratch[w].candidates);
        }
    } else {
    // Worker buffers are concatenated in worker order on all query workers.
    std::vector<std::size_t> starts(scratch.size()+1,0);
    for(std::size_t w=0;w<scratch.size();++w)starts[w+1]=starts[w]+scratch[w].candidates.size()+scratch[w].best.size();
    candidates.resize(count);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) num_threads(queryWorkers)
#endif
    for(int w=0;w<int(scratch.size());++w) {
        auto& local=scratch[w];auto out=candidates.begin()+std::ptrdiff_t(starts[w]);
        out=std::move(local.candidates.begin(),local.candidates.end(),out);
        std::vector<PairCandidate>().swap(local.candidates);
        for(const auto& [key,candidate]:local.best)*out++=candidate;
    }
    if(config.localEvents)sortLocalCandidates(candidates,requestedThreads);
    }
    if(progress)progress({"candidate_order",count,count,count});
    }
    if(!streamSearch){std::vector<SampleRecord>().swap(samples);tree.reset();}
    }
    report.measuredCandidates = candidates.size();
    for(const auto& shard:candidateShards)report.measuredCandidates+=shard.size();
    report.searchSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - searchStarted).count();

    const auto requireSampler=[&](bool any) {
        if (any && !windingDistance && !windingDistanceBatch && config.measureWindingDistances)
            throw std::invalid_argument("Fiber trace constraint winding sampler is missing");
    };
    requireSampler(!candidates.empty());
    const auto scoreStarted = std::chrono::steady_clock::now();
    const int poolWorkers = static_cast<int>(std::min<std::size_t>(
        requestedThreads,
        std::max<std::size_t>(1, streamSearch ? samples.size() : report.measuredCandidates)));
    const auto& pieces=report.pieces;
    const bool projectionProfiling=std::getenv("VC_FIBER_PROJECTION_PROFILE")!=nullptr;
    std::vector<std::unique_ptr<std::pmr::monotonic_buffer_resource>> constraintStorage;
    constraintStorage.reserve(poolWorkers);
    for(int worker=0;worker<poolWorkers;++worker)
        constraintStorage.push_back(std::make_unique<std::pmr::monotonic_buffer_resource>());
    const auto completeScore=[&](ScoredCandidate& s,bool refined){
        if(!s.constraint||refined)return;
        if(config.binaryOrientationScore){
            const bool parallel=s.constraint->parallelScore>s.constraint->perpendicularScore;
            s.constraint->parallelScore=parallel?1.:0.;
            s.constraint->perpendicularScore=parallel?0.:1.;
        }
        if(config.orthogonalProbeSpan<=0.||!alignedNormals)return;
        const auto& c=*s.constraint;
        if(c.parallelScore>=c.perpendicularScore)return;
        const auto& a=*geometries[pieces[c.pieceA].traceIndex];
        const auto& b=*geometries[pieces[c.pieceB].traceIndex];
        const double h=config.orthogonalProbeSpan;
        if(c.arcABaseVoxels<h||c.arcABaseVoxels+h>a.length()||
           c.arcBBaseVoxels<h||c.arcBBaseVoxels+h>b.length())return;
        s.legacyConnectorCount=s.parallelConnectors.size();
        for(bool moveA:{true,false})for(double offset:{-h,h})
            s.parallelConnectors.push_back(orthogonalProbeConnector(a,b,c.arcABaseVoxels+(moveA?offset:0.),c.arcBBaseVoxels+(moveA?0.:offset)));
    };
    const auto scoreGeometry=[&](std::span<const PairCandidate> candidates,
                               FiberTraceConstraintReport& report,int workers,
                               const FiberTraceConstraintProgressCallback& progress,bool refined) {
    const auto batchScoreStarted=std::chrono::steady_clock::now();
    if(progress)progress({"score",0,candidates.size(),candidates.size()});
    ScoredCandidates scored(candidates.size(),workers);
    std::vector<std::exception_ptr> failures(candidates.size());
    std::atomic<std::size_t> completedScores{0};
    std::size_t reciprocalEvaluated=0,reciprocalWindowFailures=0,reciprocalEndpointFailures=0;
    std::vector<ProjectionProfile> projectionProfiles(projectionProfiling?workers:0);
#ifdef _OPENMP
#pragma omp parallel num_threads(workers) if(workers>1) reduction(+:reciprocalEvaluated,reciprocalWindowFailures,reciprocalEndpointFailures)
#endif
    {
    std::size_t localCompleted=0;
    std::size_t geometryWorker=0;
#ifdef _OPENMP
    geometryWorker=static_cast<std::size_t>(omp_get_thread_num());
#endif
    auto& storage=*constraintStorage[geometryWorker];
#ifdef _OPENMP
#pragma omp for schedule(guided, 4096)
#endif
    for (std::ptrdiff_t index = 0;
         index < static_cast<std::ptrdiff_t>(candidates.size());
         ++index) {
        try {
            auto& s=scored[static_cast<std::size_t>(index)];
            s = scoreCandidate(
                candidates[static_cast<std::size_t>(index)],
                pieces,
                geometries,
                config,storage,projectionProfiling?&projectionProfiles[geometryWorker]:nullptr);
            reciprocalEvaluated+=s.perpendicularReciprocalEvaluated;
            reciprocalWindowFailures+=s.perpendicularReciprocalWindowFailure;
            reciprocalEndpointFailures+=s.perpendicularReciprocalEndpointFailure;
            completeScore(s,refined);
        } catch (...) {
            failures[static_cast<std::size_t>(index)] = std::current_exception();
        }
        if(cancelRequested.load(std::memory_order_relaxed))continue;
        if(progress && ++localCompleted==256) {
            const auto done=completedScores.fetch_add(localCompleted,std::memory_order_relaxed)+localCompleted;
            localCompleted=0;
            progress({"score",done,candidates.size(),candidates.size()});
            cancelled();
        }
    }
    if(progress && localCompleted) {
        const auto done=completedScores.fetch_add(localCompleted,std::memory_order_relaxed)+localCompleted;
        progress({"score",done,candidates.size(),candidates.size()});
    }
    }
    if(progress)progress({"score",candidates.size(),candidates.size(),candidates.size()});
    for (const auto& failure : failures) {
        if (failure)
            std::rethrow_exception(failure);
    }
    throwIfCancelled();
    report.localPerpendicularReciprocalEvaluated+=reciprocalEvaluated;
    report.localPerpendicularReciprocalWindowFailures+=reciprocalWindowFailures;
    report.localPerpendicularReciprocalEndpointFailures+=reciprocalEndpointFailures;
    report.orientationScoreSeconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - batchScoreStarted).count();

    if(projectionProfiling)printProjectionProfiles(projectionProfiles,refined);

    return scored;
    };
    const auto refinementCandidates=[&](std::span<const ScoredCandidate> scored,std::size_t round) {
            std::pmr::monotonic_buffer_resource groupStorage;
            std::pmr::map<PiecePair,std::pmr::vector<std::size_t>> groups{&groupStorage};
            for(std::size_t i=0;i<scored.size();++i) groups[scored[i].candidate.pieces].push_back(i);
            std::vector<PairCandidate> extra;
            for(auto& [pair,ids]:groups) {
                std::sort(ids.begin(),ids.end(),[&](auto i,auto j) {
                    return std::tie(scored[i].candidate.arcA,scored[i].candidate.arcB) <
                        std::tie(scored[j].candidate.arcA,scored[j].candidate.arcB);
                });
                const auto state=[&](const ScoredCandidate& s) {
                    // Geometry extraction is complete before the first volume
                    // read. Measured validity, winding category and normal sign
                    // cannot suppress or introduce geometric refinement work.
                    return !s.constraint ? 0 : s.constraint->parallelScore>.5 ? 1 : 2;
                };
                for(std::size_t k=1;k<ids.size();++k) {
                    const auto& a=scored[ids[k-1]]; const auto& b=scored[ids[k]];
                    double gap=std::abs(a.candidate.arcA-b.candidate.arcA);
                    if(state(a)==state(b) || gap<config.localSpacingBaseVoxels/std::pow(2.,round+1) ||
                       gap>2*config.localSpacingBaseVoxels ||
                       std::abs(a.candidate.arcB-b.candidate.arcB)>2*config.localSpacingBaseVoxels) continue;
                    auto c=a.candidate;
                    c.arcA=.5*(a.candidate.arcA+b.candidate.arcA);
                    c.arcB=.5*(a.candidate.arcB+b.candidate.arcB);
                    extra.push_back(c);
                }
            }
            return extra;
    };
    const auto appendOutcomes=[&](std::span<ScoredCandidate> scored,FiberTraceConstraintReport& report) {
    for (auto& result : scored) {
        if(config.localEvents)
            ++report.localOutcomesByRelation[localRelationName(result.initialLocalRelation)]
                [result.constraint ? "accepted" : result.failureCheck ? result.failureCheck : "unattributed"];
        if(!result.constraint && result.failureCheck)++report.localFailureChecks[result.failureCheck];
        if (result.constraint) {
            if (alignedNormals != nullptr) {
                if (result.constraint->signedWindingDelta &&
                    result.constraint->signedParallelWindingDelta) {
                    ++report.signedWindingConstraints;
                } else {
                    ++report.skippedSignedWindingConstraints;
                }
            }
            report.constraints.push_back(std::move(*result.constraint));
        } else if (result.rejection == RejectReason::Tangent)
            ++report.rejectedTangents;
        else if (result.rejection == RejectReason::Winding)
            ++report.rejectedWinding;
        else if (result.rejection == RejectReason::WindingCutoff)
            ++report.rejectedWindingCutoff;
        else if (result.rejection == RejectReason::Consistency)
            ++report.localRejectedConsistency;
    }
    };
    std::vector<FiberTraceConstraintReport> workerReports(poolWorkers);
    const auto mergeAudit=[&](const FiberTraceConstraintReport& local) {
        for(const auto& [key,value]:local.localFailureChecks)report.localFailureChecks[key]+=value;
        for(const auto& [key,values]:local.localOutcomesByRelation)
            for(const auto& [name,value]:values)report.localOutcomesByRelation[key][name]+=value;
        for(const auto& [key,value]:local.localWindingFailureOverlap)report.localWindingFailureOverlap[key]+=value;
#define MERGE(field) report.field+=local.field
        MERGE(localWindingChecksEvaluated); MERGE(localDeduplicatedCandidates);
        MERGE(localPerpendicularReciprocalEvaluated); MERGE(localPerpendicularReciprocalWindowFailures);
        MERGE(localPerpendicularReciprocalEndpointFailures); MERGE(localRejectedConsistency);
        MERGE(localRefinedCandidates); MERGE(signedWindingConstraints); MERGE(skippedSignedWindingConstraints);
        MERGE(rejectedTangents); MERGE(rejectedWinding); MERGE(rejectedWindingCutoff);
        MERGE(orientationScoreSeconds); MERGE(windingScoreSeconds);
#undef MERGE
    };
    const auto workerIndex=[] {
#ifdef _OPENMP
        return std::size_t(omp_get_thread_num());
#else
        return std::size_t{0};
#endif
    };
    const auto parallel=[&](std::size_t n,auto&& fn) {
        if(!n)return;
        std::exception_ptr failure;std::mutex mutex;std::atomic<bool> failed{false};
        // CPU reductions may contain millions of tiny independent entries.
        // Claim coarse contiguous blocks, not an OpenMP ticket per entry.
        const auto grain=std::max<std::size_t>(1,(n+std::size_t(poolWorkers)*4-1)/(std::size_t(poolWorkers)*4));
        const auto jobs=(n+grain-1)/grain;
        const auto activeWorkers=std::min<std::size_t>(poolWorkers,jobs);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) num_threads(static_cast<int>(activeWorkers)) if(activeWorkers>1)
#endif
        for(std::ptrdiff_t job=0;job<static_cast<std::ptrdiff_t>(jobs);++job)try{
            const auto begin=std::size_t(job)*grain,end=std::min(n,begin+grain);
            for(auto i=begin;i<end&&!failed.load(std::memory_order_relaxed);++i)fn(i,workerIndex());
        }catch(...){std::lock_guard lock(mutex);if(!failure)failure=std::current_exception();failed.store(true,std::memory_order_relaxed);}
        if(failure){if(stream.failed)stream.failed(failure);std::rethrow_exception(failure);}
    };
    struct ScorePointers {
        std::span<ScoredCandidate*> values;
        std::size_t size()const{return values.size();}
        ScoredCandidate& operator[](std::size_t i)const{return *values[i];}
    };
    struct GeometryPointers {
        const std::vector<ScoredCandidate*>& values;
        std::size_t size()const{return values.size();}
        FiberTraceConstraint& operator[](std::size_t i)const{return *values[i]->constraint;}
    };
    // Both schedules use exactly the same borrowed handoff and measurement
    // implementation. Storage owners remain alive until this call returns.
    const auto handoff=[&](std::vector<ScoredCandidate*>& accepted,
        const std::vector<cv::Vec3d>& positions,std::size_t retained) {
        if(progress)progress({"geometry_complete",retained,retained,retained});
        if(stream.inspectGeometry) {
            std::vector<const FiberTraceConstraint*> records;records.reserve(accepted.size());
            for(auto* value:accepted)records.push_back(value->constraint);
            stream.inspectGeometry(records);
        }
        std::vector<FiberTraceConstraintReport> measurementReports(
            std::max<std::size_t>(poolWorkers,config.parallelThreads));
        const FiberTraceConstraintStream::Measure measure=[&](std::span<const std::size_t> indices,std::size_t worker) {
            auto& audit=measurementReports.at(worker);
            std::vector<ScoredCandidate*> pointers;pointers.reserve(indices.size());
            for(auto i:indices)pointers.push_back(accepted.at(i));
            ScorePointers view{pointers};const auto start=std::chrono::steady_clock::now();
            measureCandidates(view,config,windingDistance,windingDistanceBatch,alignedNormals,1,&audit);
            audit.windingScoreSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            audit.constraints.reserve(pointers.size());
            for(auto* value:pointers)appendOutcomes(std::span<ScoredCandidate>(value,1),audit);
            std::vector<FiberTraceConstraint> result;result.swap(audit.constraints);
            audit.localRetainedCertifiedEvents+=result.size();
            return result;
        };
        stream.geometryReady(report.pieces,positions,measure);
        report.localCertifiedEvents=accepted.size();
        for(const auto& local:workerReports)mergeAudit(local);
        for(const auto& local:measurementReports) {
            report.localRetainedCertifiedEvents+=local.localRetainedCertifiedEvents;
            mergeAudit(local);
        }
        report.scoreSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-scoreStarted).count();
    };
    if(config.pairOwnedGeometry) {
        const auto begin=std::chrono::steady_clock::now();
        if(progress)progress({"pair_pipeline",0,candidateShards.size(),report.measuredCandidates});
        std::vector<std::vector<ScoredCandidate>> resolved(candidateShards.size());
        std::vector<std::size_t> retained(candidateShards.size());
        std::vector<ProjectionProfile> initialProfiles(projectionProfiling?poolWorkers:0),
            refinedProfiles(projectionProfiling?poolWorkers:0);
        parallel(candidateShards.size(),[&](std::size_t shard,std::size_t worker) {
            auto& input=candidateShards[shard];auto& values=resolved[shard];auto& audit=workerReports[worker];
            std::sort(input.begin(),input.end(),localCandidateLess);
            values.reserve(input.size()+input.size()/4);
            const auto score=[&](const PairCandidate& candidate,bool refined) {
                auto value=scoreCandidate(candidate,pieces,geometries,config,*constraintStorage[worker],
                    projectionProfiling?(refined?&refinedProfiles[worker]:&initialProfiles[worker]):nullptr);
                completeScore(value,refined);
                audit.localPerpendicularReciprocalEvaluated+=value.perpendicularReciprocalEvaluated;
                audit.localPerpendicularReciprocalWindowFailures+=value.perpendicularReciprocalWindowFailure;
                audit.localPerpendicularReciprocalEndpointFailures+=value.perpendicularReciprocalEndpointFailure;
                values.push_back(std::move(value));
            };
            const auto dedup=[&] {
                const auto count=deduplicateLocalEvents(values,audit);
                audit.localDeduplicatedCandidates+=values.size()-count;values.resize(count);
            };
            for(const auto& candidate:input)score(candidate,false);
            std::vector<PairCandidate>().swap(input);
            dedup();
            for(std::size_t round=0;round<config.localRefinementRounds;++round) {
                auto extra=refinementCandidates(values,round);
                audit.localRefinedCandidates+=extra.size();
                for(const auto& candidate:extra)score(candidate,true);
                if(!extra.empty())dedup();
            }
            thinLocalParallelEvents(values,config.localParallelSpacingBaseVoxels);
            retained[shard]=values.size();
            for(auto& value:values)if(!value.constraint)
                appendOutcomes(std::span<ScoredCandidate>(&value,1),audit);
            std::erase_if(values,[](const auto& value){return !value.constraint;});
            std::vector<ScoredCandidate*> pointers;pointers.reserve(values.size());
            for(auto& value:values)pointers.push_back(&value);
            GeometryPointers geometry{pointers};
            if(config.localNormalizeEvidence)normalizeLocalParallelEvidence(geometry,pieces,geometries,config);
        });
        if(projectionProfiling){printProjectionProfiles(initialProfiles,false);printProjectionProfiles(refinedProfiles,true);}
        if(progress)progress({"pair_pipeline",candidateShards.size(),candidateShards.size(),report.measuredCandidates});
        // Prefixes scale with buckets, not encounters. Filling the final
        // borrowed encounter directory/positions is parallel and copy-free.
        std::vector<std::size_t> offsets(resolved.size()+1);
        for(std::size_t i=0;i<resolved.size();++i)offsets[i+1]=offsets[i]+resolved[i].size();
        std::vector<ScoredCandidate*> accepted(offsets.back());
        std::vector<cv::Vec3d> positions(offsets.back());
        parallel(resolved.size(),[&](std::size_t shard,std::size_t) {
            for(std::size_t i=0;i<resolved[shard].size();++i) {
                auto& value=resolved[shard][i];accepted[offsets[shard]+i]=&value;
                positions[offsets[shard]+i]=value.constraint->pointABaseXYZ;
            }
        });
        report.orientationScoreSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        handoff(accepted,positions,std::accumulate(retained.begin(),retained.end(),std::size_t{}));
        return report;
    }
    if(stream.prepared)stream.prepared(report.pieces);
    const auto initialCandidateCount=candidates.size();
    if(progress)progress({"score_batches",0,initialCandidateCount,0});
    // Pure geometry touches no volume data. Keep its cache-friendly source
    // order; all winding and normal reads below are independently ROI-batched.
    const auto geometryScore=[&](std::span<const PairCandidate> input,bool refined) {
        if(progress)progress({"geometry_cpu",0,input.size(),0});
        try {
        auto scored=scoreGeometry(input,report,poolWorkers,{},refined);
        if(progress)progress({"geometry_cpu",input.size(),input.size(),0});
        return scored;
        }catch(...){if(stream.failed)stream.failed(std::current_exception());throw;}
    };
    using Range=std::pair<std::size_t,std::size_t>;
    std::vector<Range> pairRanges;
    const auto reductionSize=std::max<std::size_t>(4096,std::min(config.candidateBatchSize,
        (candidates.size()+poolWorkers-1)/poolWorkers));
    // Large CPU reduction blocks, not a container/job for each fiber pair.
    // Extend a boundary only to keep deduplication/refinement evidence together.
    // These blocks do no sampling; all reads above/below use spatial ROIs.
    for(std::size_t begin=0;begin<candidates.size();) {
        auto end=std::min(candidates.size(),begin+reductionSize);
        if(config.localEvents)while(end<candidates.size()&&candidates[end-1].pieces.a==candidates[end].pieces.a&&
              candidates[end-1].pieces.b==candidates[end].pieces.b)++end;
        pairRanges.emplace_back(begin,end);begin=end;
    }
    const auto deduplicate=[&](ScoredCandidates& scored,std::vector<Range>& ranges) {
        if(!config.localEvents)return;
        if(progress)progress({"cpu_deduplicate",0,scored.size(),0});
        std::vector<std::size_t> counts(ranges.size());
        parallel(ranges.size(),[&](std::size_t pair,std::size_t worker){
            const auto [begin,end]=ranges[pair];
            counts[pair]=deduplicateLocalEvents(std::span<ScoredCandidate>(scored).subspan(begin,end-begin),workerReports[worker]);
            workerReports[worker].localDeduplicatedCandidates+=end-begin-counts[pair];
        });
        std::vector<Range> next(ranges.size());std::size_t total=0;
        for(std::size_t p=0;p<ranges.size();++p){next[p]={total,total+counts[p]};total+=counts[p];}
        if(total==scored.size()){
            ranges=std::move(next);
            if(progress)progress({"cpu_deduplicate",total,total,0});
            return;
        }
        ScoredCandidates compact(total,poolWorkers);
        parallel(ranges.size(),[&](std::size_t p,std::size_t){
            for(std::size_t j=0;j<counts[p];++j)compact[next[p].first+j]=std::move(scored[ranges[p].first+j]);
        });
        scored=std::move(compact);ranges=std::move(next);
        if(progress)progress({"cpu_deduplicate",total,total,0});
    };
    const auto measureROI=[&](ScoredCandidates& values) {
        std::vector<std::size_t> accepted;
        for(std::size_t i=0;i<values.size();++i)if(values[i].constraint)accepted.push_back(i);
        // A few coarse read jobs per CPU avoid dense-region serial tails. On
        // full inputs this bound grows to the configured maximum batch size.
        const auto waves=std::size_t(poolWorkers)*4;
        const auto readBatchLimit=std::min(config.candidateBatchSize,
            std::max<std::size_t>(1,(accepted.size()+waves-1)/waves));
        const auto plan=vc::core::util::spatialBatches(accepted.size(),config.scoringRegionBaseVoxels,
            readBatchLimit,poolWorkers,[&](std::size_t i){return values[accepted[i]].constraint->pointABaseXYZ;});
        report.windingBatches+=plan.batches.size();report.windingRegions+=plan.regions;
        report.scoringBatches+=plan.batches.size();report.scoringRegions+=plan.regions;
        report.maximumBatchCandidates=std::max(report.maximumBatchCandidates,plan.maximumWeight);
        report.maximumWindingBatchCandidates=std::max(report.maximumWindingBatchCandidates,plan.maximumWeight);
        std::atomic<std::size_t> done{0};
        if(progress)progress({"winding_roi",0,accepted.size(),0});
        try {vc::core::util::parallelSpatialBatches(plan.batches.size(),poolWorkers,[&](std::size_t job,std::size_t worker,int innerWorkers){
            const auto [begin,end,weight]=plan.batches[job];std::vector<ScoredCandidate*> pointers;
            pointers.reserve(weight);
            for(auto i=begin;i<end;++i)pointers.push_back(&values[accepted[plan.order[i]]]);
            ScorePointers view{pointers};const auto started=std::chrono::steady_clock::now();
            measureCandidates(view,config,windingDistance,windingDistanceBatch,alignedNormals,innerWorkers,&workerReports[worker]);
            workerReports[worker].windingScoreSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
            const auto completed=done.fetch_add(weight)+weight;
            if(progress)progress({"winding_roi",completed,accepted.size(),completed});
        });}catch(...){if(stream.failed)stream.failed(std::current_exception());throw;}
    };
    // Waves of consecutive pair ranges: dedup and refinement read only their own
    // range, so scoring the ranges a wave at a time gives the same survivors in
    // the same order. Only the accepted scores outlive their wave (copied into
    // retained arenas); the wave's scores and scoring arenas are released, so
    // memory follows one wave, not every candidate of the volume.
    std::vector<std::unique_ptr<std::pmr::monotonic_buffer_resource>> retainedStorage;
    retainedStorage.reserve(poolWorkers);
    for(int worker=0;worker<poolWorkers;++worker)
        retainedStorage.push_back(std::make_unique<std::pmr::monotonic_buffer_resource>());
    std::vector<ScoredCandidates> kept;std::size_t retainedTotal=0;
    if(streamSearch) {
        // Tasks: runs of whole pieces, about streamTaskSamples query samples each.
        constexpr std::size_t streamTaskSamples=1024;
        std::vector<std::size_t> firstSample(report.pieces.size()+1,0);
        for(const auto& sample:samples)++firstSample[sample.piece+1];
        for(std::size_t piece=0;piece<report.pieces.size();++piece)firstSample[piece+1]+=firstSample[piece];
        std::vector<Range> tasks;
        for(std::size_t begin=0;begin<report.pieces.size();) {
            auto end=begin+1;
            while(end<report.pieces.size()&&firstSample[end]-firstSample[begin]<streamTaskSamples)++end;
            tasks.emplace_back(begin,end);begin=end;
        }
        kept.resize(tasks.size());
        const bool parallelFilter=!tracePairFilter||config.parallelPairFilter;
        const int workers=parallelFilter?poolWorkers:1; // an arbitrary filter keeps its serial callbacks
        std::vector<QueryScratch> streamScratch(workers);
        std::vector<std::size_t> taskRetained(tasks.size()),taskCandidates(tasks.size());
        std::atomic<std::size_t> doneSamples{0},doneCandidates{0},doneRetained{0};
        std::exception_ptr failure;std::mutex failureMutex;std::atomic<bool> failed{false};
        if(progress)progress({"stream",0,samples.size(),0});
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1) num_threads(workers) if(workers>1)
#endif
        for(std::ptrdiff_t task=0;task<static_cast<std::ptrdiff_t>(tasks.size());++task) {
            if(failed.load(std::memory_order_relaxed)||cancelled())continue;
            try {
                const auto worker=workerIndex();
                auto& local=streamScratch[worker];auto& audit=workerReports[worker];
                const auto [firstPiece,endPiece]=tasks[std::size_t(task)];
                local.candidates.clear();
                for(auto g=firstSample[firstPiece];g<firstSample[endPiece];++g)querySample(g,local);
                auto& input=local.candidates;
                std::sort(input.begin(),input.end(),localCandidateLess);
                std::pmr::monotonic_buffer_resource arena;
                std::vector<ScoredCandidate> values;values.reserve(input.size()+input.size()/4);
                const auto score=[&](const PairCandidate& candidate,bool refined) {
                    auto value=scoreCandidate(candidate,pieces,geometries,config,arena);
                    completeScore(value,refined);
                    audit.localPerpendicularReciprocalEvaluated+=value.perpendicularReciprocalEvaluated;
                    audit.localPerpendicularReciprocalWindowFailures+=value.perpendicularReciprocalWindowFailure;
                    audit.localPerpendicularReciprocalEndpointFailures+=value.perpendicularReciprocalEndpointFailure;
                    values.push_back(std::move(value));
                };
                const auto dedup=[&] {
                    const auto count=deduplicateLocalEvents(values,audit);
                    audit.localDeduplicatedCandidates+=values.size()-count;values.resize(count);
                };
                for(const auto& candidate:input)score(candidate,false);
                dedup();
                for(std::size_t round=0;round<config.localRefinementRounds;++round) {
                    auto extra=refinementCandidates(values,round);
                    audit.localRefinedCandidates+=extra.size();
                    for(const auto& candidate:extra)score(candidate,true);
                    if(!extra.empty())dedup();
                }
                thinLocalParallelEvents(values,config.localParallelSpacingBaseVoxels);
                std::size_t accepted=0;
                for(auto& value:values) {
                    if(value.constraint)++accepted;
                    else appendOutcomes(std::span<ScoredCandidate>(&value,1),audit);
                }
                ScoredCandidates block(accepted,1);std::size_t at=0;
                for(const auto& value:values)if(value.constraint)block.data()[at++]=retainScore(value,*retainedStorage[worker]);
                kept[std::size_t(task)]=std::move(block);
                taskRetained[std::size_t(task)]=values.size();taskCandidates[std::size_t(task)]=input.size();
                const auto samplesDone=doneSamples.fetch_add(firstSample[endPiece]-firstSample[firstPiece])+firstSample[endPiece]-firstSample[firstPiece];
                const auto candidatesDone=doneCandidates.fetch_add(input.size())+input.size();
                const auto retainedDone=doneRetained.fetch_add(accepted)+accepted;
                if(progress)progress({"stream",samplesDone,samples.size(),candidatesDone});
                (void)retainedDone;
            } catch(...) {
                std::lock_guard lock(failureMutex);if(!failure)failure=std::current_exception();
                failed.store(true,std::memory_order_relaxed);
            }
        }
        if(failure){if(stream.failed)stream.failed(failure);std::rethrow_exception(failure);}
        throwIfCancelled();
        for(const auto& local:streamScratch)report.spatialHits+=local.spatialHits;
        report.measuredCandidates=std::accumulate(taskCandidates.begin(),taskCandidates.end(),std::size_t{0});
        retainedTotal=std::accumulate(taskRetained.begin(),taskRetained.end(),std::size_t{0});
        std::vector<SampleRecord>().swap(samples);tree.reset();
        if(progress)progress({"stream",doneSamples.load(),doneSamples.load(),report.measuredCandidates});
        requireSampler(doneRetained.load()>0);
    }
    const std::size_t rangesPerWave=std::size_t(poolWorkers)*8;
    for(std::size_t first=0;first<pairRanges.size();first+=rangesPerWave) {
        const auto last=std::min(pairRanges.size(),first+rangesPerWave);
        const auto base=pairRanges[first].first;
        std::vector<Range> ranges;ranges.reserve(last-first);
        for(auto k=first;k<last;++k)ranges.emplace_back(pairRanges[k].first-base,pairRanges[k].second-base);
        {
        auto scored=geometryScore(std::span<const PairCandidate>(candidates).subspan(base,pairRanges[last-1].second-base),false);
        deduplicate(scored,ranges);
        if(config.localEvents)for(std::size_t round=0;round<config.localRefinementRounds;++round) {
            std::vector<std::vector<PairCandidate>> byPair(ranges.size());
            parallel(ranges.size(),[&](std::size_t p,std::size_t){
                const auto [begin,end]=ranges[p];
                byPair[p]=refinementCandidates(std::span<const ScoredCandidate>(scored).subspan(begin,end-begin),round);
            });
            std::vector<Range> extraRanges(ranges.size());std::size_t total=0;
            for(std::size_t p=0;p<ranges.size();++p){extraRanges[p]={total,total+byPair[p].size()};total+=byPair[p].size();}
            // A later round lowers the minimum gap. No candidates at this scale
            // does not imply that the finer scales are empty; stopping here would
            // make refinement depend on unrelated candidates in the same batch.
            if(!total)continue;
            std::vector<PairCandidate> extra(total);
            parallel(ranges.size(),[&](std::size_t p,std::size_t){
                std::move(byPair[p].begin(),byPair[p].end(),extra.begin()+extraRanges[p].first);
                std::vector<PairCandidate>().swap(byPair[p]);
            });
            byPair.clear();byPair.shrink_to_fit();
            auto refined=geometryScore(extra,true);report.localRefinedCandidates+=refined.size();
            std::vector<Range> next(ranges.size());std::size_t combined=0;
            for(std::size_t p=0;p<ranges.size();++p){
                const auto count=ranges[p].second-ranges[p].first+extraRanges[p].second-extraRanges[p].first;
                next[p]={combined,combined+count};combined+=count;
            }
            ScoredCandidates merged(combined,poolWorkers);
            parallel(ranges.size(),[&](std::size_t p,std::size_t){
                const auto [begin,end]=ranges[p];const auto at=next[p].first;
                for(auto i=begin;i<end;++i)merged[at+i-begin]=std::move(scored[i]);
                const auto [first,last]=extraRanges[p];
                for(auto i=first;i<last;++i)merged[at+end-begin+i-first]=std::move(refined[i]);
            });
            scored=std::move(merged);ranges=std::move(next);deduplicate(scored,ranges);
        }
        if(config.localEvents)parallel(ranges.size(),[&](std::size_t p,std::size_t){
            const auto [begin,end]=ranges[p];
            thinLocalParallelEvents(std::span<ScoredCandidate>(scored).subspan(begin,end-begin),config.localParallelSpacingBaseVoxels);
        });
        retainedTotal+=scored.size();
        // Rejected scores are counted now; accepted ones move to the retained arenas.
        std::vector<std::size_t> offsets(ranges.size()+1,0);
        parallel(ranges.size(),[&](std::size_t p,std::size_t worker){
            for(auto i=ranges[p].first;i<ranges[p].second;++i) {
                if(scored[i].constraint)++offsets[p+1];
                else appendOutcomes(std::span<ScoredCandidate>(&scored[i],1),workerReports[worker]);
            }
        });
        for(std::size_t p=0;p<ranges.size();++p)offsets[p+1]+=offsets[p];
        ScoredCandidates block(offsets.back(),poolWorkers);
        parallel(ranges.size(),[&](std::size_t p,std::size_t worker){
            auto at=offsets[p];
            for(auto i=ranges[p].first;i<ranges[p].second;++i)
                if(scored[i].constraint)block[at++]=retainScore(scored[i],*retainedStorage[worker]);
        });
        kept.push_back(std::move(block));
        }
        for(auto& storage:constraintStorage)storage=std::make_unique<std::pmr::monotonic_buffer_resource>();
        if(progress)progress({"geometry_waves",last,pairRanges.size(),retainedTotal});
    }
    std::vector<PairCandidate>().swap(candidates);
    ScoredCandidates scored;
    {
        std::vector<std::size_t> offsets(kept.size()+1,0);
        for(std::size_t b=0;b<kept.size();++b)offsets[b+1]=offsets[b]+kept[b].size();
        if(kept.size()==1)scored=std::move(kept.front());
        else {
            scored=ScoredCandidates(offsets.back(),poolWorkers);
            parallel(kept.size(),[&](std::size_t b,std::size_t){
                for(std::size_t i=0;i<kept[b].size();++i)scored[offsets[b]+i]=std::move(kept[b][i]);
            });
        }
        kept.clear();
    }
    if(progress&&!stream.geometryReady)progress({"geometry_complete",retainedTotal,retainedTotal,retainedTotal});
    if(stream.geometryReady) {
        // Geometry has completed globally, exactly once. Keep connector storage
        // alive while the application drives independent sampling/import jobs.
        std::vector<ScoredCandidate*> accepted;
        std::vector<cv::Vec3d> positions;
        for(auto& value:scored)if(value.constraint) {
            accepted.push_back(&value);positions.push_back(value.constraint->pointABaseXYZ);
        }
        GeometryPointers geometry{accepted};
        if(config.localNormalizeEvidence)normalizeLocalParallelEvidence(geometry,pieces,geometries,config);
        handoff(accepted,positions,retainedTotal);
        return report;
    }
    // Stage 2: measure every retained geometrically valid encounter once.
    // Only now can missing prediction data or winding checks discard it.
    measureROI(scored);
    if(progress)progress({"measurements_complete",scored.size(),scored.size(),scored.size()});
    const auto blocks=(scored.size()+config.candidateBatchSize-1)/config.candidateBatchSize;
    std::vector<std::vector<FiberTraceConstraint>> outcomes(blocks);
    parallel(blocks,[&](std::size_t block,std::size_t worker){
        const auto begin=block*config.candidateBatchSize,end=std::min(scored.size(),begin+config.candidateBatchSize);
        auto& local=workerReports[worker];
        appendOutcomes(std::span<ScoredCandidate>(scored).subspan(begin,end-begin),local);
        outcomes[block].swap(local.constraints);
    });
    scored=ScoredCandidates{};
    std::size_t eventCount=report.constraints.size();for(const auto& block:outcomes)eventCount+=block.size();
    report.constraints.reserve(eventCount);
    for(auto& block:outcomes){
        report.constraints.insert(report.constraints.end(),std::make_move_iterator(block.begin()),std::make_move_iterator(block.end()));
        std::vector<FiberTraceConstraint>().swap(block);
    }
    if(progress)progress({"score_batches",initialCandidateCount,initialCandidateCount,report.constraints.size()});
    for(const auto& local:workerReports)mergeAudit(local);
    if(progress)progress({"finalize",0,report.constraints.size(),report.constraints.size()});
    if(config.localEvents || config.legacyFinePieces) {
        auto splitConfig=config;
        if(config.legacyFinePieces) {
            std::erase_if(report.constraints,[](const auto& c){return c.hardContinuity;});
            report.hardConstraints=0;
            splitConfig.localNormalizeEvidence=false;
        }
        splitLocalEvents(report,geometries,splitConfig);
        report.signedWindingConstraints=report.skippedSignedWindingConstraints=0;
        if(alignedNormals != nullptr) {
            for(const auto& c:report.constraints) {
                if(c.hardContinuity)continue; // Counted by the shared finalization below.
                if(c.signedWindingDelta && c.signedParallelWindingDelta)
                    ++report.signedWindingConstraints;
                else ++report.skippedSignedWindingConstraints;
            }
        }
    }
    const auto constraintOrder=[&](const auto& left, const auto& right) {
            if(!config.localEvents && !config.legacyFinePieces)
                return std::tie(left.pieceA,left.pieceB,left.hardContinuity) <
                    std::tie(right.pieceA,right.pieceB,right.hardContinuity);
            return std::tie(left.pieceA, left.pieceB, left.hardContinuity,left.arcABaseVoxels,left.arcBBaseVoxels) <
                std::tie(right.pieceA, right.pieceB, right.hardContinuity,right.arcABaseVoxels,right.arcBBaseVoxels);
        };
    if(config.legacyFinePieces)
        std::stable_sort(report.constraints.begin(),report.constraints.end(),constraintOrder);
    else
        std::sort(report.constraints.begin(),report.constraints.end(),constraintOrder);
    if(config.spatialWindow) {
        const auto& w=*config.spatialWindow;
        std::erase_if(report.constraints,[&](const auto& c) {
            return !pointInHalfOpenBox(c.pointABaseXYZ,w.minimum,w.maximum);
        });
    }
    report.scoreSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - scoreStarted).count();
    if(progress)progress({"finalize",report.constraints.size(),report.constraints.size(),report.constraints.size()});
    if (alignedNormals != nullptr) {
        for (auto& constraint : report.constraints) {
            if (!constraint.hardContinuity)
                continue;
            constraint.signedWindingDelta = 0.0;
            constraint.signedParallelWindingDelta = 0.0;
            ++report.signedWindingConstraints;
        }
    }
    if(stream.batch) {
        const auto count=(report.constraints.size()+config.candidateBatchSize-1)/config.candidateBatchSize;
        parallel(count,[&](std::size_t job,std::size_t worker){
            const auto begin=job*config.candidateBatchSize,end=std::min(report.constraints.size(),begin+config.candidateBatchSize);
            stream.batch(worker,job,std::span<const FiberTraceConstraint>(report.constraints).subspan(begin,end-begin));
        });
    }
    return report;
}

double dominantFiberTraceConstraintWindingDistance(
    const FiberTraceConstraint& constraint) noexcept
{
    return constraint.parallelScore > constraint.perpendicularScore
        ? constraint.parallelWindingDistance
        : constraint.windingDistance;
}

std::vector<FiberTraceOrderedCrossSourceConstraint>
orderMeasuredCrossSourceFiberTraceConstraints(
    const FiberTraceConstraintReport& report,
    const std::vector<std::size_t>& sourceIdsByTrace)
{
    if (sourceIdsByTrace.size() != report.inputTraces) {
        throw std::invalid_argument(
            "Fiber trace constraint source IDs do not match input traces");
    }
    std::vector<FiberTraceOrderedCrossSourceConstraint> ordered;
    ordered.reserve(report.constraints.size());
    for (std::size_t index = 0; index < report.constraints.size(); ++index) {
        const auto& constraint = report.constraints[index];
        if (constraint.hardContinuity)
            continue;
        if (constraint.pieceA >= report.pieces.size() ||
            constraint.pieceB >= report.pieces.size()) {
            throw std::invalid_argument(
                "Fiber trace constraint references an invalid piece");
        }
        const std::size_t traceA = report.pieces[constraint.pieceA].traceIndex;
        const std::size_t traceB = report.pieces[constraint.pieceB].traceIndex;
        if (traceA >= sourceIdsByTrace.size() ||
            traceB >= sourceIdsByTrace.size()) {
            throw std::invalid_argument(
                "Fiber trace constraint piece references an invalid trace");
        }
        const std::size_t sourceA = sourceIdsByTrace[traceA];
        const std::size_t sourceB = sourceIdsByTrace[traceB];
        if (sourceA != sourceB) {
            ordered.push_back({
                index,
                std::min(sourceA, sourceB),
                std::max(sourceA, sourceB),
                constraint.perpendicularScore >= constraint.parallelScore,
            });
        }
    }
    return ordered;
}

void orientFiberTraceConstraintWindings(
    FiberTraceConstraintReport& report,
    const LasagnaNormalAlignmentField& alignedNormals)
{
    report.signedWindingConstraints = 0;
    report.skippedSignedWindingConstraints = 0;
    for (auto& constraint : report.constraints) {
        constraint.signedWindingDelta.reset();
        constraint.signedParallelWindingDelta.reset();
        constraint.perpendicularNormalAlignment.reset();
        constraint.parallelNormalAlignment.reset();
        constraint.windingNormalComponent.reset();
        if (constraint.hardContinuity) {
            constraint.signedWindingDelta = 0.0;
            constraint.signedParallelWindingDelta = 0.0;
            constraint.perpendicularNormalAlignment = 1.0;
            constraint.parallelNormalAlignment = 1.0;
            ++report.signedWindingConstraints;
            continue;
        }
        if (!(constraint.perpendicularScore > 0.0) &&
            !(constraint.parallelScore > 0.0))
            continue;
        const cv::Vec3d connector =
            constraint.pointBBaseXYZ - constraint.pointABaseXYZ;
        const double connectorLength = cv::norm(connector);
        if (!(connectorLength > kEpsilon) || !std::isfinite(connectorLength)) {
            ++report.skippedSignedWindingConstraints;
            continue;
        }
        const cv::Vec3d midpoint =
            0.5 * (constraint.pointABaseXYZ + constraint.pointBBaseXYZ);
        const auto atA = alignedNormals.nearest(constraint.pointABaseXYZ);
        const auto atMidpoint = alignedNormals.nearest(midpoint);
        const auto atB = alignedNormals.nearest(constraint.pointBBaseXYZ);
        if (!atA || !atMidpoint || !atB ||
            atA->component != atMidpoint->component ||
            atB->component != atMidpoint->component) {
            ++report.skippedSignedWindingConstraints;
            continue;
        }
        const double signedAlignment =
            (connector / connectorLength).dot(cv::Vec3d{
                atMidpoint->normal[0],
                atMidpoint->normal[1],
                atMidpoint->normal[2],
            });
        if (!std::isfinite(signedAlignment) ||
            std::abs(signedAlignment) <= kEpsilon) {
            ++report.skippedSignedWindingConstraints;
            continue;
        }
        constraint.signedWindingDelta = std::copysign(
            constraint.windingDistance, signedAlignment);
        constraint.perpendicularNormalAlignment =
            std::clamp(std::abs(signedAlignment), 0.0, 1.0);
        constraint.signedParallelWindingDelta = std::copysign(
            constraint.parallelWindingDistance, signedAlignment);
        constraint.windingNormalComponent = atMidpoint->component;
        ++report.signedWindingConstraints;
    }
}

std::vector<FiberletCropTraceLine> makeFiberTraceConstraintPieceLines(
    const std::vector<FiberletCropTraceLine>& sourceLines,
    const FiberTraceConstraintReport& constraints)
{
    if (constraints.inputTraces != sourceLines.size()) {
        throw std::invalid_argument(
            "Constraint piece source count does not match input traces");
    }
    std::vector<PolylineArcGeometry> geometries;
    geometries.reserve(sourceLines.size());
    for (const auto& line : sourceLines)
        geometries.push_back(makePolylineArcGeometry(line.pointsBaseXYZ));

    std::vector<FiberletCropTraceLine> result;
    result.reserve(constraints.pieces.size());
    for (const auto& piece : constraints.pieces) {
        if (piece.traceIndex >= geometries.size() ||
            !std::isfinite(piece.beginArcBaseVoxels) ||
            !std::isfinite(piece.endArcBaseVoxels) ||
            !(piece.endArcBaseVoxels > piece.beginArcBaseVoxels) ||
            piece.beginArcBaseVoxels < -kEpsilon ||
            piece.endArcBaseVoxels >
                geometries[piece.traceIndex].length() + kEpsilon) {
            throw std::invalid_argument(
                "Constraint piece has invalid source geometry interval");
        }
        FiberletCropTraceLine line;
        line.pointsBaseXYZ = slicePolylineArc(
            geometries[piece.traceIndex],
            piece.beginArcBaseVoxels,
            piece.endArcBaseVoxels);
        result.push_back(std::move(line));
    }
    return result;
}

FiberTraceConstraintSubsetResult selectFiberTraceReferenceNeighborhood(
    const FiberTraceConstraintReport& report, std::size_t referencePieces,
    std::optional<double> maximumWindings, double measurementScale)
{
    if (referencePieces > report.pieces.size() || !std::isfinite(measurementScale) ||
        measurementScale <= 0.0 || (maximumWindings &&
        (!std::isfinite(*maximumWindings) || *maximumWindings < 0.0)))
        throw std::invalid_argument("Invalid reference neighborhood cutoff or scale");
    std::vector<unsigned char> referenceTrace(report.inputTraces, 0);
    std::vector<unsigned char> keepTrace(report.inputTraces, maximumWindings ? 0 : 1);
    for (std::size_t p = 0; p < report.pieces.size(); ++p) {
        const auto trace = report.pieces[p].traceIndex;
        if (trace >= report.inputTraces)
            throw std::invalid_argument("Reference neighborhood has an invalid source trace");
        if (p < referencePieces) referenceTrace[trace] = keepTrace[trace] = 1;
    }
    for (std::size_t p = referencePieces; p < report.pieces.size(); ++p)
        if (referenceTrace[report.pieces[p].traceIndex])
            throw std::invalid_argument("Reference and ordinary pieces share a source trace");
    for (const auto& c : report.constraints) {
        if (c.pieceA >= report.pieces.size() || c.pieceB >= report.pieces.size())
            throw std::invalid_argument("Reference neighborhood has an invalid constraint");
        if (!maximumWindings || c.hardContinuity ||
            (c.pieceA < referencePieces) == (c.pieceB < referencePieces) ||
            !(c.perpendicularScore > 0.0) || c.perpendicularScore < c.parallelScore ||
            !c.signedWindingDelta || !std::isfinite(*c.signedWindingDelta) ||
            std::abs(*c.signedWindingDelta) * measurementScale > *maximumWindings)
            continue;
        const auto ordinary = c.pieceA < referencePieces ? c.pieceB : c.pieceA;
        keepTrace[report.pieces[ordinary].traceIndex] = 1;
    }
    std::vector<std::size_t> retained;
    for (std::size_t p = 0; p < report.pieces.size(); ++p)
        if (keepTrace[report.pieces[p].traceIndex]) retained.push_back(p);
    return subsetFiberTraceConstraintReport(report, retained);
}

FiberTraceConstraintSubsetResult subsetFiberTraceConstraintReport(const FiberTraceConstraintReport& constraints, std::span<const std::size_t> retainedPieceIndices)
{
    const std::size_t missing = std::numeric_limits<std::size_t>::max();
    FiberTraceConstraintSubsetResult result;
    result.retainedPieceIndices.assign(retainedPieceIndices.begin(), retainedPieceIndices.end());

    std::vector<std::size_t> oldPieceToNew(constraints.pieces.size(), missing);
    std::vector<std::vector<std::size_t>> retainedPiecesByTrace(constraints.inputTraces);
    std::size_t previous = 0;
    bool first = true;
    for (std::size_t newPiece = 0; newPiece < retainedPieceIndices.size(); ++newPiece) {
        const std::size_t oldPiece = retainedPieceIndices[newPiece];
        if (oldPiece >= constraints.pieces.size() || (!first && oldPiece <= previous)) {
            throw std::invalid_argument("Constraint subset piece indices must be sorted and unique");
        }
        first = false;
        previous = oldPiece;
        const std::size_t oldTrace = constraints.pieces[oldPiece].traceIndex;
        if (oldTrace >= constraints.inputTraces) {
            throw std::invalid_argument("Constraint subset piece references an invalid trace");
        }
        oldPieceToNew[oldPiece] = newPiece;
        retainedPiecesByTrace[oldTrace].push_back(oldPiece);
    }

    std::vector<std::size_t> newTraceByOldPiece(constraints.pieces.size(), missing);
    std::vector<std::size_t> newPieceIndexByOldPiece(constraints.pieces.size(), missing);
    for (std::size_t oldTrace = 0; oldTrace < constraints.inputTraces; ++oldTrace) {
        auto& pieces = retainedPiecesByTrace[oldTrace];
        std::sort(pieces.begin(), pieces.end(), [&](std::size_t a, std::size_t b) {
            return constraints.pieces[a].pieceIndex < constraints.pieces[b].pieceIndex;
        });
        std::size_t previousPieceIndex = missing;
        std::size_t localPieceIndex = 0;
        std::size_t newTrace = missing;
        for (const std::size_t oldPiece : pieces) {
            const std::size_t oldPieceIndex = constraints.pieces[oldPiece].pieceIndex;
            if (previousPieceIndex == missing || oldPieceIndex != previousPieceIndex + 1) {
                newTrace = result.retainedTraceIndices.size();
                result.retainedTraceIndices.push_back(oldTrace);
                localPieceIndex = 0;
            }
            newTraceByOldPiece[oldPiece] = newTrace;
            newPieceIndexByOldPiece[oldPiece] = localPieceIndex++;
            previousPieceIndex = oldPieceIndex;
        }
    }

    result.report = constraints;
    result.report.inputTraces = result.retainedTraceIndices.size();
    result.report.pieces.clear();
    result.report.constraints.clear();
    result.report.hardConstraints = 0;
    result.report.signedWindingConstraints = 0;
    result.report.skippedSignedWindingConstraints = 0;
    result.report.pieces.reserve(retainedPieceIndices.size());
    for (const std::size_t oldPiece : retainedPieceIndices) {
        auto piece = constraints.pieces[oldPiece];
        piece.traceIndex = newTraceByOldPiece.at(oldPiece);
        piece.pieceIndex = newPieceIndexByOldPiece.at(oldPiece);
        result.report.pieces.push_back(std::move(piece));
    }

    result.report.constraints.reserve(constraints.constraints.size());
    for (std::size_t originalIndex = 0;
         originalIndex < constraints.constraints.size(); ++originalIndex) {
        const auto& original = constraints.constraints[originalIndex];
        if (original.pieceA >= constraints.pieces.size() || original.pieceB >= constraints.pieces.size() || original.pieceA == original.pieceB) {
            throw std::invalid_argument("Constraint subset link references an invalid piece pair");
        }
        const std::size_t newA = oldPieceToNew[original.pieceA];
        const std::size_t newB = oldPieceToNew[original.pieceB];
        if (newA == missing || newB == missing)
            continue;
        auto constraint = original;
        constraint.pieceA = newA;
        constraint.pieceB = newB;
        result.report.hardConstraints += constraint.hardContinuity ? 1 : 0;
        if (constraint.signedWindingDelta) {
            ++result.report.signedWindingConstraints;
        } else if (!constraint.hardContinuity && constraint.perpendicularScore > 0.0) {
            ++result.report.skippedSignedWindingConstraints;
        }
        result.report.constraints.push_back(std::move(constraint));
        result.retainedConstraintIndices.push_back(originalIndex);
    }
    return result;
}

FiberTraceConstraintPruningResult pruneFiberTraceConstraintsByStrength(
    const FiberTraceConstraintReport& constraints,
    double maximumDistanceBaseVoxels,
    std::size_t maximumConstraintsPerTrace)
{
    if (!std::isfinite(maximumDistanceBaseVoxels) ||
        !(maximumDistanceBaseVoxels > 0.0)) {
        throw std::invalid_argument(
            "Constraint pruning maximum distance must be finite and positive");
    }
    if (maximumConstraintsPerTrace == 0) {
        throw std::invalid_argument(
            "Constraint pruning limit must be positive");
    }

    struct RankedConstraint {
        std::size_t index = 0;
        std::size_t pieceA = 0;
        std::size_t pieceB = 0;
        std::size_t traceA = 0;
        std::size_t traceB = 0;
        double strength = 0.0;
        double distance = 0.0;
    };

    if (constraints.inputTraces == 0 && !constraints.pieces.empty()) {
        throw std::invalid_argument(
            "Constraint pruning report has pieces but no input traces");
    }
    std::vector<bool> validTrace(constraints.inputTraces, false);
    for (const auto& piece : constraints.pieces) {
        if (piece.traceIndex >= constraints.inputTraces) {
            throw std::invalid_argument(
                "Constraint pruning piece references an invalid trace");
        }
        validTrace[piece.traceIndex] = true;
    }

    std::vector<RankedConstraint> ranked;
    ranked.reserve(constraints.constraints.size());
    std::vector<std::size_t> hardIndices;
    hardIndices.reserve(constraints.hardConstraints);
    std::map<PiecePair, std::size_t> uniquePairs;
    for (std::size_t index = 0; index < constraints.constraints.size(); ++index) {
        const auto& constraint = constraints.constraints[index];
        if (constraint.pieceA >= constraints.pieces.size() ||
            constraint.pieceB >= constraints.pieces.size() ||
            constraint.pieceA == constraint.pieceB) {
            throw std::invalid_argument(
                "Constraint pruning link references an invalid piece pair");
        }
        const PiecePair pair{
            std::min(constraint.pieceA, constraint.pieceB),
            std::max(constraint.pieceA, constraint.pieceB)};
        if (!uniquePairs.emplace(pair, index).second) {
            throw std::invalid_argument(
                "Constraint pruning report contains a duplicate piece pair");
        }
        const std::size_t traceA =
            constraints.pieces[constraint.pieceA].traceIndex;
        const std::size_t traceB =
            constraints.pieces[constraint.pieceB].traceIndex;
        if (constraint.hardContinuity) {
            if (traceA != traceB) {
                throw std::invalid_argument(
                    "Constraint pruning hard link crosses source traces");
            }
            hardIndices.push_back(index);
            continue;
        }
        if (traceA == traceB) {
            throw std::invalid_argument(
                "Constraint pruning soft link stays within one source trace");
        }
        if (!std::isfinite(constraint.closestDistanceBaseVoxels) ||
            constraint.closestDistanceBaseVoxels < 0.0 ||
            constraint.closestDistanceBaseVoxels >
                maximumDistanceBaseVoxels + kEpsilon ||
            !std::isfinite(constraint.parallelScore) ||
            constraint.parallelScore < 0.0 ||
            constraint.parallelScore > 1.0) {
            throw std::invalid_argument(
                "Constraint pruning link has invalid strength evidence");
        }
        const double certainty =
            std::abs(2.0 * constraint.parallelScore - 1.0);
        const double proximity = std::max(
            0.0,
            1.0 - constraint.closestDistanceBaseVoxels /
                maximumDistanceBaseVoxels);
        ranked.push_back({
            index,
            pair.a,
            pair.b,
            traceA,
            traceB,
            certainty * proximity,
            constraint.closestDistanceBaseVoxels,
        });
    }

    auto graphStats = [&](const std::vector<std::size_t>& indices) {
        FiberTraceConstraintGraphStats stats;
        std::vector<std::size_t> activeTraces;
        activeTraces.reserve(validTrace.size());
        std::vector<std::size_t> activeIndex(validTrace.size(),
                                             std::numeric_limits<std::size_t>::max());
        for (std::size_t trace = 0; trace < validTrace.size(); ++trace) {
            if (!validTrace[trace])
                continue;
            activeIndex[trace] = activeTraces.size();
            activeTraces.push_back(trace);
        }
        stats.traces = activeTraces.size();
        std::vector<std::size_t> degree(stats.traces, 0);
        std::vector<std::size_t> parent(stats.traces);
        for (std::size_t index = 0; index < parent.size(); ++index)
            parent[index] = index;
        const auto findRoot = [&](std::size_t node) {
            while (parent[node] != node) {
                parent[node] = parent[parent[node]];
                node = parent[node];
            }
            return node;
        };
        for (const std::size_t index : indices) {
            const auto& constraint = constraints.constraints[index];
            if (constraint.hardContinuity)
                continue;
            const std::size_t traceA =
                constraints.pieces[constraint.pieceA].traceIndex;
            const std::size_t traceB =
                constraints.pieces[constraint.pieceB].traceIndex;
            const std::size_t a = activeIndex[traceA];
            const std::size_t b = activeIndex[traceB];
            ++degree[a];
            ++degree[b];
            ++stats.crossTraceConstraints;
            const std::size_t rootA = findRoot(a);
            const std::size_t rootB = findRoot(b);
            if (rootA != rootB)
                parent[rootB] = rootA;
        }
        if (degree.empty())
            return stats;
        std::sort(degree.begin(), degree.end());
        stats.minimumDegree = degree.front();
        stats.maximumDegree = degree.back();
        stats.meanDegree =
            2.0 * static_cast<double>(stats.crossTraceConstraints) /
            static_cast<double>(stats.traces);
        const std::size_t middle = degree.size() / 2;
        stats.medianDegree = degree.size() % 2 == 0
            ? 0.5 * static_cast<double>(degree[middle - 1] + degree[middle])
            : static_cast<double>(degree[middle]);
        stats.isolatedTraces = static_cast<std::size_t>(
            std::count(degree.begin(), degree.end(), 0));
        for (std::size_t index = 0; index < parent.size(); ++index) {
            if (findRoot(index) == index)
                ++stats.connectedComponents;
        }
        return stats;
    };

    FiberTraceConstraintPruningResult result;
    auto& report = result.report;
    report.maximumConstraintsPerTrace = maximumConstraintsPerTrace;
    report.inputTotalConstraints = constraints.constraints.size();
    report.hardConstraints = hardIndices.size();

    std::vector<std::vector<std::size_t>> incident(constraints.inputTraces);
    std::vector<const RankedConstraint*> byIndex(constraints.constraints.size(), nullptr);
    std::vector<std::size_t> positiveIndices;
    positiveIndices.reserve(ranked.size());
    for (const auto& entry : ranked) {
        byIndex[entry.index] = &entry;
        if (!(entry.strength > 0.0)) {
            ++report.rejectedZeroStrength;
            continue;
        }
        positiveIndices.push_back(entry.index);
        incident[entry.traceA].push_back(entry.index);
        incident[entry.traceB].push_back(entry.index);
    }
    report.before = graphStats(positiveIndices);
    const auto better = [&](std::size_t leftIndex, std::size_t rightIndex) {
        const auto& left = *byIndex[leftIndex];
        const auto& right = *byIndex[rightIndex];
        if (left.strength != right.strength)
            return left.strength > right.strength;
        if (left.distance != right.distance)
            return left.distance < right.distance;
        return std::tie(left.pieceA, left.pieceB) <
            std::tie(right.pieceA, right.pieceB);
    };
    std::vector<unsigned char> nominations(constraints.constraints.size(), 0);
    for (auto& traceIncident : incident) {
        std::sort(traceIncident.begin(), traceIncident.end(), better);
        const std::size_t count =
            std::min(maximumConstraintsPerTrace, traceIncident.size());
        for (std::size_t rank = 0; rank < count; ++rank)
            ++nominations[traceIncident[rank]];
    }

    std::vector<bool> retained(constraints.constraints.size(), false);
    for (const std::size_t index : hardIndices)
        retained[index] = true;
    for (const auto& entry : ranked) {
        if (entry.strength > 0.0 && nominations[entry.index] == 2)
            retained[entry.index] = true;
    }

    std::vector<std::size_t> mutualIndices;
    mutualIndices.reserve(positiveIndices.size());
    std::vector<std::size_t> degree(constraints.inputTraces, 0);
    std::vector<std::size_t> parent(constraints.inputTraces);
    for (std::size_t trace = 0; trace < parent.size(); ++trace)
        parent[trace] = trace;
    const auto findRoot = [&](std::size_t trace) {
        while (parent[trace] != trace) {
            parent[trace] = parent[parent[trace]];
            trace = parent[trace];
        }
        return trace;
    };
    const auto unite = [&](std::size_t traceA, std::size_t traceB) {
        const std::size_t rootA = findRoot(traceA);
        const std::size_t rootB = findRoot(traceB);
        if (rootA == rootB)
            return false;
        parent[std::max(rootA, rootB)] = std::min(rootA, rootB);
        return true;
    };
    for (const std::size_t index : positiveIndices) {
        if (!retained[index])
            continue;
        mutualIndices.push_back(index);
        const auto& entry = *byIndex[index];
        ++degree[entry.traceA];
        ++degree[entry.traceB];
        unite(entry.traceA, entry.traceB);
    }
    report.mutual = graphStats(mutualIndices);
    if (report.mutual.connectedComponents < report.before.connectedComponents) {
        throw std::runtime_error(
            "Constraint pruning mutual graph has invalid connectivity");
    }
    report.expectedRecoveryBridges =
        report.mutual.connectedComponents - report.before.connectedComponents;

    std::vector<std::size_t> recoveryCandidates;
    recoveryCandidates.reserve(positiveIndices.size());
    for (const std::size_t index : positiveIndices) {
        if (!retained[index])
            recoveryCandidates.push_back(index);
    }
    std::sort(recoveryCandidates.begin(), recoveryCandidates.end(), better);
    report.recoveryCandidates = recoveryCandidates.size();
    const auto acceptRecovery = [&](std::size_t index) {
        const auto& entry = *byIndex[index];
        if (!unite(entry.traceA, entry.traceB))
            return false;
        retained[index] = true;
        ++degree[entry.traceA];
        ++degree[entry.traceB];
        ++report.recoveryBridges;
        return true;
    };

    for (const std::size_t index : recoveryCandidates) {
        const auto& entry = *byIndex[index];
        if (findRoot(entry.traceA) == findRoot(entry.traceB) ||
            degree[entry.traceA] >= maximumConstraintsPerTrace ||
            degree[entry.traceB] >= maximumConstraintsPerTrace) {
            continue;
        }
        if (acceptRecovery(index))
            ++report.capRespectingRecoveryBridges;
    }

    while (report.recoveryBridges < report.expectedRecoveryBridges) {
        std::optional<std::size_t> selected;
        std::size_t selectedOverflow = std::numeric_limits<std::size_t>::max();
        for (const std::size_t index : recoveryCandidates) {
            if (retained[index])
                continue;
            const auto& entry = *byIndex[index];
            if (findRoot(entry.traceA) == findRoot(entry.traceB))
                continue;
            const std::size_t overflow =
                (degree[entry.traceA] + 1 > maximumConstraintsPerTrace
                     ? degree[entry.traceA] + 1 - maximumConstraintsPerTrace
                     : 0) +
                (degree[entry.traceB] + 1 > maximumConstraintsPerTrace
                     ? degree[entry.traceB] + 1 - maximumConstraintsPerTrace
                     : 0);
            if (!selected || overflow < selectedOverflow ||
                (overflow == selectedOverflow && better(index, *selected))) {
                selected = index;
                selectedOverflow = overflow;
            }
        }
        if (!selected || !acceptRecovery(*selected)) {
            throw std::runtime_error(
                "Constraint pruning could not recover source graph connectivity");
        }
        if (selectedOverflow > 0)
            ++report.fallbackOverflowBridges;
        else
            ++report.capRespectingRecoveryBridges;
    }

    for (std::size_t trace = 0; trace < degree.size(); ++trace) {
        if (validTrace[trace] && degree[trace] > maximumConstraintsPerTrace)
            ++report.tracesAboveTargetDegree;
    }
    for (const std::size_t index : positiveIndices) {
        if (!retained[index])
            ++report.rejectedNotMutual;
    }
    std::vector<std::size_t> retainedIndices;
    retainedIndices.reserve(constraints.constraints.size());
    result.constraints.reserve(constraints.constraints.size());
    for (std::size_t index = 0; index < constraints.constraints.size(); ++index) {
        if (!retained[index])
            continue;
        retainedIndices.push_back(index);
        result.constraints.push_back(constraints.constraints[index]);
    }
    std::sort(result.constraints.begin(), result.constraints.end(),
        [](const auto& left, const auto& right) {
            const PiecePair leftPair{
                std::min(left.pieceA, left.pieceB),
                std::max(left.pieceA, left.pieceB)};
            const PiecePair rightPair{
                std::min(right.pieceA, right.pieceB),
                std::max(right.pieceA, right.pieceB)};
            return std::tie(leftPair.a, leftPair.b, left.hardContinuity) <
                std::tie(rightPair.a, rightPair.b, right.hardContinuity);
        });
    report.retainedTotalConstraints = result.constraints.size();
    report.after = graphStats(retainedIndices);
    if (report.recoveryBridges != report.expectedRecoveryBridges ||
        report.after.connectedComponents != report.before.connectedComponents) {
        throw std::runtime_error(
            "Constraint pruning connectivity recovery invariant failed");
    }
    return result;
}

FiberTraceConstraintObjPaths fiberTraceConstraintObjPaths(
    const std::filesystem::path& outputBase)
{
    const auto directory = outputBase.parent_path();
    const std::string stem = outputBase.has_extension()
        ? outputBase.stem().string()
        : outputBase.filename().string();
    if (stem.empty())
        throw std::invalid_argument("constraint OBJ output basename is empty");
    return {
        directory / (stem + "_perpendicular_same_winding.obj"),
        directory / (stem + "_perpendicular_separate_winding.obj"),
        directory / (stem + "_parallel_same_winding.obj"),
        directory / (stem + "_parallel_separate_winding.obj"),
    };
}

FiberTraceConstraintObjReport writeFiberTraceConstraintObjs(
    const FiberTraceConstraintReport& report,
    const std::filesystem::path& outputBase)
{
    FiberTraceConstraintObjReport result;
    result.paths = fiberTraceConstraintObjPaths(outputBase);
    std::vector<vc::core::io::NamedPolyline> perpendicularSame;
    std::vector<vc::core::io::NamedPolyline> perpendicularSeparate;
    std::vector<vc::core::io::NamedPolyline> parallelSame;
    std::vector<vc::core::io::NamedPolyline> parallelSeparate;
    for (const auto& constraint : report.constraints) {
        if (constraint.hardContinuity)
            continue;
        vc::core::io::NamedPolyline line{
            "constraint_piece_" + std::to_string(constraint.pieceA) + "_" +
                std::to_string(constraint.pieceB),
            {constraint.pointABaseXYZ, constraint.pointBBaseXYZ},
        };
        if (constraint.perpendicularScore > 0.5) {
            if (constraint.windingDistance < 0.5)
                perpendicularSame.push_back(std::move(line));
            else
                perpendicularSeparate.push_back(std::move(line));
        } else if (constraint.parallelScore > 0.5) {
            if (constraint.parallelWindingDistance < 0.5)
                parallelSame.push_back(std::move(line));
            else
                parallelSeparate.push_back(std::move(line));
        }
    }
    const auto directory = result.paths.perpendicularSameWinding.parent_path();
    if (!directory.empty())
        std::filesystem::create_directories(directory);
    vc::core::io::writePolylinesObj(
        perpendicularSame, result.paths.perpendicularSameWinding,
        "VC3D perpendicular same-winding crop-trace constraints");
    vc::core::io::writePolylinesObj(
        perpendicularSeparate, result.paths.perpendicularSeparateWinding,
        "VC3D perpendicular separate-winding crop-trace constraints");
    vc::core::io::writePolylinesObj(
        parallelSame, result.paths.parallelSameWinding,
        "VC3D parallel same-winding crop-trace constraints");
    vc::core::io::writePolylinesObj(
        parallelSeparate, result.paths.parallelSeparateWinding,
        "VC3D parallel separate-winding crop-trace constraints");
    result.perpendicularSameWinding = perpendicularSame.size();
    result.perpendicularSeparateWinding = perpendicularSeparate.size();
    result.parallelSameWinding = parallelSame.size();
    result.parallelSeparateWinding = parallelSeparate.size();
    return result;
}

FiberCrossingRefinement refineFiberCrossing(const PolylineArcGeometry& a, const PolylineArcGeometry& b,
    double arcA, double arcB, const FiberTraceConstraintConfig& config)
{
    if (!config.localEvents) throw std::invalid_argument("refineFiberCrossing needs the local-event mode");
    std::vector<std::optional<PolylineArcGeometry>> geometries;
    geometries.emplace_back(a);
    geometries.emplace_back(b);
    std::vector<FiberTraceConstraintPiece> pieces(2);
    for (std::size_t i = 0; i < 2; ++i) {
        pieces[i].traceIndex = pieces[i].pieceIndex = i;
        pieces[i].endArcBaseVoxels = geometries[i]->length();
        pieces[i].sampleArcsBaseVoxels = {std::clamp(i ? arcB : arcA, 0., geometries[i]->length())};
    }
    PairCandidate candidate;
    candidate.pieces.a = 0;
    candidate.pieces.b = 1;
    candidate.arcA = pieces[0].sampleArcsBaseVoxels[0];
    candidate.arcB = pieces[1].sampleArcsBaseVoxels[0];
    std::pmr::monotonic_buffer_resource storage;
    const auto scored = scoreLocalCandidate(candidate, pieces, geometries, config, storage);
    FiberCrossingRefinement out;
    out.accepted = scored.constraint != nullptr;
    if (!out.accepted) out.failure = scored.failureCheck ? scored.failureCheck : "rejected";
    out.parallel = scored.initialLocalRelation == 1;
    out.arcA = scored.candidate.arcA;
    out.arcB = scored.candidate.arcB;
    out.distance = length(samplePolylineArc(a, out.arcA).point - samplePolylineArc(b, out.arcB).point);
    return out;
}

}  // namespace vc::fiber_tracer
