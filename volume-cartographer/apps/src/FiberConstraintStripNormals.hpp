#pragma once
// The extraction's strip normals (normal_source "geometry" and "fused"), shared by the chunk pipeline and the
// normals-only pass (renormal_database): per fiber a strip solve over its traced polyline, with "fused" the
// presence-weighted predicted sheet axis per chain node as a sign-free target, optional signed anchors
// (normal_anchors) and the signed normals of a neighbours stage (neighbour_normals).
#include "vc/fiber_tracer/FiberStripNormals.hpp"
#include "vc/fiber_tracer/FiberStripStore.hpp"
#include "vc/fiber_tracer/PolylineGeometry.hpp"
#include "vc/fiber_tracer/FiberletCropTrace.hpp"
#include "vc/lasagna/LasagnaNormalSampler.hpp"
#include "vc/lasagna/ChannelSampler.hpp"
#include <nlohmann/json.hpp>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// Per fiber, the solved normal at every polyline vertex.
using StripNormals=std::vector<std::vector<cv::Vec3d>>;

// The normal at `arc` of fiber `source`: the unit interpolation of the two vertex normals of its segment.
vc::lasagna::NormalSample stripNormalAt(const StripNormals& strips,size_t source,
    const vc::fiber_tracer::PolylineArcGeometry& g,double arc);

struct ExtractionStripNormals {
    StripNormals strips;
    vc::fiber_tracer::FiberStripNormalOptions options;
    std::vector<std::vector<cv::Vec3d>> polylines;
    // "fused": the axis targets per chain node (null for "geometry").
    std::unique_ptr<std::vector<std::vector<vc::fiber_tracer::FiberStripAxisTarget>>> targets;
    std::optional<vc::fiber_tracer::StoredStripRun> neighbourRun;
    nlohmann::json metadata;
};
// The configured strip solve (cfg normal_source "geometry" or "fused", strip_* and fused_* settings,
// normal_anchors, neighbour_normals); `presence` is required for "fused".
// The solved normals at every `step` of arc along each fiber (its strip samples: the run's strip samples and the
// crossings' normal-surface findings); with "fused" targets each also carries the unit prediction axis of its
// nearest chain node (zero where the node has none). `strips` are `solved`'s (the caller may have moved them out).
std::vector<std::vector<vc::fiber_tracer::FiberStripSample>> extractionStripSamples(const ExtractionStripNormals& solved,
    const StripNormals& strips,const std::vector<vc::fiber_tracer::PolylineArcGeometry>& geometries,double step);
ExtractionStripNormals solveExtractionStripNormals(const nlohmann::json& cfg,const std::vector<std::string>& ids,
    const std::vector<vc::fiber_tracer::FiberletCropTraceLine>& lines,const vc::lasagna::LasagnaNormalSampler& normals,
    const vc::lasagna::LasagnaChannelBinding* presence,size_t workers);
