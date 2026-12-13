#pragma once
// The winding field's and the band solve's options from a JSON config, as vc_winding_surface and vc_winding_unwrap
// read them (keys documented there).
#include <vc_object_store/geometry/WindingField.hpp>
#include <vc_object_store/geometry/WindingSlab.hpp>

#include <nlohmann/json.hpp>

inline vc::geometry::WindingFieldOptions windingFieldOptions(const nlohmann::json& field, std::size_t workers)
{
    vc::geometry::WindingFieldOptions o;
    o.cell = field.value("cell", o.cell);
    o.spacing = field.value("spacing", o.spacing);
    o.normalWeight = field.value("normal_weight", o.normalWeight);
    o.maskRadius = field.value("mask_radius", o.maskRadius);
    o.levels = field.value("levels", o.levels);
    o.iterations = field.value("iterations", o.iterations);
    o.tolerance = field.value("tolerance", o.tolerance);
    o.device = field.value("device", o.device);
    o.coarse = field.value("coarse", o.coarse);
    o.rounds = field.value("rounds", o.rounds);
    o.bend = field.value("bend", o.bend);
    o.stiff = field.value("stiff", o.stiff);
    o.minGradient = field.value("min_gradient", o.minGradient);
    o.focus = field.value("focus", o.focus);
    o.barrierFloor = field.value("barrier_floor", o.barrierFloor);
    o.settle = field.value("settle", o.settle);
    o.barrierReach = field.value("barrier_reach", o.barrierReach);
    o.barrierStart = field.value("barrier_start", o.barrierStart);
    o.workers = workers;
    return o;
}

// `stages` (4), `levels` (2), `cells` (4), `bend_change`, `bend_change_cell`, `joint_cell`, `fit_stall_cell` (16), `fit_stall` (3e-5), `fit_stretch` (false), `fit_pull_line` (true), `tile_cell` (16), `tile` (512), `tile_ring` (256), `pocket_reach`, `twist`, `twist_free`, `tolerance`, `pull`, `bend`, `fold`,
// `reach`, `shape`, `size_soft`, `size_firm`, `size_band` (WindingBandOptions); the first stage's band is left to the caller.
inline vc::geometry::WindingBandOptions windingBandOptions(const nlohmann::json& band)
{
    vc::geometry::WindingBandOptions o;
    o.stages = band.value("stages", 4);
    o.levels = band.value("levels", o.levels);
    o.cells = band.value("cells", o.cells);
    o.levelBand = band.value("level_band", o.levelBand);
    o.movingGuide = band.value("moving_guide", o.movingGuide);
    o.joint = band.value("joint", o.joint);
    o.jointCell = band.value("joint_cell", o.jointCell);
    o.fitStallCell = band.value("fit_stall_cell", o.fitStallCell);
    o.fitStall = band.value("fit_stall", o.fitStall);
    o.tileCell = band.value("tile_cell", o.tileCell);
    o.tile = band.value("tile", o.tile);
    o.tileRing = band.value("tile_ring", o.tileRing);
    o.pocketReach = band.value("pocket_reach", o.pocketReach);
    o.bendChange = band.value("bend_change", o.bendChange);
    o.bendChangeCell = band.value("bend_change_cell", o.bendChangeCell);
    o.twist = band.value("twist", o.twist);
    o.twistFree = band.value("twist_free", o.twistFree);
    o.twistLesser = band.value("twist_lesser", o.twistLesser);
    o.tolerance = band.value("tolerance", o.tolerance);
    o.pull = band.value("pull", o.pull); o.bend = band.value("bend", o.bend); o.fold = band.value("fold", o.fold); o.reach = band.value("reach", o.reach);
    o.surface = {band.value("shape", o.surface.shape), band.value("size_soft", o.surface.soft), band.value("size_firm", o.surface.firm), band.value("size_band", o.surface.band)};
    o.surface.stretch = band.value("fit_stretch", o.surface.stretch);
    o.surface.pullLine = band.value("fit_pull_line", o.surface.pullLine);
    if (o.stages < 1) throw std::invalid_argument("band.stages must be at least 1");
    return o;
}
