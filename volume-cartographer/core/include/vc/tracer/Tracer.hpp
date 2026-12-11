#pragma once
#include "vc/core/util/Surface.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/PointCollections.hpp"
#include <nlohmann/json.hpp>

namespace vcr { class Array; }
namespace vcr::zarr { struct LevelPlacement; }
class SurfaceQuerySet;

QuadSurface *grow_surf_from_surfs(QuadSurface *seed, const std::vector<QuadSurface*> &surfs_v, const nlohmann::json &params, float voxelsize = 1.0);
// Grows a surface in `volume`, a uint8 CT level opened with
// Volume::sourceOpenOptions() (the tracer samples it point by point from the
// shared memory cache those carry); coordinates are that level's voxels.
// On resume, grow_steps limits the number of new generations, counted from the
// highest usable input generation (or the explicit rewind). With no grow_steps,
// generations remains the exclusive absolute limit.
// allowed_growth_mask normally only limits growth. Manual Add also sets
// repair_selected_exclusions=true to make its selected input-grid cells
// repairable, without clearing exclusions outside the selection.
QuadSurface *tracer(vcr::Array& volume, float scale, cv::Vec3f origin, const nlohmann::json &params,
                    float voxelsize = 1.0, QuadSurface* resume_surf = nullptr,
                    const std::filesystem::path& tgt_path = "", const nlohmann::json& meta_params = {},
                    const PointCollections& corrections = PointCollections(),
                    const cv::Mat* allowed_growth_mask = nullptr);

// Supply the opened CT placement for guides on a different grid. The original
// entry point uses level-zero coordinates.
QuadSurface *tracer(vcr::Array& volume, float scale, cv::Vec3f origin, const nlohmann::json &params,
                    float voxelsize, QuadSurface* resume_surf,
                    const std::filesystem::path& tgt_path, const nlohmann::json& meta_params,
                    const PointCollections& corrections, const cv::Mat* allowed_growth_mask,
                    const vcr::zarr::LevelPlacement& ctPlacement);

// Values of the "inpaint_support" channel that tracer inpaint (resume with
// "inpaint": true and normal grids) writes: how close each filled cell lies to
// a sheet the normal grids predict. Cells it did not fill are NONE.
enum InpaintSupport : uint8_t {
    INPAINT_SUPPORT_NONE = 0,
    INPAINT_SUPPORTED = 1,   // within INPAINT_SUPPORTED_DIST voxels of a predicted sheet
    INPAINT_WEAK = 2,        // within INPAINT_WEAK_DIST voxels
    INPAINT_UNSUPPORTED = 3, // farther: the scan does not back this fill
};
// Name of that channel, and of the surface meta key holding its summary.
inline constexpr const char* INPAINT_SUPPORT_CHANNEL = "inpaint_support";
inline constexpr float INPAINT_SUPPORTED_DIST = 1.0f;
inline constexpr float INPAINT_WEAK_DIST = 4.0f;
