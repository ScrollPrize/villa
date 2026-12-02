#pragma once
#include "vc/core/util/Surface.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/PointCollections.hpp"
#include <nlohmann/json.hpp>

namespace vcr { class Array; }
class SurfaceQuerySet;

QuadSurface *grow_surf_from_surfs(QuadSurface *seed, const std::vector<QuadSurface*> &surfs_v, const nlohmann::json &params, float voxelsize = 1.0);
// Grows a surface in `volume`, a uint8 CT level (give it a MemoryCache: the tracer
// samples it point by point); coordinates are that level's voxels.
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

// Supply the physical pyramid level when the CT is rebased. The original
// entry point uses level zero.
QuadSurface *tracer(vcr::Array& volume, float scale, cv::Vec3f origin, const nlohmann::json &params,
                    float voxelsize, QuadSurface* resume_surf,
                    const std::filesystem::path& tgt_path, const nlohmann::json& meta_params,
                    const PointCollections& corrections, const cv::Mat* allowed_growth_mask, int ctLevel);
