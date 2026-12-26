#pragma once

#include <opencv2/core/types.hpp>

#include <vector>

class QuadSurface;

namespace segmentation
{

struct VertexDelta;

// Grows (positive) or shrinks (negative) a surface's vertex grid on each side.
// New vertices are invalid (-1, -1, -1); every channel, including ones not yet
// loaded from disk, is padded or cropped with it so it stays aligned with the
// points. Channels stored at an integer multiple of the grid resolution keep
// that resolution. Returns false and leaves the geometry and channel pixels
// unchanged if a crop would remove the whole grid or a channel's dimensions
// are not integer multiples of the grid dimensions.
bool resizeSurfaceGrid(QuadSurface& surface, int top, int bottom, int left, int right);

// Sets the "mask" channel to valid at the given grid cells (x = column,
// y = row). The mask hides vertices when a segment loads, so cells that were
// invalid when it was written must be marked before new geometry there is
// saved, or the geometry is dropped on the next load. Returns true if a mask
// exists and was changed.
bool markMaskCellsValid(QuadSurface& surface, const std::vector<cv::Point>& cells);

// Hides occupied cells and retains their XYZ and explicit exclusion. Returns
// the edited vertex rectangle so the live edit and its draft update together.
cv::Rect excludeSurfaceVertices(QuadSurface& surface, const std::vector<cv::Point>& cells);

// Activate only completed repairs, retaining each changed cell's prior mask,
// exclusion marker and hidden coordinates in the same undo delta as its XYZ.
bool activateRepairedVertices(QuadSurface& surface, std::vector<VertexDelta>& deltas);
bool restoreRepairedVertices(QuadSurface& surface, const std::vector<VertexDelta>& deltas);

// Install the channels that describe a tracer's replacement grid, including
// explicit exclusions and their retained coordinates, before it is saved.
// The destination's vertices must already have been replaced by the result's.
// Tracer inpaint's support flags (channel and meta summary) are taken from the
// result when it carries them for this grid (an Inpaint run, or an Undo
// snapshot that held them); otherwise flags the surface had no longer describe
// its geometry and are replaced by an empty raster, so the next save stores
// that rather than inheriting the old one. The meta's stop_reason follows the
// result in the same way.
void applyGrowthChannels(QuadSurface& surface, QuadSurface& result);

// Clears tracer inpaint's support flag on edited vertices, whose geometry no
// longer is the scored fill, keeping each previous flag in its undo delta.
// Returns true if a flag changed (the surface's channels then need saving).
bool clearInpaintSupport(QuadSurface& surface, std::vector<VertexDelta>& deltas);
bool restoreInpaintSupport(QuadSurface& surface, const std::vector<VertexDelta>& deltas);

} // namespace segmentation
