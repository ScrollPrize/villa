#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "vc_tomography/calibration/record.hpp"

namespace vc_tomography {
struct ProjectionSubsetSeries {
    std::string entry, role;
    std::int64_t first = 0, count = 0, original_count = 0;
    std::vector<calibration::FramePiece> pieces;
    std::vector<double> angle_deg, height_mm, epoch;
};
struct ProjectionSubset {
    std::string master, label, detector;
    int rows = 0, cols = 0, slices = 0;
    double pixel_um = 0, center_mm = 0, thickness_mm = 0, context_mm = 0, pitch_mm = 0;
    std::vector<ProjectionSubsetSeries> series;
};
// Plan a physical slab from the recorded helix coordinates. Keep all angles,
// whole source-file pieces touching the slab + context, and all dark/flat series.
// Read a local metadata copy of the master to avoid checking every remote file.
ProjectionSubset plan_projection_subset(const std::string& master, double center_mm, int slices,
                                        double context_turns = 1.5);

// A single uncompressed HDF5 frame stack, shared by C++ and Python downloaders.
// Publish the file only after all writes and close() succeed; the caller owns
// atomic rename, metadata, checksums, and restart policy.
class UncompressedFrameWriter {
  public:
    UncompressedFrameWriter(const std::string& path, const std::string& dataset, std::int64_t frames,
                            int rows, int cols, const std::string& dtype, bool sparse = false);
    ~UncompressedFrameWriter();
    void write(std::int64_t first, std::int64_t count, const std::uint16_t* data);
    void write(std::int64_t first, std::int64_t count, const float* data);
    // Rows [row, row + count) of a uint16 frame, of a file made with sparse = true: the frames lie one after the
    // other and what is never written stays a hole that reads as zeros. Threads may write different rows at once.
    void write_rows(std::int64_t frame, int row, int count, const std::uint16_t* data);
    void close();
    int rows() const;
    int cols() const;
  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace vc_tomography
