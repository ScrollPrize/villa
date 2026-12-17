#pragma once
#include <span>

#include "common/device_array.hpp"
#include "common/motion.hpp"
#include "vc_tomography/helical.hpp"

namespace vc_tomography::motion {

// Per chunk, only on the paired FBP path. Keep only the narrow seam of
// the unmerged images. The filtered sinograms belong to the pipeline.
class Stack {
  public:
    Stack(Device device, Pair pair, std::vector<char> needed = {});
    void prepare(int count, int slices, int nx, int margin, const ChunkScan& main,
                 const ChunkScan& other, const std::vector<AngleBins>& bins, long first_bin);
    bool active() const { return !overlaps.empty(); }
    void capture(int scan, int first, int count, const float* sums, const float* weights, int rows, int margin);
    // One angle table per requested slice, after gaps have been filled.
    void finish_capture(const float* angles);
    // After all rows have been ramp filtered, the halo weights, second
    // weighting and ramp padding are free until the end of this chunk.
    void use_filtered(float* data, std::span<float> halo_weights, std::span<float> second_weights,
                      std::span<float> ramp_padding);
    float* row(int y);
    // y counts from the requested first slice. The central filtered row is
    // row(y + radius). All sinograms and the output are in backend memory.
    const char* project(int y, const float* angles, const float* weights, const float* centre,
                        float* dst, int ny, int nx, const BackprojectParams& bp);

  private:
    Device device;
    Pair pair;
    int count = 0, cols = 0, first_sample = 0;
    std::vector<char> needed;
    std::vector<Overlap> overlaps;
    std::vector<float> row0, slope, host_weights;
    detail::Array<float> main_strip, other_strip, image, patches, differences;
    detail::Array<Site> positions;
    float* filtered = nullptr;
    std::span<float> halo, second, padding;
    float* temporary_image(std::size_t n);
    Strips strips{};
    std::vector<Site> candidates(const float* angles, const float* data, BackprojectParams bp);
    std::vector<float> render(const Plane& p, const std::vector<Site>& sites, const float* centre,
                              const Geometry& g = {}, Neighbours neighbours = {});
    Neighbours neighbours(int y, const Geometry& g, const BackprojectParams& bp);
};

}  // namespace vc_tomography::motion
