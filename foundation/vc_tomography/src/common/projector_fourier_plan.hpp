#pragma once
#include "common/elementwise_core.hpp"
#include "common/projector_fourier.hpp"
#include "vc_tomography/filters.hpp"

namespace vc_tomography::projection::kernel::spectral {

struct Geometry {
    Layout layout{};
    int taps;
    int canvas = 0, columns = 0;  // output side and input row width for parallel rows
    std::vector<int> groups;
    std::vector<Direction> directions;
    std::vector<Weight> table;
    std::vector<float> window;
    double detector_bound = 0, spectral_bound = 0;
};

std::unique_ptr<Plan> make_cpu(Lattice, const Geometry&);
std::unique_ptr<Transforms> cpu_fft(int w, int h, int n, float*, Complex*);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
std::unique_ptr<Plan> make_cuda(Lattice, const Geometry&);
std::unique_ptr<Transforms> cuda_fft(int w, int h, int n, float*, Complex*);
#endif

// One padded plane at a time. The detector FFT and image FFT share their
// real workspace. Both scatters share deterministic integer accumulation.
template <class Backend>
class Engine final : public Plan {
    static constexpr Device device = Backend::device;
    Layout p;
    Lattice grid;
    int taps, canvas, columns;
    double detector_bound, spectral_bound;
    Backend backend;
    detail::Array<int> groups{device};
    detail::Array<Extent> reach{device};
    Extent active;
    detail::Array<Direction> directions{device};
    detail::Array<Weight> table{device};
    detail::Array<float> window{device}, real{device}, response{device};
    detail::Array<Complex> cartesian{device}, polar{device};
    detail::Array<Sum> sums{device};
    std::unique_ptr<Transforms> image, lines;

    // Dispatch once per plane. The innermost GPU and CPU kernels have
    // fixed stencil sizes and share all the moment and symmetry arithmetic.
    template <bool Transpose, bool Parallel = false>
    void regrid(std::size_t n, double step = 0) {
        const auto* in = Transpose ? polar.data() : cartesian.data();
        auto* out = Transpose ? nullptr : polar.data();
        auto* dst = Transpose ? sums.data() : nullptr;
        if (taps == 4) backend.run(n, FourierOp<Transpose, 4, Parallel>{p, in, out, dst, step});
        else backend.run(n, FourierOp<Transpose, 6, Parallel>{p, in, out, dst, step});
    }

    double unit(const float* data, std::size_t count, double bound) {
        const double magnitude = backend.maximum(data, count);
        if (magnitude == 0) return 1;
        const double scale = magnitude * bound * 0x1p-61;
        if (!(scale > 0 && std::isfinite(scale))) throw Error("projector: invalid Fourier input or path length");
        return scale;
    }
    void allocate(std::size_t bins, std::size_t samples, std::size_t frequencies, int lines_count, bool transpose) {
        real.ensure(std::max(std::size_t(p.mx) * p.my, samples));
        cartesian.ensure(bins);
        polar.ensure(frequencies);
        if (!image) image = backend.transform(p.mx, p.my, 1, real.data(), cartesian.data());
        if (!lines) lines = backend.transform(p.nu, 1, lines_count, real.data(), polar.data());
        if (transpose) sums.ensure(std::max(2 * bins, samples));
    }
    template <bool Parallel = false>
    void synthesize(std::size_t frequencies, std::size_t bins, std::size_t pixels, Plane<true> crop) {
        const auto components = (Parallel ? 2 : 6) * frequencies;
        const double step = unit(reinterpret_cast<float*>(polar.data()), components, spectral_bound);
        sums.zero(2 * bins);
        regrid<true, Parallel>(frequencies, step);
        backend.convert(sums.data(), reinterpret_cast<float*>(cartesian.data()), 2 * bins, step);
        image->inverse(cartesian.data(), real.data());
        backend.run(pixels, crop);
    }
    void index_rows(Rays rays) {
        // Compute once on the plan's device, with the same calibrated
        // subray arithmetic as the operator. Keep only two integers per row.
        reach.ensure(count);
        backend.run(count, RowExtent{p, grid, rays, reach.data()});
        std::vector<Extent> host(count);
        reach.get(host.data(), count);
        active = {grid.shape[2], -1};
        for (const auto& span : host) {
            if (span.first > span.last) continue;
            active.first = std::min(active.first, span.first);
            active.last = std::max(active.last, span.last);
        }
        p.reach = reach.data();
    }
  public:
    Engine(Lattice g, const Geometry& v)
        : p(v.layout), grid(g), taps(v.taps), canvas(v.canvas), columns(v.columns),
          detector_bound(v.detector_bound), spectral_bound(v.spectral_bound) {
        groups.put(v.groups.data(), v.groups.size());
        directions.put(v.directions.data(), v.directions.size());
        table.put(v.table.data(), v.table.size());
        window.put(v.window.data(), v.window.size());
        p.index = groups.data();
        p.dir = directions.data();
        p.table = table.data();
        p.window = window.data();
        count = v.groups.size() * p.rows;
        active = {0, grid.shape[2] - 1};
    }
    void slice(std::span<const float> angles, const float* rows, float scale, float* output,
               int x0, int y0, int nx, int ny) override {
        const int size = canvas;
        const bool compact = grid.shape[0] != size || grid.shape[1] != size;
        if (p.rows || angles.size() != std::size_t(p.groups) || nx < 1 || ny < 1 ||
            (compact && (nx != grid.shape[0] || ny != grid.shape[1])) ||
            x0 < 0 || y0 < 0 || x0 > size - nx || y0 > size - ny)
            throw Error("projector: incompatible parallel slice plan");
        std::vector<Direction> headings(p.groups);
        for (int i = 0; i < p.groups; ++i) {
            if (!std::isfinite(angles[i])) throw Error("projector: non-finite canvas angle");
            auto& d = headings[i];
            // Convert cycles per detector bin to cycles per output pixel.
            // ShiftOrigin uses the same directions for crops in output pixels.
            d.c = grid.spacing[0] * std::cos(double(angles[i]));
            d.s = grid.spacing[1] * std::sin(double(angles[i]));
        }
        directions.put(headings.data(), headings.size());
        p.dir = directions.data();
        const auto samples = std::size_t(p.nu) * p.groups;
        const auto frequencies = std::size_t(p.nu / 2 + 1) * p.groups;
        const auto bins = std::size_t(p.mx / 2 + 1) * p.my;
        allocate(bins, samples, frequencies, p.groups, true);
        backend.run(samples, CenterRows{rows, real.data(), columns, p.nu, scale / p.nu});
        lines->forward(real.data(), polar.data());
        if (compact) {
            const int dx = x0 + nx / 2 - size / 2, dy = y0 + ny / 2 - size / 2;
            if (dx || dy) backend.run(frequencies, ShiftOrigin{polar.data(), p.dir, p.nu, dx, dy});
            x0 = y0 = 0;
        }
        synthesize<true>(frequencies, bins, std::size_t(nx) * ny,
                         {p, grid.shape[0], grid.shape[1], real.data(), output, false, x0, y0, nx});
    }
    template <bool Transpose, bool Separate>
    void detector(std::size_t pixels, Rays rays, int z, const float* in, float* out, double scale) {
        auto* accum = Transpose ? sums.data() : nullptr;
        if (p.area)
            backend.run(pixels, DetectorOp<Transpose, true, Separate>{p, grid, rays, z, in, out, accum, scale, pixels});
        else
            backend.run(pixels, DetectorOp<Transpose, false, Separate>{p, grid, rays, z, in, out, accum, scale, pixels});
    }
    void apply(Rays rays, const float* in, float* out, bool transpose,
               std::span<const float> gain, bool add, bool separate) override {
        if (!p.rows) throw Error("projector: parallel slice plan has no detector");
        const int width = p.nu / 2 + 1;
        if (!gain.empty()) {
            if (!transpose) throw Error("projector: line gains require a backprojection");
            const auto samples = sample_gain(gain, width);
            response.put(samples.data(), samples.size());
        }
        const auto pixels = count * rays.cols;
        const int multiplicity = separate ? rays.across * rays.along : 1;
        const auto plane = grid.stride[2], pad = std::size_t(p.mx) * p.my;
        const auto bins = std::size_t(p.mx / 2 + 1) * p.my;
        const auto samples = std::size_t(p.nu) * (3 * p.groups);
        const auto frequencies = std::size_t(p.nu / 2 + 1) * p.groups;
        if (!p.reach && grid.shape[2] > 2) index_rows(rays);
        if (p.reach && !transpose) backend.run(pixels * multiplicity, elementwise::Fill{out, 0.f});
        if (transpose && !add && active.first > 0)
            backend.run(active.first * plane, elementwise::Fill{out, 0.f});
        if (active.last < active.first) return;
        if (transpose && !add && active.last + 1 < grid.shape[2])
            backend.run((grid.shape[2] - active.last - 1) * plane,
                        elementwise::Fill{out + (active.last + 1) * plane, 0.f});
        allocate(bins, samples, 3 * frequencies, 3 * p.groups, transpose);
        // The unaveraged transpose can scatter the full contribution
        // from every sample to the same coefficient.
        const double scale = transpose ? unit(in, pixels * multiplicity, detector_bound * multiplicity) : 0;
        for (int z = active.first; z <= active.last; ++z) {
            if (!transpose) {
                real.zero(pad);
                backend.run(plane, Plane<false>{p, grid.shape[0], grid.shape[1], in + z * plane, real.data()});
                image->forward(real.data(), cartesian.data());
                regrid<false>(frequencies);
                lines->inverse(polar.data(), real.data());
                if (separate) detector<false,true>(pixels, rays, z, real.data(), out, 0);
                else detector<false,false>(pixels, rays, z, real.data(), out, 0);
            } else {
                sums.zero(samples);
                if (separate) detector<true,true>(pixels, rays, z, in, nullptr, scale);
                else detector<true,false>(pixels, rays, z, in, nullptr, scale);
                backend.convert(sums.data(), real.data(), samples, scale);
                lines->forward(real.data(), polar.data());
                if (!gain.empty())
                    backend.run(3 * frequencies, FilterLines{polar.data(), response.data(), width});
                synthesize(frequencies, bins, plane,
                           {p, grid.shape[0], grid.shape[1], real.data(), out + z * plane, add});
            }
        }
    }
  private:
    std::size_t count;
};
}  // namespace vc_tomography::projection::kernel::spectral
