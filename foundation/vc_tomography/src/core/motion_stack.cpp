#include "motion_stack.hpp"

#include <algorithm>

#include "calibration/stats.hpp"
#include "common/interp_core.hpp"
#include "fbp_rows.hpp"

namespace vc_tomography::motion {
namespace {
constexpr int depth = 2 * radius + 1;
constexpr int subsample = 8;
static_assert(side % kBackprojectTile == 0 && side % subsample == 0);

std::vector<double> scores(const std::vector<Site>& sites, const std::vector<float>& data) {
    std::vector<double> out;
    for (std::size_t i = 0; i < sites.size(); ++i)
        if (sites[i].test) out.push_back(asymmetry(data.data() + i * side * side));
    return out;
}
}  // namespace

Stack::Stack(Device d, Pair p)
    : device(d), pair(p), main_strip(d), other_strip(d), image(d), patches(d), differences(d), scratch(d), positions(d) {
    for (int i = 0; i < depth; ++i) ring.emplace_back(d);
}

void Stack::prepare(int nr, int slices, int nx, int margin, const ChunkScan& main, const ChunkScan& other,
                    const std::vector<AngleBins>& bins, long first_bin) {
    count = nr;
    cols = nx;
    // Keep the quadrature fixed in scan coordinates as the requested
    // chunk changes. Only these rows of the weights are needed on the host.
    const int step = pair.sample_step();
    first_sample = int((step - first_bin % step) % step);
    row0.resize(nr);
    slope.resize(nr);
    std::vector<double> residual(nr), differences;
    std::vector<int> seen(nr);
    for (int s = 0; s < 2; ++s) {
        const auto& c = s ? other : main;
        for (int k = 0; k < c.p1 - c.p0; ++k) {
            const int i = c.j0[k];
            if (seen[i] & (1 << s)) return;  // multiple frames in one bin
            const double r = c.row0[k] + margin + double(c.fract_v[k]);
            row0[i] += float((r - .5 * (pair.rows - 1)) / pair.rows);
            slope[i] += 1.f / pair.rows;
            const double dt = bins[s].residual[c.p0 + k];
            if (!s) residual[i] = dt;
            else if (seen[i]) differences.push_back(dt - residual[i]);
            seen[i] |= 1 << s;
        }
    }
    if (int(differences.size()) < pair.turn + length) return;
    pair.advance = calibration::median(std::move(differences)) + pair.shift * pair.fan_per_column / pair.step();
    // The even-sized FFT samples [-height/2, height/2). Require common
    // support symmetrically on both sides, including +height/2.
    const int rows = height + slices;
    const auto n = std::size_t(count) * rows * width;
    main_strip.ensure(n);
    other_strip.ensure(n);
    strips = {main_strip.data(), other_strip.data(), rows};
}

void Stack::capture(int scan, int first, int n, const float* sums, const float* weights, int rows, int margin) {
    if (strips.main)
        VC_TOMOGRAPHY_ON(device, motion_capture, strips, scan, first, n, sums, weights, rows, cols,
                         margin - height / 2, pair.seam - width / 2);
}

void Stack::store(int y, const float* data) { ring[y % depth].copy(data, std::size_t(count) * cols); }
float* Stack::row(int y) { return ring[y % depth].data(); }

std::vector<Site> Stack::candidates(const float* angles, const float* data, BackprojectParams bp) {
    // Only the survey is coarse. All fits, checks and output sample the
    // original grid with the requested interpolation and oversampling.
    const int n = pair.grid / subsample;
    bp.x0 = bp.y0 = 0;
    bp.tiles = nullptr;
    bp.center = (bp.center - subsample / 2) / subsample;
    bp.rot_center /= subsample;
    bp.clip_radius /= subsample;
    bp.interp = interp_core::Linear;
    bp.u_scale = subsample;
    std::vector<float> fan;
    for (int i = 0; i < cols; i += subsample) fan.push_back(bp.fan[i]);
    bp.fan = fan.data();
    bp.n_fan = int(fan.size());
    std::vector<float> preview(std::size_t(n) * n);
    image.ensure(preview.size());
    VC_TOMOGRAPHY_ON(device, backproject, data, angles, image.data(), count, cols, n, n, bp);
    image.get(preview.data(), preview.size());
    return select(preview.data(), subsample, pair.grid);
}

std::vector<float> Stack::render(const Plane& p, const std::vector<Site>& sites, const float* centre,
                                 const Geometry& g, Neighbours neighbours) {
    const int n = pair.grid, pitch = (n + kBackprojectTile - 1) / kBackprojectTile;
    std::vector<int32_t> tiles;
    for (const auto& s : sites)
        for (int y = s.y; y < s.y + side; y += kBackprojectTile)
            for (int x = s.x; x < s.x + side; x += kBackprojectTile)
                tiles.push_back(y / kBackprojectTile * pitch + x / kBackprojectTile);
    auto bp = p.bp;
    bp.x0 = bp.y0 = 0;
    bp.tiles = tiles.data();
    bp.n_tiles = int(tiles.size());
    image.ensure(std::size_t(n) * n);
    const int nd = cols * int(bp.u_scale);
    if (g.views.empty()) {
        VC_TOMOGRAPHY_ON(device, backproject, centre, p.angles, image.data(), count, nd, n, n, bp);
    } else {
        VC_TOMOGRAPHY_ON(device, motion_backproject, centre, p.angles, image.data(), count, nd, n, n, bp, g.rays(), neighbours);
    }
    std::vector<float> host(sites.size() * side * side);
    positions.put(sites.data(), sites.size());
    patches.ensure(host.size());
    VC_TOMOGRAPHY_ON(device, motion_patches, image.data(), n, positions.data(), int(sites.size()), patches.data());
    patches.get(host.data(), host.size());
    return host;
}

Neighbours Stack::neighbours(int y, const Geometry& g, const BackprojectParams& bp) {
    Neighbours result;
    if (std::none_of(g.field.begin(), g.field.end(), [](const auto& d) { return d.z != 0; })) return result;
    const int os = int(bp.u_scale), degree = interp_core::spline_degree(bp.interp);
    const std::size_t samples = std::size_t(count) * cols;
    detail::Array<Column> columns(device);
    columns.put(g.columns.data(), cols);
    differences.ensure(2 * radius * samples * os);
    if (os > 1 || degree) scratch.ensure(samples);
    for (int i = 0; i < 2 * radius; ++i) {
        auto* dst = differences.data() + i * samples * os;
        auto* diff = os > 1 || degree ? scratch.data() : dst;
        VC_TOMOGRAPHY_ON(device, motion_difference, diff, row(y + i + int(i >= radius)), row(y + radius),
                         columns.data(), count, cols);
        result.delta[i] = detail::fbp_rows(device, diff, dst, count, cols, os, degree);
    }
    return result;
}

const char* Stack::project(int y, const float* angles, const float* weights, const float* centre,
                           float* dst, int ny, int nx, const BackprojectParams& bp) {
    const int nd = cols * int(bp.u_scale);
    const auto unchanged = [&](const char* reason) {
        VC_TOMOGRAPHY_ON(device, backproject, centre, angles, dst, count, nd, ny, nx, bp);
        return reason;
    };
    if (!strips.main) return unchanged("insufficient_overlap");
    const auto overlap = measure(device, strips, y, count, angles, pair.advance);
    if (overlap.samples.empty()) return unchanged("incomplete_turn");
    const auto sites = candidates(angles, row(y + radius), bp);
    std::vector<Site> test;
    for (auto s : sites)
        if (s.test) test.push_back(s);
    if (test.size() < 2) return unchanged("insufficient_texture");

    std::vector<float> rows(count);
    for (int i = 0; i < count; ++i) rows[i] = row0[i] + y * slope[i];
    const int step = pair.sample_step(), samples = (count - first_sample + step - 1) / step;
    const std::size_t pitch = std::size_t(step) * cols;
    weights += std::size_t(first_sample) * cols;
    if (device != Device::CPU || step > 1) {
        host_weights.resize(std::size_t(samples) * cols);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (device == Device::CUDA) {
            const auto bytes = cols * sizeof(float);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpy2D(host_weights.data(), bytes, weights, pitch * sizeof(float),
                                                 bytes, samples, cudaMemcpyDeviceToHost));
        } else
#endif
        {
            for (int j = 0; j < samples; ++j)
                std::copy_n(weights + j * pitch, cols, host_weights.data() + std::size_t(j) * cols);
        }
        weights = host_weights.data();
    }
    const Plane p{pair, bp, count, angles, rows.data(), weights, first_sample};
    const auto baseline = render(p, sites, centre);
    const auto initial = fit(p, sites, baseline.data(), {});
    const auto coarse = geometry(p, initial);
    if (coarse.views.empty()) return unchanged("unconstrained_geometry");
    const auto refined = fit(p, sites, render(p, sites, centre, coarse).data(), initial);
    auto g = geometry(p, refined);
    if (g.views.empty()) return unchanged("unconstrained_geometry");
    const auto original = scores(sites, baseline);
    const auto global = scores(test, render(p, test, centre, g));
    Neighbours delta;
    if (relative(p, refined, sites, overlap, g)) {
        delta = neighbours(y, g, bp);
        const auto local = scores(test, render(p, test, centre, g, delta));
        if (!improves(original, local) || improves(local, global)) {
            g.field.clear();
            g.pitch = 0;
            delta = {};
        }
    }
    if (g.field.empty() && !improves(original, global)) return unchanged("validation_failed");
    VC_TOMOGRAPHY_ON(device, motion_backproject, centre, angles, dst, count, nd, ny, nx, bp, g.rays(), delta);
    return g.field.empty() ? "global" : "3d";
}

}  // namespace vc_tomography::motion
