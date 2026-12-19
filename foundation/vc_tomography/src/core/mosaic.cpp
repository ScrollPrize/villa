// vc_tomography/mosaic.hpp: the canvas (a mosaic's tiles in one sinogram, one filtered backprojection) and a mosaic
// reconstructed so from its frames.
#include "vc_tomography/mosaic.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>

#include "common/device_array.hpp"
#include "fbp_rows.hpp"
#include "common/overlap.hpp"
#include "common/interp_core.hpp"
#include "common/projector_fourier.hpp"
#include "io/json.hpp"
#include "io/json_values.hpp"
#include "io/paths.hpp"
#include "io/text_file.hpp"
#include "io/source.hpp"
#include "vc_tomography/accumulate.hpp"
#include "vc_tomography/calibration/scan.hpp"
#include "vc_tomography/calibration/solve.hpp"
#include "vc_tomography/fourier.hpp"
#include "vc_tomography/kernels.hpp"
#include "vc_tomography/projection_store.hpp"
#include "vc_tomography/reconstruction.hpp"
#include "vc_tomography/remote.hpp"
#include "vc_tomography/sino.hpp"
#ifdef VC_TOMOGRAPHY_WITH_CUDA
#include "../cuda/cuda_utils.cuh"
#endif

namespace vc_tomography {

namespace {


using detail::Array;

const Json& member(const Json& j, const char* key) {
    const Json* v = j.find(key);
    if (!v) throw Error(std::string("mosaic: the geometry calibration has no \"") + key + "\"");
    return *v;
}

}  // namespace

// ---------------------------------------------------------------- the canvas

struct MosaicCanvas::Impl {
    explicit Impl(Device d) : G(d), W(d), ws(d), ww(d), gain(d), frac(d), pad(d), filt(d), up(d), img(d), first(d), source_views(d), bin_lower(d), column_offsets(d), measured_bins(d), brackets(d), poses(d), fans(d), targets(d), opposite(d), discs(d), ordinary(d), regional_weights(d), regional_image(d), RS(d), RW(d), ref_views(d), ref_fan(d) {}
    CanvasConfig cfg;
    std::vector<CanvasTile> tiles;
    // The sinogram may include a wider reference. grid_half and out_half
    // are the padded and requested half fields in output pixels.
    int NG = 0, size = 0, half = 0, out_size = 0, out_half = 0, grid_half = 0, n = 0, stride = 0, n_slices = 0;
    double pixel_step = 1;  // output pitch in detector bins
    std::vector<double> ref_part;    // per slice: the parts of the reference's rows added so far (1 when whole)
    std::vector<double> ref_air;
    // the tiles' rows are kept until the slice is made: to compare them with each other, or with a reference
    bool compares() const { return (cfg.levels && tiles.size() > 1) || cfg.reference.cols > 0; }
    Array<float> G, W, ws, ww, gain, frac, pad, filt, up, img;
    Array<std::int32_t> first;
    Array<CanvasView> source_views;
    Array<int> bin_lower;
    Array<double> column_offsets, measured_bins;
    Array<CanvasBracket> brackets;
    Array<CanvasPose> poses;
    Array<CanvasFan> fans;
    Array<CanvasTarget> targets;
    Array<CanvasOpposite> opposite;
    Array<CanvasDisc> discs;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    cuda::DeviceBuffer<cuda::CanvasGap> clip_gaps;
#endif
    Array<float> ordinary, regional_weights, regional_image;
    Array<float> RS, RW;             // (n_slices, NG, size): the reference's weight x value and weight on the canvas' rays
    Array<ReferenceView> ref_views;
    Array<float> ref_fan;            // the reference's fan per column [rad], where it has one
    std::unique_ptr<FourierFilter> highpass;
    bool measured() const { return cfg.rebin_angles && (cfg.rebin_kernel == "measured" || cfg.rebin_kernel == "exposure"); }
    RampGeometry rg, rg_half;
    std::unique_ptr<FourierFilter> ramp;
    BackprojectParams bp;
    int degree = 0;
    int fourier_taps = 0, fourier_width = 0, fourier_height = 0;
    bool fourier_roi = false;
    std::unique_ptr<projection::kernel::spectral::Plan> fourier;
    std::vector<int> sub;            // the angles compared for the levels
    struct Kept {                    // of one tile in one slice, until the slice is made
        bool have = false;
        std::vector<float> signal;   // aligned weighted rows retained for regional FBP
        std::vector<float> w;        // (NG, stride): its weights as placed (shifted)
        std::vector<float> angles;   // original bin angles for the direct blend
        std::vector<float> sub_s;    // (sub, stride): value x weight as placed, of the angles compared
        std::vector<std::int32_t> first;
    };
    struct Made {
        bool done = false;
        int direction = 0;
        double phase = 0;  // common angular origin in radians
        int angle_sets = 0;
        std::vector<double> mean_angles;
        std::vector<CanvasOpposite> opposite;
        std::vector<double> levels;
        CanvasRelation relation;
        std::vector<float> angles;   // (NG / 2): the angle every folded row is backprojected at
        double spread = 0;
    };
    std::vector<std::vector<Kept>> kept;   // [slice][tile]
    std::vector<Made> made;

    float* slice_of(Array<float>& a, int y) { return a.data() + static_cast<std::size_t>(y) * NG * size; }
    std::vector<double> solve_levels(int y, CanvasRelation* relation, ReferenceStep* step = nullptr);
    CanvasRebin plan_rebin(const CanvasTile& tile, const float* angles, Made& slice,
                           const std::vector<int>& native_first, std::vector<int>& target_first);
    void direct_angles(int y);
    void match_overlaps(int y);
    void make(int y);
    void filter(int y, float* sums, float* weights, Array<float>& filtered, CanvasDebug* debug);
    void project(int y, SliceRoi region, const float* filtered, float* image);
    void render(int y, const SliceRoi* roi, CanvasDebug* debug, float* out, std::optional<std::size_t> device_count);
    void exposure_regions(int y, SliceRoi region, float* result);
};

MosaicCanvas::MosaicCanvas(CanvasConfig config, std::vector<CanvasTile> tiles) : impl_(std::make_unique<Impl>(config.device)) {
    Impl& I = *impl_;
    if (tiles.empty()) throw Error("mosaic canvas: no tiles");
    if (config.n_angles < 2) throw Error("mosaic canvas: a turn needs at least two angles");
    if (!(std::isfinite(config.pixel_size_m) && config.pixel_size_m > 0)) throw Error("mosaic canvas: no pixel size");
    if (config.output_pixel_size_m != 0) {
        I.pixel_step = config.output_pixel_size_m / config.pixel_size_m;
        if (!(I.pixel_step > 0 && I.pixel_step <= 1))
            throw Error("mosaic canvas: output_pixel_size_m must be positive and no larger than the detector pitch");
    }
    if (config.bp_oversample < 1 || config.bp_oversample > 8) throw Error("bp_oversample must be 1..8");
    if (config.anchor < 0 || config.anchor >= static_cast<int>(tiles.size())) throw Error("mosaic canvas: the anchor is not one of the tiles");
    if (config.rebin_kernel != "two_pass" && config.rebin_kernel != "linear" && config.rebin_kernel != "lanczos3" && config.rebin_kernel != "measured" && config.rebin_kernel != "exposure")
        throw Error("mosaic canvas: rebin_kernel expects two_pass, linear, lanczos3, measured or exposure");
    I.n = tiles[0].cols;
    double reach = 0;
    for (const CanvasTile& t : tiles) {
        if (!(std::isfinite(t.exposure_gate_rad) && t.exposure_gate_rad >= 0)) throw Error("mosaic canvas: invalid exposure gate");
        if (t.cols != I.n || t.cols < 2) throw Error("mosaic canvas: the tiles' rows must have one width");
        if (!t.fan.empty() && (static_cast<int>(t.fan.size()) != I.n ||
            !std::all_of(t.fan.begin(), t.fan.end(), [](float a) { return std::isfinite(a); }))) throw Error("mosaic canvas: invalid per-column fan");
        if (config.rebin_angles && config.rebin_kernel != "two_pass") {
            const double radius = std::hypot(t.ax, t.ay);
            for (std::size_t c = 1; c < t.fan.size(); ++c)
                if (radius * std::abs(static_cast<double>(t.fan[c]) - t.fan[c - 1]) >= 1)
                    throw Error("mosaic canvas: column fan does not guarantee an invertible detector mapping");
        }
        reach = std::max(reach, std::hypot(t.ax, t.ay) + std::max(t.rot_center, t.cols - 1 - t.rot_center));
    }
    I.cfg = std::move(config);
    if (!I.measured() && I.cfg.n_angles % 2) throw Error("mosaic canvas: folding opposite rows needs an even number of angles");
    const CanvasReference& ref = I.cfg.reference;
    double ref_reach = 0;
    if (ref.cols) {
        if (!I.measured()) throw Error("mosaic canvas: a reference needs the measured or the exposure rebin kernel");
        if (ref.cols < 2 || ref.n_angles < 2) throw Error("mosaic canvas: the reference's rows need two columns and two angles at least");
        if (!(std::isfinite(ref.rot_center) && ref.rot_center >= 0 && ref.rot_center <= ref.cols - 1)) throw Error("mosaic canvas: the reference's axis is not in its rows");
        if (!(std::isfinite(ref.pixel_ratio) && ref.pixel_ratio >= 1)) throw Error("mosaic canvas: the reference's pixel is the canvas' or coarser (pixel_ratio 1 or more)");
        if (!(ref.share > 0 && ref.share <= 1)) throw Error("mosaic canvas: the reference's share is in (0, 1]");
        if (ref.taper < 0 || 2 * ref.taper >= ref.cols) throw Error("mosaic canvas: the reference's taper does not fit its rows");
        if (!(std::isfinite(ref.ax) && std::isfinite(ref.ay))) throw Error("mosaic canvas: the reference has no place");
        if (!(ref.share * 0.5 > I.cfg.mend_threshold)) throw Error("mosaic canvas: the reference's share is below what counts as recorded (mend_threshold)");
        if (!(std::isfinite(ref.slack) && ref.slack >= 0)) throw Error("mosaic canvas: the reference's slack is 0 or more");
        if (!ref.fan.empty() && (static_cast<int>(ref.fan.size()) != ref.cols || !std::all_of(ref.fan.begin(), ref.fan.end(), [](float a) { return std::isfinite(a); })))
            throw Error("mosaic canvas: the reference's fan is one finite angle per column of its rows");
        ref_reach = std::hypot(ref.ax, ref.ay) + ref.pixel_ratio * std::max(ref.rot_center, ref.cols - 1 - ref.rot_center) + ref.slack;
        if (!ref.fan.empty()) I.ref_fan.put(ref.fan.data(), ref.fan.size());
    }
    I.tiles = std::move(tiles);
    I.NG = I.cfg.n_angles;
    if (I.cfg.half <= 0) I.cfg.half = static_cast<int>(std::ceil(reach)) + 1;
    I.half = std::max(I.cfg.half, ref.cols ? static_cast<int>(std::ceil(ref_reach)) + 1 : 0);
    if (I.half / I.pixel_step > (std::numeric_limits<int>::max() - 1) / 2)
        throw Error("mosaic canvas: output grid is too large");
    I.grid_half = static_cast<int>(std::floor(I.half / I.pixel_step));
    I.out_half = static_cast<int>(std::floor(I.cfg.half / I.pixel_step));
    I.out_size = 2 * I.out_half + 1;
    I.size = 2 * I.half + 1;
    I.stride = shift_row_stride(I.n);
    // the weight's fall at either end of a tile's rows
    std::vector<float> gain(static_cast<std::size_t>(I.n), 1.f);
    const int taper = std::min(I.cfg.taper, I.n / 2);
    for (int c = 0; c < taper; ++c) {
        const float g = static_cast<float>(0.5 - 0.5 * std::cos(M_PI * (c + 0.5) / taper));
        gain[static_cast<std::size_t>(c)] = g, gain[static_cast<std::size_t>(I.n - 1 - c)] = g;
    }
    I.gain.put(gain.data(), gain.size());
    // one ramp over rows as wide as the canvas, the axis at their middle; half the turn is backprojected
    I.rg = ramp_geometry(I.size, I.NG, static_cast<float>(I.half), 1, false, I.measured());
    I.rg_half = I.rg;
    I.rg_half.n_proj = I.NG / 2;
    auto ramp = ramp_filter_spec(I.rg, ramp_scale(I.NG, false), I.cfg.ramp_filter_name, I.cfg.ramp_filter_par);
    if (!I.cfg.ramp_gain.empty()) {
        const auto gain = projection::kernel::spectral::sample_gain(I.cfg.ramp_gain, ramp.filter.size());
        for (std::size_t k = 0; k < gain.size(); ++k) {
            ramp.filter[k] *= gain[k];
            if (!std::isfinite(ramp.filter[k])) throw Error("mosaic canvas: ramp gain overflow");
        }
    }
    I.ramp = make_fourier_filter(I.cfg.device, ramp);
    if (I.cfg.rebin_angles && I.cfg.rebin_kernel == "exposure" && I.tiles.size() > 1 &&
        std::all_of(I.tiles.begin(), I.tiles.end(), [](const CanvasTile& t) { return t.exposure_gate_rad > 0; })) {
        if (!(I.cfg.exposure_fade > 0)) throw Error("mosaic canvas: expected a positive regional taper");
        I.highpass = make_fourier_filter(I.cfg.device, band_filter_spec(1, 1, I.size, .04, .10));
    }
    I.cfg.quadratic_overlap = I.cfg.quadratic_overlap && I.highpass && I.cfg.levels &&
                              !I.cfg.reference.cols && I.n >= overlap::Span::min_width;
    I.bp.rot_center = static_cast<float>(I.half);
    I.bp.center = static_cast<float>(I.half);
    I.bp.scale = static_cast<float>(1.0 / (I.cfg.pixel_size_m * 1e2));
    I.bp.clip_outer_circle = false;
    I.fourier_roi = I.cfg.bp_interp == "fourier4_roi" || I.cfg.bp_interp == "fourier6_roi";
    if (I.fourier_roi || I.cfg.bp_interp == "fourier4" || I.cfg.bp_interp == "fourier6") {
        I.fourier_taps = I.cfg.bp_interp.starts_with("fourier4") ? 4 : 6;
    } else {
        if (I.pixel_step != 1) throw Error("mosaic canvas: a finer output pitch requires a Fourier backprojector");
        I.bp.interp = interp_from_name(I.cfg.bp_interp);
        I.bp.u_scale = static_cast<float>(I.cfg.bp_oversample);
        I.degree = interp_core::spline_degree(I.bp.interp);
    }
    for (int g = 0; g < I.NG; g += std::max(1, I.cfg.level_step)) I.sub.push_back(g);
}

MosaicCanvas::~MosaicCanvas() = default;
int MosaicCanvas::size() const { return impl_->out_size; }
int MosaicCanvas::tile_columns() const { return impl_->n; }
int MosaicCanvas::sinogram_size() const { return impl_->size; }
bool MosaicCanvas::exposure_weighted() const { return bool(impl_->highpass); }
int MosaicCanvas::half() const { return impl_->out_half; }
const CanvasConfig& MosaicCanvas::config() const { return impl_->cfg; }

void MosaicCanvas::begin(int n_slices) {
    Impl& I = *impl_;
    if (n_slices < 1) throw Error("mosaic canvas: a chunk of no slices");
    I.n_slices = n_slices;
    const std::size_t all = static_cast<std::size_t>(n_slices) * I.NG * I.size;
    I.G.zero(all);
    I.W.zero(all);
    I.kept.assign(static_cast<std::size_t>(n_slices), std::vector<Impl::Kept>(I.tiles.size()));
    I.made.assign(static_cast<std::size_t>(n_slices), Impl::Made{});
    I.ref_part.assign(static_cast<std::size_t>(n_slices), 0.0);
    I.ref_air.assign(static_cast<std::size_t>(n_slices), 0.0);
    if (I.cfg.reference.cols) {
        I.RS.zero(all);
        I.RW.zero(all);
    }
}

void MosaicCanvas::add_view_angles(int y, const float* angles) {
    Impl& I = *impl_;
    if (!I.measured() || y < 0 || y >= I.n_slices) throw Error("mosaic: expected a measured-mode slice");
    auto& m = I.made[y];
    if (m.direction || m.done) throw Error("mosaic: supply target angles before adding rows");
    for (int r = 0; r < I.NG; ++r)
        if (!std::isfinite(angles[r])) throw Error("mosaic: nonfinite target angle");
    m.mean_angles.resize(I.NG);
    ++m.angle_sets;
    for (int r = 0; r < I.NG; ++r) {
        double& a = m.mean_angles[r];
        a = m.angle_sets == 1 ? angles[r] : a + std::remainder(angles[r] - a, 2 * M_PI) / m.angle_sets;
    }
}

CanvasRebin MosaicCanvas::Impl::plan_rebin(const CanvasTile& t, const float* angles, Made& slice,
                                          const std::vector<int>& native_first, std::vector<int>& target_first) {
    // A uniform physical grid shared by every tile. Work in bin units for
    // the periodic angular lookup. The second half is exactly conjugate.
    const bool native = this->measured();
    if (native && slice.mean_angles.empty()) slice.mean_angles.assign(angles, angles + NG);
    if (!slice.direction) {
        double travel = 0;
        for (int r = 1; r < NG; ++r)
            travel += std::remainder(static_cast<double>(angles[r]) - angles[r - 1], 2 * M_PI);
        if (NG == 2) travel = static_cast<double>(angles[1]) - angles[0];
        slice.direction = travel >= 0 ? 1 : -1;
        // Minimize the angular displacement of the first tile's views to the
        // uniform grid. Unwrap residuals against its first bin, including
        // acquisitions whose mean phase straddles the half-bin boundary.
        const double bin_width = slice.direction * 2 * M_PI / NG;
        double residual = 0;
        for (int r = 0; r < NG; ++r)
            residual += std::remainder((angles[r] - static_cast<double>(angles[0])) / bin_width - r, static_cast<double>(NG));
        slice.phase = angles[0] + bin_width * residual / NG;
    }
    const double step = slice.direction * 2 * M_PI / NG;
    const auto wrap = [this](double bin) {
        double v = std::fmod(bin, static_cast<double>(NG));
        if (v < 0) v += NG;
        return v < NG ? v : 0.0;
    };
    const auto bin_of = [&](double a, int r) {
        return a == static_cast<float>(slice.phase + r * step) ? double(r) : wrap((a - slice.phase) / step);
    };
    std::vector<double> measured(NG);
    std::vector<CanvasView> views(NG + 2);
    for (int r = 0; r < NG; ++r) {
        const double bin = bin_of(angles[r], r);
        measured[r] = bin;
        views[r + 1] = {bin, r};
        slice.spread = std::max(slice.spread, std::fabs(std::remainder(bin - (native ? bin_of(slice.mean_angles[r], r) : r), static_cast<double>(NG))));
    }
    std::sort(views.begin() + 1, views.end() - 1, [](CanvasView a, CanvasView b) {
        return a.bin < b.bin || (a.bin == b.bin && a.row < b.row);
    });
    views.front() = {views[NG].bin - NG, views[NG].row};
    views.back() = {views[1].bin + NG, views[1].row};
    std::vector<int> lower(NG);
    int k = 0;
    for (int r = 0; r < NG; ++r) {
        while (views[k + 1].bin <= r) ++k;
        lower[r] = k;
    }
    CanvasRebin grid{};
    const bool gather = cfg.rebin_kernel != "two_pass";
    if (gather || !t.fan.empty()) {
        source_views.put(views.data(), views.size());
        bin_lower.put(lower.data(), lower.size());
    }
    if (!gather && !t.fan.empty()) {
        measured_bins.put(measured.data(), measured.size());
        std::vector<double> fan_bins(t.fan.size());
        std::transform(t.fan.begin(), t.fan.end(), fan_bins.begin(), [&](float fan) { return wrap(fan / step); });
        column_offsets.put(fan_bins.data(), fan_bins.size());
        grid = {source_views.data(), bin_lower.data(), column_offsets.data(), measured_bins.data()};
    }

    std::vector<CanvasTarget> target(gather ? NG : 0);
    for (int r = 0; r < NG; ++r) {
        const double a = native ? slice.mean_angles[r] : slice.phase + r * step;
        const double origin = half - t.rot_center + t.ax * std::cos(a) + t.ay * std::sin(a);
        target_first[r] = static_cast<int>(std::floor(origin));
        if (gather) target[r] = {target_first[r], origin - target_first[r], native ? bin_of(a, r) : double(r)};
    }
    if (gather) {
        std::vector<CanvasPose> source(NG);
        for (int r = 0; r < NG; ++r) {
            const double cs = std::cos(static_cast<double>(angles[r])), sn = std::sin(static_cast<double>(angles[r]));
            const double projection = t.ax * cs + t.ay * sn;
            source[r] = {native_first[r], half - t.rot_center + projection - native_first[r],
                         projection, -t.ax * sn + t.ay * cs};
        }
        std::vector<CanvasFan> columns;
        columns.reserve(t.fan.size());
        for (double angle : t.fan)
            columns.push_back({angle / step, std::cos(angle) - 1, std::sin(angle)});
        poses.put(source.data(), NG);
        targets.put(target.data(), NG);
        fans.put(columns.data(), columns.size());
        return grid;
    }
    std::vector<CanvasBracket> br(NG);
    for (int r = 0; r < NG; ++r) {
        const CanvasView lo = views[lower[r]], hi = views[lower[r] + 1];
        br[r] = {lo.row, hi.row, target_first[r] - native_first[lo.row], target_first[r] - native_first[hi.row],
                 static_cast<float>((r - lo.bin) / (hi.bin - lo.bin))};
    }
    brackets.put(br.data(), br.size());
    return grid;
}

void MosaicCanvas::add(int tile, int y, const float* rows, const float* weights, const float* angles) {
    Impl& I = *impl_;
    if (tile < 0 || tile >= static_cast<int>(I.tiles.size()) || y < 0 || y >= I.n_slices) throw Error("mosaic canvas: no such tile or slice");
    if (I.made[static_cast<std::size_t>(y)].done) throw Error("mosaic canvas: the slice is made; nothing more is added to it");
    Impl::Kept& K = I.kept[static_cast<std::size_t>(y)][static_cast<std::size_t>(tile)];
    if (K.have) throw Error("mosaic canvas: a tile's rows of a slice are added once");
    const CanvasTile& t = I.tiles[static_cast<std::size_t>(tile)];
    const int NG = I.NG, n = I.n, stride = I.stride;
    // where the tile's column 0 falls on the canvas at every row's angle: whole columns, and the fraction its rows are delayed by
    K.first.resize(static_cast<std::size_t>(NG));
    std::vector<float> frac(NG);
    for (int r = 0; r < NG; ++r) {
        if (!std::isfinite(angles[r])) throw Error("mosaic canvas: nonfinite view angle");
        const double x = I.half - t.rot_center + t.ax * std::cos(static_cast<double>(angles[r])) + t.ay * std::sin(static_cast<double>(angles[r]));
        K.first[r] = static_cast<int>(std::floor(x));
        frac[r] = static_cast<float>(x - K.first[r]);
    }
    CanvasRebin grid{};
    if (I.cfg.rebin_angles) {
        const std::vector<int> native_first = K.first;
        grid = I.plan_rebin(t, angles, I.made[y], native_first, K.first);
    } else K.angles.assign(angles, angles + NG);
    I.first.put(K.first.data(), K.first.size());
    I.frac.put(frac.data(), frac.size());
    const std::size_t rown = static_cast<std::size_t>(NG) * stride;
    I.ws.ensure(rown);
    I.ww.ensure(rown);
    // Reuse the ramp's scratch for the native rows during angular rebinning.
    // The direct blend writes straight to the buffers consumed by place_rows.
    float* native_s = I.ws.data();
    float* native_w = I.ww.data();
    if (I.cfg.rebin_angles) {
        I.pad.ensure(rown);
        I.filt.ensure(rown);
        native_s = I.pad.data();
        native_w = I.filt.data();
    }
    const bool gather = I.cfg.rebin_angles && I.cfg.rebin_kernel != "two_pass";
    const CanvasGather rays{I.source_views.data(), I.bin_lower.data(), I.poses.data(), t.fan.empty() ? nullptr : I.fans.data(),
                            I.targets.data(), I.cfg.rebin_kernel == "lanczos3" || I.measured()};
    float* G = I.slice_of(I.G, y);
    float* W = I.slice_of(I.W, y);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (I.cfg.device == Device::CUDA) {
        if (grid.fan) cuda::rebin_tile_rows(grid, rows, weights, I.gain.data(), NG, n, stride, native_s, native_w);
        else cuda::tile_rows(rows, weights, I.gain.data(), NG, n, stride, native_s, native_w);
        cuda::shift_rows(native_s, NG, n, 0.f, nullptr, I.frac.data());
        cuda::shift_rows(native_w, NG, n, 0.f, nullptr, I.frac.data());
        if (gather) cuda::gather_rows(rays, native_s, native_w, NG, n, stride, I.ws.data(), I.ww.data());
        else if (I.cfg.rebin_angles) cuda::rebin_placed_rows(I.brackets.data(), native_s, native_w, NG, n, stride, I.ws.data(), I.ww.data());
        cuda::place_rows(I.ws.data(), I.first.data(), 1.f, false, NG, n, stride, G, I.size);
        cuda::place_rows(I.ww.data(), I.first.data(), 1.f, true, NG, n, stride, W, I.size);
    } else
#endif
    {
        if (grid.fan) cpu::rebin_tile_rows(grid, rows, weights, I.gain.data(), NG, n, stride, native_s, native_w);
        else cpu::tile_rows(rows, weights, I.gain.data(), NG, n, stride, native_s, native_w);
        cpu::shift_rows(native_s, NG, n, 0.f, I.frac.data());
        cpu::shift_rows(native_w, NG, n, 0.f, I.frac.data());
        if (gather) cpu::gather_rows(rays, native_s, native_w, NG, n, stride, I.ws.data(), I.ww.data());
        else if (I.cfg.rebin_angles) cpu::rebin_placed_rows(I.brackets.data(), native_s, native_w, NG, n, stride, I.ws.data(), I.ww.data());
        cpu::place_rows(I.ws.data(), I.first.data(), 1.f, false, NG, n, stride, G, I.size);
        cpu::place_rows(I.ww.data(), I.first.data(), 1.f, true, NG, n, stride, W, I.size);
    }
    // kept on the host until the slice is made: the weights as placed (a level is added through them, and the
    // angles are averaged by them), and of the angles compared the values
    if (I.highpass || !I.cfg.rebin_angles || I.compares()) {
        K.w.resize(rown);
        I.ww.get(K.w.data(), rown);
    }
    if (!I.highpass && I.compares()) {
        K.sub_s.resize(I.sub.size() * static_cast<std::size_t>(stride));
        for (std::size_t q = 0; q < I.sub.size(); ++q) I.ws.get(K.sub_s.data() + q * stride, static_cast<std::size_t>(stride), static_cast<std::size_t>(I.sub[q]) * stride);
    }
    if (I.highpass) {
        K.signal.resize(rown);
        I.ws.get(K.signal.data(), rown);
    }
    K.have = true;
}

void MosaicCanvas::add_reference(int y, const float* rows, const float* weights, const float* angles, double part) {
    Impl& I = *impl_;
    const CanvasReference& ref = I.cfg.reference;
    if (!ref.cols) throw Error("mosaic canvas: no reference was configured");
    if (y < 0 || y >= I.n_slices) throw Error("mosaic canvas: no such slice");
    Impl::Made& M = I.made[static_cast<std::size_t>(y)];
    if (M.done) throw Error("mosaic canvas: the slice is made; nothing more is added to it");
    if (!(part > 0 && part <= 1)) throw Error("mosaic canvas: a part of the reference's rows is in (0, 1]");
    if (I.ref_part[static_cast<std::size_t>(y)] + part > 1 + 1e-9) throw Error("mosaic canvas: the reference's rows of a slice are added once (its parts add up to 1)");
    const int NG = I.NG, n_ref = ref.n_angles, n = ref.cols;
    if (static_cast<int>(M.mean_angles.size()) != NG) throw Error("mosaic canvas: the reference's rows are added after the slice's view angles or its first tile");
    // the reference's turn: t[i] the angle travelled from its first row to row i, in the direction it turns
    double travel = 0;
    for (int i = 0; i < n_ref; ++i) {
        if (!std::isfinite(angles[i])) throw Error("mosaic canvas: nonfinite reference angle");
        if (i) travel += std::remainder(static_cast<double>(angles[i]) - angles[i - 1], 2 * M_PI);
    }
    const double direction = travel >= 0 ? 1.0 : -1.0;
    std::vector<double> t(static_cast<std::size_t>(n_ref) + 1, 0.0);
    for (int i = 1; i < n_ref; ++i) {
        t[i] = t[i - 1] + direction * std::remainder(static_cast<double>(angles[i]) - angles[i - 1], 2 * M_PI);
        if (!(t[i] > t[i - 1])) throw Error("mosaic canvas: the reference's rows do not turn one way");
    }
    if (!(t[n_ref - 1] < 2 * M_PI)) throw Error("mosaic canvas: the reference's rows are more than one turn");
    t[n_ref] = 2 * M_PI;
    const auto row_of = [&](double a) {
        double tau = std::fmod(direction * (a - angles[0]), 2 * M_PI);
        if (tau < 0) tau += 2 * M_PI;
        const int i = std::clamp(static_cast<int>(std::upper_bound(t.begin(), t.end(), tau) - t.begin()) - 1, 0, n_ref - 1);
        const double p = i + (tau - t[i]) / (t[i + 1] - t[i]);
        return p < n_ref ? p : 0.0;
    };
    std::vector<ReferenceView> views(static_cast<std::size_t>(NG));
    for (int r = 0; r < NG; ++r) {
        const double a = M.mean_angles[r];
        views[r] = {row_of(a), row_of(a + M_PI), I.half + ref.ax * std::cos(a) + ref.ay * std::sin(a)};
    }
    I.ref_views.put(views.data(), views.size());
    const float share = static_cast<float>(part);
    // its fan: column c of the row at angle th holds the parallel ray of angle th - fan[c] (as a tile's columns do),
    // so the ray of angle a is in the row fan[c] further on: fan[c] x (rows per radian) rows, in the sense it turns
    const float* fan = ref.fan.empty() ? nullptr : I.ref_fan.data();
    const double fan_rows = direction * n_ref / (2 * M_PI);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (I.cfg.device == Device::CUDA)
        cuda::reference_rows(I.ref_views.data(), rows, weights, fan, fan_rows, n_ref, n, ref.rot_center, 1.0 / ref.pixel_ratio, ref.taper, NG, I.size, share, I.slice_of(I.RS, y), I.slice_of(I.RW, y));
    else
#endif
        cpu::reference_rows(I.ref_views.data(), rows, weights, fan, fan_rows, n_ref, n, ref.rot_center, 1.0 / ref.pixel_ratio, ref.taper, NG, I.size, share, I.slice_of(I.RS, y), I.slice_of(I.RW, y));
    // air: the median over the angles compared of the mean of the outermost columns of its rows (inside the taper),
    // at the end or ends furthest from its axis: rays that miss a sample its field holds
    double air = ref.air;
    if (!std::isfinite(air)) {
        const int band = std::max(4, n / 100), step = std::max(1, I.cfg.level_step);
        const double reach = std::max(ref.rot_center, n - 1 - ref.rot_center);
        std::vector<int> ends;   // the first column of each band
        if (ref.rot_center >= 0.98 * reach) ends.push_back(ref.taper);
        if (n - 1 - ref.rot_center >= 0.98 * reach) ends.push_back(n - ref.taper - band);
        std::vector<float> v(static_cast<std::size_t>(band)), w(static_cast<std::size_t>(band));
        std::vector<double> means;
        const auto fetch = [&](const float* from, float* to) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            if (I.cfg.device == Device::CUDA) {
                VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpy(to, from, static_cast<std::size_t>(band) * sizeof(float), cudaMemcpyDeviceToHost));
                return;
            }
#endif
            std::memcpy(to, from, static_cast<std::size_t>(band) * sizeof(float));
        };
        for (int i = 0; i < n_ref; i += step)
            for (int c0 : ends) {
                if (c0 < 0 || c0 + band > n) continue;
                fetch(rows + static_cast<std::size_t>(i) * n + c0, v.data());
                fetch(weights + static_cast<std::size_t>(i) * n + c0, w.data());
                double num = 0, den = 0;
                for (int c = 0; c < band; ++c)
                    if (w[c] > 0) num += static_cast<double>(w[c]) * v[c], den += w[c];
                if (den > 0) means.push_back(num / den);
            }
        if (means.empty()) throw Error("mosaic canvas: the reference recorded nothing at the outer end of its rows; its air value cannot be measured");
        std::nth_element(means.begin(), means.begin() + static_cast<std::ptrdiff_t>(means.size() / 2), means.end());
        air = means[means.size() / 2];
    }
    I.ref_air[static_cast<std::size_t>(y)] += part * air;
    I.ref_part[static_cast<std::size_t>(y)] += part;
}

void MosaicCanvas::clear_reference(int y) {
    Impl& I = *impl_;
    if (!I.cfg.reference.cols) throw Error("mosaic canvas: no reference was configured");
    if (y < 0 || y >= I.n_slices) throw Error("mosaic canvas: no such slice");
    if (I.made[static_cast<std::size_t>(y)].done) throw Error("mosaic canvas: the slice is made");
    const std::size_t all = static_cast<std::size_t>(I.NG) * I.size;
    I.RS.zero_at(static_cast<std::size_t>(y) * all, all);
    I.RW.zero_at(static_cast<std::size_t>(y) * all, all);
    I.ref_part[static_cast<std::size_t>(y)] = 0, I.ref_air[static_cast<std::size_t>(y)] = 0;
}

void MosaicCanvas::move_reference(double ax, double ay, double pixel_ratio) {
    Impl& I = *impl_;
    CanvasReference& ref = I.cfg.reference;
    if (!ref.cols) throw Error("mosaic canvas: no reference was configured");
    if (!(std::isfinite(ax) && std::isfinite(ay) && std::isfinite(pixel_ratio) && pixel_ratio >= 1)) throw Error("mosaic canvas: the reference's place is finite, its pixel the canvas' or coarser");
    for (double part : I.ref_part)
        if (part != 0) throw Error("mosaic canvas: a slice holds rows of the reference from its place before (clear_reference)");
    const double reach = std::hypot(ax, ay) + pixel_ratio * std::max(ref.rot_center, ref.cols - 1 - ref.rot_center);
    if (static_cast<int>(std::ceil(reach)) + 1 > I.half) throw Error("mosaic canvas: the reference's rows would reach beyond the sinogram the canvas was made with (CanvasReference::slack)");
    ref.ax = ax, ref.ay = ay, ref.pixel_ratio = pixel_ratio;
}

CanvasRelation MosaicCanvas::compare_reference(int y, ReferenceStep* step) {
    Impl& I = *impl_;
    if (!I.cfg.reference.cols) throw Error("mosaic canvas: no reference was configured");
    if (y < 0 || y >= I.n_slices) throw Error("mosaic canvas: no such slice");
    if (I.made[static_cast<std::size_t>(y)].done) throw Error("mosaic canvas: the slice is made; its relation is relation()");
    if (std::fabs(I.ref_part[static_cast<std::size_t>(y)] - 1) > 1e-6) throw Error("mosaic canvas: the slice has no rows of the reference, or a part of them");
    CanvasRelation relation;
    I.solve_levels(y, &relation, step);
    return relation;
}

// One level per tile: over the rays two tiles both recorded at one angle (weights above kShared on both), the
// weighted mean of the difference of their values is the difference of their levels; least squares over the pairs,
// each by the weight it was measured with, the anchor's level 0. A tile that shares no ray with another keeps 0.
//
// With a reference (relation not null), in the same system: over the rays a tile and the reference both recorded,
//   value_tile + level_tile = gain h + curve h^2,   h = the reference's value - air
// every ray by the product of the two weights. A tile's rays enter as the Cholesky factor of their normal equations
// (the same least squares in three rows). The levels are then absolute: no tile that shares rays with the reference,
// or with a tile that does, is held at 0.
//
// With `step`: the reference's rows moved along the columns by d(a, x) = ax cos a + ay sin a + e x (x: the column
// from its axis) read h - h' d on a ray, h' their slope along the columns, and leave the residual r + F'(h) h' d
// (F the relation). The step is the least squares of that over the same rays, levels and relation held.
std::vector<double> MosaicCanvas::Impl::solve_levels(int y, CanvasRelation* relation, ReferenceStep* step) {
    constexpr float kShared = 0.05f;   // a weight map is 1 where the flat is brightest
    constexpr int kLeast = 50;         // columns of an angle
    const std::size_t T = tiles.size();
    const std::vector<Kept>& K = kept[static_cast<std::size_t>(y)];
    std::vector<double> levels(T, 0.0);
    struct Pair {
        std::size_t i, j;
        double num = 0, den = 0;
    };
    std::vector<Pair> pairs;
    for (std::size_t i = 0; i < T; ++i)
        for (std::size_t j = i + 1; j < T; ++j)
            if (K[i].have && K[j].have && std::hypot(tiles[i].ax - tiles[j].ax, tiles[i].ay - tiles[j].ay) < 2.0 * n) pairs.push_back({i, j});
#pragma omp parallel for schedule(dynamic)
    for (std::ptrdiff_t p = 0; p < static_cast<std::ptrdiff_t>(pairs.size()); ++p) {
        Pair& P = pairs[static_cast<std::size_t>(p)];
        const Kept &A = K[P.i], &B = K[P.j];
        for (std::size_t q = 0; q < sub.size(); ++q) {
            const std::size_t g = static_cast<std::size_t>(sub[q]);
            const int fa = A.first[g], fb = B.first[g], lo = std::max(fa, fb), hi = std::min(fa, fb) + n;
            if (hi - lo < kLeast) continue;
            const std::size_t row = g * stride;
            const float *wa = A.w.data() + row, *wb = B.w.data() + row;
            const float* sa = highpass ? A.signal.data() + row : A.sub_s.data() + q * stride;
            const float* sb = highpass ? B.signal.data() + row : B.sub_s.data() + q * stride;
            double num = 0, den = 0;
            int m = 0;
            for (int c = lo; c < hi; ++c) {
                const float a = wa[c - fa], b = wb[c - fb];
                if (!(a > kShared && b > kShared)) continue;
                const double w = static_cast<double>(a) * b;
                num += w * (static_cast<double>(sb[c - fb]) / b - static_cast<double>(sa[c - fa]) / a);
                den += w;
                ++m;
            }
            if (m >= kLeast) P.num += num, P.den += den;
        }
    }
    // the reference: every tile's rays against it
    const int terms = relation ? (cfg.reference.curve ? 2 : 1) : 0, dim = 1 + terms;
    struct Against {
        double M[3][3] = {}, m[3] = {}, tt = 0, den = 0;
        std::size_t rays = 0;
    };
    std::vector<Against> against(relation ? T : 0);
    std::vector<float> hs, hw;   // the reference's rows of the angles compared
    if (relation) {
        const std::size_t all = static_cast<std::size_t>(NG) * size;
        hs.resize(sub.size() * static_cast<std::size_t>(size)), hw.resize(hs.size());
        for (std::size_t q = 0; q < sub.size(); ++q) {
            const std::size_t from = static_cast<std::size_t>(y) * all + static_cast<std::size_t>(sub[q]) * size;
            RS.get(hs.data() + q * size, static_cast<std::size_t>(size), from);
            RW.get(hw.data() + q * size, static_cast<std::size_t>(size), from);
        }
        const double air = ref_air[static_cast<std::size_t>(y)];
#pragma omp parallel for schedule(dynamic)
        for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(T); ++k) {
            const Kept& A = K[static_cast<std::size_t>(k)];
            if (!A.have) continue;
            Against& S = against[static_cast<std::size_t>(k)];
            for (std::size_t q = 0; q < sub.size(); ++q) {
                const std::size_t g = static_cast<std::size_t>(sub[q]), row = g * stride;
                const int f = A.first[g];
                const float* wa = A.w.data() + row;
                const float* sa = highpass ? A.signal.data() + row : A.sub_s.data() + q * stride;
                const float *rs = hs.data() + q * size, *rw = hw.data() + q * size;
                for (int c = std::max(0, -f); c < n && f + c < size; ++c) {
                    const float a = wa[c], b = rw[f + c];
                    if (!(a > kShared && b > kShared)) continue;
                    const double w = static_cast<double>(a) * b, h = static_cast<double>(rs[f + c]) / b - air, t = -static_cast<double>(sa[c]) / a;
                    const double d[3] = {1.0, -h, -h * h};
                    for (int i = 0; i < dim; ++i) {
                        for (int j = i; j < dim; ++j) S.M[i][j] += w * d[i] * d[j];
                        S.m[i] += w * d[i] * t;
                    }
                    S.tt += w * t * t, S.den += w;
                    ++S.rays;
                }
            }
        }
    }
    calibration::LinearProblem problem;
    problem.unknowns = T + static_cast<std::size_t>(terms);
    std::vector<std::size_t> parent(T + 1);   // the last: the reference
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](std::size_t i) {
        while (i != parent[i]) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (const Pair& P : pairs) {
        if (!(P.den > 0)) continue;
        const auto i = root(P.i), j = root(P.j);
        parent[std::max(i, j)] = std::min(i, j);
        const double s = std::sqrt(P.den);
        const std::int64_t e = static_cast<std::int64_t>(problem.y.size());
        problem.row.push_back(e), problem.col.push_back(static_cast<std::int64_t>(P.i)), problem.value.push_back(s);    // level_i - level_j = mean(value_j - value_i)
        problem.row.push_back(e), problem.col.push_back(static_cast<std::int64_t>(P.j)), problem.value.push_back(-s);
        problem.y.push_back(s * P.num / P.den);
    }
    for (std::size_t k = 0; k < against.size(); ++k) {
        Against& S = against[k];
        if (S.rays < static_cast<std::size_t>(kLeast)) continue;
        {
            const auto i = root(k), j = root(T);
            parent[std::max(i, j)] = std::min(i, j);
        }
        // M = R' R (upper R; a pivot at nothing leaves its unknown to the other equations), z = R'^-1 m: |R x - z|^2 is
        // these rays' sum of squares up to a constant
        double R[3][3] = {}, z[3] = {};
        for (int i = 0; i < dim; ++i) {
            double pivot = S.M[i][i];
            for (int q = 0; q < i; ++q) pivot -= R[q][i] * R[q][i];
            if (!(pivot > 1e-12 * S.M[i][i])) continue;
            R[i][i] = std::sqrt(pivot);
            for (int j = i + 1; j < dim; ++j) {
                double v = S.M[i][j];
                for (int q = 0; q < i; ++q) v -= R[q][i] * R[q][j];
                R[i][j] = v / R[i][i];
            }
            double v = S.m[i];
            for (int q = 0; q < i; ++q) v -= R[q][i] * z[q];
            z[i] = v / R[i][i];
        }
        const std::int64_t column[3] = {static_cast<std::int64_t>(k), static_cast<std::int64_t>(T), static_cast<std::int64_t>(T + 1)};
        for (int i = 0; i < dim; ++i) {
            if (!(R[i][i] > 0)) continue;
            const std::int64_t e = static_cast<std::int64_t>(problem.y.size());
            for (int j = i; j < dim; ++j) problem.row.push_back(e), problem.col.push_back(column[j]), problem.value.push_back(R[i][j]);
            problem.y.push_back(z[i]);
        }
    }
    if (relation && root(T) == T) throw Error("mosaic canvas: the reference shares no ray with a tile");
    if (problem.y.empty()) return levels;
    // Each connected group measures relative levels and needs one reference: the reference itself, where the group
    // holds it (its air is 0), else a tile held at 0.
    const auto anchored = root(cfg.anchor);
    const std::size_t with_reference = relation ? root(T) : T + 1;
    for (std::size_t k = 0; k < T; ++k) {
        if (relation && !cfg.levels) problem.fixed.push_back(static_cast<std::int64_t>(k));   // no levels asked for: the relation alone
        else if (parent[k] == k && k != with_reference) problem.fixed.push_back(k == anchored ? cfg.anchor : k);
    }
    problem.fixed_value.assign(problem.fixed.size(), 0.0);
    const calibration::LinearSolution found = calibration::solve_linear(problem);
    if (!relation) {
        if (found.usable && found.x.size() == T) levels = found.x;
        return levels;
    }
    if (!found.usable || found.x.size() != T + static_cast<std::size_t>(terms)) throw Error("mosaic canvas: what relates the reference to the tiles could not be solved: " + found.message);
    levels.assign(found.x.begin(), found.x.begin() + static_cast<std::ptrdiff_t>(T));
    relation->air = ref_air[static_cast<std::size_t>(y)];
    relation->gain = found.x[T];
    relation->curve = terms == 2 ? found.x[T + 1] : 0.0;
    double sse = 0, den = 0;
    relation->rays = 0;
    for (std::size_t k = 0; k < against.size(); ++k) {
        const Against& S = against[k];
        if (S.rays < static_cast<std::size_t>(kLeast)) continue;
        const double x[3] = {levels[k], relation->gain, relation->curve};
        double q = S.tt;
        for (int i = 0; i < dim; ++i) {
            q -= 2 * x[i] * S.m[i];
            for (int j = 0; j < dim; ++j) q += x[i] * x[j] * S.M[std::min(i, j)][std::max(i, j)];
        }
        sse += q, den += S.den, relation->rays += S.rays;
    }
    relation->residual = den > 0 ? std::sqrt(std::max(0.0, sse / den)) : 0.0;
    if (!step) return levels;
    const int unknowns = step->with_ratio ? 3 : 2;
    const int apart = std::max(1, static_cast<int>(std::lround(cfg.reference.pixel_ratio / 2)));   // the slope: over the reference's own pixel
    const double air = relation->air, gain = relation->gain, curve = relation->curve;
    const std::vector<double>& angle = made[static_cast<std::size_t>(y)].mean_angles;
    struct Normal {
        double A[3][3] = {}, b[3] = {};
    };
    std::vector<Normal> normal(T);
#pragma omp parallel for schedule(dynamic)
    for (std::ptrdiff_t k = 0; k < static_cast<std::ptrdiff_t>(T); ++k) {
        const Kept& A = K[static_cast<std::size_t>(k)];
        if (!A.have || against[static_cast<std::size_t>(k)].rays < static_cast<std::size_t>(kLeast)) continue;
        Normal& N = normal[static_cast<std::size_t>(k)];
        const double level = levels[static_cast<std::size_t>(k)];
        for (std::size_t q = 0; q < sub.size(); ++q) {
            const std::size_t g = static_cast<std::size_t>(sub[q]), row = g * stride;
            const int f = A.first[g];
            const double ca = std::cos(angle[g]), sn = std::sin(angle[g]), centre = half + cfg.reference.ax * ca + cfg.reference.ay * sn;
            const float* wa = A.w.data() + row;
            const float* sa = highpass ? A.signal.data() + row : A.sub_s.data() + q * stride;
            const float *rs = hs.data() + q * size, *rw = hw.data() + q * size;
            for (int c = std::max(0, apart - f); c < n && f + c + apart < size; ++c) {
                const int j = f + c;
                const float a = wa[c], b = rw[j], below = rw[j - apart], above = rw[j + apart];
                if (!(a > kShared && b > kShared && below > kShared && above > kShared)) continue;
                const double w = static_cast<double>(a) * b, h = static_cast<double>(rs[j]) / b - air;
                const double slope = (static_cast<double>(rs[j + apart]) / above - static_cast<double>(rs[j - apart]) / below) / (2 * apart);
                const double r = static_cast<double>(sa[c]) / a + level - (gain * h + curve * h * h);
                const double d = (gain + 2 * curve * h) * slope;
                const double p[3] = {d * ca, d * sn, d * (j - centre) / half};   // the ratio's column scaled to the others'
                for (int i = 0; i < unknowns; ++i) {
                    for (int m = i; m < unknowns; ++m) N.A[i][m] += w * p[i] * p[m];
                    N.b[i] += w * p[i] * r;
                }
            }
        }
    }
    double A[3][3] = {}, b[3] = {}, R[3][3] = {}, z[3] = {}, x[3] = {};
    for (const Normal& N : normal)
        for (int i = 0; i < unknowns; ++i) {
            for (int m = i; m < unknowns; ++m) A[i][m] += N.A[i][m];
            b[i] += N.b[i];
        }
    // A = R' R (upper R), R' z = -b, R x = z
    for (int i = 0; i < unknowns; ++i) {
        double pivot = A[i][i];
        for (int q = 0; q < i; ++q) pivot -= R[q][i] * R[q][i];
        if (!(pivot > 1e-10 * A[i][i]) || !(A[i][i] > 0)) throw Error("mosaic canvas: the rays compared do not tell where the reference stands");
        R[i][i] = std::sqrt(pivot);
        for (int m = i + 1; m < unknowns; ++m) {
            double v = A[i][m];
            for (int q = 0; q < i; ++q) v -= R[q][i] * R[q][m];
            R[i][m] = v / R[i][i];
        }
        double v = -b[i];
        for (int q = 0; q < i; ++q) v -= R[q][i] * z[q];
        z[i] = v / R[i][i];
    }
    for (int i = unknowns - 1; i >= 0; --i) {
        double v = z[i];
        for (int m = i + 1; m < unknowns; ++m) v -= R[i][m] * x[m];
        x[i] = v / R[i][i];
    }
    step->ax = x[0], step->ay = x[1], step->ratio = unknowns == 3 ? x[2] / half : 0.0;
    return levels;
}

void MosaicCanvas::Impl::direct_angles(int y) {
    Made& M = made[y];
    const auto& K = kept[y];
    const std::size_t T = tiles.size();
    // the angle of every row: the tiles' by the weight each has in the row; then of the two rows folded onto each other
    std::vector<double> sum_w(static_cast<std::size_t>(NG), 0.0), sum_a(static_cast<std::size_t>(NG), 0.0);
    const std::size_t any = static_cast<std::size_t>(std::find_if(K.begin(), K.end(), [](const Kept& k) { return k.have; }) - K.begin());
    if (any == T) throw Error("mosaic canvas: a slice no tile was added to");
    std::vector<std::vector<double>> row_w(T);
    for (std::size_t k = 0; k < T; ++k) {
        if (!K[k].have) continue;
        row_w[k].assign(static_cast<std::size_t>(NG), 0.0);
        const float* w = K[k].w.data();
#pragma omp parallel for schedule(static)
        for (int r = 0; r < NG; ++r) {
            double s = 0;
            const float* row = w + static_cast<std::size_t>(r) * stride;
            for (int c = 0; c < n; ++c) s += row[c] > 0.f ? row[c] : 0.f;
            row_w[k][static_cast<std::size_t>(r)] = s;
        }
        for (int r = 0; r < NG; ++r) {
            const double ref = K[any].angles[r];
            sum_w[r] += row_w[k][r];
            sum_a[r] += row_w[k][r] * (ref + std::remainder(K[k].angles[r] - ref, 2 * M_PI));
        }
    }
    const int H = NG / 2;
    const double step = 2 * M_PI / NG;
    M.angles.resize(static_cast<std::size_t>(H));
    std::vector<double> at(static_cast<std::size_t>(NG));
    for (int r = 0; r < NG; ++r) at[static_cast<std::size_t>(r)] = sum_w[static_cast<std::size_t>(r)] > 0 ? sum_a[static_cast<std::size_t>(r)] / sum_w[static_cast<std::size_t>(r)] : K[any].angles[static_cast<std::size_t>(r)];
    for (int r = 0; r < H; ++r) {
        const double wa = sum_w[static_cast<std::size_t>(r)], wb = sum_w[static_cast<std::size_t>(r + H)];
        const double a = at[static_cast<std::size_t>(r)], b = a + std::remainder(at[r + H] - a - M_PI, 2 * M_PI);
        M.angles[static_cast<std::size_t>(r)] = static_cast<float>(wa + wb > 0 ? (wa * a + wb * b) / (wa + wb) : a);
    }
    M.spread = 0;
    for (std::size_t k = 0; k < T; ++k) {
        if (!K[k].have) continue;
        for (int r = 0; r < NG; ++r) {
            if (!(row_w[k][static_cast<std::size_t>(r)] > 0)) continue;
            const double mine = K[k].angles[static_cast<std::size_t>(r)] - (r < H ? 0.0 : M_PI);
            M.spread = std::max(M.spread, std::fabs(std::remainder(mine - M.angles[r % H], 2 * M_PI)) / step);
        }
    }
}

static std::vector<CanvasOpposite> opposite_plan(const std::vector<double>& angles, int direction) {
    const int n = static_cast<int>(angles.size());
    const double step = direction * 2 * M_PI / n;
    std::vector<CanvasView> views(n);
    for (int r = 0; r < n; ++r) {
        double bin = std::fmod((angles[r] - angles[0]) / step, double(n));
        if (bin < 0) bin += n;
        views[r] = {bin, r};
    }
    std::sort(views.begin(), views.end(), [](CanvasView a, CanvasView b) { return a.bin < b.bin; });
    const auto at = [&](int i) {
        // The six-tap stencil may wrap more than once for very short turns.
        const int idx = (i % n + n) % n;
        return CanvasView{views[idx].bin + i - idx, views[idx].row};
    };
    std::vector<CanvasOpposite> plan(n);
    for (int i = 0; i < n; ++i) {
        auto& p = plan[views[i].row];
        // Periodic trapezoidal weight, including 1/2 for full-turn redundancy.
        p.quadrature = static_cast<float>(0.25 * (at(i + 1).bin - at(i - 1).bin));
        const double mirror = std::fmod(views[i].bin + 0.5 * n, double(n));
        const int lo = static_cast<int>(std::upper_bound(views.begin(), views.end(), mirror,
            [](double b, CanvasView v) { return b < v.bin; }) - views.begin()) - 1;
        const double t = (mirror - at(lo).bin) / (at(lo + 1).bin - at(lo).bin);
        p.fraction = static_cast<float>(t);
        p.lanczos = n >= 6 && p.fraction > 0 && p.fraction < 1;
        float norm = 0;
        for (int j = 0; j < 6; ++j) {
            const int k = lo + j - 2;
            const double gap = at(k).bin - at(k - 1).bin;
            if (j && (gap <= 0 || gap > 1.5)) p.lanczos = false;
            p.row[j] = at(k).row;
            p.coefficient[j] = interp_core::lanczos3(j - 2 - p.fraction);
            norm += p.coefficient[j];
        }
        for (float& coefficient : p.coefficient) coefficient /= norm;
    }
    return plan;
}

// Unlike the two fixed detectors of a helical pair, the common columns of
// two tiles move with every view. Solve all pairs on the same unchanged rows
// retained by the exposure blend, alongside the host solve for tile levels.
void MosaicCanvas::Impl::match_overlaps(int y) {
    auto& K = kept[y];
    const auto& levels = made[y].levels;
    const int T = static_cast<int>(K.size()), neighbours = T - 1;
    std::vector<std::vector<overlap::TileMatch>> matches(T);
    for (auto& v : matches) v.resize(std::size_t(NG) * neighbours);
#pragma omp parallel for
    for (int r = 0; r < NG; ++r) {
        const auto row = std::size_t(r) * stride, slot = std::size_t(r) * neighbours;
        for (int i = 0; i < T; ++i) {
            const Kept& a = K[i];
            if (!a.have) continue;
            for (int j = i + 1; j < T; ++j) {
                const Kept& b = K[j];
                if (!b.have || a.first[r] == b.first[r]) continue;
                const int left = std::max(a.first[r], b.first[r]);
                const int width = n - std::abs(a.first[r] - b.first[r]);
                if (width < overlap::Span::min_width) continue;
                const overlap::Span sa{left - a.first[r], width, a.first[r] > b.first[r]};
                const overlap::Span sb{left - b.first[r], width, !sa.main_right};
                overlap::Moments m{};
                for (int t = 0; t < sa.count(); ++t) {
                    const auto x = row + sa.first + overlap::Span::guard + t;
                    const auto z = row + sb.first + overlap::Span::guard + t;
                    if (!(a.w[x] > 0.f && b.w[z] > 0.f)) break;
                    const float d = float(b.signal[z] / b.w[z] + levels[j] - a.signal[x] / a.w[x] - levels[i]);
                    if (!std::isfinite(d)) break;
                    m.sample(sa, t, d);
                }
                const auto fit = m.fit(sa);
                if (!fit.valid) continue;
                // Each row omits its own tile from the neighbour list.
                matches[i][slot + j - 1] = {sa, fit};
                matches[j][slot + i] = {sb, {-fit.offset, -fit.slope, -fit.curve, 1.f}};
            }
        }
    }
    Array<overlap::TileMatch> plan(cfg.device);
    float* canvas = slice_of(G, y);
    for (int k = 0; k < T; ++k) {
        Kept& tile = K[k];
        if (!tile.have) continue;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (cfg.device == Device::CUDA) {
            plan.put(matches[k].data(), matches[k].size());
            first.put(tile.first.data(), NG);
            ws.put(tile.signal.data(), tile.signal.size());
            ww.put(tile.w.data(), tile.w.size());
            cuda::apply_tile_matches(NG, {plan.data(), neighbours, n, stride, size, first.data(), ww.data(), ws.data(), canvas});
            ws.get(tile.signal.data(), tile.signal.size());
        } else
#endif
            cpu::apply_tile_matches(NG, {matches[k].data(), neighbours, n, stride, size, tile.first.data(),
                                         tile.w.data(), tile.signal.data(), canvas});
    }
}

void MosaicCanvas::Impl::make(int y) {
    Made& M = made[static_cast<std::size_t>(y)];
    std::vector<Kept>& K = kept[static_cast<std::size_t>(y)];
    const std::size_t T = tiles.size(), rown = static_cast<std::size_t>(NG) * stride, all = static_cast<std::size_t>(NG) * size;
    float* Gy = slice_of(G, y);
    float* Wy = slice_of(W, y);
    M.levels.assign(T, 0.0);
    const bool referenced = cfg.reference.cols > 0;
    if (referenced && std::fabs(ref_part[static_cast<std::size_t>(y)] - 1) > 1e-6) throw Error("mosaic canvas: the slice has no rows of the reference, or a part of them");
    if ((cfg.levels && T > 1) || referenced) {
        M.levels = solve_levels(y, referenced ? &M.relation : nullptr);
        for (std::size_t k = 0; k < T; ++k) {
            if (!K[k].have || M.levels[k] == 0.0) continue;
            ww.put(K[k].w.data(), rown);
            first.put(K[k].first.data(), K[k].first.size());
            const float level = static_cast<float>(M.levels[k]);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            if (cfg.device == Device::CUDA) cuda::place_rows(ww.data(), first.data(), level, true, NG, n, stride, Gy, size);
            else
#endif
                cpu::place_rows(ww.data(), first.data(), level, true, NG, n, stride, Gy, size);
        }
    }
    if (cfg.quadratic_overlap) match_overlaps(y);
    if (referenced) {
        // the reference enters the weighted mean, its values through the relation
        const CanvasRelation& r = M.relation;
        const float air = static_cast<float>(r.air), gain = static_cast<float>(r.gain), curve = static_cast<float>(r.curve), share = static_cast<float>(cfg.reference.share);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (cfg.device == Device::CUDA) cuda::place_reference(slice_of(RS, y), slice_of(RW, y), air, gain, curve, share, all, Gy, Wy);
        else
#endif
            cpu::place_reference(slice_of(RS, y), slice_of(RW, y), air, gain, curve, share, all, Gy, Wy);
    }
    if (measured()) {
        if (!M.direction) throw Error("mosaic canvas: a slice no tile was added to");
        M.angles.assign(M.mean_angles.begin(), M.mean_angles.end());
        M.opposite = opposite_plan(M.mean_angles, M.direction);
        if (!highpass) K.clear();
        M.done = true;
        return;
    }
    if (cfg.rebin_angles) {
        if (!M.direction) throw Error("mosaic canvas: a slice no tile was added to");
        M.angles.resize(NG / 2);
        for (int r = 0; r < NG / 2; ++r) M.angles[r] = static_cast<float>(M.phase + r * (M.direction * 2 * M_PI / NG));
    } else direct_angles(y);
    K.clear();
    K.shrink_to_fit();
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (cfg.device == Device::CUDA) {
        cuda::fold_opposite(Gy, NG, size);
        cuda::fold_opposite(Wy, NG, size);
        cuda::divide(Gy, Wy, all);
        if (cfg.mend_threshold > 0) cuda::mend_null_weights(Gy, Wy, NG, 1, size, cfg.mend_threshold, 0, size);
    } else
#endif
    {
        cpu::fold_opposite(Gy, NG, size);
        cpu::fold_opposite(Wy, NG, size);
        cpu::divide(Gy, Wy, all);
        if (cfg.mend_threshold > 0) cpu::mend_null_weights(Gy, Wy, NG, 1, size, cfg.mend_threshold, 0, size);
    }
    M.done = true;
}

// Complete and ramp-filter one set of full-width weighted rays. The regional
// sums may occupy pad: completion consumes them before ramp padding reuses it.
void MosaicCanvas::Impl::filter(int y, float* Gy, float* Wy, Array<float>& filtered, CanvasDebug* debug) {
    const Made& M = made[y];
    const int bp_views = static_cast<int>(M.angles.size()), os = cfg.bp_oversample;
    const std::size_t all = static_cast<std::size_t>(NG) * size, bp_samples = static_cast<std::size_t>(bp_views) * size;
    pad.ensure(static_cast<std::size_t>(NG) * rg.npad);
    filtered.ensure(bp_samples);
    // The measured path also uses this workspace for the unscaled support.
    if (!fourier_taps) up.ensure(bp_samples * os);
    else if (measured()) up.ensure(bp_samples);
    if (measured()) {
        opposite.put(M.opposite.data(), NG);
        float* completed = filtered.data();
        float* support = up.data();
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (cfg.device == Device::CUDA) {
            cuda::complete_views(opposite.data(), Gy, Wy, NG, size, completed, support);
            if (cfg.mend_threshold > 0) cuda::mend_null_weights(completed, support, NG, 1, size, cfg.mend_threshold, 0, size);
        } else
#endif
        {
            cpu::complete_views(opposite.data(), Gy, Wy, NG, size, completed, support);
            if (cfg.mend_threshold > 0) cpu::mend_null_weights(completed, support, NG, 1, size, cfg.mend_threshold, 0, size);
        }
    }
    if (debug) {
        debug->sino.resize(all), debug->weights.resize(all);
        W.get(debug->weights.data(), all, static_cast<std::size_t>(y) * all);
        if (measured()) {
            up.get(debug->sino.data(), all);
            std::size_t supported = 0, borrowed = 0;
            for (std::size_t i = 0; i < all; ++i) {
                if (debug->sino[i] <= cfg.mend_threshold) continue;
                ++supported;
                if (debug->weights[i] <= cfg.mend_threshold) ++borrowed;
            }
            debug->opposite_only_fraction = supported ? double(borrowed) / supported : 0;
            debug->weights.swap(debug->sino);
            filtered.get(debug->sino.data(), all);
        } else G.get(debug->sino.data(), all, static_cast<std::size_t>(y) * all);
        debug->angles = M.angles;
    }
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (cfg.device == Device::CUDA) {
        if (measured()) cuda::pad_measured(opposite.data(), filtered.data(), NG, size, rg.npad, rg.switch_pos, pad.data());
        else cuda::ramp_pad(Gy, pad.data(), rg);
        ramp->apply(pad.data(), pad.data(), bp_views);
        cuda::ramp_crop(pad.data(), filtered.data(), measured() ? rg : rg_half);
    } else
#endif
    {
        if (measured()) cpu::pad_measured(opposite.data(), filtered.data(), NG, size, rg.npad, rg.switch_pos, pad.data());
        else cpu::ramp_pad(Gy, pad.data(), rg);
        ramp->apply(pad.data(), pad.data(), bp_views);
        cpu::ramp_crop(pad.data(), filtered.data(), measured() ? rg : rg_half);
    }
    if (debug) {
        debug->filtered.resize(bp_samples);
        filtered.get(debug->filtered.data(), bp_samples);
    }
}

void MosaicCanvas::Impl::project(int y, SliceRoi R, const float* filtered, float* image) {
    const Made& M = made[y];
    const int bp_views = static_cast<int>(M.angles.size()), os = cfg.bp_oversample;
    const int ny = R.y1 - R.y0, nx = R.x1 - R.x0;
    if (fourier_taps) {
        const int side = 2 * grid_half + 1;
        const int w = fourier_roi ? nx : side, h = fourier_roi ? ny : side;
        if (!fourier || w != fourier_width || h != fourier_height) {
            fourier.reset();
            fourier = projection::kernel::spectral::make_slice(size, bp_views, cfg.device, fourier_taps, w, h, side, pixel_step);
            fourier_width = w;
            fourier_height = h;
        }
        fourier->slice(M.angles, filtered, bp.scale, image, R.x0, R.y0, nx, ny);
        return;
    }
    BackprojectParams bp = this->bp;
    bp.x0 = R.x0, bp.y0 = R.y0;
    const float* rows = detail::fbp_rows(cfg.device, filtered, up.data(), bp_views, size, os, degree);
    VC_TOMOGRAPHY_ON(cfg.device, backproject, rows, M.angles.data(), image, bp_views, size * os, ny, nx, bp);
}

void MosaicCanvas::Impl::exposure_regions(int y, SliceRoi output, float* result) {
    const Made& M = made[y];
    const auto& aligned = kept[y];
    std::vector<CanvasDisc> footprints;
    std::vector<std::size_t> focuses;
    std::vector<SliceRoi> regions;
    for (std::size_t k = 0; k < tiles.size(); ++k) {
        if (!aligned[k].have) continue;
        const auto& t = tiles[k];
        const double radius = std::max(t.rot_center, t.cols - 1 - t.rot_center) / pixel_step;
        const double x = grid_half + t.ax / pixel_step, y0 = grid_half + t.ay / pixel_step;
        const double dx = std::clamp(x, double(output.x0), double(output.x1 - 1)) - x;
        const double dy = std::clamp(y0, double(output.y0), double(output.y1 - 1)) - y0;
        if (dx * dx + dy * dy >= radius * radius) continue;
        focuses.push_back(k);
        footprints.push_back({x, y0, radius, std::min(radius, cfg.exposure_fade / pixel_step)});
        regions.push_back({std::max(output.x0, int(std::ceil(x - radius))), std::min(output.x1, int(std::floor(x + radius)) + 1),
                           std::max(output.y0, int(std::ceil(y0 - radius))), std::min(output.y1, int(std::floor(y0 + radius)) + 1)});
    }
    if (focuses.empty()) return;
    discs.put(footprints.data(), footprints.size());
    const auto blend = [&](int focus, SliceRoi region, const float* image) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (cfg.device == Device::CUDA)
            cuda::blend_region(discs.data(), footprints.size(), focus, region, output, image, result);
        else
#endif
            cpu::blend_region(discs.data(), footprints.size(), focus, region, output, image, result);
    };
    blend(-1, output, nullptr);
    const std::size_t samples = std::size_t(NG) * size;
    std::vector<double> sine(NG), cosine(NG);
    std::vector<float> quality(NG);
    for (int r = 0; r < NG; ++r) {
        sine[r] = std::sin(M.mean_angles[r]);
        cosine[r] = std::cos(M.mean_angles[r]);
    }
    for (std::size_t i = 0; i < focuses.size(); ++i) {
        const auto& center = tiles[focuses[i]];
        pad.zero(samples);
        regional_weights.zero(samples);
        for (std::size_t k = 0; k < tiles.size(); ++k) {
            const Kept& K = aligned[k];
            if (!K.have) continue;
            const auto& t = tiles[k];
            for (int r = 0; r < NG; ++r) {
                const double travel = t.exposure_gate_rad * ((center.ax - t.ax) * sine[r] - (center.ay - t.ay) * cosine[r]);
                const double q = travel * 0.5;
                quality[r] = float(.01 + .99 / (1. + q * q * q * q));
            }
            const float level = static_cast<float>(M.levels[k]);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            if (cfg.device == Device::CUDA) {
                frac.put(quality.data(), NG);
                first.put(K.first.data(), NG);
                ws.put(K.signal.data(), K.signal.size());
                ww.put(K.w.data(), K.w.size());
                cuda::place_exposure(ws.data(), ww.data(), first.data(), frac.data(), level, NG, n, stride, pad.data(), regional_weights.data(), size);
            } else
#endif
                cpu::place_exposure(K.signal.data(), K.w.data(), K.first.data(), quality.data(), level, NG, n, stride, pad.data(), regional_weights.data(), size);
        }
        filter(y, pad.data(), regional_weights.data(), filt, nullptr);
        const auto add = [&](float scale) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            if (cfg.device == Device::CUDA) cuda::add_scaled(filt.data(), ordinary.data(), scale, samples);
            else
#endif
                cpu::add_scaled(filt.data(), ordinary.data(), scale, samples);
        };
        add(-1.f);
        for (int r = 0; r < NG; r += 64) {
            float* rows = filt.data() + std::size_t(r) * size;
            highpass->apply(rows, rows, std::min(64, NG - r));
        }
        add(1.f);
        const auto& region = regions[i];
        regional_image.ensure(std::size_t(region.x1-region.x0) * (region.y1-region.y0));
        project(y, region, filt.data(), regional_image.data());
        blend(int(i), regions[i], regional_image.data());
    }
}

void MosaicCanvas::slice(int y, float* out, const SliceRoi* roi, CanvasDebug* debug) {
    impl_->render(y, roi, debug, out, std::nullopt);
}

void MosaicCanvas::slice_into(int y, float* out, std::size_t count, const SliceRoi* roi) {
    impl_->render(y, roi, nullptr, out, count);
}

void MosaicCanvas::Impl::render(int y, const SliceRoi* roi, CanvasDebug* debug, float* out,
                                std::optional<std::size_t> device_count) {
    Impl& I = *this;
    if (y < 0 || y >= I.n_slices) throw Error("mosaic canvas: no such slice");
    const int size = I.out_size, m = I.grid_half - I.out_half;
    const SliceRoi whole{0, size, 0, size};
    const SliceRoi asked = roi ? *roi : whole;
    if (!(0 <= asked.x0 && asked.x0 < asked.x1 && asked.x1 <= size && 0 <= asked.y0 && asked.y0 < asked.y1 && asked.y1 <= size)) throw Error("mosaic canvas: the region is not inside the canvas");
    const SliceRoi R{asked.x0 + m, asked.x1 + m, asked.y0 + m, asked.y1 + m};   // in the padded output grid
    const int ny = R.y1 - R.y0, nx = R.x1 - R.x0;
    const auto count = std::size_t(ny) * nx;
    if (!out || (device_count && *device_count != count)) throw Error("mosaic canvas: wrong slice output size");
    if (!I.made[static_cast<std::size_t>(y)].done) I.make(y);
    const bool download = !device_count && I.cfg.device != Device::CPU;
    if (download) I.img.ensure(count);
    float* target = download ? I.img.data() : out;
    auto& baseline = I.highpass ? I.ordinary : I.filt;
    I.filter(y, I.slice_of(I.G, y), I.slice_of(I.W, y), baseline, debug);
    I.project(y, R, baseline.data(), target);
    if (I.highpass) I.exposure_regions(y, R, target);
    if (download) I.img.get(out, count);
    if (!I.cfg.clip_to_tiles) return;
    // Compute the same integer boundaries on the host for either destination.
    // Each row has at most one more gap than the number of covering discs.
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    const std::size_t stride = I.tiles.size() + 1;
    std::vector<cuda::CanvasGap> gaps(device_count && I.cfg.device == Device::CUDA ? ny * stride : 0);
#endif
#pragma omp parallel for schedule(static)
    for (int r = 0; r < ny; ++r) {
        std::vector<std::pair<int, int>> spans;
        const double Y = R.y0 + r - I.grid_half;
        for (const CanvasTile& t : I.tiles) {
            const double radius = std::max(t.rot_center, t.cols - 1 - t.rot_center) / I.pixel_step;
            const double dy = Y - t.ay / I.pixel_step;
            if (std::fabs(dy) > radius) continue;
            const double w = std::sqrt(radius * radius - dy * dy);
            const double center = I.grid_half + t.ax / I.pixel_step;
            spans.emplace_back(static_cast<int>(std::ceil(center - w)) - R.x0, static_cast<int>(std::floor(center + w)) + 1 - R.x0);
        }
        std::sort(spans.begin(), spans.end());
        float* row = out + static_cast<std::size_t>(r) * nx;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        std::size_t index = r * stride;
#endif
        const auto clear = [&](int lo, int hi) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            if (!gaps.empty()) {
                gaps[index++] = {lo, hi};
                return;
            }
#endif
            std::fill(row + lo, row + hi, 0.f);
        };
        int x = 0;
        for (const auto& [a, b] : spans) {
            if (a > x) clear(x, std::min(a, nx));
            x = std::max(x, std::min(b, nx));
            if (x >= nx) break;
        }
        if (x < nx) clear(x, nx);
    }
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (!gaps.empty()) {
        I.clip_gaps.upload(gaps.data(), gaps.size());
        cuda::clear_canvas_gaps(out, ny, nx, I.clip_gaps.data(), stride);
    }
#endif
}

const std::vector<double>& MosaicCanvas::levels(int y) const {
    if (y < 0 || y >= impl_->n_slices || !impl_->made[static_cast<std::size_t>(y)].done) throw Error("mosaic canvas: the slice is not made");
    return impl_->made[static_cast<std::size_t>(y)].levels;
}
const CanvasRelation& MosaicCanvas::relation(int y) const {
    if (y < 0 || y >= impl_->n_slices || !impl_->made[static_cast<std::size_t>(y)].done) throw Error("mosaic canvas: the slice is not made");
    if (!impl_->cfg.reference.cols) throw Error("mosaic canvas: no reference was configured");
    return impl_->made[static_cast<std::size_t>(y)].relation;
}
double MosaicCanvas::angle_spread(int y) const {
    if (y < 0 || y >= impl_->n_slices || !impl_->made[static_cast<std::size_t>(y)].done) throw Error("mosaic canvas: the slice is not made");
    return impl_->made[static_cast<std::size_t>(y)].spread;
}

// ---------------------------------------------------------------- a mosaic from its frames

namespace {

// What a tile's own pipeline hands on per slice (an external backprojector that takes the rows as measured): the
// tile's rows go to the canvas, and its own slice is left empty.
class Collector : public ExternalBackprojector {
  public:
    MosaicCanvas* canvas = nullptr;
    int tile = 0, h_lo = 0, n_angles = 0, cols = 0;
    bool rebin_angles = false;
    bool uses_column_fan() const override { return rebin_angles; }
    bool filtered() const override { return false; }
    bool measured_only() const override { return true; }
    void slice(int view_height, const float* rows, const float* weights, int n_angles_, int n_det, const float* angles, const BackprojectParams&, int, const SliceRoi& roi,
               Device, float* out) override {
        if (n_angles_ != n_angles || n_det != cols) throw Error("mosaic: a tile's rows are not of the canvas' angles and columns");
        canvas->add(tile, view_height - h_lo, rows, weights, angles);
        std::fill(out, out + static_cast<std::size_t>(roi.y1 - roi.y0) * (roi.x1 - roi.x0), 0.f);
    }
};

// What the reference's pipeline hands on per slice of its own: its rows go to every slice of the chunk that lies
// between that height and the next, by the part each takes of it.
class ReferenceCollector : public ExternalBackprojector {
  public:
    MosaicCanvas* canvas = nullptr;
    int n_angles = 0, cols = 0;
    std::vector<double> slices;   // the reference's slice (fractional) of every slice of the chunk
    // while the reference is measured: its slices go here and not to the canvas (slice, rows, weights, angles)
    std::function<void(int, const float*, const float*, const float*)> on_slice;
    bool filtered() const override { return false; }
    bool measured_only() const override { return true; }
    bool uses_column_fan() const override { return true; }   // the canvas reads its rows by their columns' fan
    void slice(int view_height, const float* rows, const float* weights, int n_angles_, int n_det, const float* angles, const BackprojectParams&, int, const SliceRoi& roi,
               Device, float* out) override {
        if (n_angles_ != n_angles || n_det != cols) throw Error("mosaic: the reference's rows are not of the angles and columns it was opened with");
        if (on_slice) on_slice(view_height, rows, weights, angles);
        else for (std::size_t y = 0; y < slices.size(); ++y) {
            const double below = std::floor(slices[y]), part = slices[y] - below;
            if (view_height == static_cast<int>(below) && part < 1) canvas->add_reference(static_cast<int>(y), rows, weights, angles, 1 - part);
            else if (view_height == static_cast<int>(below) + 1 && part > 0) canvas->add_reference(static_cast<int>(y), rows, weights, angles, part);
        }
        std::fill(out, out + static_cast<std::size_t>(roi.y1 - roi.y0) * (roi.x1 - roi.x0), 0.f);
    }
};

}  // namespace

struct MosaicReconstruction::Impl {
    MosaicOptions options;
    std::string geometry;
    Json params;                     // the parameters asked for, over the defaults
    std::string tile_params;         // what every tile's pipeline is given
    struct Tile {
        MosaicTile pub;
        std::string projections;     // its group of the store
        std::optional<TileReconstruction> open;
        std::optional<calibration::DarksFlats> reduced;
    };
    std::vector<Tile> tiles;
    std::vector<MosaicTile> listing;  // every tile's `pub`, as tiles() gives them
    int anchor = 0, n_angles = 0, cols = 0, factor = 1, angle_bin = 1, max_chunk_slices = 1;
    double row_origin = 0, pixel_size_m = 0;
    std::optional<double> angle_subset_phase;
    std::optional<double> angle_grid_phase;
    std::pair<int, int> doable{0, 0};
    std::shared_ptr<Collector> collector = std::make_shared<Collector>();
    std::unique_ptr<MosaicCanvas> canvas;
    std::vector<std::vector<double>> levels;
    std::vector<double> spread;
    // the reference (MosaicOptions::reference): its own pipeline, its place and heights against the mosaic's
    struct Reference {
        std::optional<TileReconstruction> open;
        std::string name, master, named;   // named: its master as its calibration names it
        std::string place_from, ratio_from, height_from;   // "options", "calibration" or "records"
        double ax = 0, ay = 0, pixel_um = 0, row_um = 0, pixel_ratio = 1, height_um = 0, row_origin = 0, rot_center = 0;
        int n_angles = 0, cols = 0;
        std::pair<int, int> doable{0, 0};
    };
    std::optional<Reference> ref;
    std::shared_ptr<ReferenceCollector> ref_collector;
    std::vector<CanvasRelation> relations;
    double pixel_um = 0;             // of the mosaic's frames
    // Heights: a scan's slices count the rows its sample travels, 1 + axial_scale of them per row of the record
    // (the stage's travel over the nominal pixel), so a slice is pixel / (1 + axial_scale) of the stage's travel
    // (row_um; the mosaic's is its anchor's), and z = (slice + row_origin) row_um is a height of the stage both
    // scans share up to where their detectors stand: z_reference = z_mosaic + height_um.
    double row_um = 0;
    // the reference's slice (fractional) at the height of the mosaic's slice h, and the mosaic's at the reference's r
    double reference_slice(double h) const { return ((h + row_origin) * row_um + ref->height_um) / ref->row_um - ref->row_origin; }
    double mosaic_slice(double r) const { return ((r + ref->row_origin) * ref->row_um - ref->height_um) / row_um - row_origin; }
    // the tiles' rows of slices lo .. lo + n - 1 into the canvas, begun anew
    void gather(int lo, int n, const std::string& slice_tag);

    TileReconstruction& open(std::size_t k) {
        Tile& t = tiles[k];
        if (t.open) return *t.open;
        TileOptions o;
        o.device = options.device;
        o.params = tile_params;
        if (static_cast<int>(k) != anchor || n_angles) o.row_origin = row_origin + t.pub.height;
        o.cache_dir = options.cache_dir;
        o.reduce = options.reduce, o.bin = options.bin;
        o.projections = t.projections;
        o.log = options.log;
        o.angle_subset_phase = angle_subset_phase;
        o.angle_grid_phase = angle_grid_phase;
        if (t.reduced) o.reduced = &*t.reduced;
        std::shared_ptr<Collector> c = collector;
        o.external_backprojector = [c](const FilterParams&) { return std::static_pointer_cast<ExternalBackprojector>(c); };
        t.open = tile_reconstructor(t.pub.master, geometry, t.pub.name, o);
        if (!t.reduced && !t.open->reduced.dark.empty()) t.reduced = t.open->reduced;   // (reduced once; a store's are read by the tile)
        return *t.open;
    }
    void close(std::size_t k) {
        if (!options.keep_tiles && tiles[k].open && tiles[k].open->reconstructor)
            tiles[k].open->reconstructor->release_device();
    }
};

MosaicReconstruction::MosaicReconstruction(const std::string& projections, const std::string& geometry_text, MosaicOptions options) : impl_(std::make_unique<Impl>()) {
    Impl& I = *impl_;
    I.options = std::move(options);
    I.collector->rebin_angles = I.options.rebin_angles;
    I.geometry = geometry_text;
    if (I.options.reduce < 0 || I.options.reduce > 3) throw Error("mosaic: reduce is 0, 1, 2 or 3");
    I.factor = FrameGrid::of(I.options.reduce, I.options.bin).factor;
    I.params = Json::parse(update_parameters(default_parameters(), I.options.params.empty() ? "{}" : I.options.params));
    if (!I.options.tile_family.empty()) {
        if (!geometry_text.empty()) throw Error("mosaic: choose either a tile family or an existing geometry calibration");
        const auto paths = calibration::mosaic_masters(projections, I.options.tile_family);
        const auto timing = io::strip(io::text_of(member(I.params, "row_time_us")));
        I.geometry = geometry_calibration_file("", I.options.cache_dir, paths, timing, I.options.device, I.options.log, {},
                                               I.options.projection_store, I.options.reduce, I.options.bin).second;
    }
    if (I.geometry.empty()) throw Error("mosaic: give a tile family and cache directory or an existing geometry calibration");
    const Json cal = Json::parse(I.geometry);
    const Json* model = cal.find("model");
    if (!model || !model->is(Json::String) || model->string != "joint") throw Error("mosaic: a joint geometry calibration (vc_tomography_calibration geometry's file) is needed");
    const Json& L = member(cal, "layout");
    const auto& masters = member(cal, "scans").array;
    const auto& names = member(L, "scans").array;
    const auto& places = member(member(cal, "parameters"), "scans").array;
    if (masters.size() != names.size() || masters.size() != places.size() || masters.empty()) throw Error("mosaic: the geometry calibration's scans, layout and parameters differ in number");
    I.anchor = static_cast<int>(member(L, "anchor").number);
    if (I.anchor < 0 || I.anchor >= static_cast<int>(masters.size())) throw Error("mosaic: the geometry calibration's anchor is not one of its scans");
    bool placed = masters.size() == 1;
    const auto join_last3 = [](const std::string& base, const std::string& named) {
        std::vector<std::string> parts;
        for (std::size_t pos = 0; pos < named.size();) {
            while (pos < named.size() && named[pos] == '/') ++pos;
            const std::size_t end = named.find('/', pos);
            if (pos < named.size()) parts.push_back(named.substr(pos, end == std::string::npos ? std::string::npos : end - pos));
            if (end == std::string::npos) break;
            pos = end + 1;
        }
        std::string out = base;
        while (out.size() > 1 && out.back() == '/') out.pop_back();
        for (std::size_t i = parts.size() > 3 ? parts.size() - 3 : 0; i < parts.size(); ++i) out += "/" + parts[i];
        return io::source::normal(out);
    };
    std::vector<std::string> candidate_local(masters.size());
    for (std::size_t k = 0; k < masters.size(); ++k)
        if (!projections.empty()) candidate_local[k] = join_last3(projections, masters[k].string);
    // Resolve master paths and pre-fetch remote master bytes concurrently across tiles.
    std::vector<std::string> resolved_master(masters.size());
    {
        std::mutex err_m;
        std::string err;
        std::vector<std::thread> workers;
        const auto resolve_one = [&](std::size_t k) {
            try {
                const std::string& named = masters[k].string;
                const std::string& local = candidate_local[k];
                const std::string chosen = !local.empty() && io::source::is_file(local) ? local : named;
                if (!io::source::is_file(chosen))
                    throw Error("mosaic: tile " + member(names[k], "name").string + "'s master is neither at " + named + " nor at " + local);
                resolved_master[k] = chosen;
                if (io::source::remote(chosen)) io::source::bytes(chosen);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(err_m);
                if (err.empty()) err = e.what();
            }
        };
        if (masters.size() > 1 && (io::source::remote(projections) || io::source::remote(masters[0].string))) {
            for (std::size_t k = 0; k < masters.size(); ++k) workers.emplace_back(resolve_one, k);
            for (auto& th : workers) th.join();
        } else {
            for (std::size_t k = 0; k < masters.size(); ++k) resolve_one(k);
        }
        if (!err.empty()) throw Error(err);
    }
    for (std::size_t k = 0; k < masters.size(); ++k) {
        Impl::Tile t;
        t.pub.name = member(names[k], "name").string;
        t.pub.master = resolved_master[k];
        const auto& d = member(places[k], "d").array;
        if (d.size() != 2) throw Error("mosaic: a tile's place is two numbers");
        t.pub.ax = -d[0].number / I.factor, t.pub.ay = d[1].number / I.factor;
        t.pub.height = member(places[k], "height").number;
        if (static_cast<int>(k) != I.anchor && (d[0].number != 0 || d[1].number != 0)) placed = true;
        I.tiles.push_back(std::move(t));
    }
    if (!placed)
        throw Error("mosaic: the geometry calibration holds no place for its tiles (every d is 0); a whole-canvas reconstruction needs the tiles' places and "
                    "heights against the anchor, which vc_tomography_calibration geometry gives when it is run on all the tiles");
    // the parameters: the canvas takes the backprojector and the ramp's window, every tile's pipeline the rest
    ReconConfig asked;
    {
        const Json* spec = I.params.find("backprojector");
        apply_backprojector(spec && spec->is(Json::String) ? spec->string : "fbp", asked);
        if (asked.backprojector != "fbp") throw Error("mosaic: the whole-canvas reconstruction is a filtered backprojection (backprojector=fbp(...))");
        if (member(I.params, "mode").string != "corrected") throw Error("mosaic: a mosaic is reconstructed in mode corrected");
    }
    // every tile's pipeline: the changes asked for; its rows as measured go to the canvas (an external backprojector),
    // one bin of one turn per row
    // The canvas balances the tiles' rows as measured, without the filtered backprojection's sharpness weighting: the
    // tiles do not measure a blur field the canvas would not use, and the run says so where the weighting is asked for.
    {
        const Json* sw = I.params.find("sharpness_weighting");
        const bool off = !sw || sw->is(Json::Null) || (sw->is(Json::String) && (sw->string.empty() || sw->string == "off" || sw->string == "none"));
        if (!off && I.options.log) I.options.log("sharpness weighting not applied: the mosaic canvas balances the tiles' rows as measured");
    }
    const auto for_tiles = [&](int n_grid) {
        Json t = Json::parse(I.options.params.empty() ? "{}" : I.options.params);
        if (!t.is(Json::Object)) throw Error("mosaic: the parameters are a JSON object");
        t.put("backprojector", Json::of(std::string("python")));
        t.put("angle_interp", Json::of(std::string("nearest")));
        t.put("sharpness_weighting", Json::of(std::string("off")));
        if (n_grid) t.put("n_grid", Json::whole_number(n_grid));
        return t.text();
    };
    I.tile_params = for_tiles(0);
    if (!I.options.projection_store.empty())
        for (Impl::Tile& t : I.tiles) {
            const calibration::Scan scan = calibration::open_scan(t.pub.master);
            t.projections = projection_store_tile_group(I.options.projection_store, scan.sample_name);
        }
    const Json* subset_j = I.params.find("angle_subset");
    const bool has_angle_subset = subset_j && subset_j->is(Json::String) && !subset_j->string.empty();
    const Json* ab_j = I.params.find("angle_bin");
    I.angle_bin = ab_j && ab_j->is(Json::Number) ? static_cast<int>(ab_j->number) : 1;
    if (I.angle_bin < 1) throw Error("mosaic: angle_bin must be >= 1");
    const bool sync_grid = has_angle_subset || I.angle_bin > 1;
    const bool measured_angles = I.options.rebin_angles && (I.options.rebin_kernel == "measured" || I.options.rebin_kernel == "exposure");
    // the anchor first: its numbering of the slices and its angles are everyone's (kept open, no redundant reopen)
    {
        const std::size_t a = static_cast<std::size_t>(I.anchor);
        TileReconstruction& t = I.open(a);
        I.row_origin = t.row_origin - I.tiles[a].pub.height;
        I.n_angles = t.reconstructor->n_grid();
        I.cols = t.reconstructor->merged_width();
        I.pixel_size_m = t.reconstructor->config().pixel_size_m;
        if (has_angle_subset) I.angle_subset_phase = t.reconstructor->angle_subset_phase();
        if (I.n_angles % 2 && !measured_angles) {
            if (!sync_grid || I.n_angles < 2)
                throw Error("mosaic: the tiles' turn must have an even number of angles");
            I.n_angles &= ~1;
            I.tile_params = for_tiles(I.n_angles);
            I.tiles[a].open.reset();
            I.open(a);
        }
        if (sync_grid) I.angle_grid_phase = I.tiles[a].open->reconstructor->angle_grid_phase();
        I.tile_params = for_tiles(I.n_angles);
    }
    I.collector->n_angles = I.n_angles, I.collector->cols = I.cols;
    std::vector<CanvasTile> on_canvas;
    for (std::size_t k = 0; k < I.tiles.size(); ++k) {
        TileReconstruction& t = I.open(k);
        MosaicTile& p = I.tiles[k].pub;
        p.rot_center = t.rot_center;
        p.doable = t.reconstructor->doable();
        if (t.reconstructor->n_grid() != I.n_angles || t.reconstructor->merged_width() != I.cols)
            throw Error("mosaic: tile " + p.name + " has other angles or columns than the anchor");
        I.doable = k == 0 ? p.doable : std::make_pair(std::max(I.doable.first, p.doable.first), std::min(I.doable.second, p.doable.second));
        // The physical acquisition step is independent of the requested reconstruction grid.
        if (t.scan.exposure_arc) {
            double fraction = *t.scan.exposure_arc;
            const Json* period = L.find("frame_period_s");
            if (period && period->is(Json::Number) && period->number > 0 && t.scan.count_time_s) {
                const double timed = *t.scan.count_time_s / period->number;
                if (timed > 0 && timed <= 1) fraction = timed;
            }
            p.exposure_gate_rad = ((I.angle_bin - 1) + fraction) * recorded_angle_step(t.scan.unwrapped_angles_deg) * (M_PI / 180.);
        }
        on_canvas.push_back(CanvasTile{p.rot_center, p.ax, p.ay, I.cols, t.reconstructor->fan_of_columns(), p.exposure_gate_rad});
        I.close(k);
    }
    if (I.doable.second <= I.doable.first) throw Error("mosaic: no slice that every tile can give");
    CanvasConfig c;
    c.device = I.options.device;
    c.n_angles = I.n_angles;
    c.pixel_size_m = I.pixel_size_m;
    c.bp_interp = asked.bp_interp, c.bp_oversample = asked.bp_oversample;
    c.ramp_filter_name = asked.ramp_filter_name, c.ramp_filter_par = asked.ramp_filter_par;
    c.taper = std::max(0, I.options.taper / I.factor);
    c.quadratic_overlap = io::truth(member(I.params, "quadratic_overlap"));
    c.levels = I.options.levels;
    c.exposure_fade = 600. / I.factor;
    c.anchor = I.anchor;
    c.rebin_angles = I.options.rebin_angles;
    c.rebin_kernel = I.options.rebin_kernel;
    if (const Json* v = I.params.find("mend_threshold"); v && v->is(Json::Number)) c.mend_threshold = static_cast<float>(v->number);
    if (const MosaicReference& R = I.options.reference; !R.geometry.empty()) {
        if (I.factor != 1) throw Error("mosaic: a reference is taken with the frames at full resolution (reduce 0, bin 1)");
        if (!measured_angles) throw Error("mosaic: a reference needs the measured or the exposure rebin kernel");
        const Json rcal = Json::parse(R.geometry);
        const Json* rmodel = rcal.find("model");
        if (!rmodel || !rmodel->is(Json::String) || rmodel->string != "joint") throw Error("mosaic: the reference needs its own joint geometry calibration (vc_tomography_calibration geometry's file)");
        const Json& RL = member(rcal, "layout");
        const auto& rmasters = member(rcal, "scans").array;
        const auto& rnames = member(RL, "scans").array;
        if (rmasters.size() != rnames.size() || rmasters.empty()) throw Error("mosaic: the reference's calibration names its scans and its layout differently");
        std::size_t at = static_cast<std::size_t>(member(RL, "anchor").number);
        if (!R.scan.empty()) {
            at = rnames.size();
            for (std::size_t k = 0; k < rnames.size(); ++k)
                if (member(rnames[k], "name").string == R.scan) at = k;
        }
        if (at >= rnames.size()) throw Error("mosaic: the reference's calibration holds no scan " + R.scan);
        Impl::Reference ref;
        ref.name = member(rnames[at], "name").string;
        const std::string& named = rmasters[at].string;
        ref.named = named;
        const std::string local = R.projections.empty() ? std::string() : join_last3(R.projections, named);
        ref.master = !local.empty() && io::source::is_file(local) ? local : named;
        if (!io::source::is_file(ref.master)) throw Error("mosaic: the reference's master is neither at " + named + " nor at " + local);
        I.pixel_um = member(L, "pixel_um").number;
        ref.pixel_um = member(RL, "pixel_um").number;
        const auto travel = [](const Json& scan) {   // rows the sample travels per row of the record
            const Json* scale = scan.find("axial_scale");
            return 1.0 + (scale && scale->is(Json::Number) ? scale->number : 0.0);
        };
        const auto& rplaces = member(member(rcal, "parameters"), "scans").array;
        if (rplaces.size() != rnames.size()) throw Error("mosaic: the reference's calibration names its scans and its parameters differently");
        I.row_um = I.pixel_um / travel(places[static_cast<std::size_t>(I.anchor)]);
        ref.row_um = ref.pixel_um / travel(rplaces[at]);
        // where it stands: as given, else as the mosaic's calibration holds it for this scan, else from the records
        const Json* held = cal.find("reference");
        {
            const Json* scan = held ? held->find("scan") : nullptr;
            const Json* master = held ? held->find("master") : nullptr;
            if (!(scan && scan->is(Json::String) && scan->string == ref.name && master && master->is(Json::String) && io::basename(master->string) == io::basename(named))) held = nullptr;
        }
        const auto kept = [&](const char* key) -> std::optional<double> {
            const Json* v = held ? held->find(key) : nullptr;
            return v && v->is(Json::Number) && std::isfinite(v->number) ? std::optional<double>(v->number) : std::nullopt;
        };
        const double by_records = ref.pixel_um / I.pixel_um;
        ref.pixel_ratio = std::isfinite(R.pixel_ratio) ? R.pixel_ratio : kept("pixel_ratio").value_or(by_records);
        ref.ratio_from = std::isfinite(R.pixel_ratio) ? "options" : kept("pixel_ratio") ? "calibration" : "records";
        if (!(ref.pixel_ratio >= 1)) throw Error("mosaic: the reference's pixel is finer than the mosaic's");
        if (std::isfinite(R.ax) && std::isfinite(R.ay)) ref.ax = R.ax, ref.ay = R.ay, ref.place_from = "options";
        else if (kept("ax") && kept("ay")) ref.ax = *kept("ax"), ref.ay = *kept("ay"), ref.place_from = "calibration";
        else {
            ref.place_from = "records";
            // from the two records' motors: where its stages stand from the anchor's, in the mosaic's pixels
            const Json* tiled = cal.find("tiles");
            const Json* orientation = tiled ? tiled->find("motors_orientation") : nullptr;
            const Json* on_ref = rnames[at].find("on_stage_px");
            const Json* on_anchor = names[static_cast<std::size_t>(I.anchor)].find("on_stage_px");
            const auto pair = [](const Json* j) { return j && j->is(Json::Array) && j->array.size() == 2 && j->array[0].is(Json::Number) && j->array[1].is(Json::Number); };
            if (!orientation || !orientation->is(Json::Number) || !pair(on_ref) || !pair(on_anchor))
                throw Error("mosaic: the calibrations do not hold the motors that place the reference on the mosaic's stage (tiles.motors_orientation, the scans' on_stage_px); give its place");
            const std::array<double, 2> d = calibration::geometry_calibration::motor_displacement(static_cast<int>(orientation->number), on_ref->array[0].number * by_records - on_anchor->array[0].number,
                                                                            on_ref->array[1].number * by_records - on_anchor->array[1].number);
            ref.ax = -d[0], ref.ay = d[1];
        }
        ref.height_um = std::isfinite(R.height_um) ? R.height_um : kept("height_um").value_or((member(RL, "rows").number - 1) / 2 * ref.row_um - (member(L, "rows").number - 1) / 2 * I.row_um);
        ref.height_from = std::isfinite(R.height_um) ? "options" : kept("height_um") ? "calibration" : "records";
        TileOptions o;
        o.device = I.options.device;
        o.params = for_tiles(0);
        o.cache_dir = I.options.cache_dir;
        o.log = I.options.log;
        I.ref_collector = std::make_shared<ReferenceCollector>();
        std::shared_ptr<ReferenceCollector> rc = I.ref_collector;
        o.external_backprojector = [rc](const FilterParams&) { return std::static_pointer_cast<ExternalBackprojector>(rc); };
        ref.open = tile_reconstructor(ref.master, R.geometry, ref.name, o);
        ref.row_origin = ref.open->row_origin, ref.rot_center = ref.open->rot_center;
        ref.n_angles = ref.open->reconstructor->n_grid(), ref.cols = ref.open->reconstructor->merged_width();
        ref.doable = ref.open->reconstructor->doable();
        rc->n_angles = ref.n_angles, rc->cols = ref.cols;
        if (!I.options.keep_tiles) ref.open->reconstructor->release_device();
        I.ref = std::move(ref);
        // the slices the reference holds both heights of
        const int lowest = static_cast<int>(std::ceil(I.mosaic_slice(I.ref->doable.first))), highest = static_cast<int>(std::floor(I.mosaic_slice(I.ref->doable.second - 1)));
        I.doable = {std::max(I.doable.first, lowest), std::min(I.doable.second, highest + 1)};
        if (I.doable.second <= I.doable.first) throw Error("mosaic: the reference holds none of the heights the tiles give");
        c.reference.cols = I.ref->cols, c.reference.n_angles = I.ref->n_angles, c.reference.rot_center = I.ref->rot_center;
        c.reference.ax = I.ref->ax, c.reference.ay = I.ref->ay, c.reference.pixel_ratio = I.ref->pixel_ratio;
        c.reference.taper = R.taper, c.reference.share = R.share, c.reference.curve = R.curve, c.reference.air = R.air, c.reference.slack = R.slack;
        c.reference.fan = I.ref->open->reconstructor->fan_of_columns();
    }
    I.canvas = std::make_unique<MosaicCanvas>(c, std::move(on_canvas));
    if (I.ref_collector) I.ref_collector->canvas = I.canvas.get();
    I.collector->canvas = I.canvas.get();
    for (const Impl::Tile& t : I.tiles) I.listing.push_back(t.pub);
    // Size the per-batch slice count so multi-slice chunks amortize filter margins without taking all of either
    // memory. The host's batch budget is min(16 GiB, MemAvailable / 3) (or VC_TOMOGRAPHY_MOSAIC_BATCH_BYTES). A
    // discrete GPU's batch uses at most half its free memory. A GPU that allocates from system RAM (integrated, e.g.
    // GB10) has no memory of its own: its working set is taken from the host's budget with the host arrays, and its
    // reported free memory (which counts the page cache as used) is not consulted.
    {
        const std::size_t size = static_cast<std::size_t>(I.canvas->sinogram_size());
        const std::size_t ng = static_cast<std::size_t>(I.n_angles);
        const std::size_t sino_bytes = sizeof(float) * ng * size;
        const std::size_t gpu_per_slice = (I.ref ? 4 : 2) * sino_bytes;  // G + W accumulators, and the reference's two
        std::size_t host_budget = std::size_t{8} << 30;
        if (const char* env = std::getenv("VC_TOMOGRAPHY_MOSAIC_BATCH_BYTES"); env && *env) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(env, &end, 10);
            if (end != env && v > 0) host_budget = static_cast<std::size_t>(v);
        } else {
            // On Linux, size the host batch budget up to min(16 GiB, MemAvailable / 3).
            std::ifstream meminfo("/proc/meminfo");
            std::string key;
            std::size_t kb = 0;
            while (meminfo >> key >> kb) {
                if (key == "MemAvailable:") {
                    host_budget = std::clamp<std::size_t>((kb << 10) / 3, std::size_t{1} << 30, std::size_t{16} << 30);
                    break;
                }
                meminfo.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            }
        }
        const std::size_t kept_arrays = I.canvas->exposure_weighted() ? 2
            : ((!I.options.rebin_angles || (I.options.levels && I.tiles.size() > 1) || I.ref) ? 1 : 0);
        std::size_t host_per_slice = kept_arrays * sizeof(float) * ng * I.tiles.size() * static_cast<std::size_t>(shift_row_stride(I.cols));
        std::size_t host_fixed = 0;
        std::size_t gpu_limit = 64;
        if (I.options.device == Device::CPU) host_per_slice += gpu_per_slice;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (I.options.device == Device::CUDA) {
            const std::size_t image = static_cast<std::size_t>(I.canvas->size());
            const RampGeometry rg = ramp_geometry(static_cast<int>(size), I.n_angles, static_cast<float>((size - 1) / 2), 1, false, measured_angles);
            const std::size_t pad_bytes = sizeof(float) * ng * static_cast<std::size_t>(rg.npad);
            const std::size_t up_bytes = sino_bytes * static_cast<std::size_t>(std::max(1, c.bp_oversample));
            const std::size_t img_bytes = sizeof(float) * image * image;
            std::size_t fixed_vram = pad_bytes + sino_bytes + up_bytes + img_bytes;
            if (I.canvas->exposure_weighted()) fixed_vram += 2 * sino_bytes + img_bytes / 2;
            int dev = 0, integrated = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess && integrated) {
                host_per_slice += gpu_per_slice;
                host_fixed = fixed_vram;
            } else {
                std::size_t free_vram = 0, total_vram = 0;
                if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > 0) {
                    const std::size_t half = free_vram / 2;
                    const std::size_t avail = half > fixed_vram ? half - fixed_vram : 0;
                    gpu_limit = std::max<std::size_t>(1, avail / std::max<std::size_t>(1, gpu_per_slice));
                }
            }
        }
#endif
        const std::size_t host_avail = host_budget > host_fixed ? host_budget - host_fixed : 0;
        const std::size_t host_limit = host_per_slice ? std::max<std::size_t>(1, host_avail / host_per_slice) : 64;
        I.max_chunk_slices = static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>({gpu_limit, host_limit, 64})));
    }
}

MosaicReconstruction::~MosaicReconstruction() = default;

MosaicOptions mosaic_settings(const std::vector<std::string>& items) {
    MosaicOptions o;
    std::vector<std::string> rest;
    const auto value_of = [](const std::string& s, const char* key) -> std::optional<std::string> {
        const std::string head = std::string(key) + "=";
        return s.rfind(head, 0) == 0 ? std::optional<std::string>(s.substr(head.size())) : std::nullopt;
    };
    for (const std::string& s : items) {
        if (value_of(s, "geometry")) continue;
        if (const auto v = value_of(s, "reference")) o.reference.geometry = io::read_text(*v);
        else if (const auto v = value_of(s, "reference_projections")) o.reference.projections = *v;
        else if (const auto v = value_of(s, "reference_scan")) o.reference.scan = *v;
        else if (const auto v = value_of(s, "reference_taper")) o.reference.taper = std::stoi(*v);
        else if (const auto v = value_of(s, "tile_taper")) o.taper = std::stoi(*v);
        else if (const auto v = value_of(s, "tile_levels")) o.levels = *v != "false" && *v != "0";
        else if (const auto v = value_of(s, "tile_rebin")) {
            if (*v == "linear" || *v == "lanczos3" || *v == "measured" || *v == "exposure") o.rebin_angles = true, o.rebin_kernel = *v;
            else {
                if (*v != "true" && *v != "false" && *v != "1" && *v != "0") throw Error("tile_rebin expects true, false, linear, lanczos3, measured or exposure");
                o.rebin_kernel = "two_pass";
                o.rebin_angles = *v == "true" || *v == "1";
            }
        } else rest.push_back(s);
    }
    o.params = parse_settings(rest);
    return o;
}
std::pair<int, int> MosaicReconstruction::doable() const { return impl_->doable; }
int MosaicReconstruction::size() const { return impl_->canvas->size(); }
double MosaicReconstruction::pixel_size_m() const { return impl_->pixel_size_m; }
const std::vector<MosaicTile>& MosaicReconstruction::tiles() const { return impl_->listing; }
const std::vector<std::vector<double>>& MosaicReconstruction::levels() const { return impl_->levels; }
const std::vector<double>& MosaicReconstruction::angle_spread() const { return impl_->spread; }
const std::vector<CanvasRelation>& MosaicReconstruction::relations() const { return impl_->relations; }

int MosaicReconstruction::max_chunk() const {
    return impl_->max_chunk_slices;
}

std::string MosaicReconstruction::info_json() const {
    const Impl& I = *impl_;
    Json tiles = Json::list();
    for (const Impl::Tile& t : I.tiles)
        tiles.add(Json::dict()
                      .set("name", Json::of(t.pub.name))
                      .set("master", Json::of(t.pub.master))
                      .set("ax", Json::of(t.pub.ax))
                      .set("ay", Json::of(t.pub.ay))
                      .set("height", Json::of(t.pub.height))
                      .set("exposure_gate_rad", Json::of(t.pub.exposure_gate_rad))
                      .set("rot_center", Json::of(t.pub.rot_center))
                      .set("doable", Json::list().add(Json::whole_number(t.pub.doable.first)).add(Json::whole_number(t.pub.doable.second))));
    const CanvasConfig& c = I.canvas->config();
    Json out = Json::dict();
    if (I.ref)
        out.set("reference", Json::dict()
                                 .set("name", Json::of(I.ref->name))
                                 .set("master", Json::of(I.ref->master))
                                 .set("ax", Json::of(I.ref->ax))
                                 .set("ay", Json::of(I.ref->ay))
                                 .set("pixel_ratio", Json::of(I.ref->pixel_ratio))
                                 .set("height_um", Json::of(I.ref->height_um))
                                 .set("row_origin", Json::of(I.ref->row_origin))
                                 .set("row_um", Json::of(I.ref->row_um))
                                 .set("mosaic_row_um", Json::of(I.row_um))
                                 .set("rot_center", Json::of(I.ref->rot_center))
                                 .set("n_angles", Json::whole_number(I.ref->n_angles))
                                 .set("columns", Json::whole_number(I.ref->cols))
                                 .set("share", Json::of(c.reference.share))
                                 .set("curve", Json::of_bool(c.reference.curve))
                                 .set("slack", Json::of(c.reference.slack))
                                 .set("fan_per_column", Json::of(I.ref->open->reconstructor->fan_per_column()))
                                 .set("from", Json::dict().set("place", Json::of(I.ref->place_from)).set("pixel_ratio", Json::of(I.ref->ratio_from)).set("height_um", Json::of(I.ref->height_from)))
                                 .set("doable", Json::list().add(Json::whole_number(I.ref->doable.first)).add(Json::whole_number(I.ref->doable.second))));
    return out
        .set("doable", Json::list().add(Json::whole_number(I.doable.first)).add(Json::whole_number(I.doable.second)))
        .set("size", Json::whole_number(I.canvas->size()))
        .set("sinogram_size", Json::whole_number(I.canvas->sinogram_size()))
        .set("half", Json::whole_number(I.canvas->half()))
        .set("n_angles", Json::whole_number(I.n_angles))
        .set("columns", Json::whole_number(I.cols))
        .set("pixel_size_m", Json::of(I.pixel_size_m))
        .set("reduce", Json::whole_number(I.options.reduce))
        .set("bin", Json::whole_number(I.options.bin))
        .set("angle_bin", Json::whole_number(I.angle_bin))
        .set("row_origin", Json::of(I.row_origin))
        .set("anchor", Json::of(I.tiles[static_cast<std::size_t>(I.anchor)].pub.name))
        .set("taper", Json::whole_number(c.taper))
        .set("quadratic_overlap", Json::of_bool(c.quadratic_overlap))
        .set("levels", Json::of_bool(c.levels))
        .set("rebin_angles", Json::of_bool(c.rebin_angles))
        .set("rebin_kernel", Json::of(c.rebin_angles ? c.rebin_kernel : "direct"))
        .set("exposure_weighted", Json::of_bool(I.canvas->exposure_weighted()))
        .set("bp_interp", Json::of(c.bp_interp))
        .set("bp_oversample", Json::whole_number(c.bp_oversample))
        .set("ramp_filter_name", Json::of(c.ramp_filter_name))
        .set("tile_parameters", Json::parse(I.tile_params))
        .set("tiles", tiles)
        .text();
}

void MosaicReconstruction::Impl::gather(int lo, int n, const std::string& slice_tag) {
    Impl& I = *this;
    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::time_point since) {
        return std::chrono::duration<double>(Clock::now() - since).count();
    };
    const bool verbose = static_cast<bool>(I.options.log);
    I.canvas->begin(n);
    if (I.options.rebin_angles && (I.options.rebin_kernel == "measured" || I.options.rebin_kernel == "exposure")) {
        for (std::size_t k = 0; k < I.tiles.size(); ++k) {
            const auto angles = I.open(k).reconstructor->nearest_view_angles(lo, lo + n);
            for (int y = 0; y < n; ++y)
                I.canvas->add_view_angles(y, angles.data() + static_cast<std::size_t>(y) * I.n_angles);
            I.close(k);
        }
    }
    std::vector<float> own(static_cast<std::size_t>(n));   // a tile's own slices: one pixel each, left empty
    const SliceRoi one{0, 1, 0, 1};
    const auto t_tiles = Clock::now();
    const std::size_t n_tiles = I.tiles.size();
    for (std::size_t k = 0; k < n_tiles; ++k) {
        const auto t_one = Clock::now();
        const std::uint64_t b0 = verbose ? remote_counts().bytes : 0;
        TileReconstruction& t = I.open(k);
        // Cross-tile I/O pipelining: begin fetching tile k+1's first angle block while tile k finishes GPU work.
        if (k + 1 < n_tiles) I.open(k + 1).reconstructor->prefetch_start(lo, lo + n);
        I.collector->tile = static_cast<int>(k), I.collector->h_lo = lo;
        t.reconstructor->reconstruct(lo, lo + n, own.data(), nullptr, &one);
        I.close(k);
        if (verbose) {
            const double dt = secs(t_one), elapsed = secs(t_tiles);
            const double eta = elapsed * static_cast<double>(n_tiles - k - 1) / static_cast<double>(k + 1);
            const std::uint64_t db = remote_counts().bytes - b0;
            char buf[256];
            if (db > 0) {
                const double gb = static_cast<double>(db) * 1e-9;
                const double mb_s = dt > 1e-6 ? (static_cast<double>(db) * 1e-6 / dt) : 0.0;
                std::snprintf(buf, sizeof(buf), "mosaic %s: tile %zu/%zu (%s) %.1f s (%.2f GB, %.1f MB/s) | elapsed %.1f s, ~%.0f s left",
                              slice_tag.c_str(), k + 1, n_tiles, I.listing[k].name.c_str(), dt, gb, mb_s, elapsed, eta);
            } else {
                std::snprintf(buf, sizeof(buf), "mosaic %s: tile %zu/%zu (%s) %.1f s | elapsed %.1f s, ~%.0f s left",
                              slice_tag.c_str(), k + 1, n_tiles, I.listing[k].name.c_str(), dt, elapsed, eta);
            }
            I.options.log(buf);
        }
    }
}

void MosaicReconstruction::reconstruct(int h_lo, int h_hi, float* out, const SliceRoi* roi, std::vector<CanvasDebug>* debug) {
    Impl& I = *impl_;
    if (h_lo < I.doable.first || h_hi > I.doable.second || h_hi <= h_lo) throw Error("mosaic: slices outside the doable span");
    const int size = I.canvas->size(), limit = std::min(max_chunk(), h_hi - h_lo);
    const std::size_t plane = roi ? static_cast<std::size_t>(roi->y1 - roi->y0) * (roi->x1 - roi->x0) : static_cast<std::size_t>(size) * size;
    if (debug) debug->assign(static_cast<std::size_t>(h_hi - h_lo), CanvasDebug{});
    I.levels.clear(), I.spread.clear(), I.relations.clear();
    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::time_point since) {
        return std::chrono::duration<double>(Clock::now() - since).count();
    };
    const bool verbose = static_cast<bool>(I.options.log);
    for (int lo = h_lo; lo < h_hi;) {
        const auto t_chunk = Clock::now();
        const int n = std::min(limit, h_hi - lo);
        const SliceRoi one{0, 1, 0, 1};
        const std::string slice_tag = (n == 1) ? ("slice " + std::to_string(lo)) : ("slices " + std::to_string(lo) + ".." + std::to_string(lo + n - 1));
        I.gather(lo, n, slice_tag);
        if (I.ref) {
            // the reference's slices either side of every slice of the chunk
            const auto t_ref = Clock::now();
            ReferenceCollector& rc = *I.ref_collector;
            rc.slices.resize(static_cast<std::size_t>(n));
            int first = std::numeric_limits<int>::max(), last = std::numeric_limits<int>::min();
            for (int y = 0; y < n; ++y) {
                const double s = I.reference_slice(lo + y), below = std::floor(s);
                rc.slices[static_cast<std::size_t>(y)] = s;
                first = std::min(first, static_cast<int>(below)), last = std::max(last, static_cast<int>(below) + (s > below ? 1 : 0));
            }
            std::vector<float> own_ref(static_cast<std::size_t>(last - first + 1));
            I.ref->open->reconstructor->reconstruct(first, last + 1, own_ref.data(), nullptr, &one);
            if (!I.options.keep_tiles) I.ref->open->reconstructor->release_device();
            if (verbose) {
                char buf[200];
                std::snprintf(buf, sizeof(buf), "mosaic %s: reference %s slices %d..%d %.1f s", slice_tag.c_str(), I.ref->name.c_str(), first, last, secs(t_ref));
                I.options.log(buf);
            }
        }
        const auto t_fbp = Clock::now();
        for (int y = 0; y < n; ++y) {
            const auto index = static_cast<std::size_t>(lo - h_lo + y);
            I.canvas->slice(y, out + index * plane, roi, debug ? &(*debug)[index] : nullptr);
            I.levels.push_back(I.canvas->levels(y));
            I.spread.push_back(I.canvas->angle_spread(y));
            if (I.ref) I.relations.push_back(I.canvas->relation(y));
        }
        if (verbose) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "mosaic %s: canvas FBP %.1f s (chunk total %.1f s)",
                          slice_tag.c_str(), secs(t_fbp), secs(t_chunk));
            I.options.log(buf);
        }
        lo += n;
    }
}

ReferenceMeasurement MosaicReconstruction::measure_reference(int h, const ReferenceSearch& search) {
    Impl& I = *impl_;
    if (!I.ref) throw Error("mosaic: no reference to measure (MosaicOptions::reference)");
    if (h < I.doable.first || h >= I.doable.second) throw Error("mosaic: slice outside the doable span");
    if (search.rows < 2 || search.iterations < 1) throw Error("mosaic: measure_reference searches two rows either side at least, in one step or more");
    Impl::Reference& ref = *I.ref;
    MosaicCanvas& canvas = *I.canvas;
    ReferenceCollector& rc = *I.ref_collector;
    SliceReconstructor& pipe = *ref.open->reconstructor;
    const CanvasReference start = canvas.config().reference;
    const std::string tag = "slice " + std::to_string(h);
    const auto say = [&](const std::string& text) {
        if (I.options.log) I.options.log("mosaic " + tag + ": reference " + ref.name + " " + text);
    };
    const auto number = [](const char* format, double v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), format, v);
        return std::string(buf);
    };
    I.gather(h, 1, tag);
    // whatever happens, the canvas and the reference's pipeline are left as they were
    struct Restore {
        std::function<void()> f;
        ~Restore() { f(); }
    } restore{[&] {
        rc.on_slice = nullptr;
        try {
            canvas.clear_reference(0);
            canvas.move_reference(start.ax, start.ay, start.pixel_ratio);
        } catch (...) {
        }
        if (!I.options.keep_tiles) pipe.release_device();
    }};
    const std::size_t count = static_cast<std::size_t>(ref.n_angles) * ref.cols;
    const SliceRoi one{0, 1, 0, 1};
    double ax = start.ax, ay = start.ay, ratio = start.pixel_ratio;
    const auto square = [](double v) { return v * v; };
    // The reference's slices about the height found, held in the device's memory: the place is fitted and the height
    // looked for again from these, and its frames are read no more.
    constexpr int kNear = 3;   // whole slices compared either side once a height is known
    struct Held {
        Array<float> rows, weights;
        std::vector<float> angles;
        explicit Held(Device d) : rows(d), weights(d) {}
    };
    std::vector<std::unique_ptr<Held>> held;
    int held_first = 0;
    const auto hold = [&](int first, int last) {
        held.clear();
        for (int r = first; r <= last; ++r) held.push_back(std::make_unique<Held>(I.options.device));
        held_first = first;
        int got = 0;
        rc.on_slice = [&](int r, const float* rows, const float* weights, const float* angles) {
            if (r < first || r > last) return;
            Held& H = *held[static_cast<std::size_t>(r - first)];
            H.rows.copy(rows, count), H.weights.copy(weights, count), H.angles.assign(angles, angles + ref.n_angles);
            ++got;
        };
        std::vector<float> own(static_cast<std::size_t>(last - first + 1));
        pipe.reconstruct(first, last + 1, own.data(), nullptr, &one);
        rc.on_slice = nullptr;
        if (got != last - first + 1) throw Error("mosaic: the reference's pipeline did not give every slice asked for");
    };
    const auto holds = [&](int first, int last) { return !held.empty() && first >= held_first && last < held_first + static_cast<int>(held.size()); };
    // (whatever the canvas holds of the reference is forgotten, and its place set as it stands)
    const auto add = [&](int r, double part) {
        Held& H = *held[static_cast<std::size_t>(r - held_first)];
        canvas.add_reference(0, H.rows.data(), H.weights.data(), H.angles.data(), part);
    };
    const auto placed_anew = [&] {
        canvas.clear_reference(0);
        canvas.move_reference(ax, ay, ratio);
    };

    // the relation's residual with each of the reference's whole slices first .. last, at the place as it stands:
    // from the slices held, else from its pipeline
    const auto compare_whole = [&](int first, int last) {
        std::vector<std::pair<int, double>> found;
        placed_anew();
        if (holds(first, last)) {
            for (int r = first; r <= last; ++r) {
                canvas.clear_reference(0);
                add(r, 1.0);
                found.emplace_back(r, canvas.compare_reference(0).residual);
            }
            canvas.clear_reference(0);
            return found;
        }
        rc.on_slice = [&](int r, const float* rows, const float* weights, const float* angles) {
            canvas.clear_reference(0);
            canvas.add_reference(0, rows, weights, angles, 1.0);
            found.emplace_back(r, canvas.compare_reference(0).residual);
        };
        std::vector<float> own(static_cast<std::size_t>(last - first + 1));
        pipe.reconstruct(first, last + 1, own.data(), nullptr, &one);
        rc.on_slice = nullptr;
        canvas.clear_reference(0);
        std::sort(found.begin(), found.end());
        if (static_cast<int>(found.size()) != last - first + 1) throw Error("mosaic: the reference's pipeline did not give every slice asked for");
        return found;
    };
    // the height the residual is least at, within `reach` rows of `about`; the search moves on while the least is
    // at an end of it
    const auto least = [&](int about, int reach, std::vector<std::pair<int, double>>* compared) {
        for (int attempt = 0; attempt < 4; ++attempt) {
            const int first = std::max(ref.doable.first, about - reach), last = std::min(ref.doable.second - 1, about + reach);
            if (last - first < 2) throw Error("mosaic: the reference holds too few heights about the mosaic's slice");
            const std::vector<std::pair<int, double>> found = compare_whole(first, last);
            std::size_t m = 0;
            for (std::size_t i = 1; i < found.size(); ++i)
                if (found[i].second < found[m].second) m = i;
            say("slices " + std::to_string(first) + ".." + std::to_string(last) + ": residual least at " + std::to_string(found[m].first) + " (" + number("%.5f", found[m].second) + "; at the ends " +
                number("%.5f", found.front().second) + ", " + number("%.5f", found.back().second) + ")");
            if (m > 0 && m + 1 < found.size()) {
                if (compared) *compared = found;
                const double a = square(found[m - 1].second), b = square(found[m].second), c = square(found[m + 1].second), bend = a - 2 * b + c;
                return found[m].first + (bend > 0 ? 0.5 * (a - c) / bend : 0.0);
            }
            if ((m == 0 && first == ref.doable.first) || (m > 0 && last == ref.doable.second - 1))
                throw Error("mosaic: the reference's heights end before the relation's residual is least");
            about = found[m].first;
        }
        throw Error("mosaic: the relation's residual keeps falling beyond the heights searched: the reference is far from the height it starts at (MosaicReference::height_um)");
    };
    // the relation at the place as it stands and at the height `at`: the two slices either side by their parts
    const auto compare_at = [&](double at, ReferenceStep* step) {
        const int lo = static_cast<int>(std::floor(at));
        const double part = at - lo;
        if (lo < ref.doable.first || lo + 1 >= ref.doable.second) throw Error("mosaic: the height measured lies at the end of what the reference holds");
        const int first = std::max(ref.doable.first, lo - kNear), last = std::min(ref.doable.second - 1, lo + 1 + kNear);
        if (!holds(first, last)) hold(first, last);
        placed_anew();
        if (part < 1) add(lo, 1 - part);
        if (part > 0) add(lo + 1, part);
        return canvas.compare_reference(0, step);
    };

    ReferenceMeasurement out;
    out.slice = h;
    double at = I.reference_slice(h);
    const double far = start.pixel_ratio * std::max(ref.rot_center, ref.cols - 1 - ref.rot_center);   // of its rows' ends from its axis [canvas px]
    bool placed = false;
    for (int round = 0; round < 6; ++round) {
        std::vector<std::pair<int, double>> compared;
        const double found = least(static_cast<int>(std::lround(at)), round == 0 ? search.rows : kNear, round == 0 ? &compared : nullptr);
        for (const auto& [slice, residual] : compared) out.heights.push_back(slice), out.residuals.push_back(residual);
        const bool settled = round > 0 && std::fabs(found - at) < 0.05;
        at = found;
        say("height: its slice " + number("%.3f", at));
        if (settled) {
            out.converged = placed;
            break;
        }
        ReferenceStep step;
        step.with_ratio = search.ratio;
        CanvasRelation best = compare_at(at, &step);
        if (round == 0) out.at_start = best;
        double bx = ax, by = ay, br = ratio, scale = 1;
        placed = false;
        for (int i = 0; i < search.iterations; ++i) {
            if (scale * std::max({std::fabs(step.ax), std::fabs(step.ay), std::fabs(step.ratio) * far}) < 0.01) {
                placed = true;
                break;
            }
            ax = bx + scale * step.ax, ay = by + scale * step.ay, ratio = br * (1 + scale * step.ratio);
            ReferenceStep next;
            next.with_ratio = search.ratio;
            const CanvasRelation q = compare_at(at, &next);
            ++out.iterations;
            say("place (" + number("%.2f", ax) + ", " + number("%.2f", ay) + ") ratio " + number("%.5f", ratio) + ": residual " + number("%.5f", q.residual) + (q.residual < best.residual ? "" : " (not kept)"));
            if (q.residual < best.residual) best = q, bx = ax, by = ay, br = ratio, step = next, scale = std::min(1.0, 2 * scale);
            else scale /= 2;
        }
        ax = bx, ay = by, ratio = br;
        out.relation = best;
    }
    out.ax = ax, out.ay = ay, out.pixel_ratio = ratio;
    out.reference_slice = at;
    out.height_um = (at + ref.row_origin) * ref.row_um - (h + I.row_origin) * I.row_um;
    return out;
}

std::string MosaicReconstruction::calibration_with_reference(const std::vector<ReferenceMeasurement>& measured) const {
    const Impl& I = *impl_;
    if (!I.ref) throw Error("mosaic: no reference (MosaicOptions::reference)");
    if (measured.empty()) throw Error("mosaic: no measurement of the reference to write");
    double ax = 0, ay = 0, ratio = 0, height = 0;
    Json slices = Json::list();
    for (const ReferenceMeasurement& m : measured) {
        ax += m.ax / measured.size(), ay += m.ay / measured.size(), ratio += m.pixel_ratio / measured.size(), height += m.height_um / measured.size();
        slices.add(Json::dict()
                       .set("slice", Json::whole_number(m.slice))
                       .set("ax", Json::of(m.ax))
                       .set("ay", Json::of(m.ay))
                       .set("pixel_ratio", Json::of(m.pixel_ratio))
                       .set("height_um", Json::of(m.height_um))
                       .set("reference_slice", Json::of(m.reference_slice))
                       .set("residual", Json::of(m.relation.residual))
                       .set("residual_at_start", Json::of(m.at_start.residual))
                       .set("rays", Json::whole_number(static_cast<long long>(m.relation.rays)))
                       .set("air", Json::of(m.relation.air))
                       .set("gain", Json::of(m.relation.gain))
                       .set("curve", Json::of(m.relation.curve))
                       .set("iterations", Json::whole_number(m.iterations))
                       .set("converged", Json::of_bool(m.converged)));
    }
    Json cal = Json::parse(I.geometry);
    cal.put("reference", Json::dict()
                             .set("scan", Json::of(I.ref->name))
                             .set("master", Json::of(I.ref->named))
                             .set("ax", Json::of(ax))
                             .set("ay", Json::of(ay))
                             .set("pixel_ratio", Json::of(ratio))
                             .set("height_um", Json::of(height))
                             .set("slices", std::move(slices)));
    return cal.text();
}

}  // namespace vc_tomography
