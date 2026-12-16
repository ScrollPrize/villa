#include <algorithm>
#include <cmath>
#include <numeric>

#include "common/accumulate_core.hpp"
#include "common/interp_core.hpp"
#include "vc_tomography/accumulate.hpp"
#include "common/overlap.hpp"
#include "vc_tomography/sino.hpp"
#include "../common/elementwise_core.hpp"
#include "each.hpp"

namespace vc_tomography {

ContributorList make_contributors(const int32_t* j0, int n_proj, int n_grid, int g0, int g1, bool upper_bin) {
    ContributorList c;
    c.g0 = g0;
    c.g1 = g1;
    const int L = g1 - g0;
    std::vector<std::vector<std::pair<int32_t, int8_t>>> lists(L);
    for (int k = 0; k < n_proj; ++k) {  // ascending projection order
        const int a = j0[k], b = (j0[k] + 1) % n_grid;
        if (a >= g0 && a < g1) lists[a - g0].push_back({k, 0});  // j0 == n_grid is dropped (reference)
        if (upper_bin && b >= g0 && b < g1) lists[b - g0].push_back({k, 1});
    }
    c.offsets.resize(L + 1, 0);
    for (int i = 0; i < L; ++i) c.offsets[i + 1] = c.offsets[i] + static_cast<int32_t>(lists[i].size());
    c.proj.reserve(c.offsets[L]);
    c.role.reserve(c.offsets[L]);
    for (auto& l : lists)
        for (auto [k, r] : l) {
            c.proj.push_back(k);
            c.role.push_back(r);
        }
    return c;
}

void contributor_slots(const ContributorList& c, int n_proj, std::vector<int32_t>& slot, std::vector<int32_t>& slot_proj) {
    slot.assign(static_cast<std::size_t>(n_proj), -1);
    for (int32_t k : c.proj) slot[k] = 0;
    slot_proj.clear();
    for (int k = 0; k < n_proj; ++k)
        if (slot[k] == 0) {
            slot[k] = static_cast<int32_t>(slot_proj.size());
            slot_proj.push_back(k);
        }
}

ColumnCachePlan column_cache_plan(const AccumScanView& s, const ContributorList& c, const AccumParams& p) {
    ColumnCachePlan k;
    k.measured_exact = p.measured_only && s.x_exact && (s.col_offset || s.map_cols);
    k.use = (!p.measured_only || k.measured_exact) && !s.col_val && !c.proj.empty();
    if (!k.use) return k;
    contributor_slots(c, s.n_proj, k.slot, k.slot_proj);
    k.shift = s.x_exact && (s.fract_x != 0.f || s.col_offset || s.map_cols);
    k.stride = k.shift ? shift_row_stride(s.det_cols) : s.det_cols;
    return k;
}

void set_x_kernel(AccumScanView& v, int interp, bool exact) {
    v.x_taps = 0;
    v.x_exact = 0;
    if (v.fract_x == 0.f || interp == interp_core::Linear) return;
    v.x_exact = exact ? 1 : 0;
    if (interp != interp_core::Cubic && interp != interp_core::Lanczos3)
        throw Error("x_interp must be linear, cubic or lanczos3");
    const int T = interp == interp_core::Cubic ? 4 : 6;
    double w[8], sum = 0;
    for (int i = 0; i < T; ++i) {   // tap i: column c0 - T / 2 + i, at  i - T / 2 + fract_x  from the source position
        const float d = static_cast<float>(i - T / 2) + v.fract_x;
        w[i] = interp == interp_core::Cubic ? interp_core::keys(d) : interp_core::lanczos3(d);
        sum += w[i];
    }
    for (int i = 0; i < T; ++i) v.x_w[i] = static_cast<float>(w[i] / sum);
    v.x_taps = T;
}

int z_kernel_from_name(const std::string& name) {
    using namespace interp_core;
    return named(name, {Linear, Cubic, Lanczos3, Lanczos8}, "z_interp");
}

const char* z_kernel_name(int interp) { return interp_core::name_of(interp); }

int z_kernel_context(int interp) {
    if (interp == interp_core::Linear) return 0;
    if (interp == interp_core::Cubic) return 1;
    if (interp == interp_core::Lanczos3) return 2;
    if (interp == interp_core::Lanczos8) return 7;
    throw Error("z_interp must be linear, cubic, lanczos3 or lanczos8");
}

std::vector<float> z_kernel_weights(const std::vector<float>& fract_v, int interp) {
    const int T = 2 + 2 * z_kernel_context(interp);
    if (T == 2) return {};
    std::vector<float> out(fract_v.size() * T);
    static_assert(2 + 2 * 7 <= z_max_taps, "the widest vertical kernel fits the callers' weight buffers");
    for (std::size_t k = 0; k < fract_v.size(); ++k) {
        double w[z_max_taps], sum = 0;
        for (int i = 0; i < T; ++i) {   // tap i: row t - (T / 2 - 1) + i, at  i - (T / 2 - 1) - a  from the position t + a
            const float d = static_cast<float>(i - (T / 2 - 1)) - fract_v[k];
            w[i] = interp == interp_core::Cubic ? interp_core::keys(d) : interp == interp_core::Lanczos8 ? interp_core::lanczos8(d) : interp_core::lanczos3(d);
            sum += w[i];
        }
        for (int i = 0; i < T; ++i) out[k * T + i] = static_cast<float>(w[i] / sum);
    }
    return out;
}

std::vector<float> z_kernel_lut(int interp, int n) {
    std::vector<float> fr(n + 1);
    for (int i = 0; i <= n; ++i) fr[i] = static_cast<float>(i) / static_cast<float>(n);
    return z_kernel_weights(fr, interp);
}

LuminosityKernel luminosity_kernel() {
    LuminosityKernel k;
    const int r = k.radius;
    const float sigma = r / 2.f;
    k.gx.resize(2 * r + 1);
    k.gz.resize(2 * r + 1);
    for (int d = -r; d <= r; ++d) {
        k.gx[d + r] = std::exp(-0.5f * d * d / (sigma * sigma));
        k.gz[d + r] = std::exp(-0.5f * d * d / (sigma * sigma));
    }
    return k;
}

namespace cpu {

using namespace vc_tomography::accum_core;

void accumulate(const AccumScanView& view, const ContributorList& c, const AccumParams& p, float* R, float* RW,
                const float* weight2, float* R2, float* RW2) {
    const int L = c.g1 - c.g0;
    AccumScanView s = view;
    // the vertically interpolated values of the block's projections, once each (they are the same at every column
    // tap of every pixel a sample lands on); measured-only gridding interpolates per corner instead, unless the scan
    // has a lateral registration or the lateral part of a map: then its measured values are read exactly as well
    // (AccumScanView::col_wt)
    thread_local std::vector<float> col, col_wt, col_w, col_w2, ff;
    const ColumnCachePlan cache = column_cache_plan(s, c, p);
    const bool measured_exact = cache.measured_exact;
    if (cache.use) {
        const std::vector<int32_t>& slot = cache.slot;
        const std::vector<int32_t>& slot_proj = cache.slot_proj;
        const int n_slots = static_cast<int>(slot_proj.size()), W = s.det_cols;
        const bool shift = cache.shift;
        const int stride = cache.stride;
        col.resize(static_cast<std::size_t>(n_slots) * p.H * stride);
        if (measured_exact) col_wt.resize(col.size());
        // (not measured-only: the rows' weights with their values, of both weight maps; the gather below reads them)
        const std::size_t n_w = measured_exact ? 0 : static_cast<std::size_t>(n_slots) * p.H * W;
        col_w.resize(n_w);
        col_w2.resize(weight2 ? n_w : 0);
        // every raw sample flat-fielded once (the vertical kernel reads each at up to z_taps stack rows)
        ff.resize(static_cast<std::size_t>(n_slots) * s.win_rows * W);
        float* const flat_fielded = ff.data();   // (the calling thread's buffers: `ff`, `col` name others in each worker)
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
        for (int q = 0; q < n_slots; ++q)
            for (int w = 0; w < s.win_rows; ++w) {
                float* out = flat_fielded + (static_cast<std::size_t>(q) * s.win_rows + w) * W;
                for (int x = 0; x < W; ++x) out[x] = flat_field_of_window(s, slot_proj[q], w, x);
            }
        s.col_slot = slot.data();
        s.ff = flat_fielded;
        float* const values = col.data();
        float* const weights = col_wt.data();
        float* const w1 = col_w.data();
        float* const w2 = weight2 ? col_w2.data() : nullptr;
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
        for (int q = 0; q < n_slots; ++q)
            for (int t = 0; t < p.H; ++t) {
                float* out = values + (static_cast<std::size_t>(q) * p.H + t) * stride;
                if (measured_exact) {
                    float* wt = weights + (static_cast<std::size_t>(q) * p.H + t) * stride;
                    for (int x = 0; x < W; ++x) measured_value(s, slot_proj[q], t, x, p, out[x], wt[x]);
                    measured_row_for_exact_read(out, wt, W, s.col_guard);
                    continue;
                }
                // (a row to be read exactly must be finite: a pixel without a flat signal has no finite value and,
                // by the reconstructor's weight maps and column_weight, no weight: 0 in its place)
                const std::size_t o = (static_cast<std::size_t>(q) * p.H + t) * W;
                for (int x = 0; x < W; ++x)
                    column_cache_entry(s, weight2, slot_proj[q], t, x, p.non_zero, shift, out[x], w1 + o + x, w2 ? w2 + o + x : nullptr);
            }
        if (shift && s.map_cols) {   // each ideal column from its detector column: the detector map, the frames' scale
            std::vector<ResampleRow> row(static_cast<std::size_t>(n_slots) * p.H);
            for (int q = 0; q < n_slots; ++q)
                for (int t = 0; t < p.H; ++t) row[static_cast<std::size_t>(q) * p.H + t] = resample_row(s, slot_proj[q], t);
            ResampleGeometry g;
            g.map = s.map;
            g.slope_col = s.slope_col;
            g.scale_col = s.scale_col;
            g.scale_row = s.scale_row;
            resample_rows(values, n_slots * p.H, W, row.data(), g);
        } else if (shift && s.col_offset) {   // each row by its own amount: the frames' lateral registration
            std::vector<float> delay(static_cast<std::size_t>(n_slots) * p.H);
            for (int q = 0; q < n_slots; ++q)
                for (int t = 0; t < p.H; ++t) delay[static_cast<std::size_t>(q) * p.H + t] = column_delay(s, slot_proj[q], t);
            shift_rows(values, n_slots * p.H, W, s.fract_x, delay.data());
        } else if (shift) {
            shift_rows(values, n_slots * p.H, W, s.fract_x);
        }
        s.col_val = values;
        s.col_slot = slot.data();
        s.col_rows = p.H;
        s.col_stride = stride;
        s.col_shifted = shift ? 1 : 0;
        if (measured_exact) s.col_wt = weights;
        else s.col_w = w1;
    }
    for (int pass = 0; pass < (weight2 ? 2 : 1); ++pass) {
        if (pass == 1) {
            s.weight = weight2;
            if (s.col_w) s.col_w = col_w2.data();
        }
        float* const Rp = pass ? R2 : R;
        float* const RWp = pass ? RW2 : RW;
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
        for (int jl = 0; jl < L; ++jl)
            for (int t = 0; t < p.H; ++t) {
                float* r = Rp + (static_cast<std::size_t>(jl) * p.H + t) * p.NX;
                float* w = RWp + (static_cast<std::size_t>(jl) * p.H + t) * p.NX;
                for (int X = 0; X < p.NX; ++X) {
                    float a = r[X], b = w[X];
                    for (int e = c.offsets[jl]; e < c.offsets[jl + 1]; ++e)
                        contribute(s, c.proj[e], c.role[e], t, X, p, a, b);
                    r[X] = a;
                    w[X] = b;
                }
            }
    }
}

void luminosity_sums(const float* R, const float* RW, int L, int H, int NX, int cx, const LuminosityKernel& k,
                     float* A, float* B) {
#pragma omp parallel for collapse(2)
    for (int j = 0; j < L; ++j)
        for (int t = 0; t < H; ++t)
            window_sum(R, RW, H, NX, j, t, cx, k.gx.data(), k.gz.data(), k.radius, A[j * H + t], B[j * H + t]);
}

void luminosity_apply(float* R, const float* RW, const float* W_prev, const float* A_ha, const float* B_ha,
                      const float* A_tot, const float* B_tot, int L, int H, int NX, float rep) {
#pragma omp parallel for collapse(2)
    for (int j = 0; j < L; ++j)
        for (int t = 0; t < H; ++t) {
            const int q = j * H + t;
            const float d = luminosity_diff(A_ha[q], B_ha[q], A_tot[q], B_tot[q]);
            const float dfin = (d * (rep + 100.0f)) / 200.0f;
            const std::size_t o = static_cast<std::size_t>(q) * NX;
            for (int x = 0; x < NX; ++x) R[o + x] += d * W_prev[o + x] - dfin * RW[o + x];
        }
}

void fit_overlap(overlap::Span span, overlap::Channel ch, int rows, int nx, const float* saved, overlap::Fit* fits) {
#pragma omp parallel for
    for (int q = 0; q < rows; ++q) {
        overlap::Moments m{};
        for (int t = 0; t < span.count(); ++t)
            overlap::observe(m, span, ch, std::size_t(q) * nx, t, saved[std::size_t(q) * span.count() + t]);
        fits[q] = m.fit(span);
    }
}

void apply_overlap(overlap::Span span, overlap::Channel ch, int rows, int nx, int height, const float* gz, int radius,
                   const overlap::Fit* fits) {
#pragma omp parallel for
    for (int q = 0; q < rows; ++q) {
        if (!fits[q].valid) continue;
        const auto fit = overlap::smooth(fits, q, height, gz, radius);
        const float d = overlap::offset(ch, q);
        for (int t = 0; t < span.width; ++t) overlap::adjust(span, fit, t, std::size_t(q) * nx, ch, d);
    }
}

void add_into(float* R, const float* A, std::size_t n) { each(n, elementwise::AddInto{R, A}); }
void divide(float* R, const float* RW, std::size_t n) { each(n, elementwise::Divide{R, RW}); }

void mend_null_weights(float* R, const float* RW, int L, int H, int NX, float thr, int x0, int x1) {
#pragma omp parallel for collapse(2)
    for (int j = 0; j < L; ++j)
        for (int t = 0; t < H; ++t) {
            const std::size_t o = (static_cast<std::size_t>(j) * H + t) * NX;
            mend_row(R + o, RW + o, NX, thr, x0, x1);
        }
}

void extend_filter_context(float* R, const float* RW, int L, int H, int NX, float empty, bool fill_columns) {
#pragma omp parallel for
    for (int j = 0; j < L; ++j) {
        const std::size_t base = static_cast<std::size_t>(j) * H * NX;
        std::vector<int> source(H);
        for (int y = 0; y < H; ++y) {
            const float* w = RW + base + static_cast<std::size_t>(y) * NX;
            source[y] = std::any_of(w, w + NX, [](float v) { return v > 0.f; }) ? y : -1;
        }
        nearest_filter_rows(source.data(), H);
        for (int y = 0; y < H; ++y) {
            if (!fill_columns && source[y] == y) continue;
            for (int x = 0; x < NX; ++x) fill_filter_pixel(R + base, RW + base, NX, y, x, source[y], empty, fill_columns);
        }
    }
}

void prepare_measured(float* R, float* RW, int L, int H, int NX, float thr, bool fill, float empty) {
#pragma omp parallel for
    for (int q = 0; q < L * H; ++q) {
        const std::size_t o = static_cast<std::size_t>(q) * NX;
        measured_support(R + o, RW + o, NX, thr);
    }
    if (fill) extend_filter_context(R, RW, L, H, NX, empty, true);
}

}  // namespace cpu
}  // namespace vc_tomography
