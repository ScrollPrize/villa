// Port of nabuxx span_info.cpp / etfscan.cpp geometry (float/double choices kept).
#include "vc_tomography/helical.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <tuple>

namespace vc_tomography {

SpanInfo make_span_info(const ScanTrajectory& t, double tol_steps) {
    if (t.z_translation_m.empty()) throw Error("make_span_info: bad trajectory");
    return make_span_info(t, tol_steps, t.z_translation_m.front());
}

SpanInfo make_span_info(const ScanTrajectory& t, double tol_steps, double z_origin_m) {
    const int n = static_cast<int>(t.n());
    if (n < 2 || static_cast<int>(t.z_translation_m.size()) != n) throw Error("make_span_info: bad trajectory");
    if (!(t.z_translation_scale > 0)) throw Error("make_span_info: z_translation_scale must be positive");
    if ((!t.row_offset.empty() && static_cast<int>(t.row_offset.size()) != n) ||
        (!t.row_slope.empty() && static_cast<int>(t.row_slope.size()) != n) ||
        (!t.col_offset.empty() && static_cast<int>(t.col_offset.size()) != n) ||
        (!t.col_slope.empty() && static_cast<int>(t.col_slope.size()) != n) ||
        (!t.col_scale.empty() && static_cast<int>(t.col_scale.size()) != n) ||
        (!t.row_scale.empty() && static_cast<int>(t.row_scale.size()) != n))
        throw Error("make_span_info: row_offset / row_slope / col_offset / col_slope / col_scale / row_scale must have one "
                    "value per projection");
    SpanInfo s;
    s.z_pix_per_proj.resize(n);
    s.x_pix_per_proj.resize(n);
    s.integer_shift_v.resize(n);
    s.fract_complement.resize(n);
    const double zp0 = z_origin_m / t.pixel_size_m;
    for (int i = 0; i < n; ++i) {
        s.z_pix_per_proj[i] = static_cast<float>((t.z_translation_m[i] / t.pixel_size_m - zp0) * t.z_translation_scale);
        const double lat = t.lateral_correction_m.empty() ? 0.0 : t.lateral_correction_m[i] / t.pixel_size_m;
        s.x_pix_per_proj[i] = static_cast<float>(lat) + t.x_readjustment;
        const float trans_v = s.z_pix_per_proj[i] + t.z_readjustment + (t.row_offset.empty() ? 0.f : t.row_offset[i]);
        const int c = static_cast<int>(std::ceil(trans_v));
        s.integer_shift_v[i] = c;
        s.fract_complement[i] = static_cast<float>(c) - trans_v;
    }
    const float zmax = *std::max_element(s.z_pix_per_proj.begin(), s.z_pix_per_proj.end());
    const float zmin = *std::min_element(s.z_pix_per_proj.begin(), s.z_pix_per_proj.end());
    const int top = std::max(t.det_rows, static_cast<int>(std::ceil(static_cast<float>(t.det_rows) + zmax + t.z_readjustment)));
    const int bottom = std::min(0, static_cast<int>(std::floor(0.0f + zmin + t.z_readjustment)));
    s.h_first = bottom;
    const int nh = top - bottom + 1;
    s.sunshine_start.assign(nh, -1);
    s.sunshine_end.assign(nh, -1);
    const double avg_step = (t.angles_deg[n - 1] - t.angles_deg[0]) / (n - 1);
    const float bonus = static_cast<float>(std::fabs(avg_step * tol_steps));
    // the detector's rows that hold data (ScanTrajectory::row_first, row_end; every row if none are named)
    const bool some_rows = t.row_end > t.row_first;
    if (some_rows && (t.row_first < 0 || t.row_end > t.det_rows)) throw Error("make_span_info: the rows that hold data lie outside the detector");
    const int row_lo = some_rows ? t.row_first : 0, row_hi = some_rows ? t.row_end : t.det_rows;
#pragma omp parallel for schedule(dynamic, 16)
    for (int ih = 0; ih < nh; ++ih) {
        const int h = bottom + ih;
        int first = -1, last = -1;
        for (int i = 0; i < n; ++i) {
            const int pos = h - s.integer_shift_v[i];
            const int lim = row_hi - (std::fabs(s.fract_complement[i]) > 1e-6f ? 1 : 0);
            if (pos >= row_lo && pos < lim) {
                if (first < 0) first = i;
                last = i;
            }
        }
        if (first < 0) continue;
        const double a0 = t.angles_deg[first], a1 = t.angles_deg[last];
        const float delta = static_cast<float>(std::max(a0, a1) - std::min(a0, a1));
        if (delta + bonus >= 360.0f) {
            s.sunshine_start[ih] = first;
            s.sunshine_end[ih] = last + 1;
        }
    }
    s.doable_lo = s.doable_hi = 0;
    int lo = 0, hi = 0;
    bool found = false;  // heights can be negative: no sentinel value
    for (int ih = 0; ih < nh; ++ih)
        if (s.sunshine_start[ih] >= 0) {
            if (!found) lo = bottom + ih;
            found = true;
            hi = bottom + ih;
        }
    if (!found) throw Error("make_span_info: no doable height");
    s.doable_lo = lo;
    s.doable_hi = hi;
    return s;
}

std::pair<int, int> doable_span(const std::vector<SpanInfo>& spans) {
    if (spans.empty()) throw Error("doable_span: no scans");
    int lo = spans[0].doable_lo, hi = spans[0].doable_hi;
    for (const auto& s : spans) {
        lo = std::max(lo, s.doable_lo);
        hi = std::min(hi, s.doable_hi);
    }
    if (hi <= lo) throw Error("doable_span: empty intersection");
    return {lo, hi};  // used half-open, as the reference
}

std::pair<int, int> doable_span(const std::vector<SpanInfo>& spans, const std::vector<int>& place) {
    if (spans.empty()) throw Error("doable_span: no scans");
    if (place.size() != spans.size()) throw Error("doable_span: one place per scan");
    std::vector<int> places = place;
    std::sort(places.begin(), places.end());
    places.erase(std::unique(places.begin(), places.end()), places.end());
    if (places.size() == spans.size()) return doable_span(spans);  // one scan per place
    int first = spans[0].doable_lo, last = spans[0].doable_hi;
    for (const SpanInfo& s : spans) first = std::min(first, s.doable_lo), last = std::max(last, s.doable_hi);
    const auto sees = [](const SpanInfo& s, int h) {
        const int ih = h - s.h_first;
        return ih >= 0 && ih < static_cast<int>(s.sunshine_start.size()) && s.sunshine_start[static_cast<std::size_t>(ih)] >= 0;
    };
    int lo = 0, hi = -1, run_lo = 0;  // the longest run of heights every place sees: [lo, hi]
    bool in_run = false;
    for (int h = first; h <= last + 1; ++h) {
        bool all = h <= last;
        for (std::size_t p = 0; all && p < places.size(); ++p) {
            bool some = false;
            for (std::size_t k = 0; k < spans.size(); ++k) some = some || (place[k] == places[p] && sees(spans[k], h));
            all = some;
        }
        if (all && !in_run) run_lo = h, in_run = true;
        if (!all && in_run) {
            in_run = false;
            if (h - 1 - run_lo > hi - lo) lo = run_lo, hi = h - 1;
        }
    }
    if (hi <= lo) throw Error("doable_span: no height that every place across the beam sees");
    return {lo, hi};  // used half-open, as the reference
}

std::pair<int, int> chunk_projection_span(const SpanInfo& s, int h0, int h1) {
    int first = -1, last = -1;
    for (int h = h0; h <= h1; ++h) {
        const int ih = h - s.h_first;
        if (ih < 0 || ih >= static_cast<int>(s.sunshine_start.size()) || s.sunshine_start[ih] < 0)
            throw Error("chunk_projection_span: height " + std::to_string(h) + " is not doable");
        first = first < 0 ? s.sunshine_start[ih] : std::min(first, s.sunshine_start[ih]);
        last = std::max(last, s.sunshine_end[ih] - 1);
    }
    return {first, last + 1};
}

double recorded_angle_step(const std::vector<double>& a) {
    if (a.size() < 2) throw Error("a scan of one frame has no angle per frame");
    std::vector<double> steps(a.size() - 1);
    for (std::size_t i = 0; i + 1 < a.size(); ++i) steps[i] = std::fabs(a[i + 1] - a[i]);
    std::nth_element(steps.begin(), steps.begin() + static_cast<std::ptrdiff_t>(steps.size() / 2), steps.end());
    const double nominal = steps[steps.size() / 2];
    if (!(nominal > 0 && std::isfinite(nominal))) throw Error("cannot infer an angular grid without a finite nonzero frame step");
    // Encoder rounding cancels over the scan. Count each gap by the steps it spans.
    double travel = 0, intervals = 0;
    for (double delta : steps) {
        travel += delta;
        intervals += std::round(delta / nominal);
    }
    return travel / intervals;
}

double signed_recorded_angle_step(const std::vector<double>& a) {
    const double step = recorded_angle_step(a);
    return std::copysign(step, a.back() - a.front());
}

int grid_angle_count(const std::vector<double>& a) {
    return grid_angle_count(recorded_angle_step(a));
}

int grid_angle_count(double step_deg) {
    const double count = std::nearbyint(360.0 / step_deg);
    if (!(count >= 2 && count <= std::numeric_limits<int>::max())) throw Error("invalid number of grid angles");
    return static_cast<int>(count);
}

double angle_grid_phase(const std::vector<double>& a, int n_grid) {
    if (a.empty()) return 0;
    const double f0 = a[0] * n_grid / 360.0;
    return f0 - std::nearbyint(f0);
}

double exposure_drift(const std::vector<double>& a, std::size_t end, double step_deg) {
    if (!end || !(step_deg > 0)) return 0;
    double drift = 0;
    for (std::size_t i = end; i < a.size(); ++i) {
        const double periods = (a[i] - a[i - 1]) / step_deg;
        drift += periods - std::round(periods);
    }
    return drift;
}

AngleBins nearest_angle_bins(const std::vector<double>& a, int n_grid, double phase, double view_step_deg, double slot_origin_deg) {
    AngleBins out;
    const std::size_t n = a.size();
    out.bin.resize(n);
    out.residual.resize(n);
    const double per_deg = n_grid / 360.0;
    long b = 0;
    if (view_step_deg > 0 && n) {
        const double origin = std::isfinite(slot_origin_deg) ? slot_origin_deg : a.front();
        const double last = origin * per_deg + (a.back() - origin) / view_step_deg;
        b = static_cast<long>(std::ceil(last - phase - 0.5));
    }
    for (std::size_t p = n; p-- > 0;) {
        const double f = a[p] * per_deg;
        if (!(view_step_deg > 0)) b = static_cast<long>(std::floor(f - phase + 0.5));
        else if (p + 1 < n) b += std::lround((a[p] - a[p + 1]) / view_step_deg);
        out.bin[p] = static_cast<int32_t>(b);
        out.residual[p] = static_cast<float>(f - static_cast<double>(b));
    }
    return out;
}

double binned_angle_grid_phase(const std::vector<double>& a, int n_grid, int angle_bin) {
    if (angle_bin < 1) throw Error("binned_angle_grid_phase: angle_bin must be >= 1");
    if (angle_bin == 1) return angle_grid_phase(a, n_grid);
    if (a.empty()) return 0;
    const double f0 = a[0] * n_grid / 360.0;
    const double dir = a.size() >= 2 && a.back() < a.front() ? -1.0 : 1.0;
    const double shifted = f0 + dir * 0.5 * (angle_bin - 1) / static_cast<double>(angle_bin);
    return shifted - std::nearbyint(shifted);
}

AngleBins binned_angle_bins(const std::vector<double>& a, int n_grid, int angle_bin, double phase) {
    if (angle_bin < 1) throw Error("binned_angle_bins: angle_bin must be >= 1");
    return nearest_angle_bins(a, n_grid, phase);
}

std::vector<int32_t> angle_subset(const std::vector<double>& a, int n_grid, double phase, int count, int index, double view_step_deg, double slot_origin_deg) {
    if (count < 1 || index < 0 || index >= count) throw Error("angle_subset: index must be in [0, count)");
    const AngleBins bins = nearest_angle_bins(a, n_grid, phase, view_step_deg, slot_origin_deg);
    std::vector<int32_t> keep;
    for (std::size_t p = 0; p < a.size(); ++p) {
        const int r = bins.bin[p] % count;
        if ((r < 0 ? r + count : r) == index) keep.push_back(static_cast<int32_t>(p));
    }
    return keep;
}

FlatInterpolation interpolate_flats(const FlatSeriesInfo& flats, float ang) {
    const auto& angles = flats.angles_deg;
    if (angles.empty()) throw Error("flat interpolation: no flats");
    const auto next = angles.front() > angles.back()
        ? std::lower_bound(angles.begin(), angles.end(), ang, std::greater<float>{})
        : std::lower_bound(angles.begin(), angles.end(), ang);
    const int i = static_cast<int>(next - angles.begin());
    if (next == angles.begin()) return {0, 0, 0};
    if (next == angles.end()) return {i - 1, i - 1, 0};
    return {i - 1, i, (ang - angles[i - 1]) / (angles[i] - angles[i - 1])};
}

std::pair<int, int> chunk_projections(const ScanTrajectory& t, const SpanInfo& s, int h_lo, int h_hi, int margin,
                                      bool full_context, bool padded_rows, bool may_miss) {
    // the reference includes the height h_hi itself (inclusive end of span_v) when selecting projections
    int p0 = 0, p1 = 0;
    if (!may_miss) {
        std::tie(p0, p1) = chunk_projection_span(s, h_lo, h_hi);
    } else {  // the heights of the chunk this scan sees (the others are another scan's at its place)
        int first = -1, last = -1;
        for (int h = h_lo; h <= h_hi; ++h) {
            const int ih = h - s.h_first;
            if (ih < 0 || ih >= static_cast<int>(s.sunshine_start.size()) || s.sunshine_start[static_cast<std::size_t>(ih)] < 0) continue;
            first = first < 0 ? s.sunshine_start[static_cast<std::size_t>(ih)] : std::min(first, s.sunshine_start[static_cast<std::size_t>(ih)]);
            last = std::max(last, s.sunshine_end[static_cast<std::size_t>(ih)] - 1);
        }
        if (first < 0 && !full_context) return {0, 0};
        if (first >= 0) p0 = first, p1 = last + 1;
    }
    if (full_context) {
        // All observations contributing to the central slices AND their filter/luminosity
        // context. Selecting only the central heights makes the context depend on chunking.
        p0 = static_cast<int>(t.n());
        p1 = 0;
        for (int p = 0; p < static_cast<int>(t.n()); ++p) {
            const int first = s.integer_shift_v[p];
            const int last = first + t.det_rows - 1 - ((padded_rows || s.fract_complement[p] > 0.f) ? 1 : 0);
            if (last >= h_lo - margin && first < h_hi + margin) {
                p0 = std::min(p0, p);
                p1 = p + 1;
            }
        }
        if (p1 <= p0) {
            if (may_miss) return {0, 0};
            throw Error("prepare_chunk_scan: no projection sees the chunk");
        }
    }
    return {p0, p1};
}

int max_chunk_projections(const ScanTrajectory& t, const SpanInfo& s, int lo, int hi, int rows, int margin,
                          bool full_context, bool padded_rows, bool may_miss) {
    int most = 0;
#pragma omp parallel for schedule(static) reduction(max : most)
    for (int h = lo; h < hi; ++h) {
        try {
            const auto [p0, p1] = chunk_projections(t, s, h, std::min(hi, h + rows), margin, full_context, padded_rows, may_miss);
            most = std::max(most, p1 - p0);
        } catch (const Error&) {   // (not a chunk that can be reconstructed)
        }
    }
    return most;
}

ChunkScan prepare_chunk_scan(const ScanTrajectory& t, const SpanInfo& s, const std::vector<double>& control_A,
                             const FlatSeriesInfo& flats, int h_lo, int h_hi, int margin, int n_grid,
                             double nominal_current, bool full_context, bool padded_rows, bool may_miss) {
    ChunkScan c;
    const auto [p0, p1] = chunk_projections(t, s, h_lo, h_hi, margin, full_context, padded_rows, may_miss);
    c.p0 = p0;
    c.p1 = p1;
    const int n = p1 - p0;
    c.row0.resize(n);
    c.fract_v.resize(n);
    c.j0.resize(n);
    c.alpha.resize(n);
    c.current_div.resize(n);
    c.weight_factor.resize(n);
    c.flat_frac.resize(n);
    c.flat_i0.resize(n);
    c.flat_i1.resize(n);
    for (int k = 0; k < n; ++k) {
        const int p = p0 + k;
        c.row0[k] = h_lo - margin - s.integer_shift_v[p];
        c.fract_v[k] = s.fract_complement[p];
        if (!t.row_slope.empty()) c.row_slope.push_back(t.row_slope[p]);
        if (!t.col_offset.empty() || !t.col_slope.empty()) {
            c.col_offset.push_back(t.col_offset.empty() ? 0.f : t.col_offset[p]);
            c.col_slope.push_back(t.col_slope.empty() ? 0.f : t.col_slope[p]);
        }
        if (!t.col_scale.empty()) c.col_scale.push_back(t.col_scale[p]);
        if (!t.row_scale.empty()) c.row_scale.push_back(t.row_scale[p]);
        // angular splat (InterpInfo::setup_for_iproj)
        double a = t.angles_deg[p] * (2 * M_PI / 360.0);
        a = std::fmod(a, 2 * M_PI);
        if (a < 0) a += 2 * M_PI;
        const float f_pos = static_cast<float>(n_grid * (a / (2 * M_PI)));
        c.j0[k] = static_cast<int>(std::floor(f_pos));
        c.alpha[k] = f_pos - static_cast<float>(c.j0[k]);  // j0 NOT wrapped (reference drops j0 == n_grid)
        // current normalisation (float32(I/0.2), as the reference)
        const float cd = static_cast<float>(control_A[p] / nominal_current);
        c.current_div[k] = cd;
        c.weight_factor[k] = cd;
        // flat interpolation in angle (lower_bound semantics, clamped)
        const float ang = static_cast<float>(t.angles_deg[p]);
        const auto flat = interpolate_flats(flats, ang);
        c.flat_i0[k]=flat.i0; c.flat_i1[k]=flat.i1; c.flat_frac[k]=flat.fraction;
    }
    // horizontal placement: merged column of source column cc = sx + floor(x_shift) + cc (+ fract)
    // (p0 is a projection of the scan also where the chunk holds none of it)
    const float x_shift = -s.x_pix_per_proj[p0];  // constant here (no lateral correction drift assumed)
    for (int k = 1; k < n; ++k)
        if (s.x_pix_per_proj[p0 + k] != s.x_pix_per_proj[p0])
            throw Error("prepare_chunk_scan: per-projection lateral correction is not supported yet");
    c.sx = t.shift_x;
    c.ixs = static_cast<int>(std::floor(x_shift));
    c.fract_x = x_shift - static_cast<float>(c.ixs);
    return c;
}

}  // namespace vc_tomography
