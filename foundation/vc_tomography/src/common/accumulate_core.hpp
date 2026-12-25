#pragma once
// Per-pixel accumulation / luminosity / mend arithmetic shared by CPU and CUDA.
// The reference runs on the CPU without FMA: every op is a separately rounded float op.
#include <cstddef>
#include <cstdint>

#include "detector_map_core.hpp"
#include "hd_math.hpp"
#include "vc_tomography/accumulate.hpp"
#include "vc_tomography/sino.hpp"
#include "sino_core.hpp"
#include "sld_core.hpp"

namespace vc_tomography::accum_core {

using namespace vc_tomography::hd;

// a well mixed 32-bit number of x (lowbias32)
HR_HD std::uint32_t mix32(std::uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

// a standard normal number from a well mixed one: two uniform numbers of it through Box and Muller
HR_HD float normal_of(std::uint32_t h) {
    const float u1 = static_cast<float>((mix32(h ^ 0x68bc21ebU) >> 8) + 1U) * (1.0f / 16777216.0f);   // (0, 1]
    const float u2 = static_cast<float>(mix32(h ^ 0x02e5be93U) >> 8) * (1.0f / 16777216.0f);          // [0, 1)
    return mul(sqrtf(mul(-2.0f, logf(u1))), cosf(mul(6.283185307f, u2)));
}

// The standard normal number of noise splitting for a pixel of a frame (AccumScanView::split_key): from the key, the
// frame (a projection: its place in the scan, split_proj0 + k; a flat: kSplitFlat + its place) and the pixel.
HR_HD float split_normal(const AccumScanView& s, std::uint32_t frame, std::size_t pix) {
    const std::uint32_t h = mix32(mix32(s.split_key ^ mix32(frame + 0x9e3779b9U)) ^
                                  mix32(static_cast<std::uint32_t>(pix) + 0x85ebca6bU));
    return normal_of(h);
}

// A smooth field of noise splitting (AccumScanView::split_spacing) at detector row r, column c of a frame:
// standard normal numbers on a lattice of `spacing` pixels, joined by cubic B-splines; of unit variance on average
// (the mean over a cell of the sum of the squared weights is (151 / 315)^2).
HR_HD float split_smooth(const AccumScanView& s, std::uint32_t frame, int r, int c, float spacing, std::uint32_t which) {
    const float gy = static_cast<float>(r) / spacing, gx = static_cast<float>(c) / spacing;
    const float fy = hd::floor(gy), fx = hd::floor(gx);
    const float ty = gy - fy, tx = gx - fx;
    const int iy = static_cast<int>(fy), ix = static_cast<int>(fx);
    float wy[4], wx[4];
    for (int axis = 0; axis < 2; ++axis) {
        const float t = axis ? tx : ty;
        float* w = axis ? wx : wy;
        const float u = 1.0f - t;
        w[0] = u * u * u * (1.0f / 6.0f);
        w[1] = (3.0f * t * t * t - 6.0f * t * t + 4.0f) * (1.0f / 6.0f);
        w[2] = (3.0f * u * u * u - 6.0f * u * u + 4.0f) * (1.0f / 6.0f);
        w[3] = t * t * t * (1.0f / 6.0f);
    }
    const std::uint32_t base = mix32(s.split_key ^ mix32(frame + 0x9e3779b9U)) ^ mix32(which + 0x27d4eb2fU);
    float v = 0.f;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t node = static_cast<std::uint32_t>(iy + i + 8) * 65536U + static_cast<std::uint32_t>(ix + j + 8);
            v += wy[i] * wx[j] * normal_of(mix32(base ^ mix32(node + 0xc2b2ae35U)));
        }
    return v * (315.0f / 151.0f);
}

// the number of noise splitting for a pixel of a frame: the white one and the smooth fields, of unit variance
HR_HD float split_number(const AccumScanView& s, std::uint32_t frame, int r, int c, std::size_t pix) {
    float z = split_normal(s, frame, pix);
    if (s.split_amp[0] != 0.f || s.split_amp[1] != 0.f) {   // the share of the noise that neighbouring pixels have in common
        for (int i = 0; i < 2; ++i)
            if (s.split_amp[i] != 0.f) z += s.split_amp[i] * split_smooth(s, frame, r, c, s.split_spacing[i], static_cast<std::uint32_t>(i));
        z *= s.split_norm;
    }
    return z;
}
constexpr std::uint32_t kSplitFlat = 0xf1a70000U;   // the frame ids of a scan's flats (above any projection's place)

// flat-fielded intensity of projection k at stack row t, source column c, from the frame
HR_HD float flat_field_of_frame(const AccumScanView& s, int k, int t, int c) {
    const int r = s.row0[k] + t;  // raw detector row
    const std::size_t pix = static_cast<std::size_t>(r) * s.det_cols + c;
    const std::size_t slot = s.raw_slot ? static_cast<std::size_t>(s.raw_slot[k]) : static_cast<std::size_t>(k);
    float u = static_cast<float>(s.raw[(slot * s.win_rows + (t + s.win_off)) * s.det_cols + c]);
    if (s.split_scale != 0.f) {   // noise splitting: the sample with a known share of its own noise's size added
        const float var = add(mul(s.split_gain, sub(u, s.dark[pix])), s.split_floor);
        const float z = split_number(s, static_cast<std::uint32_t>(s.split_proj0 + k), r, c, pix);
        u = add(u, mul(mul(s.split_scale, sqrtf(var > 0.f ? var : 0.f)), z));
    }
    float sig = div(sub(u, s.dark[pix]), s.current_div[k]);
    if (s.glare) {   // scintillator light diffusion: minus the glare, interpolated between its sampled projections
        const std::size_t cell = static_cast<std::size_t>(s.glare_rows) * s.glare_cols;
        const float gf = s.glare_frac[k];
        const int r0 = r - (s.glare_row0 ? s.glare_row0[s.glare_i0[k]] : 0);
        const int r1 = r - (s.glare_row0 ? s.glare_row0[s.glare_i1[k]] : 0);
        const float g0 = sld_core::glare_sample(s.glare + s.glare_i0[k] * cell, s.glare_rows, s.glare_cols, s.glare_inv_bin, r0, c);
        const float g1 = sld_core::glare_sample(s.glare + s.glare_i1[k] * cell, s.glare_rows, s.glare_cols, s.glare_inv_bin, r1, c);
        sig = sub(sig, add(mul(sub(1.0f, gf), g0), mul(gf, g1)));
    }
    const std::size_t plane = static_cast<std::size_t>(s.det_rows) * s.det_cols;
    const float f = s.flat_frac[k];
    float flat0 = s.flats[s.flat_i0[k] * plane + pix], flat1 = s.flats[s.flat_i1[k] * plane + pix];
    if (s.split_scale != 0.f && s.split_flat_frames > 0.f) {
        // noise splitting of the flats: a flat is the mean of split_flat_frames frames, so its noise is that much
        // smaller than a frame's at its level (the flat's counts: its value x the projection's current divisor), and
        // the same in every projection of the scan
        const float cd = s.current_div[k];
        const float v0 = add(mul(s.split_gain, mul(flat0, cd)), s.split_floor), v1 = add(mul(s.split_gain, mul(flat1, cd)), s.split_floor);
        const float amp = s.split_scale / (cd * sqrtf(s.split_flat_frames));
        flat0 += amp * sqrtf(v0 > 0.f ? v0 : 0.f) * split_number(s, kSplitFlat + static_cast<std::uint32_t>(s.flat_i0[k]), r, c, pix);
        if (s.flat_i1[k] != s.flat_i0[k]) flat1 += amp * sqrtf(v1 > 0.f ? v1 : 0.f) * split_number(s, kSplitFlat + static_cast<std::uint32_t>(s.flat_i1[k]), r, c, pix);
        else flat1 = flat0;
    }
    const float flat = add(mul(sub(1.0f, f), flat0), mul(f, flat1));
    return div(sig, flat);
}

// flat-fielded intensity of projection k at stack row t, source column c: what accumulate computed of it for the
// block in hand (AccumScanView::ff), else computed here
HR_HD float flat_field(const AccumScanView& s, int k, int t, int c) {
    if (s.ff) return s.ff[(static_cast<std::size_t>(s.col_slot[k]) * s.win_rows + (t + s.win_off)) * s.det_cols + c];
    return flat_field_of_frame(s, k, t, c);
}

// the entry of AccumScanView::ff for window row w of projection k, column c (0 for a row off the detector)
HR_HD float flat_field_of_window(const AccumScanView& s, int k, int w, int c) {
    const int t = w - s.win_off, r = s.row0[k] + t;
    return r >= 0 && r < s.det_rows ? flat_field_of_frame(s, k, t, c) : 0.f;
}

// The vertical position of the sample for stack row t at column c: window row tt and fraction a, i.e. row
// t + fract_v[k], plus the frame's row offset at that column (AccumScanView::row_slope); with a detector map or a
// row scale (AccumScanView::map_rows) the detector row that looks at that row.
HR_HD void row_position(const AccumScanView& s, int k, int t, int c, int& tt, float& a) {
    tt = t;
    a = s.fract_v[k];
    if (s.row_slope || s.map_rows) {
        float pos = a;
        if (s.row_slope) pos = add(a, mul(s.row_slope[k], sub(static_cast<float>(c), s.slope_col)));
        if (s.map_rows) pos = map_core::source_row(s.map, s.row_scale ? s.row_scale[k] : 0.0f, s.scale_row, c, s.row0[k] + t, pos);
        const float fl = hd::floor(pos);
        tt = t + static_cast<int>(fl);
        a = sub(pos, fl);
    }
}

// What the row of projection k at stack row t is delayed by, beyond fract_x, for the frame's lateral registration
// (AccumScanView::col_offset, col_slope): the cached value at column c is then the value at source position
// c - fract_x + col_offset + col_slope (row - slope_row).
HR_HD float column_delay(const AccumScanView& s, int k, int t) {
    const float row = add(static_cast<float>(s.row0[k] + t), s.fract_v[k]);
    return -add(s.col_offset[k], mul(s.col_slope[k], sub(row, s.slope_row)));
}

// The row of resample_rows (sino.hpp) for the cached row of projection k at stack row t: its ideal row and roll, the
// delay shift_rows gives it (fract_x, and column_delay with a lateral registration) and its scales.
HR_HD ResampleRow resample_row(const AccumScanView& s, int k, int t) {
    ResampleRow w;
    w.y = static_cast<double>(s.row0[k] + t) + static_cast<double>(s.fract_v[k]);
    w.shift = s.col_offset ? s.fract_x + column_delay(s, k, t) : s.fract_x;
    w.row_slope = s.row_slope ? s.row_slope[k] : 0.0f;
    w.col_scale = s.col_scale ? s.col_scale[k] : 0.0f;
    w.row_scale = s.row_scale ? s.row_scale[k] : 0.0f;
    return w;
}

// the vertical kernel's weights for projection k at fraction a (per projection, or with a roll from the table: its
// nearest fraction; with a detector map or a row scale interpolated between the two fractions around a, into buf)
HR_HD const float* z_weights(const AccumScanView& s, int k, float a, float* buf) {
    if (s.map_rows && s.z_lut) {
        const float f = mul(a, static_cast<float>(s.z_lut_n));
        int i0 = static_cast<int>(f);
        i0 = i0 < 0 ? 0 : (i0 > s.z_lut_n - 1 ? s.z_lut_n - 1 : i0);
        const float u = sub(f, static_cast<float>(i0));
        const float* w0 = s.z_lut + static_cast<std::size_t>(i0) * s.z_taps;
        for (int i = 0; i < s.z_taps; ++i) buf[i] = add(mul(sub(1.0f, u), w0[i]), mul(u, w0[s.z_taps + i]));
        return buf;
    }
    if (s.row_slope && s.z_lut)
        return s.z_lut + static_cast<std::size_t>(static_cast<int>(add(mul(a, static_cast<float>(s.z_lut_n)), 0.5f))) * s.z_taps;
    return s.z_w + static_cast<std::size_t>(k) * s.z_taps;
}

// The value at row t + a from the z_taps rows around it (weights zw); false: one of them is off the
// detector, unweighted or (with `finite`) not finite, and the caller interpolates rows t, t + 1 linearly.
// `log_values`: -log of each row first.
HR_HD bool z_kernel_value(const AccumScanView& s, int k, int t, const float* zw, int c, bool finite, bool log_values,
                          float clip_min, float clip_max, float& val) {
    const int T = s.z_taps, t0 = t - (T / 2 - 1), first = s.row0[k] + t0;
    if (first < 0 || first + T > s.det_rows) return false;
    float v = 0.f;
    for (int i = 0; i < T; ++i) {
        if (!(s.weight[static_cast<std::size_t>(first + i) * s.det_cols + c] > 0.f)) return false;
        float f = flat_field(s, k, t0 + i, c);
        if (finite && !hd::is_finite(f)) return false;
        if (log_values) f = sino_core::minus_log(f, clip_min, clip_max);
        v = add(v, mul(zw[i], f));
    }
    val = v;
    return true;
}

// window row of the (interpolated) sample used at window row t (raw row r = row0 + t), with the reference's edge
// padding (`pad`): rows above / below the detector take the value at raw row 0 / det_rows - 2 and the weight non_zero
HR_HD int padded_row(const AccumScanView& s, int k, int t, bool& pad) {
    const int r = s.row0[k] + t;
    pad = true;
    if (r < 0) return -s.row0[k];
    if (r > s.det_rows - 2) return s.det_rows - 2 - s.row0[k];
    pad = false;
    return t;
}

// vertically interpolated value at the position (t, a) row_position gives for column c
HR_HD float column_interp_at(const AccumScanView& s, int k, int t, float a, int c) {
    bool pad;
    const int tv = padded_row(s, k, t, pad);
    float val, zw[z_max_taps];
    if (!(a != 0.0f && s.z_taps > 0 && !pad && z_kernel_value(s, k, t, z_weights(s, k, a, zw), c, false, false, 0.f, 0.f, val))) {
        val = flat_field(s, k, tv, c);
        if (a != 0.0f) {
            const float next = flat_field(s, k, tv + 1, c);
            const float both = add(mul(sub(1.0f, a), val), mul(a, next));
            // (one of the two rows holds a pixel without a finite value, e.g. a row of a detector's time stamp beside
            // the first lit row: the other row's value, which is the one that carries the weight)
            val = hd::is_finite(both) || !(hd::is_finite(val) || hd::is_finite(next)) ? both : (hd::is_finite(val) ? val : next);
        }
    }
    return val;
}

// vertically interpolated value at window row t of column c: the value of column_value
HR_HD float column_interp(const AccumScanView& s, int k, int t0, int c) {
    int t;
    float a;
    row_position(s, k, t0, c, t, a);
    return column_interp_at(s, k, t, a, c);
}

// what accumulate computed of column_interp for the block in hand (AccumScanView::col_val)
HR_HD float column_cached(const AccumScanView& s, int k, int t, int c) {
    return s.col_val[(static_cast<std::size_t>(s.col_slot[k]) * s.col_rows + t) * s.col_stride + c];
}

// vertically interpolated weight (of the map `weight`: AccumScanView::weight, or a second one) at the position
// (t, a) row_position gives for column c
HR_HD float column_weight_at(const AccumScanView& s, const float* weight, int k, int t, float a, int c, float non_zero) {
    bool pad;
    const int tv = padded_row(s, k, t, pad);
    const int rr = s.row0[k] + tv;
    if (pad) {
        if (!s.weight_vertical_padding) return 0.f;
        // (a row that pads the detector repeats its first or last but one row: where that row's pixel has no flat
        // signal there is no value to repeat, and the padding has no weight either)
        const std::size_t pix = static_cast<std::size_t>(rr) * s.det_cols + c, plane = static_cast<std::size_t>(s.det_rows) * s.det_cols;
        return s.flats[s.flat_i0[k] * plane + pix] > 0.f && s.flats[s.flat_i1[k] * plane + pix] > 0.f ? non_zero : 0.f;
    }
    const float dw = s.weight_factor[k];
    const float w0 = mul(weight[static_cast<std::size_t>(rr) * s.det_cols + c], dw);
    if (a == 0.0f) return w0;
    const float w1 = mul(weight[static_cast<std::size_t>(rr + 1) * s.det_cols + c], dw);
    return add(mul(sub(1.0f, a), w0), mul(a, w1));
}

// vertically interpolated weight at window row t of column c: what accumulate computed of it for the block in hand
// (AccumScanView::col_w), else computed here
HR_HD float column_weight(const AccumScanView& s, int k, int t0, int c, float non_zero) {
    if (s.col_w) return s.col_w[(static_cast<std::size_t>(s.col_slot[k]) * s.col_rows + t0) * s.det_cols + c];
    int t;
    float a;
    row_position(s, k, t0, c, t, a);
    return column_weight_at(s, s.weight, k, t, a, c, non_zero);
}

// The block's cache of projection k at stack row t, detector column c, with the row's position found once: the
// vertically interpolated value (column_interp; `finite`: a value that is not finite becomes 0, for rows that are
// read exactly) and the vertically interpolated weights of the scan's weight map and of a second one (null: none).
HR_HD void column_cache_entry(const AccumScanView& s, const float* weight2, int k, int t0, int c, float non_zero, bool finite,
                              float& val, float* wt, float* wt2) {
    int t;
    float a;
    row_position(s, k, t0, c, t, a);
    const float v = column_interp_at(s, k, t, a, c);
    val = finite && !hd::is_finite(v) ? 0.f : v;
    if (wt) *wt = column_weight_at(s, s.weight, k, t, a, c, non_zero);
    if (wt2) *wt2 = column_weight_at(s, weight2, k, t, a, c, non_zero);
}

// vertically interpolated value (column_interp, or what was computed of it: column_cached, unless those rows are
// the shifted ones) and weight at window row t
HR_HD void column_value(const AccumScanView& s, int k, int t, int c, float non_zero, float& val, float& wt) {
    val = s.col_val && !s.col_shifted ? column_cached(s, k, t, c) : column_interp(s, k, t, c);
    wt = column_weight(s, k, t, c, non_zero);
}

// the same sample as the splat uses it: value x weight, weight. A sample without weight adds nothing, whatever its
// value, and a value that is not finite (a pixel whose flat equals its dark: the detector's time stamp, a dead pixel)
// is a sample without weight: zero times infinity would otherwise spoil the sum, and the filters after it the chunk.
HR_HD void column_sample(const AccumScanView& s, int k, int t, int c, float non_zero, float& v, float& w) {
    float val, wt;
    column_value(s, k, t, c, non_zero, val, wt);
    if (!(wt > 0.f) || !hd::is_finite(val)) {
        v = 0.f;
        w = 0.f;
        return;
    }
    v = mul(val, wt);
    w = wt;
}

// Interpolation corners carry their own measured weights; invalid corners and detector
// padding never contribute. In particular, do not multiply an invalid value by zero.
HR_HD void measured_column(const AccumScanView& s, int k, int t0, int c, const AccumParams& p,
                           float& v, float& w) {
    v = w = 0.f;
    int t;
    float a;
    row_position(s, k, t0, c, t, a);
    const int base_row = s.row0[k] + t;
    if (base_row < 0 || base_row >= s.det_rows || (a > 0.f && base_row + 1 >= s.det_rows)) return;
    float kv, zw[z_max_taps];
    if (a > 0.f && s.z_taps > 0 && z_kernel_value(s, k, t, z_weights(s, k, a, zw), c, true, p.log_values, p.log_clip_min, p.log_clip_max, kv)) {
        // every row is measured: the kernel's value with the linear weight
        const float fac = s.weight_factor[k];
        const float w0 = mul(mul(s.weight[static_cast<std::size_t>(base_row) * s.det_cols + c], fac), sub(1.f, a));
        const float w1 = mul(mul(s.weight[static_cast<std::size_t>(base_row + 1) * s.det_cols + c], fac), a);
        const float wl = add(w0, w1);
        if (wl > 0.f && hd::is_finite(wl)) {
            v = mul(kv, wl);
            w = wl;
            return;
        }
    }
    for (int dz = 0; dz < 2; ++dz) {
        const float f = dz ? a : sub(1.f, a);
        const int r = s.row0[k] + t + dz;
        if (f <= 0.f || r < 0 || r >= s.det_rows) continue;
        const float wt = mul(mul(s.weight[static_cast<std::size_t>(r) * s.det_cols + c], s.weight_factor[k]), f);
        if (!(wt > 0.f) || !hd::is_finite(wt)) continue;
        float val = flat_field(s, k, t + dz, c);
        if (!hd::is_finite(val)) continue;
        if (p.log_values) val = sino_core::minus_log(val, p.log_clip_min, p.log_clip_max);
        v = add(v, mul(val, wt));
        w = add(w, wt);
    }
}

// Fractional column offset with the scan's kernel (AccumScanView::x_taps > 0) in place of the two splat shares: the
// value at source position c0 - fract_x from the x_taps columns around it, with the splat's weight
// (fract_x w(c0 - 1) + (1 - fract_x) w(c0)), so that RW is the splat's. Only where every tap is a measured column
// with a positive weight (never a value the splat would not have used); false: nothing added, use the splat.
HR_HD bool kernel_term(const AccumScanView& s, int k, int t, int c0, float A, const AccumParams& p, float& R, float& RW) {
    const int T = s.x_taps, first = c0 - T / 2;
    if (first < 0 || first + T > s.det_cols) return false;
    if (p.measured_only && A <= 0.f) return true;
    float val = 0.f, wlin = 0.f;
    for (int i = 0; i < T; ++i) {
        float v, w;
        if (p.measured_only) {
            measured_column(s, k, t, first + i, p, v, w);
            if (!(w > 0.f)) return false;
            v = div(v, w);
        } else {
            column_value(s, k, t, first + i, p.non_zero, v, w);
            if (!(w > 0.f)) return false;
        }
        val = add(val, mul(s.x_w[i], v));
        if (i == T / 2 - 1) wlin = add(wlin, mul(s.fract_x, w));
        if (i == T / 2) wlin = add(wlin, mul(sub(1.0f, s.fract_x), w));
    }
    R = add(R, mul(mul(val, wlin), A));
    RW = add(RW, mul(wlin, A));
    return true;
}

// Fractional column offset from the block's shifted rows (AccumScanView::col_shifted): the row's band-limited value
// at source position c0 - fract_x, with the splat's weight as in kernel_term. Over the columns the lanczos3 kernel
// would take (c0 - 3 .. c0 + 2 on the detector, positive weights at the splat's two); false: nothing added, use the
// splat (with the unshifted values).
HR_HD bool exact_term(const AccumScanView& s, int k, int t, int c0, float A, const AccumParams& p, float& R, float& RW) {
    if (c0 - 3 < 0 || c0 + 3 > s.det_cols) return false;
    const float w0 = column_weight(s, k, t, c0 - 1, p.non_zero), w1 = column_weight(s, k, t, c0, p.non_zero);
    if (!(w0 > 0.f) || !(w1 > 0.f)) return false;
    const float wlin = add(mul(s.fract_x, w0), mul(sub(1.0f, s.fract_x), w1));
    const float val = column_cached(s, k, t, c0);
    // (a row with a pixel that is not finite is not finite anywhere after its exact shift: the splat of the row's own
    // values then, which leaves that pixel out; see column_sample)
    if (!hd::is_finite(val)) return false;
    R = add(R, mul(mul(val, wlin), A));
    RW = add(RW, mul(wlin, A));
    return true;
}

// the measured weight kept with column_cached's value (AccumScanView::col_wt)
HR_HD float cached_weight(const AccumScanView& s, int k, int t, int c) {
    return s.col_wt[(static_cast<std::size_t>(s.col_slot[k]) * s.col_rows + t) * s.col_stride + c];
}

// Measured pixels only, from the block's exactly read rows (AccumScanView::col_wt): the row's value at source
// position c0 - fract_x with the splat's weight of the two columns around it, where both carry a weight (measured,
// and no unmeasured column or end of the row within col_guard columns); elsewhere nothing. The rows are intensities
// (what the detector band-limits; their -log is not band-limited): with AccumParams::log_values the -log is taken
// of the value read.
HR_HD void measured_exact_term(const AccumScanView& s, int k, int t, int c0, float A, const AccumParams& p, float& R, float& RW) {
    if (c0 - 1 < 0 || c0 >= s.det_cols || A <= 0.f) return;
    const float w0 = cached_weight(s, k, t, c0 - 1), w1 = cached_weight(s, k, t, c0);
    if (!(w0 > 0.f) || !(w1 > 0.f)) return;
    const float wlin = add(mul(s.fract_x, w0), mul(sub(1.0f, s.fract_x), w1));
    float val = column_cached(s, k, t, c0);
    if (p.log_values) val = sino_core::minus_log(val, p.log_clip_min, p.log_clip_max);
    R = add(R, mul(mul(val, wlin), A));
    RW = add(RW, mul(wlin, A));
}

// all contributions of projection k (role: 0 lower bin, 1 upper bin) to merged column X, row t,
// in project_radio order: [c-1 right share] [left border pad (c == 0)] [c left share] [right border pad]
HR_HD void contribute(const AccumScanView& s, int k, int role, int t, int X, const AccumParams& p,
                      float& R, float& RW) {
    const int NX = p.NX, border = p.border;
    const float non_zero = p.non_zero;
    const float al = s.alpha[k];
    const float A = role == 0 ? sub(1.0f, al) : al;
    const int W = s.det_cols;
    const int rel = X - s.sx;                // column relative to the scan's origin (k in the reference)
    const int c0 = rel - s.ixs;              // source column whose left share lands on X
    const int c1 = c0 - 1;                   // source column whose right share lands on X
    // (all taps inside the detector: no border pad lands on X either)
    if (s.col_shifted && p.measured_only) {
        measured_exact_term(s, k, t, c0, A, p, R, RW);
        return;
    }
    if (s.col_shifted) {
        if (exact_term(s, k, t, c0, A, p, R, RW)) return;
    } else if (s.x_taps > 0 && kernel_term(s, k, t, c0, A, p, R, RW)) {
        return;
    }
    auto add_term = [&](int c, float fx) {
        if (p.measured_only && (A <= 0.f || fx <= 0.f)) return;
        float v, w;
        if (p.measured_only) measured_column(s, k, t, c, p, v, w);
        else column_sample(s, k, t, c, non_zero, v, w);
        R = add(R, mul(mul(v, A), fx));
        RW = add(RW, mul(mul(w, A), fx));
    };
    // i_col = c1 (processed before c0): its right share (fx = fract_x)
    if (c1 >= 0 && c1 < W) add_term(c1, s.fract_x);
    // i_col = 0: left border pad over relative columns [max(0, ixs + 1 - border), ixs + 1)
    if (!p.measured_only && rel >= imax(0, s.ixs + 1 - border) && rel < s.ixs + 1 && X >= 0 && X < NX) add_term(0, non_zero);
    // i_col = c0: its left share (fx = 1 - fract_x)
    if (c0 >= 0 && c0 < W) add_term(c0, sub(1.0f, s.fract_x));
    // i_col = W - 1: right border pad over relative columns [ixs + W, min(NX, ixs + W + border))
    if (!p.measured_only && rel >= s.ixs + W && rel < imin(NX, s.ixs + W + border) && X >= 0 && X < NX) add_term(W - 1, non_zero);
}

// ---------------------------------------------------------------- luminosity
HR_HD void window_sum(const float* R, const float* RW, int H, int NX, int j, int t, int cx, const float* gx,
                      const float* gz, int radius, float& sr, float& sw) {
    const int t0 = imax(0, t - radius), t1 = imin(H - 1, t + radius);
    const int x0 = imax(0, cx - radius), x1 = imin(NX - 1, cx + radius);
    sr = 0.f;
    sw = 0.f;
    for (int jj = t0; jj <= t1; ++jj) {
        const float gzw = gz[jj - t + radius];
        const std::size_t row = (static_cast<std::size_t>(j) * H + jj) * NX;
        for (int col = x0; col <= x1; ++col) {
            const float g = mul(gzw, gx[col - cx + radius]);
            sr = add(sr, mul(g, R[row + col]));
            sw = add(sw, mul(g, RW[row + col]));
        }
    }
}

HR_HD float luminosity_diff(float A_ha, float B_ha, float A_tot, float B_tot) {
    // slot 0: HA sums; slot 1: -HA + total (accumulated as in store_luminosity_infos)
    const float c1 = add(-A_ha, A_tot), w1 = add(-B_ha, B_tot);
    const float lum0 = (B_ha != 0.0f) ? div(A_ha, B_ha) : 0.0f;
    const float lum1 = (w1 != 0.0f) ? div(c1, w1) : 0.0f;
    return sub(lum1, lum0);
}

// What takes the scans before and the added one to one level at their seam, as factors. Scans of one sample differ by
// the beam and the flats, which scale a ray: a shift that is right at the seam takes the rays behind dense material
// to zero and below, and the logarithm makes streaks of them.
struct LuminosityGains {
    float before = 1.f, added = 1.f;
};
HR_HD LuminosityGains luminosity_gains(float A_ha, float B_ha, float A_tot, float B_tot, float rep) {
    const float w1 = B_tot - B_ha;
    const float lum0 = B_ha > 0.f ? A_ha / B_ha : 0.f, lum1 = w1 > 0.f ? (A_tot - A_ha) / w1 : 0.f;
    if (!(lum0 > 0.f) || !(lum1 > 0.f)) return {};   // no light at the seam: nothing to compare
    const float level = lum1 + (lum0 - lum1) * (rep + 100.f) / 200.f;
    return {level / lum0, level / lum1};
}
// the factor of a sum of both, by the added scan's share of the weight
HR_HD float luminosity_gain(const LuminosityGains& g, float w_prev, float w) {
    const float share = w > 0.f ? fminf(fmaxf(1.f - w_prev / w, 0.f), 1.f) : 0.f;
    return g.before + (g.added - g.before) * share;
}

// ---------------------------------------------------------------- mend
HR_HD int nearest_supported(const float* w, int NX, int x, float lim) {
    for (int d = 1; d < NX; ++d) {
        if (x - d >= 0 && w[x - d] >= lim && w[x - d] > 0.f) return x - d;
        if (x + d < NX && w[x + d] >= lim && w[x + d] > 0.f) return x + d;
    }
    return -1;
}

HR_HD void measured_support(float* r, float* w, int NX, float thr) {
    float sum = 0.f;
    int count = 0;
    for (int x = 0; x < NX; ++x) {
        if (w[x] > 0.f && hd::is_finite(w[x]) && hd::is_finite(r[x])) { sum = add(sum, w[x]); ++count; }
        else w[x] = 0.f;
    }
    const float lim = count ? mul(thr, div(sum, static_cast<float>(count))) : 0.f;
    for (int x = 0; x < NX; ++x) if (w[x] < lim) w[x] = 0.f;
}

// Start with y for a supported row and -1 for an empty row. Choose the closest measured
// row at each height, breaking ties towards the lower index. An empty view stays empty.
HR_HD void nearest_filter_rows(int* source, int height) {
    int prev = -1;
    for (int y = 0; y < height; ++y) {
        if (source[y] == y) prev = y;
        else source[y] = prev;
    }
    int next = -1;
    for (int y = height - 1; y >= 0; --y) {
        const int left = source[y];
        if (left == y) next = y;
        else if (next >= 0 && (left < 0 || next - y < y - left)) source[y] = next;
    }
}

// Fill only filter inputs. The measured weights and the source pixels are never modified.
HR_HD void fill_filter_pixel(float* frame, const float* w, int nx, int y, int x, int src, float empty, bool fill_columns) {
    const std::size_t dst = static_cast<std::size_t>(y) * nx + x;
    if (src == y && (!fill_columns || w[dst] > 0.f)) return;
    if (src < 0) { frame[dst] = empty; return; }
    const std::size_t row = static_cast<std::size_t>(src) * nx;
    const int col = !fill_columns || w[row + x] > 0.f ? x : nearest_supported(w + row, nx, x, 0.f);
    frame[dst] = col < 0 ? empty : frame[row + col];
}

// the columns of [x0, x1) whose weight is below lim take the value of the nearest column (either side, anywhere in
// the row) whose weight reaches it (ties: the left one)
HR_HD void fill_below(float* r, const float* w, int NX, float lim, int x0, int x1) {
    // (run by run: every column of a run of columns below the level has the same supported columns either side, and
    // nearest_supported for each of them is the nearer of the two, found once)
    for (int x = x0; x < x1;) {
        if (!(w[x] < lim)) { ++x; continue; }
        int e = x + 1;
        while (e < x1 && w[e] < lim) ++e;
        int left = x - 1, right = e;
        while (left >= 0 && !(w[left] >= lim && w[left] > 0.f)) --left;
        while (right < NX && !(w[right] >= lim && w[right] > 0.f)) ++right;
        for (int c = x; c < e; ++c) {
            // (a supported column lies outside the run: beyond its ends, or beyond the domain's)
            const bool l = left >= 0, g = right < NX;
            if (l && (!g || c - left <= right - c)) r[c] = r[left];
            else if (g) r[c] = r[right];
        }
        x = e;
    }
}

// one row (length NX) of R / RW, nabuxx mend_null_weights semantics on the usable columns [x0, x1) of the merged row:
// columns there whose weight is below thr x (mean weight over [x0, x1)) take the value of the nearest column (either
// side, anywhere in the row) whose weight reaches that level (ties: the left one)
HR_HD void mend_row(float* r, const float* w, int NX, float thr, int x0, int x1) {
    x0 = x0 < 0 ? 0 : x0;
    x1 = x1 > NX ? NX : x1;
    const int n_valid = x1 - x0;
    if (n_valid <= 0) return;
    float s = 0.f;
    for (int x = x0; x < x1; ++x) s = add(s, w[x]);
    const float avg = div(s, static_cast<float>(n_valid));
    fill_below(r, w, NX, mul(avg, thr), x0, x1);
}

// One row of measured values and weights by detector column (measured_column: value over weight, weight; zero and
// zero where unmeasured), made ready for an exact read (AccumScanView::col_wt): the unmeasured columns take the
// value of the nearest measured one, and the weights within `guard` columns of an unmeasured column or of the row's
// ends become zero.
HR_HD void measured_row_for_exact_read(float* val, float* w, int n, int guard) {
    fill_below(val, w, n, 1.17549435e-38f, 0, n);
    // (a measured column to be dropped is negated first, so that the second pass still tells it from an unmeasured one)
    int last = -1;
    for (int x = 0; x < n; ++x) {
        if (!(w[x] > 0.f)) { w[x] = 0.f; last = x; }
        else if (x - last <= guard) w[x] = -w[x];
    }
    last = n;
    for (int x = n - 1; x >= 0; --x) {
        if (w[x] == 0.f) last = x;
        else if (last - x <= guard && w[x] > 0.f) w[x] = -w[x];
    }
    for (int x = 0; x < n; ++x) if (w[x] < 0.f) w[x] = 0.f;
}

// the measured intensity of projection k at stack row t, detector column c (measured_column without the -log: see
// measured_exact_term) as value and weight; zero and zero where unmeasured or not finite
HR_HD void measured_value(const AccumScanView& s, int k, int t, int c, AccumParams p, float& val, float& wt) {
    float v, w;
    p.log_values = false;
    measured_column(s, k, t, c, p, v, w);
    val = wt = 0.f;
    if (!(w > 0.f)) return;
    const float q = div(v, w);
    if (!hd::is_finite(q)) return;
    val = q;
    wt = w;
}

}  // namespace vc_tomography::accum_core
