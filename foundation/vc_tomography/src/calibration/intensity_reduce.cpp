// vc_tomography/calibration/intensity.hpp: the reduction of darks and flats, the weight map and its apodisation widths, and detector
// images at the reduced resolutions of frames stored as JPEG 2000.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#include "vc_tomography/calibration/intensity.hpp"
#include "vc_tomography/raw_reader.hpp"

namespace vc_tomography::calibration {

std::vector<float> mean_frames(RawReader& reader, const int32_t* file_index, const int32_t* frame_index, std::size_t n, const float* dark,
                               const double* control_A, double nominal_A, const std::function<void(std::size_t)>& progress) {
    if (!n) throw Error("mean_frames: no frames");
    if (reader.dtype() != "uint16") throw Error("mean_frames: frames of 16-bit counts");
    if ((dark == nullptr) != (control_A == nullptr)) throw Error("mean_frames: a dark and the ring current of every frame go together");
    const std::size_t px = static_cast<std::size_t>(reader.rows()) * static_cast<std::size_t>(reader.cols());
    const std::size_t batch = 40;
    std::vector<uint16_t> buf(std::min(batch, n) * px);
    std::vector<float> acc(px);
    const std::ptrdiff_t P = static_cast<std::ptrdiff_t>(px);
    // (frames of a remote file: the batches to come are asked for while this one is summed; local ones: nothing)
    const std::vector<int32_t> from_top(batch, 0);
    const auto announce = [&](std::size_t s) {
        if (s < n) reader.prefetch_rows(file_index + s, frame_index + s, from_top.data(), std::min(n, s + batch) - s, reader.rows());
    };
    announce(batch), announce(2 * batch);
    for (std::size_t s = 0; s < n; s += batch) {
        const std::size_t e = std::min(n, s + batch);
        announce(s + 3 * batch);
        reader.read_frames(file_index + s, frame_index + s, e - s, buf.data());
        for (std::size_t k = s; k < e; ++k) {
            const uint16_t* F = buf.data() + (k - s) * px;
            const bool first = k == 0;
            // every pixel's sum runs over the frames in order (float32, as numpy.mean of the stack does not: this is
            // the reference's arithmetic); the pixels are independent
            if (dark) {
                const float scale = static_cast<float>(nominal_A) / static_cast<float>(control_A[k]);
#pragma omp parallel for schedule(static)
                for (std::ptrdiff_t i = 0; i < P; ++i) {
                    const float f = dark[i] + (static_cast<float>(F[i]) - dark[i]) * scale;
                    acc[static_cast<std::size_t>(i)] = first ? f : acc[static_cast<std::size_t>(i)] + f;
                }
            } else {
#pragma omp parallel for schedule(static)
                for (std::ptrdiff_t i = 0; i < P; ++i) {
                    const float f = static_cast<float>(F[i]);
                    acc[static_cast<std::size_t>(i)] = first ? f : acc[static_cast<std::size_t>(i)] + f;
                }
            }
        }
        if (progress) progress(e - s);
    }
    const float count = static_cast<float>(n);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < P; ++i) acc[static_cast<std::size_t>(i)] /= count;
    return acc;
}

std::vector<float> weight_map(const std::vector<const float*>& flats, int rows, int cols, double transition_width_vertical, double sigma, int crop_top,
                              int crop_bottom) {
    if (flats.empty()) throw Error("weight_map: no flats");
    const std::size_t px = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    std::vector<float> prof(flats[0], flats[0] + px);
    for (std::size_t k = 1; k < flats.size(); ++k)
        for (std::size_t i = 0; i < px; ++i) prof[i] += flats[k][i];
    const float count = static_cast<float>(flats.size());
    float top = 0;
    for (std::size_t i = 0; i < px; ++i) {
        prof[i] /= count;
        top = i ? std::max(top, prof[i]) : prof[i];
    }
    for (float& v : prof) v /= top;
    std::vector<float> a(px), g(px);
    gaussian_filter1d<float>(prof.data(), a.data(), 1, static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), 1, sigma, "reflect");
    gaussian_filter1d<float>(a.data(), g.data(), 1, static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), 2, sigma, "reflect");
    const std::vector<float> border = weight_border_v(rows, transition_width_vertical, crop_top, crop_bottom);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) g[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)] *= border[static_cast<std::size_t>(r)];
    return g;
}

std::array<int, 2> lit_rows(const float* flat_less_dark, int rows, int cols, double share) {
    if (rows < 1 || cols < 1) throw Error("lit_rows: no image");
    std::vector<double> level(static_cast<std::size_t>(rows), 0.0);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int c = 0; c < cols; ++c) s += flat_less_dark[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)];
        level[static_cast<std::size_t>(r)] = s / cols;
    }
    const int brightest = static_cast<int>(std::max_element(level.begin(), level.end()) - level.begin());
    const double least = share * level[static_cast<std::size_t>(brightest)];
    int lo = brightest, hi = brightest + 1;
    while (lo > 0 && level[static_cast<std::size_t>(lo - 1)] >= least) --lo;
    while (hi < rows && level[static_cast<std::size_t>(hi)] >= least) ++hi;
    return {lo, hi};
}

double flat_detail(const float* flat, const float* reference, const float* dark, int rows, int cols) {
    constexpr int box = 31, half = box / 2, margin = 60;
    if (rows <= 2 * margin || cols <= 2 * margin) return std::numeric_limits<double>::quiet_NaN();
    const std::size_t R = static_cast<std::size_t>(rows), Cn = static_cast<std::size_t>(cols), n = R * Cn;
    std::vector<double> q(n);
    for (std::size_t p = 0; p < n; ++p) {
        const double d = dark ? static_cast<double>(dark[p]) : 0.0;
        q[p] = (static_cast<double>(flat[p]) - d) / std::max(static_cast<double>(reference[p]) - d, 1.0);
    }
    const auto median = [](std::vector<double> v) {
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
        return v[v.size() / 2];
    };
    const double m = median(q);
    if (!(m > 0.0)) return std::numeric_limits<double>::quiet_NaN();
    for (double& v : q) v /= m;
    // the 31 px box mean, edges padded (separable: along the rows, then the columns)
    std::vector<double> h(n), b(n);
    const auto clamp = [](long i, long size) { return static_cast<std::size_t>(std::clamp(i, 0L, size - 1)); };
    for (std::size_t r = 0; r < R; ++r) {
        const double* in = q.data() + r * Cn;
        double s = 0.0;
        for (long k = -half; k <= half; ++k) s += in[clamp(k, cols)];
        for (long c = 0; c < cols; ++c) {
            h[r * Cn + static_cast<std::size_t>(c)] = s / box;
            s += in[clamp(c + half + 1, cols)] - in[clamp(c - half, cols)];
        }
    }
    for (std::size_t c = 0; c < Cn; ++c) {
        double s = 0.0;
        for (long k = -half; k <= half; ++k) s += h[clamp(k, rows) * Cn + c];
        for (long r = 0; r < rows; ++r) {
            b[static_cast<std::size_t>(r) * Cn + c] = s / box;
            s += h[clamp(r + half + 1, rows) * Cn + c] - h[clamp(r - half, rows) * Cn + c];
        }
    }
    std::vector<double> hp;
    hp.reserve((R - 2 * margin) * (Cn - 2 * margin));
    for (std::size_t r = margin; r < R - margin; ++r)
        for (std::size_t c = margin; c < Cn - margin; ++c) hp.push_back(q[r * Cn + c] - b[r * Cn + c]);
    const double mid = median(hp);
    for (double& v : hp) v = std::fabs(v - mid);
    return 1.4826 * median(hp);
}

FlatCheck check_occluded_flats(const std::vector<const float*>& flats, const float* dark, int rows, int cols, double min_ratio, double max_detail) {
    FlatCheck out;
    const std::size_t n_px = static_cast<std::size_t>(std::max(rows, 0)) * static_cast<std::size_t>(std::max(cols, 0));
    if (flats.size() < 2 || n_px == 0) return out;
    const std::size_t step = std::max<std::size_t>(1, n_px / 65536);
    const auto quantile = [](std::vector<double>& v, double q) {
        const std::size_t k = std::min(v.size() - 1, static_cast<std::size_t>(q * static_cast<double>(v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
        return v[k];
    };
    double best_med = -1.0;
    std::vector<double> buf;
    buf.reserve(n_px / step + 1);
    for (std::size_t i = 0; i < flats.size(); ++i) {
        buf.clear();
        for (std::size_t p = 0; p < n_px; p += step)
            buf.push_back(static_cast<double>(flats[i][p]) - (dark ? static_cast<double>(dark[p]) : 0.0));
        if (buf.empty()) continue;
        const double med = quantile(buf, 0.5);
        if (med > best_med) best_med = med, out.reference = i;
    }
    buf.clear();
    const float* ref = flats[out.reference];
    for (std::size_t p = 0; p < n_px; p += step)
        buf.push_back(static_cast<double>(ref[p]) - (dark ? static_cast<double>(dark[p]) : 0.0));
    if (buf.empty()) return out;
    const double thresh = 0.25 * quantile(buf, 0.99);
    if (!(thresh > 0.0)) return out;
    for (std::size_t i = 0; i < flats.size(); ++i) {
        if (i == out.reference) continue;
        buf.clear();
        const float* cur = flats[i];
        for (std::size_t p = 0; p < n_px; p += step) {
            const double d = dark ? static_cast<double>(dark[p]) : 0.0;
            const double r = static_cast<double>(ref[p]) - d;
            if (r >= thresh) buf.push_back((static_cast<double>(cur[p]) - d) / r);
        }
        if (buf.size() < 16) continue;
        const double p5 = quantile(buf, 0.05);
        const double p95 = quantile(buf, 0.95);
        const double detail = flat_detail(cur, ref, dark, rows, cols);
        if ((p95 > 0.0 && p5 < min_ratio * p95) || detail > max_detail) out.occluded.push_back({i, p5, p95, detail});
    }
    return out;
}

ApodisationWidths apodisation_widths(int n_cols, double est_cor_main_offset, double companion_dx, double transition_width_horizontal,
                                     double transition_width_borders) {
    const double r = (n_cols - 1) / 2.0 + est_cor_main_offset;
    ApodisationWidths w;
    if (companion_dx < 0) {  // companion on the left of the main scan (the reference's)
        if (r < (n_cols - 1) / 2.0) throw Unsupported("the rotation axis lies in the main scan's left half and the companion on its left: the axis is taken to lie in the half away from the companion");
        const double pente = std::min(2 * transition_width_horizontal, n_cols - r);
        w.main_left = transition_width_borders, w.main_right = pente;
        w.companion_left = 0.0, w.companion_right = transition_width_borders;
    } else if (companion_dx > 0) {  // on its right: the same, mirrored
        if (r > (n_cols - 1) / 2.0) throw Unsupported("the rotation axis lies in the main scan's right half and the companion on its right: the axis is taken to lie in the half away from the companion");
        const double pente = std::min(2 * transition_width_horizontal, r + 1.0);
        w.main_left = pente, w.main_right = transition_width_borders;
        w.companion_left = transition_width_borders, w.companion_right = 0.0;
    } else {
        throw Error("a companion at the main scan's own columns has no side");
    }
    return w;
}

namespace {

// the low-pass of JPEG 2000's irreversible (9/7) wavelet, taps 0, +-1, .. +-4; unit gain
constexpr double kLow97[5] = {0.6029490182363579, 0.2668641184428723, -0.07822326652898785, -0.01686411844287495, 0.02674875741080976};

// n samples at x[0], x[stride], ..: sample q of the result is the low-pass about x[2 q] (whole-sample symmetric at
// both ends); (n + 1) / 2 samples at out[0], out[out_stride], ..
void low_band(const double* x, std::size_t n, std::ptrdiff_t stride, double* out, std::ptrdiff_t out_stride, bool reversible) {
    const long last = static_cast<long>(n) - 1;
    const auto at = [&](long i) {
        if (last == 0) return x[0];
        i = std::labs(i) % (2 * last);
        if (i > last) i = 2 * last - i;
        return x[i * stride];
    };
    if (reversible) {
        const auto detail = [&](long i) { return at(i) - std::floor((at(i - 1) + at(i + 1)) * 0.5); };
        if (n == 1) { *out = *x; return; }
        double left = detail(1);
        for (long i = 0; i <= last; i += 2) {
            const double right = detail(i + 1);
            out[(i / 2) * out_stride] = at(i) + std::floor((left + right + 2.0) * 0.25);
            left = right;
        }
        return;
    }
    for (long q = 0, i = 0; i <= last; ++q, i += 2) {
        double s = kLow97[0] * x[i * stride];
        for (int m = 1; m < 5; ++m) s = s + kLow97[m] * (at(i - m) + at(i + m));
        out[q * out_stride] = s;
    }
}

}  // namespace

std::vector<float> at_resolution(const double* images, std::size_t n, int rows, int cols, int reduce, int chunk_rows, int* out_rows, int* out_cols, bool reversible, int bit_depth) {
    if (reduce < 0 || rows < 1 || cols < 1 || chunk_rows < 1) throw Error("at_resolution: bad sizes");
    const FrameGrid grid = FrameGrid::of(reduce, 1);
    if (chunk_rows < rows && chunk_rows % grid.factor) throw Error("at_resolution: chunk boundaries must align with the reduced grid");
    if (reversible && (bit_depth < 1 || bit_depth > 16)) throw Error("at_resolution: reversible detector counts require 1 to 16 bits");
    const double max_count = reversible ? (1 << bit_depth) - 1 : 0;
    const int keep_rows = grid.size(rows);
    int final_cols = cols;
    for (int l = 0; l < reduce; ++l) final_cols = (final_cols + 1) / 2;
    if (out_rows) *out_rows = keep_rows;
    if (out_cols) *out_cols = final_cols;
    std::vector<float> out(n * static_cast<std::size_t>(keep_rows) * static_cast<std::size_t>(final_cols));
    const int padded = ((rows + chunk_rows - 1) / chunk_rows) * chunk_rows;  // zeros beyond the frame in the last chunk
    const std::ptrdiff_t N = static_cast<std::ptrdiff_t>(n);
#pragma omp parallel for schedule(dynamic)
    for (std::ptrdiff_t im = 0; im < N; ++im) {
        std::size_t R = static_cast<std::size_t>(padded), C = static_cast<std::size_t>(cols);
        std::vector<double> x(R * C, 0.0), y;
        std::copy(images + static_cast<std::size_t>(im) * static_cast<std::size_t>(rows) * C,
                  images + (static_cast<std::size_t>(im) + 1) * static_cast<std::size_t>(rows) * C, x.begin());
        for (int level = 0; level < reduce; ++level) {
            const std::size_t c = static_cast<std::size_t>(1 + ((chunk_rows - 1) >> level));
            // down the rows, each chunk of rows alone
            std::size_t R2 = 0;
            for (std::size_t a = 0; a < R; a += c) R2 += (std::min(c, R - a) + 1) / 2;
            y.assign(R2 * C, 0.0);
            std::size_t at_row = 0;
            for (std::size_t a = 0; a < R; a += c) {
                const std::size_t len = std::min(c, R - a);
                for (std::size_t k = 0; k < C; ++k)
                    low_band(x.data() + a * C + k, len, static_cast<std::ptrdiff_t>(C), y.data() + at_row * C + k, static_cast<std::ptrdiff_t>(C), reversible);
                at_row += (len + 1) / 2;
            }
            // along the columns
            const std::size_t C2 = (C + 1) / 2;
            x.assign(R2 * C2, 0.0);
            for (std::size_t r = 0; r < R2; ++r) low_band(y.data() + r * C, C, 1, x.data() + r * C2, 1, reversible);
            R = R2, C = C2;
        }
        float* o = out.data() + static_cast<std::size_t>(im) * static_cast<std::size_t>(keep_rows) * static_cast<std::size_t>(final_cols);
        for (std::size_t r = 0; r < static_cast<std::size_t>(keep_rows); ++r)
            for (std::size_t k = 0; k < C; ++k) o[r * C + k] = static_cast<float>(reversible ? std::clamp(x[r * C + k], 0.0, max_count) : x[r * C + k]);
    }
    return out;
}

std::vector<float> binned_images(const float* images, std::size_t n, int rows, int cols, int bin, int* out_rows, int* out_cols) {
    if (bin < 1 || rows < bin || cols < bin) throw Error("binned_images: bins of " + std::to_string(bin) + " x " + std::to_string(bin) + " in images of " + std::to_string(rows) + " x " + std::to_string(cols));
    const int R = rows / bin, C = cols / bin;
    if (out_rows) *out_rows = R;
    if (out_cols) *out_cols = C;
    std::vector<float> out(n * static_cast<std::size_t>(R) * C);
    const double scale = 1.0 / (static_cast<double>(bin) * bin);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(n) * R; ++t) {
        const std::size_t k = static_cast<std::size_t>(t) / R;
        const int r = static_cast<int>(t % R);
        const float* image = images + k * static_cast<std::size_t>(rows) * cols;
        std::vector<double> sum(static_cast<std::size_t>(C), 0.0);
        for (int y = 0; y < bin; ++y) {
            const float* row = image + (static_cast<std::size_t>(r) * bin + y) * cols;
            for (int c = 0; c < C; ++c)
                for (int x = 0; x < bin; ++x) sum[c] += row[static_cast<std::size_t>(c) * bin + x];
        }
        float* o = out.data() + (k * R + r) * C;
        for (int c = 0; c < C; ++c) o[c] = static_cast<float>(sum[c] * scale);
    }
    return out;
}

}  // namespace vc_tomography::calibration
