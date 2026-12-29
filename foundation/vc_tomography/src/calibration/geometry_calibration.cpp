// vc_tomography/calibration/geometry_calibration.hpp: the layout of the scans, the plan of their comparisons, their
// measurement, and the step that runs them with the solve (calibrate_geometry; the solve is geometry_fit.cpp).
#include "vc_tomography/calibration/geometry_calibration.hpp"

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <limits>
#include <set>

#include "calibration/util.hpp"
#include "calibration/view_timing.hpp"
#include "vc_tomography/calibration/intensity.hpp"
#include "vc_tomography/calibration/refill.hpp"
#include "vc_tomography/calibration/solve.hpp"
#include "vc_tomography/remote.hpp"
#include "vc_tomography/helical.hpp"
#include "io/json.hpp"
#include "io/text_file.hpp"
#include "io/source.hpp"

namespace vc_tomography::calibration::geometry_calibration {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void say(const Log& log, const std::string& line) {
    if (log) log(line);
}

// -ln((raw - dark) / mean flat) of rows [row0, row0 + nrows) of one frame, the whole width: (nrows, cols)
std::vector<float> integrals(Session& session, int scan, int stretch, std::int64_t frame, int row0, int nrows) {
    Frames& f = session.frames(scan);
    const std::size_t cols = static_cast<std::size_t>(f.cols());
    std::vector<std::uint16_t> raw(static_cast<std::size_t>(nrows) * cols);
    const std::int32_t r0 = row0;
    f.read_rows(stretch, &frame, &r0, 1, nrows, raw.data());
    std::vector<float> out(static_cast<std::size_t>(nrows) * cols);
    line_integrals(session.flat_field(scan), raw.data(), &r0, 1, nrows, 0, static_cast<int>(cols), false, out.data());
    return out;
}

// the columns' profile of nrows rows of a frame from already-read line integrals (nrows x cols), less its running mean over 31 columns
std::vector<double> profile_from_integrals(const float* p, int nrows, int cols) {
    std::vector<float> mean(static_cast<std::size_t>(cols), 0.0f);
    for (int r = 0; r < nrows; ++r)
        for (int c = 0; c < cols; ++c) mean[static_cast<std::size_t>(c)] += p[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)];
    for (float& v : mean) v /= static_cast<float>(nrows);
    const int k = 31, half = k / 2;
    std::vector<double> out(static_cast<std::size_t>(cols));
    for (int c = 0; c < cols; ++c) {
        double s = 0;
        for (int j = -half; j <= half; ++j) s += static_cast<double>(mean[static_cast<std::size_t>(std::clamp(c + j, 0, cols - 1))]) * (1.0 / k);
        out[static_cast<std::size_t>(c)] = static_cast<double>(mean[static_cast<std::size_t>(c)]) - s;
    }
    return out;
}

// batch-read column profiles for a list of (frame, row0) strips of one scan/stretch in a single read_rows call
std::vector<std::vector<double>> profiles_batch(Session& session, int scan, int stretch, const std::vector<std::int64_t>& frames,
                                                const std::vector<std::int32_t>& row0s, int nrows, int cols) {
    std::vector<std::vector<double>> out(frames.size());
    if (frames.empty()) return out;
    const std::size_t plane = static_cast<std::size_t>(nrows) * static_cast<std::size_t>(cols);
    std::vector<std::uint16_t> raw(frames.size() * plane);
    session.frames(scan).read_rows(stretch, frames.data(), row0s.data(), frames.size(), nrows, raw.data());
    std::vector<float> integ(frames.size() * plane);
    line_integrals(session.flat_field(scan), raw.data(), row0s.data(), frames.size(), nrows, 0, cols, false, integ.data());
    for (std::size_t i = 0; i < frames.size(); ++i)
        out[i] = profile_from_integrals(integ.data() + i * plane, nrows, cols);
    return out;
}

// cc[k + n] += sum_c a[c] b[c + k] for k in (-n, n). least > 0: each lag's sum divided by the two profiles'
// lengths over the columns the lag has in common (their correlation there, -1..1), and lags with fewer than
// `least` columns in common left out: a lag far from zero is then not at a disadvantage for its few columns.
void add_lag(const std::vector<double>& a, const std::vector<double>& b, std::vector<double>& cc, long least = 0) {
    const long n = static_cast<long>(a.size());
#pragma omp parallel for schedule(static)
    for (long k = -n + 1; k < n; ++k) {
        double s = 0;
        const long lo = std::max(0L, -k), hi = std::min(n, n - k);
        for (long c = lo; c < hi; ++c) s += a[static_cast<std::size_t>(c)] * b[static_cast<std::size_t>(c + k)];
        if (least > 0) {
            if (hi - lo < least) continue;
            double sa = 0, sb = 0;
            for (long c = lo; c < hi; ++c) sa += a[static_cast<std::size_t>(c)] * a[static_cast<std::size_t>(c)], sb += b[static_cast<std::size_t>(c + k)] * b[static_cast<std::size_t>(c + k)];
            s = sa > 0 && sb > 0 ? s / std::sqrt(sa * sb) : 0.0;
        }
        cc[static_cast<std::size_t>(k + n)] += s;
    }
}

// the columns two profiles must have in common for a lag to count: a twentieth of the detector width, in [32, 256]
// (a 2x2-binned 2208-column BM18 scan like PHerc0125 leaves 147 columns in common for opposite views and HA/TA;
// frames read at a quarter leave the opposite views of a Paris4 tile 150 columns and two scans moved sideways by
// all but 378 columns of 4416 leave each other 94)
long least_in_common(int cols) { return std::clamp(cols / 20, 32, 256); }

std::size_t argmax(const std::vector<double>& v) { return static_cast<std::size_t>(std::max_element(v.begin(), v.end()) - v.begin()); }

std::vector<std::int64_t> whole(const std::vector<double>& v) {
    std::vector<std::int64_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<std::int64_t>(v[i]);  // towards zero, as numpy's astype(int)
    return out;
}

Json num(double v) { return Json::of(v); }
Json count(long long v) { return Json::whole_number(v); }

// ---- the plans' shared pieces (plan, plan_tiles)

// the scan's helix stretch (the last that is one), -1: none
int helix_of(const ScanLayout& sc) {
    int h = -1;
    for (int a = 0; a < static_cast<int>(sc.stretches.size()); ++a)
        if (sc.stretches[static_cast<std::size_t>(a)].helix) h = a;
    return h;
}

// Frames from p_lo to p_hi at the angles a turn (N frames) / `angles` apart. Where that is more than `most` (or
// always, without `all_if_few`), the positions are spread evenly over the span and each moved to the nearest frame
// at its angle: the angles in turn, so that they stay evenly spread around the turn.
std::vector<std::int64_t> around_the_turn(std::int64_t p_lo, std::int64_t p_hi, int N, int angles, int most, bool all_if_few) {
    const double base = static_cast<double>(N) / angles, span = static_cast<double>(p_hi - p_lo);
    std::vector<std::int64_t> positions;
    if (all_if_few && std::floor(span / base) + 1 <= most) {
        for (double at = 0; at <= span; at += base) positions.push_back(p_lo + static_cast<std::int64_t>(std::llround(at)));
        return positions;
    }
    const int count = std::max(angles, most - most % angles);
    for (int j = 0; j < count; ++j) {
        const double phase = (j % angles) * base;
        double at = N * std::round((j * span / std::max(1, count - 1) - phase) / N) + phase;
        if (at < 0) at += N;
        if (at > span) at -= N;
        if (at >= 0 && at <= span) positions.push_back(p_lo + static_cast<std::int64_t>(std::llround(at)));
    }
    std::sort(positions.begin(), positions.end());
    positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
    return positions;
}

// First rows of A's block (nr rows) for which it and B's, Nr rows higher and with margins of 40, lie inside the
// rows [L0, L1): as many bands as fit side by side, up to `most`; one band: the middle of the room
std::vector<std::int64_t> bands_of(int Nr, int nr, int L0, int L1, int most) {
    const int m = 40, a0 = std::max(L0, L0 + m - Nr), a1 = std::min(L1 - nr, L1 - nr - m - Nr);
    if (a1 < a0) return {};
    const int count = std::clamp(1 + (a1 - a0) / nr, 1, most);
    if (count == 1) return {(a0 + a1) / 2};
    return whole(linspace(a0, a1, count));
}

// As bands_of, for a pair of scans that share too few rows for side-by-side bands: one band at each end of the
// rows where the block fits (they overlap), so the patches lie at different distances from the detector's middle
// row, which the rows' timing between the scans is measured from.
std::vector<std::int64_t> end_bands_of(int Nr, int nr, int L0, int L1) {
    const int m = 40, a0 = std::max(L0, L0 + m - Nr), a1 = std::min(L1 - nr, L1 - nr - m - Nr);
    if (a1 < a0) return {};
    if (a1 == a0) return {a0};
    return {a0, a1};
}

// a block of `frames` frames, rows x cols, of scan_a's stretch_a at frame_a against scan_b's stretch_b (frame_a +
// hint), at the rows row_a and the columns col_a, col_b
ViewRequest block_request(int scan_a, int stretch_a, int scan_b, int stretch_b, std::int64_t frame_a, std::int64_t hint, int rows, int cols,
                          int row_a, int col_a, int col_b, int frames = 32) {
    ViewRequest q;
    q.scan_a = scan_a, q.scan_b = scan_b;
    q.stretch_a = stretch_a, q.stretch_b = stretch_b;
    q.frame_a = frame_a, q.frame_hint = hint;
    q.frames = frames, q.rows = rows, q.cols = cols;
    q.row_a = row_a, q.col_a = col_a, q.col_b = col_b;
    return q;
}
}  // namespace

bool Blocked::holds(double frame, int row_lo, int row_hi) const {
    if (frames.empty()) return false;
    const int rows = static_cast<int>(mask.size() / frames.size());
    std::size_t k = 0;
    for (std::size_t i = 1; i < frames.size(); ++i)
        if (std::fabs(static_cast<double>(frames[i]) - frame) < std::fabs(static_cast<double>(frames[k]) - frame)) k = i;
    const int lo = std::max(0, row_lo), hi = std::min(rows, std::max(0, row_hi));
    for (int r = lo; r < hi; ++r)
        if (mask[k * static_cast<std::size_t>(rows) + static_cast<std::size_t>(r)]) return true;
    return false;
}

namespace {

std::vector<std::int64_t> blocked_sample_frames(std::int64_t first, std::int64_t end, int per_turn, bool fast = false) {
    const std::int64_t n = end - first;
    const int samples = fast ? 8 : static_cast<int>(std::max<std::int64_t>(8, n / std::max(1, per_turn / 16)));
    std::vector<std::int64_t> frames = whole(linspace(static_cast<double>(first), static_cast<double>(end - 1), samples));
    frames.erase(std::unique(frames.begin(), frames.end()), frames.end());
    return frames;
}

// Fast subsampled row-strip layout for blocked_rows: up to 16 evenly spaced 8-row strips across [lit0, lit1).
struct BlockedFastStrips {
    std::vector<std::int32_t> row0s;
    int band_rows = 8;
};

BlockedFastStrips blocked_fast_strips(const int lit[2]) {
    BlockedFastStrips s;
    const int lit_h = lit[1] - lit[0];
    if (lit_h <= 128) {
        s.band_rows = lit_h;
        s.row0s.push_back(static_cast<std::int32_t>(lit[0]));
        return s;
    }
    s.band_rows = 8;
    const int n_bands = std::min(16, std::max(1, (lit_h + 15) / 16));
    const std::vector<std::int64_t> starts = whole(linspace(static_cast<double>(lit[0]), static_cast<double>(lit[1] - s.band_rows), n_bands));
    for (std::int64_t r : starts) s.row0s.push_back(static_cast<std::int32_t>(r));
    s.row0s.erase(std::unique(s.row0s.begin(), s.row0s.end()), s.row0s.end());
    return s;
}

// Rows that hold something across the whole width in frames [first, end) of a stretch, sampled 16 times a turn
// (or 8 frames x strided 8-row bands in fast mode):
// the mean of the lowest columns of a row is not air there. Nothing found: no frames. label: the stretch, for the log.
// lit: the rows the beam lights, [first, end) (Acquisition::lit_rows): the others are neither looked at nor marked.
Blocked blocked_rows(Session& session, int scan, int stretch, std::int64_t first, std::int64_t end, int per_turn, const int lit[2], const std::string& label, const Log& log, bool fast = false) {
    const int rows = session.frames(scan).rows(), cols = session.frames(scan).cols();
    const int few = std::max(8, cols / 50);
    const std::vector<std::int64_t> frames = blocked_sample_frames(first, end, per_turn, fast);
    Blocked b;
    b.frames = frames;
    b.mask.assign(frames.size() * static_cast<std::size_t>(rows), 0);
    std::vector<std::pair<int, int>> spans;
    if (fast) {
        const BlockedFastStrips strips = blocked_fast_strips(lit);
        const std::size_t nb = strips.row0s.size();
        const int bh = strips.band_rows;
        std::vector<std::int64_t> req_frames;
        std::vector<std::int32_t> req_rows;
        req_frames.reserve(frames.size() * nb);
        req_rows.reserve(frames.size() * nb);
        for (std::int64_t fr : frames)
            for (std::int32_t r0 : strips.row0s) req_frames.push_back(fr), req_rows.push_back(r0);
        session.frames(scan).prefetch_rows(stretch, req_frames.data(), req_rows.data(), req_frames.size(), bh);
        const std::size_t strip_px = static_cast<std::size_t>(bh) * static_cast<std::size_t>(cols);
        std::vector<std::uint16_t> raw(nb * strip_px);
        std::vector<float> integ(nb * strip_px);
        std::vector<std::int64_t> f_one(nb);
        for (std::size_t i = 0; i < frames.size(); ++i) {
            std::fill(f_one.begin(), f_one.end(), frames[i]);
            session.frames(scan).read_rows(stretch, f_one.data(), strips.row0s.data(), nb, bh, raw.data());
            line_integrals(session.flat_field(scan), raw.data(), strips.row0s.data(), nb, bh, 0, cols, false, integ.data());
            std::vector<float> q(static_cast<std::size_t>(rows), 0.0f);
            std::vector<int> sampled_rows;
            sampled_rows.reserve(nb * static_cast<std::size_t>(bh));
            std::vector<float> sampled_q(nb * static_cast<std::size_t>(bh));
#pragma omp parallel for schedule(static)
            for (std::size_t s = 0; s < nb * static_cast<std::size_t>(bh); ++s) {
                const float* row_p = integ.data() + s * static_cast<std::size_t>(cols);
                std::vector<float> line(row_p, row_p + cols);
                std::nth_element(line.begin(), line.begin() + few, line.end());
                float acc = 0;
                for (int c = 0; c < few; ++c) acc += line[static_cast<std::size_t>(c)];
                sampled_q[s] = acc / static_cast<float>(few);
            }
            for (std::size_t bi = 0; bi < nb; ++bi)
                for (int dr = 0; dr < bh; ++dr) {
                    const int r = strips.row0s[bi] + dr;
                    sampled_rows.push_back(r);
                    q[static_cast<std::size_t>(r)] = sampled_q[bi * static_cast<std::size_t>(bh) + static_cast<std::size_t>(dr)];
                }
            // Nearest-neighbor fill of unsampled lit rows so the +-24 halo behaves consistently.
            for (int r = lit[0]; r < lit[1]; ++r) {
                auto it = std::lower_bound(sampled_rows.begin(), sampled_rows.end(), r);
                int nearest = (it == sampled_rows.end()) ? sampled_rows.back()
                            : (it == sampled_rows.begin()) ? *it
                            : (std::abs(*it - r) < std::abs(*(it - 1) - r) ? *it : *(it - 1));
                q[static_cast<std::size_t>(r)] = q[static_cast<std::size_t>(nearest)];
            }
            std::vector<float> sorted = sampled_q;
            std::sort(sorted.begin(), sorted.end());
            const std::size_t m = sorted.size() / 2;
            const float med = sorted.size() % 2 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2.0f;
            const float limit = med + 0.1f;
            int lo = -1, hi = -1;
            for (int r = lit[0]; r < lit[1]; ++r) {
                bool hit = false;
                for (int j = std::max(lit[0], r - 24); j <= std::min(lit[1] - 1, r + 24) && !hit; ++j) hit = q[static_cast<std::size_t>(j)] > limit;
                if (!hit) continue;
                b.mask[i * static_cast<std::size_t>(rows) + static_cast<std::size_t>(r)] = 1;
                if (lo < 0) lo = r;
                hi = r;
            }
            if (lo >= 0) spans.emplace_back(lo, hi);
        }
    } else {
        {  // (frames read from a remote location are asked for together, not one after the other)
            const std::vector<std::int32_t> from_top(frames.size(), 0);
            session.frames(scan).prefetch_rows(stretch, frames.data(), from_top.data(), frames.size(), rows);
        }
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const std::vector<float> p = integrals(session, scan, stretch, frames[i], 0, rows);
            std::vector<float> q(static_cast<std::size_t>(rows));
#pragma omp parallel for schedule(static)
            for (int r = 0; r < rows; ++r) {
                std::vector<float> line(p.begin() + static_cast<std::ptrdiff_t>(r) * cols, p.begin() + static_cast<std::ptrdiff_t>(r + 1) * cols);
                std::nth_element(line.begin(), line.begin() + few, line.end());
                float s = 0;
                for (int c = 0; c < few; ++c) s += line[static_cast<std::size_t>(c)];
                q[static_cast<std::size_t>(r)] = s / static_cast<float>(few);
            }
            std::vector<float> sorted(q.begin() + lit[0], q.begin() + lit[1]);
            std::sort(sorted.begin(), sorted.end());
            const std::size_t m = sorted.size() / 2;
            const float med = sorted.size() % 2 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2.0f;
            const float limit = med + 0.1f;
            int lo = -1, hi = -1;
            for (int r = lit[0]; r < lit[1]; ++r) {
                bool hit = false;  // with 24 rows around a row that holds something
                for (int j = std::max(lit[0], r - 24); j <= std::min(lit[1] - 1, r + 24) && !hit; ++j) hit = q[static_cast<std::size_t>(j)] > limit;
                if (!hit) continue;
                b.mask[i * static_cast<std::size_t>(rows) + static_cast<std::size_t>(r)] = 1;
                if (lo < 0) lo = r;
                hi = r;
            }
            if (lo >= 0) spans.emplace_back(lo, hi);
        }
    }
    if (spans.empty()) return Blocked{};
    std::set<std::pair<int, int>> distinct(spans.begin(), spans.end());
    std::string where;
    if (distinct.size() == 1) where = fmt("rows %d..%d", spans[0].first, spans[0].second);
    else {
        int lo = spans[0].first, hi = spans[0].second;
        for (const auto& s : spans) lo = std::min(lo, s.first), hi = std::max(hi, s.second);
        where = fmt("rows between %d and %d, changing with the frame,", lo, hi);
    }
    say(log, fmt("  %s: %s hold something across the whole width in %zu of %zu sampled frames; kept out", label.c_str(), where.c_str(), spans.size(), frames.size()));
    return b;
}

// The sense of the rows against the axis stage in which the requests register better: the sign, its mean
// correlation, and the other sense's.
struct RowSense {
    double sign = -1, score = -1, other = -1;
};
RowSense row_sense(Session& session, const std::vector<ViewRequest>& reqs, Device device) {
    RowSense out;
    for (const double sign : {-1.0, 1.0}) {
        std::vector<double> got;
        for (const ViewMeasurement& r : session.measure(reqs, sign, device))
            if (r.planned && r.ok) got.push_back(r.correlation);
        const double score = got.empty() ? 0.0 : mean_of(got);
        if (score > out.score) out.other = out.score, out.score = score, out.sign = sign;
        else out.other = score;
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------- the layout, the plan, the measurement

namespace {

// The axis column of a scan, coarsely: the column profiles of frames half a turn apart in one stretch, the second
// reversed and its rows `sense` x the record's travel further on, correlated over all lags that leave 256 columns
// in common. score: their mean correlation at the lag found. (course.rows as the record has them, sense +1.)
// near, within: only axis columns within `within` of `near` are looked at (where the record's motors put the axis).
struct CoarseAxis {
    double axis = std::nan(""), score = 0;
};
struct CoarseProfile {
    std::vector<double> cc;
    int pairs = 0;
};
struct AxisPairSpec {
    std::int64_t fa = 0, fb = 0;
    std::int32_t ra = 0, rb = 0;
};
constexpr int kCoarseBand = 256;

// Closest recorded encoder angle on a monotone stretch, including either endpoint.
std::int64_t nearest_frame(const std::vector<double>& angles, std::int64_t lo, std::int64_t hi, double target) {
    const bool increasing = angles[hi] >= angles[lo];
    auto end = angles.begin() + hi + 1;
    auto it = std::lower_bound(angles.begin() + lo, end, target,
                               [increasing](double a, double b) { return increasing ? a < b : a > b; });
    if (it != angles.begin() + lo && (it == end || std::fabs(it[-1] - target) <= std::fabs(*it - target))) --it;
    return it - angles.begin();
}

std::vector<AxisPairSpec> coarse_axis_pairs(int rows, const StretchLayout& st, int per_turn, double sense) {
    if (rows < kCoarseBand) throw Error("geometry calibration: the detector has fewer than 256 rows");
    const int N = per_turn;
    std::vector<AxisPairSpec> specs;
    for (const std::int64_t offset : whole(linspace(N / 20, N / 2 - N / 20, 8))) {
        const std::int64_t p = st.first + offset;
        if (p >= st.end) continue;
        const auto& angles = st.course.angle_deg;
        const double direction = angles[st.end - 1] >= angles[p] ? 1.0 : -1.0;
        const double target = angles[p] + direction * 180.0;
        const auto opposite = nearest_frame(angles, p, st.end - 1, target);
        if (std::fabs(angles[opposite] - target) > 180.0 / N + 1e-7) continue;
        const int D = static_cast<int>(std::lround(sense * (st.course.rows[static_cast<std::size_t>(opposite)] - st.course.rows[static_cast<std::size_t>(p)])));
        const int lo = std::max(0, -D), hi = rows - kCoarseBand - std::max(0, D);
        if (hi < lo) return {};  // half a turn's travel leaves no rows in common
        // the rows nearest the middle that hold nothing across the whole width in either frame
        int r0 = (lo + hi) / 2;
        const auto is_free = [&](int r) { return !st.blocked.holds(static_cast<double>(p), r, r + kCoarseBand) && !st.blocked.holds(static_cast<double>(opposite), r + D, r + D + kCoarseBand); };
        if (!is_free(r0)) {
            int best = -1;
            for (int r = lo; r <= hi; r += 16)
                if (is_free(r) && (best < 0 || std::abs(r - r0) < std::abs(best - r0))) best = r;
            if (best < 0) continue;
            r0 = best;
        }
        specs.push_back({p, opposite, static_cast<std::int32_t>(r0), static_cast<std::int32_t>(r0 + D)});
    }
    return specs;
}

CoarseProfile coarse_axis_profile(Session& session, int scan, const StretchLayout& st, const std::vector<AxisPairSpec>& specs) {
    const int cols = session.frames(scan).cols();
    CoarseProfile cp;
    if (specs.empty()) return cp;
    cp.cc.assign(2 * static_cast<std::size_t>(cols), 0.0);
    std::vector<std::int64_t> frames;
    std::vector<std::int32_t> row0s;
    frames.reserve(specs.size() * 2);
    row0s.reserve(specs.size() * 2);
    for (const AxisPairSpec& s : specs) {
        frames.push_back(s.fa), row0s.push_back(s.ra);
        frames.push_back(s.fb), row0s.push_back(s.rb);
    }
    std::vector<std::vector<double>> profs = profiles_batch(session, scan, st.index, frames, row0s, kCoarseBand, cols);
    for (std::size_t i = 0; i < specs.size(); ++i) {
        std::vector<double>& b = profs[2 * i + 1];
        std::reverse(b.begin(), b.end());
        add_lag(profs[2 * i], b, cp.cc, least_in_common(cols));
        ++cp.pairs;
    }
    return cp;
}

CoarseAxis pick_coarse_axis(const CoarseProfile& cp, int cols, double near = std::nan(""), double within = 0) {
    if (!cp.pairs || cp.cc.empty()) return {};
    const auto axis_at = [&](std::size_t k) { return (cols - 1 - (static_cast<double>(k) - cols)) / 2.0; };
    std::size_t k = argmax(cp.cc);
    if (std::isfinite(near)) {
        bool any = false;
        for (std::size_t j = 0; j < cp.cc.size(); ++j)
            if (std::fabs(axis_at(j) - near) <= within && (!any || cp.cc[j] > cp.cc[k])) k = j, any = true;
        if (!any) return {};
    }
    return {axis_at(k), cp.cc[k] / cp.pairs};
}

// How far the windows of a scan with its axis at `axis` keep from the ends of the strip its opposite views share.
// 40 where the strip has the room: B's block takes up to 32 columns on either side (pick_size: a quick transform
// size). A strip narrower than that leaves room for windows of 32 columns alone, whose block takes 8 on either
// side: they keep 12 (a rotation axis near the detector's edge, in frames read reduced).
int window_edge(double axis, int cols) { return 2.0 * std::min(axis, cols - 1 - axis) >= 32 + 84 ? 40 : 12; }

// The rows asked of a block of a helix compared with itself a turn on, where a turn's travel leaves `rows - travel`
// rows in common: 128 where there are as many; 48 where there are `least` (PlanCounts::turn_least: a helix that
// travels nearly the detector's height per turn, in frames read reduced; the cut then takes what fits beside its
// margins, 32 rows of 56); 0: none.
int turn_rows(int rows, double travel, int least) { return rows - travel >= 128 ? 128 : rows - travel >= least ? 48 : 0; }
// PlanCounts::turn_least of frames read at 1 / factor (reduced: 2^reduce; binned: the bin): 88 at full resolution up
// to a half (a 48-row block plus its cut's margins, so a 2x2-binned 1104-row detector like PHerc0125 with ~110 rows
// of turn overlap still registers), 56 at a quarter or less (a 32-row cut and its margins)
int turn_least(int factor) { return factor >= 4 ? 56 : 88; }

// the widest window of a scan with its axis at `axis`: a power of two from 32 to 512 inside the strip its opposite
// views share, with room for the cut's margins (window_edge); 0: none
int window_width(double axis, int cols) {
    const double strip = 2.0 * std::min(axis, cols - 1 - axis);
    if (strip < 32 + 84) return strip >= 32 + 2 * 12 ? 32 : 0;
    return std::min(512, static_cast<int>(std::pow(2.0, std::floor(std::log2(strip - 84)))));
}

// the first columns of A's windows of width W whose mirror image about `axis` lies on the detector with a margin:
// up to max_windows (default 3), or none
std::vector<std::int64_t> mirrored_windows(double axis, int cols, int W, int max_windows = 3) {
    const int axis2 = static_cast<int>(std::nearbyint(2 * axis)), edge = window_edge(axis, cols);
    const int lo = std::max(0, axis2 - (W - 1) - (cols - W)) + edge, hi = std::min(cols - W, axis2 - (W - 1)) - edge;
    if (hi < lo) return {};
    const int count = std::clamp(1 + (hi - lo) / W, 1, std::max(1, max_windows));
    if (count == 1) return {(lo + hi) / 2};
    return whole(linspace(lo, hi, count));
}

// Mirroring reverses the column fan, so conjugate views differ by twice its angle.
// The fan is in units of the unsigned angular step; frame indices follow B's acquisition direction.
double opposite_frame_shear(double fan, const StretchLayout& b) {
    const auto& angle = b.course.angle_deg;
    return angle[b.end - 1] < angle[b.first] ? -2 * fan : 2 * fan;
}

ViewRequest opposite_request(const StretchLayout& st, int scan, std::int64_t frame, int per_turn, double axis, int W, std::int64_t col_a, int rows, int row_a, double fan, int frames = 32) {
    ViewRequest q;
    q.label = "opposite";
    q.scan_a = q.scan_b = scan;
    q.stretch_a = q.stretch_b = st.index;
    q.frame_a = frame, q.frame_hint = per_turn / 2;
    q.angle_offset_deg = 180.0, q.mirror = true;
    q.frames = frames, q.rows = rows, q.cols = W;
    q.row_a = row_a, q.col_a = static_cast<int>(col_a);
    q.col_b = static_cast<int>(std::nearbyint(2 * axis)) - (W - 1) - static_cast<int>(col_a);
    q.frame_shear = opposite_frame_shear(fan, st);
    return q;
}

// How many columns higher scan k holds what scan j holds at equal frames, coarsely: the column profiles of four
// frames of a stretch both have (a rest turn if there is one), correlated over all lags that leave 256 columns in
// common. score: their mean correlation at the lag found (0: no stretch of the same name with frames in common).
struct CoarseMove {
    int move = 0;
    double score = 0;
};
CoarseProfile coarse_move_profile(Session& session, const Acquisition& acq, int j, int k, bool helix) {
    const ScanLayout& A = acq.scans[static_cast<std::size_t>(j)];
    const ScanLayout& B = acq.scans[static_cast<std::size_t>(k)];
    const int rows = acq.rows, cols = acq.cols, band = 256;
    const StretchLayout* sa = nullptr;
    const StretchLayout* sb = nullptr;
    for (const StretchLayout& a : A.stretches)
        for (const StretchLayout& b : B.stretches)
            if (!sa && a.helix == helix && a.name == b.name && std::min(a.end, b.end) - std::max(a.first, b.first) > 64) sa = &a, sb = &b;
    if (!sa) return {};
    const std::int64_t first = std::max(sa->first, sb->first), end = std::min(sa->end, sb->end);
    std::vector<std::int64_t> frames;
    std::vector<std::int32_t> row0s;
    for (const std::int64_t p : whole(linspace(static_cast<double>(first + (end - first) / 10), static_cast<double>(first + (end - first) / 2), 4))) {
        int r0 = -1;
        for (int r = 0; r + band <= rows; r += 16)
            if (!sa->blocked.holds(static_cast<double>(p), r, r + band) && !sb->blocked.holds(static_cast<double>(p), r, r + band) &&
                (r0 < 0 || std::abs(r - (rows - band) / 2) < std::abs(r0 - (rows - band) / 2)))
                r0 = r;
        if (r0 < 0) continue;
        frames.push_back(p);
        row0s.push_back(static_cast<std::int32_t>(r0));
    }
    if (frames.empty()) return {};
    session.frames(j).prefetch_rows(sa->index, frames.data(), row0s.data(), frames.size(), band);
    session.frames(k).prefetch_rows(sb->index, frames.data(), row0s.data(), frames.size(), band);
    const auto pa = profiles_batch(session, j, sa->index, frames, row0s, band, cols);
    const auto pb = profiles_batch(session, k, sb->index, frames, row0s, band, cols);
    CoarseProfile cp;
    cp.cc.assign(2 * static_cast<std::size_t>(cols), 0.0);
    for (std::size_t i = 0; i < frames.size(); ++i) {
        add_lag(pa[i], pb[i], cp.cc, least_in_common(cols));
        ++cp.pairs;
    }
    return cp;
}

CoarseMove pick_coarse_move(const CoarseProfile& cp, int cols, double near = std::nan(""), double within = 0) {
    if (!cp.pairs || cp.cc.empty()) return {};
    std::size_t at = argmax(cp.cc);
    if (std::isfinite(near)) {
        bool any = false;
        for (std::size_t i = 0; i < cp.cc.size(); ++i)
            if (std::fabs(static_cast<double>(i) - cols - near) <= within && (!any || cp.cc[i] > cp.cc[at])) at = i, any = true;
        if (!any) return {};
    }
    return {static_cast<int>(at) - cols, cp.cc[at] / cp.pairs};
}

}  // namespace

bool axis_in_field(const ScanLayout& scan, int cols) { return !std::isnan(scan.axis) && window_width(scan.axis, cols) > 0; }

Acquisition read_acquisition(Session& session, Device device, const Log& log, bool fast, bool check_blocked) {
    Acquisition acq;
    const int S = static_cast<int>(session.size());
    acq.rows = session.frames(0).rows(), acq.cols = session.frames(0).cols();
    acq.pixel_um = pixel_um(session.record(0));
    const int rows = acq.rows, cols = acq.cols;
    // the projection stretches on disk, named from the record's own order
    for (int k = 0; k < S; ++k) {
        const Record& rec = session.record(k);
        if (session.frames(k).rows() != rows || session.frames(k).cols() != cols || pixel_um(rec) != acq.pixel_um)
            throw Error("geometry calibration: scan " + std::to_string(k) + " has another detector format or pixel size than the first");
        ScanLayout sc;
        sc.name = rec.label.empty() ? "scan" + std::to_string(k) : rec.label;
        int rest = 0, helices = 0;
        std::string found, absent;
        std::int64_t before = 0;  // projection frames of the stretches before this one
        for (std::size_t i = 0; i < rec.stretches.size(); ++i) {
            const Stretch& st = rec.stretches[i];
            if (st.role != Role::Projection) continue;
            const std::int64_t offset = before;
            before += st.n_frames;
            if (!st.latched()) continue;
            StretchLayout sl;
            sl.offset = offset;
            sl.helix = !st.z_center.empty();
            sl.name = sl.helix ? "helix" : "rest" + std::to_string(++rest);
            sl.index = static_cast<int>(i);
            for (const auto& [first, end] : st.frames_on_disk())  // the longest run of frames on disk
                if (end - first > sl.end - sl.first) sl.first = first, sl.end = end;
            if (sl.end - sl.first < 64) {
                absent += " " + sl.name;
                continue;
            }
            if (sl.helix && ++helices > 1) throw Error("geometry calibration: the record of scan " + sc.name + " holds more than one helix");
            sl.course = trajectory(rec, st, 1.0);
            found += fmt(" %s %lld..%lld of %lld", sl.name.c_str(), static_cast<long long>(sl.first), static_cast<long long>(sl.end - 1), static_cast<long long>(st.n_frames));
            sc.stretches.push_back(std::move(sl));
        }
        if (sc.stretches.empty()) throw Error("geometry calibration: no projection stretch of scan " + sc.name + " is on disk");
        say(log, fmt("  scan %d (%s): frames on disk:%s%s%s", k, sc.name.c_str(), found.c_str(), absent.empty() ? "" : "; not on disk:", absent.c_str()));
        acq.scans.push_back(std::move(sc));
    }
    // frames per turn and the angle per frame, the same in every scan
    double step_deg = 0;
    for (int k = 0; k < S; ++k) {
        const ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
        for (const StretchLayout& st : sc.stretches) {
            const auto& angle = st.course.angle_deg;
            if (angle.size() < 2) throw Error("geometry calibration: a stretch holds fewer than two encoder angles");
            const bool increasing = angle.back() >= angle.front();
            if (!std::is_sorted(angle.begin(), angle.end(), [increasing](double a, double b) { return increasing ? a < b : a > b; }))
                throw Error("geometry calibration: encoder reverses direction within a projection stretch");
            const int per_turn = grid_angle_count(angle);
            const double step = std::copysign(360.0 / per_turn, angle.back() - angle.front());
            if (!step_deg) acq.per_turn = per_turn, step_deg = step;
            if (per_turn != acq.per_turn) throw Error("geometry calibration: " + sc.name + " has another number of frames per turn");
            if (step * step_deg < 0) throw Error("geometry calibration: opposite rotation directions across stretches are unsupported");
        }
    }
    const int N = acq.per_turn;
    {
        const double source_mm = session.record(0).technique.number("scan/source_sample_distance", std::nan(""));
        // the sense of the divergence against the recorded angle: a record may state it (scan/fan_sense, -1: the other
        // sense than PHerc0343P's opposite views show); a BLISS record states none
        const double sense = session.record(0).technique.number("scan/fan_sense", 1.0) < 0 ? -1.0 : 1.0;
        if (std::isfinite(source_mm) && source_mm > 0) {
            acq.fan = sense * acq.pixel_um * 1e-3 / source_mm / (std::fabs(step_deg) * (kPi / 180.0));
            if (sense < 0) say(log, "  the record states the beam's divergence in the other sense: a ray at a higher column is a parallel beam's further back in angle");
        } else
            say(log, "  the record states no source distance: the beam's divergence is left out of the comparisons (no fan)");
    }
    {
        bool have_period = false, missing_period = false;
        for (int k = 0; k < S; ++k)
            for (const auto& st : acq.scans[k].stretches) {
                const auto& periods = session.record(k).stretches[st.index].timer_period;
                if (periods.empty()) { missing_period = true; continue; }
                const double period = median_of(periods);
                if (!(period > 0 && std::isfinite(period))) throw Error("geometry calibration: invalid frame period");
                if (have_period && !same_frame_period(period, acq.period_s))
                    throw Error("geometry calibration: different frame periods cannot share a rolling-shutter calibration");
                if (!have_period) acq.period_s = period;
                have_period = true;
            }
        if (have_period && missing_period) throw Error("geometry calibration: frame period missing for one of the projection stretches");
    }
    // the rows the beam lights, in every scan
    acq.lit_rows[0] = 0, acq.lit_rows[1] = rows;
    for (int k = 0; k < S; ++k) {
        const std::array<int, 2> lit = lit_rows(session.flat_field(k).gain.data(), rows, cols);
        acq.lit_rows[0] = std::max(acq.lit_rows[0], lit[0]), acq.lit_rows[1] = std::min(acq.lit_rows[1], lit[1]);
    }
    if (acq.lit_rows[1] - acq.lit_rows[0] < rows) {
        if (acq.lit_rows[1] - acq.lit_rows[0] < 128) throw Error("geometry calibration: the scans' flats light fewer than 128 rows in common");
        say(log, fmt("  the beam lights rows %d..%d of %d (the flats' rows above %.2f of the brightest): the comparisons are kept inside them", acq.lit_rows[0], acq.lit_rows[1] - 1, rows, kLitShare));
    }
    // rows that hold something across the whole width, among those the beam lights: prefetch all tiles concurrently first
    if (check_blocked) {
        if (fast) {
            const BlockedFastStrips strips = blocked_fast_strips(acq.lit_rows);
            for (int k = 0; k < S; ++k)
                for (const StretchLayout& st : acq.scans[static_cast<std::size_t>(k)].stretches) {
                    const std::vector<std::int64_t> sample_frames = blocked_sample_frames(st.first, st.end, N, true);
                    std::vector<std::int64_t> req_frames;
                    std::vector<std::int32_t> req_rows;
                    req_frames.reserve(sample_frames.size() * strips.row0s.size());
                    req_rows.reserve(sample_frames.size() * strips.row0s.size());
                    for (std::int64_t fr : sample_frames)
                        for (std::int32_t r0 : strips.row0s) req_frames.push_back(fr), req_rows.push_back(r0);
                    session.frames(k).prefetch_rows(st.index, req_frames.data(), req_rows.data(), req_frames.size(), strips.band_rows);
                }
        } else {
            for (int k = 0; k < S; ++k)
                for (const StretchLayout& st : acq.scans[static_cast<std::size_t>(k)].stretches) {
                    const std::vector<std::int64_t> sample_frames = blocked_sample_frames(st.first, st.end, N, false);
                    const std::vector<std::int32_t> from_top(sample_frames.size(), 0);
                    session.frames(k).prefetch_rows(st.index, sample_frames.data(), from_top.data(), sample_frames.size(), rows);
                }
        }
        for (int k = 0; k < S; ++k)
            for (StretchLayout& st : acq.scans[static_cast<std::size_t>(k)].stretches)
                st.blocked = blocked_rows(session, k, st.index, st.first, st.end, N, acq.lit_rows, fmt("scan %d %s", k, st.name.c_str()), log, fast);
    }
    // what the motors say of each scan's place
    const double px_mm = acq.pixel_um * 1e-3;
    for (int k = 0; k < S; ++k) {
        const Record& rec = session.record(k);
        ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
        const auto& at_start = rec.stretches[static_cast<std::size_t>(sc.stretches.front().index)].positioners_start;
        const auto place = [&](const std::string& motor) {
            const auto it = at_start.find(motor);
            return motor.empty() || it == at_start.end() ? std::nan("") : it->second / px_mm;
        };
        sc.on_stage[0] = place(tomo_motor(rec, "sample_u")), sc.on_stage[1] = place(tomo_motor(rec, "sample_v"));
        sc.across_beam = place(rec.translation_y[1]);
    }
    // Where profiles alone do not find a scan's content (a strip of a few dozen columns: frames read reduced, of
    // scans that overlap little), it is looked for where the record's motors put it, within 64 stored pixels (the
    // stage across the beam at nothing puts the axis on the detector's middle column: PHerc0343P to 0.5 px,
    // Paris4's tiles to 5, PHercParis4's four scans at 2.4 um to 16), and taken at half the correlation.
    const double near_motors = std::max(8.0, 64.0 / session.grid().factor);
    // Precompute and prefetch coarse_axis strips across all tiles and both senses concurrently before processing.
    struct ScanAxisPlan {
        const StretchLayout* helix = nullptr;
        const StretchLayout* rest = nullptr;
        std::vector<AxisPairSpec> specs[2];
    };
    std::vector<ScanAxisPlan> axis_plans(static_cast<std::size_t>(S));
    for (int k = 0; k < S; ++k) {
        ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
        ScanAxisPlan& ap = axis_plans[static_cast<std::size_t>(k)];
        for (const StretchLayout& t : sc.stretches) {
            if (t.helix) ap.helix = &t;
            else if (!ap.rest && t.end - t.first > N / 2 + N / 10) ap.rest = &t;
        }
        const StretchLayout* target = ap.rest ? ap.rest : ap.helix;
        if (!target) continue;
        std::vector<std::int64_t> pframes;
        std::vector<std::int32_t> prow0s;
        if (ap.rest) {
            ap.specs[0] = coarse_axis_pairs(rows, *ap.rest, N, 1.0);
            for (const AxisPairSpec& s : ap.specs[0]) {
                pframes.push_back(s.fa), prow0s.push_back(s.ra);
                pframes.push_back(s.fb), prow0s.push_back(s.rb);
            }
        } else {
            ap.specs[0] = coarse_axis_pairs(rows, *ap.helix, N, -1.0);
            ap.specs[1] = coarse_axis_pairs(rows, *ap.helix, N, 1.0);
            for (int si = 0; si < 2; ++si)
                for (const AxisPairSpec& s : ap.specs[si]) {
                    pframes.push_back(s.fa), prow0s.push_back(s.ra);
                    pframes.push_back(s.fb), prow0s.push_back(s.rb);
                }
        }
        if (!pframes.empty()) session.frames(k).prefetch_rows(target->index, pframes.data(), prow0s.data(), pframes.size(), kCoarseBand);
    }
    // per scan the coarse axis column and, from its helix, the sense of the rows
    double sense_sum = 0;
    int senses = 0;
    std::string said;
    for (int k = 0; k < S; ++k) {
        ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
        const ScanAxisPlan& ap = axis_plans[static_cast<std::size_t>(k)];
        const StretchLayout* helix = ap.helix;
        const StretchLayout* rest = ap.rest;
        // a rest turn's opposite views lie on the same rows whatever the rows' sense; a helix' do not: both tried
        CoarseProfile cp[2];
        CoarseAxis axis[2];  // by the sense: -1, +1
        if (rest) {
            cp[0] = coarse_axis_profile(session, k, *rest, ap.specs[0]);
            axis[0] = axis[1] = pick_coarse_axis(cp[0], cols);
        } else if (helix) {
            cp[0] = coarse_axis_profile(session, k, *helix, ap.specs[0]);
            cp[1] = coarse_axis_profile(session, k, *helix, ap.specs[1]);
            axis[0] = pick_coarse_axis(cp[0], cols);
            axis[1] = pick_coarse_axis(cp[1], cols);
        }
        double bar = 0.2;  // the correlation an axis column is taken at
        const double motors = (cols - 1) / 2.0 + sc.across_beam;
        if (!(std::max(axis[0].score, axis[1].score) >= bar && window_width((axis[1].score > axis[0].score ? axis[1] : axis[0]).axis, cols) > 0) && std::isfinite(motors) &&
            window_width(motors, cols) > 0) {
            bar = 0.1;
            if (rest) axis[0] = axis[1] = pick_coarse_axis(cp[0], cols, motors, near_motors);
            else if (helix) axis[0] = pick_coarse_axis(cp[0], cols, motors, near_motors), axis[1] = pick_coarse_axis(cp[1], cols, motors, near_motors);
        }
        const CoarseAxis& likely = axis[1].score > axis[0].score ? axis[1] : axis[0];
        const bool in_field = likely.score >= bar && window_width(likely.axis, cols) > 0;
        double sense = 0;
        RowSense found;
        if (helix && helix->end - helix->first > 2 * N + 200) {
            const double travel = std::fabs(helix->course.rows[static_cast<std::size_t>(helix->first + N)] - helix->course.rows[static_cast<std::size_t>(helix->first)]);
            if (const int shared = turn_rows(rows, travel, turn_least(session.grid().factor))) {  // the helix a turn apart shares a patch of rows
                std::vector<ViewRequest> reqs;
                const int W = 512 <= cols - 64 ? 512 : 256;
                for (const std::int64_t p : whole(linspace(static_cast<double>(helix->first + 64), static_cast<double>(helix->end - N - 128), 3))) {
                    ViewRequest q;
                    q.scan_a = q.scan_b = k;
                    q.stretch_a = q.stretch_b = helix->index;
                    q.frame_a = p, q.frame_hint = N;
                    q.frames = 32, q.rows = shared, q.cols = W, q.row_a = -1;
                    q.col_a = q.col_b = (cols - W) / 2;
                    reqs.push_back(q);
                }
                found = row_sense(session, reqs, device);
                sense = found.sign;
            }
        }
        if (helix && sense == 0 && in_field) {  // the helix' opposite views, mirrored about the axis found
            const int W = window_width(likely.axis, cols);
            const std::vector<std::int64_t> windows = mirrored_windows(likely.axis, cols, W);
            std::vector<ViewRequest> reqs;
            if (!windows.empty() && helix->end - helix->first > N / 2 + 256)
                for (const std::int64_t p : whole(linspace(static_cast<double>(helix->first + 64), static_cast<double>(helix->end - N / 2 - 128), 3)))
                    reqs.push_back(opposite_request(*helix, k, p, N, likely.axis, W, windows[windows.size() / 2], std::min(256, rows / 4), -1, acq.fan));
            if (!reqs.empty()) {
                found = row_sense(session, reqs, device);
                sense = found.sign;
            }
        }
        if (helix && sense != 0) {
            if (found.score < 0.3) throw Error("the helix of scan " + sc.name + " registers with itself in neither sense of the rows (a turn on, or half a turn on mirrored)");
            sense_sum += sense, ++senses;
            said += fmt("%s%s %+.0f (%.2f, the other sense %.2f)", said.empty() ? "" : ", ", sc.name.c_str(), sense, found.score, found.other);
        }
        const CoarseAxis& chosen = sense > 0 ? axis[1] : sense < 0 ? axis[0] : likely;
        sc.axis_from_opposite_profiles = chosen.score >= bar && window_width(chosen.axis, cols) > 0;
        if (sc.axis_from_opposite_profiles) sc.axis = chosen.axis;
        say(log, fmt("  scan %d (%s): axis column about %.1f (profiles half a turn apart correlate %.2f%s)%s", k, sc.name.c_str(), chosen.axis, chosen.score,
                     bar < 0.2 ? fmt("; looked for within %.0f px of the motors' %.1f", near_motors, motors).c_str() : "", std::isnan(sc.axis) ? ": not taken as inside the field" : ""));
    }
    bool has_helix = false;
    for (const ScanLayout& sc : acq.scans)
        for (const StretchLayout& t : sc.stretches) has_helix = has_helix || t.helix;
    if (!senses && has_helix) throw Error("geometry calibration: no scan has a helix whose views register with each other: the sense of the rows is not known");
    if (!senses) {
        // Circular scans: two scans at one place (on the rotation stage and across the beam) and different heights
        // hold the same content at equal frames on rows the heights' difference apart, in one sense or the other.
        const auto first_height = [&](int k) { return acq.scans[static_cast<std::size_t>(k)].stretches.front().course.rows[static_cast<std::size_t>(acq.scans[static_cast<std::size_t>(k)].stretches.front().first)]; };
        std::vector<ViewRequest> reqs;
        const int W = 512 <= cols - 64 ? 512 : 256, lit = acq.lit_rows[1] - acq.lit_rows[0];
        bool heights_differ = false;
        for (int j = 0; j < S; ++j)
            for (int k = j + 1; k < S; ++k) {
                const ScanLayout& a = acq.scans[static_cast<std::size_t>(j)];
                const ScanLayout& b = acq.scans[static_cast<std::size_t>(k)];
                const double apart = std::fabs(first_height(k) - first_height(j));
                heights_differ = heights_differ || apart >= 1.0;
                const double beside = std::fabs(a.across_beam - b.across_beam), on_stage = std::hypot(a.on_stage[0] - b.on_stage[0], a.on_stage[1] - b.on_stage[1]);
                if ((std::isfinite(beside) && beside > 1.0) || (std::isfinite(on_stage) && on_stage > 1.0)) continue;
                const int shared = static_cast<int>(lit - apart);  // lit rows both hold
                if (apart < 48 || shared < 128 + 80) continue;
                const StretchLayout& sa = a.stretches.front();
                const StretchLayout& sb = b.stretches.front();
                const std::int64_t first = std::max(sa.first, sb.first) + 16, last = std::min(sa.end, sb.end) - 80;
                if (last < first) continue;
                for (const std::int64_t p : whole(linspace(static_cast<double>(first), static_cast<double>(last), 3))) {
                    ViewRequest q;
                    q.scan_a = j, q.scan_b = k;
                    q.stretch_a = sa.index, q.stretch_b = sb.index;
                    q.frame_a = p, q.frame_hint = 0;
                    q.frames = 32, q.rows = std::min(256, shared - 80), q.cols = W, q.row_a = -1;
                    q.col_a = q.col_b = (cols - W) / 2;
                    reqs.push_back(q);
                }
            }
        if (!reqs.empty()) {
            const RowSense found = row_sense(session, reqs, device);
            if (found.score < 0.3) throw Error("geometry calibration: scans at different heights register with each other in neither sense of the rows");
            sense_sum = found.sign, senses = 1;
            said = fmt("%+.0f from scans at different heights (%.2f, the other sense %.2f)", found.sign, found.score, found.other);
        } else if (heights_differ) {
            throw Error("geometry calibration: no scan has a helix, and no two scans at one place across the beam share rows at different heights: the sense of the rows is not known");
        } else {
            sense_sum = -1, senses = 1;
            said = "-1, not measured: no scan has a helix and all lie at one height, so nothing depends on it";
        }
    }
    if (std::fabs(sense_sum) != senses) throw Error("geometry calibration: the scans disagree about the sense of the rows against the axis stage: " + said);
    acq.row_sign = sense_sum > 0 ? 1.0 : -1.0;
    // the anchor, from what the motors say of each scan's place
    // (a record that does not name the stages on the rotation says nothing against the same place)
    const auto apart = [&](int j, int k) {
        const ScanLayout& a = acq.scans[static_cast<std::size_t>(j)];
        const ScanLayout& b = acq.scans[static_cast<std::size_t>(k)];
        const double d = std::hypot(a.on_stage[0] - b.on_stage[0], a.on_stage[1] - b.on_stage[1]);
        return std::isnan(d) ? 0.0 : d;
    };
    {
        bool mosaic = false;
        double middle[2] = {0, 0};
        int known = 0;
        for (int k = 0; k < S; ++k) {
            mosaic = mosaic || apart(0, k) > 1.0;
            const ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
            if (!std::isnan(sc.on_stage[0]) && !std::isnan(sc.on_stage[1])) middle[0] += sc.on_stage[0], middle[1] += sc.on_stage[1], ++known;
        }
        acq.anchor = -1;
        double nearest = 0;
        for (int k = 0; k < S; ++k) {
            const ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
            if (!axis_in_field(sc, cols)) continue;
            const double away = mosaic && known ? std::hypot(sc.on_stage[0] - middle[0] / known, sc.on_stage[1] - middle[1] / known) : 0.0;
            if (acq.anchor < 0 || away < nearest) acq.anchor = k, nearest = away;  // of scans at one place: the first
        }
        for (int k = 0; k < S && acq.anchor < 0; ++k) {
            ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
            const double motors = (cols - 1) / 2.0 + sc.across_beam;
            if (!std::isfinite(motors) || window_width(motors, cols) <= 0) continue;
            sc.axis = motors, acq.anchor = k;
            say(log, fmt("  WARNING: scan %d (%s): no scan's axis column is found from its frames; taken where the record's motors put it, %.1f (%d columns from the detector's edge)",
                         k, sc.name.c_str(), motors, static_cast<int>(std::min(motors, cols - 1 - motors))));
        }
        if (acq.anchor < 0) throw Error("geometry calibration: no scan has its rotation axis inside the detector's field");
        for (int k = 0; k < S; ++k) acq.scans[static_cast<std::size_t>(k)].moved_on_stage = apart(acq.anchor, k) > 1.0;
    }
    // A scan whose axis is not in its field: from where its content lies against a scan at the same place whose
    // axis is known, the one nearest across the beam by the motors (of several scans moved sideways one after the
    // other, each holds content of its neighbour alone). The scans nearest the anchor across the beam first.
    std::vector<int> outward;
    for (int k = 0; k < S; ++k)
        if (std::isnan(acq.scans[static_cast<std::size_t>(k)].axis)) outward.push_back(k);
    const auto across = [&](int j, int k) {
        const double d = std::fabs(acq.scans[static_cast<std::size_t>(j)].across_beam - acq.scans[static_cast<std::size_t>(k)].across_beam);
        return std::isnan(d) ? 0.0 : d;
    };
    std::stable_sort(outward.begin(), outward.end(), [&](int a, int b) { return across(acq.anchor, a) < across(acq.anchor, b); });
    for (const int k : outward) {
        ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
        // (of scans at several heights, one at this scan's own: profiles at equal frames hold the same content there)
        const auto other_height = [&](int j) {
            const StretchLayout& a = acq.scans[static_cast<std::size_t>(j)].stretches.front();
            const StretchLayout& b = sc.stretches.front();
            return std::fabs(a.course.rows[static_cast<std::size_t>(a.first)] - b.course.rows[static_cast<std::size_t>(b.first)]) > rows / 4.0;
        };
        int ref = -1;
        for (int j = 0; j < S; ++j)
            if (j != k && !std::isnan(acq.scans[static_cast<std::size_t>(j)].axis) && apart(j, k) <= 1.0 &&
                (ref < 0 || std::make_pair(other_height(j), across(j, k)) < std::make_pair(other_height(ref), across(ref, k))))
                ref = j;
        if (ref < 0) {
            say(log, fmt("  scan %d (%s): no scan whose axis column is known shares its place on the rotation stage: its axis column is not known", k, sc.name.c_str()));
            continue;
        }
        const ScanLayout& other = acq.scans[static_cast<std::size_t>(ref)];
        const double motors = sc.across_beam - other.across_beam;
        // the frames at rest, else those of the helix where they find the move outright: a turn at rest can lie
        // where the sample shows little (PHerc0841, PHerc0846B: 0.10 to 0.14 at rest; the helix 0.60 and 0.27). A
        // helix that finds nothing either is not looked at near the motors: PHerc0800's (0.14 at 53 px from the
        // motors, 3 px off the published axis) put TA_B where no pair registered; the rest turn's peaks near the
        // motors are kept to that, as before.
        const CoarseProfile move_cp = coarse_move_profile(session, acq, ref, k, false);
        CoarseMove found = pick_coarse_move(move_cp, cols);
        if (found.score < 0.2)
            if (const CoarseMove there = pick_coarse_move(coarse_move_profile(session, acq, ref, k, true), cols); there.score >= 0.2) found = there;
        double bar = 0.2;
        if (found.score < bar && std::isfinite(motors)) bar = 0.1, found = pick_coarse_move(move_cp, cols, motors, near_motors);
        if (found.score < bar && std::isfinite(motors)) {
            sc.axis = other.axis + motors;
            say(log, fmt("  WARNING: scan %d (%s): its content was not found in scan %d (profiles at equal frames correlate %.2f); placed by the motors, %+.1f px from scan %d: axis column about %.1f",
                         k, sc.name.c_str(), ref, found.score, motors, ref, sc.axis));
            continue;
        }
        if (found.score < bar) {
            say(log, fmt("  scan %d (%s): its content was not found in scan %d (profiles at equal frames correlate %.2f): its axis column is not known", k, sc.name.c_str(), ref, found.score));
            continue;
        }
        sc.axis = other.axis + found.move;
        say(log, fmt("  scan %d (%s): its content lies %+d columns from scan %d's (profiles at equal frames correlate %.2f%s; the stage across the beam moved %+.1f px by its motor): axis column about %.1f",
                     k, sc.name.c_str(), found.move, ref, found.score, bar < 0.2 ? ", looked for near the motors'" : "", motors, sc.axis));
    }
    acq.width = 512;
    for (ScanLayout& sc : acq.scans) {
        if (axis_in_field(sc, cols)) acq.width = std::min(acq.width, window_width(sc.axis, cols));
        const StretchLayout* ref = &sc.stretches.front();
        for (StretchLayout& st : sc.stretches) {
            for (double& v : st.course.rows) v *= acq.row_sign;
            if (st.helix) ref = &st;
        }
        sc.mid_height = ref->course.rows[static_cast<std::size_t>((ref->first + ref->end) / 2)];
    }
    say(log, fmt("  %d x %d px, %d frames per turn; row sense %+.0f: %s; windows of %d columns; anchor: scan %d (%s)", rows, cols, N, acq.row_sign, said.c_str(), acq.width, acq.anchor,
                 acq.scans[static_cast<std::size_t>(acq.anchor)].name.c_str()));
    return acq;
}

std::string acquisition_json(const Acquisition& acq) {
    Json scans = Json::list();
    for (const ScanLayout& sc : acq.scans) {
        Json stretches = Json::list();
        for (const StretchLayout& st : sc.stretches) {
            Json d = Json::dict();
            d.set("name", Json::of(st.name)).set("index", count(st.index)).set("helix", Json::of_bool(st.helix)).set("frames", count(static_cast<long long>(st.course.rows.size())));
            d.set("first", count(st.first)).set("end", count(st.end)).set("offset", count(st.offset)).set("blocked_frames", count(static_cast<long long>(st.blocked.frames.size())));
            stretches.add(d);
        }
        Json d = Json::dict();
        d.set("name", Json::of(sc.name)).set("mid_height", num(sc.mid_height)).set("coarse_axis", num(sc.axis)).set("axis_in_field", Json::of_bool(axis_in_field(sc, acq.cols)));
        d.set("on_stage_px", Json::list().add(num(sc.on_stage[0])).add(num(sc.on_stage[1]))).set("across_beam_px", num(sc.across_beam)).set("moved_on_stage", Json::of_bool(sc.moved_on_stage));
        scans.add(d.set("stretches", stretches));
    }
    Json out = Json::dict();
    out.set("rows", count(acq.rows)).set("cols", count(acq.cols)).set("frames_per_turn", count(acq.per_turn)).set("pixel_um", num(acq.pixel_um)).set("row_sign", num(acq.row_sign));
    out.set("row_time", num(acq.row_time)).set("rows_from_middle", Json::of_bool(acq.rows_from_middle)).set("frame_period_s", num(acq.period_s)).set("fan", num(acq.fan)).set("per_depth", num(acq.per_depth)).set("window_columns", count(acq.width));
    if (acq.lit_rows[1] > acq.lit_rows[0]) out.set("lit_rows", Json::list().add(count(acq.lit_rows[0])).add(count(acq.lit_rows[1])));
    out.set("anchor", count(acq.anchor)).set("scans", scans);
    return out.text();
}

std::vector<Planned> plan(const Acquisition& acq, const PlanCounts& n) {
    const int R = acq.rows, C = acq.cols, N = acq.per_turn, W = acq.width;
    const int nrows = std::min(256, R / 4);
    if (n.angles_per_turn < 1 || n.max_positions < 2) throw Error("geometry calibration: a plan needs an angle per turn and two positions");
    std::vector<Planned> out;
    const auto add_between = [&](const char* kind, int scan_a, int a, int scan_b, int b, const ViewRequest& q, bool from_block) {
        Planned p;
        p.kind = kind, p.scan_a = scan_a, p.scan_b = scan_b, p.a = a, p.b = b, p.from_block = from_block;
        p.request = q;
        p.request.label = kind;
        out.push_back(p);
    };
    const auto add = [&](const char* kind, int scan, int a, int b, const ViewRequest& q, bool from_block = false) { add_between(kind, scan, a, scan, b, q, from_block); };
    const auto around = [&](std::int64_t p_lo, std::int64_t p_hi, int most) { return around_the_turn(p_lo, p_hi, N, n.angles_per_turn, most, true); };
    // First rows of A's block for which it and B's, Nr rows higher and with its margins, lie on the detector: as
    // many bands as fit side by side, up to five.
    // (inside the rows the beam lights, where it lights a part of the detector: L0, L1)
    const int L0 = acq.lit_rows[1] > acq.lit_rows[0] ? acq.lit_rows[0] : 0, L1 = acq.lit_rows[1] > acq.lit_rows[0] ? acq.lit_rows[1] : R;
    const auto bands = [&](int Nr, int nr) { return bands_of(Nr, nr, L0, L1, std::max(1, n.bands)); };
    const std::vector<std::int64_t> across = whole(linspace(13, C - W - 13, std::clamp((C - 26) / W, 1, std::max(1, n.windows))));
    const auto same_columns = [&](const StretchLayout& a, const StretchLayout& b, int scan, std::int64_t frame, std::int64_t hint, std::int64_t col, int rows_, int row_a) {
        return block_request(scan, a.index, scan, b.index, frame, hint, rows_, W, row_a, static_cast<int>(col), static_cast<int>(col), n.block_frames);
    };
    for (int k = 0; k < static_cast<int>(acq.scans.size()); ++k) {
        const ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
        const int helix = helix_of(sc);
        // opposite views
        if (axis_in_field(sc, C)) {
            const std::vector<std::int64_t> windows = mirrored_windows(sc.axis, C, W, std::min(3, std::max(1, n.windows)));
            if (windows.empty()) throw Error("the rotation axis of scan " + sc.name + " is too close to the detector's edge for opposite views");
            for (int a = 0; a < static_cast<int>(sc.stretches.size()); ++a) {
                const StretchLayout& st = sc.stretches[static_cast<std::size_t>(a)];
                const std::int64_t p_lo = st.first + 16, p_hi = st.end - N / 2 - 80;
                if (p_hi < p_lo) continue;
                for (const std::int64_t p : around(p_lo, p_hi, n.max_positions)) {
                    const int Nr = static_cast<int>(std::lround(st.course.rows[static_cast<std::size_t>(p + 16 + N / 2)] - st.course.rows[static_cast<std::size_t>(p + 16)]));
                    for (const std::int64_t row_a : bands(Nr, nrows))
                        for (const std::int64_t ca : windows) add("opposite", k, a, a, opposite_request(st, k, p, N, sc.axis, W, ca, nrows, static_cast<int>(row_a), acq.fan, n.block_frames), st.helix);
                }
            }
        }
        if (helix < 0) continue;
        const StretchLayout& hx = sc.stretches[static_cast<std::size_t>(helix)];
        // the helix a turn apart, where a turn's travel leaves a patch of rows in common
        if (hx.end - hx.first > N + 200) {
            const double travel = std::fabs(hx.course.rows[static_cast<std::size_t>(hx.first + N)] - hx.course.rows[static_cast<std::size_t>(hx.first)]);
            if (const int shared = turn_rows(R, travel, n.turn_least))
                for (const std::int64_t p : whole(linspace(static_cast<double>(hx.first + 16), static_cast<double>(hx.end - N - 100), n.n_turn)))
                    for (const std::int64_t ca : across) add("turn", k, helix, helix, same_columns(hx, hx, k, p, N, ca, shared, -1));
        }
        // each rest turn against the helix at equal angle, in the turn of the helix nearest the rest turn's height
        for (int a = 0; a < static_cast<int>(sc.stretches.size()); ++a) {
            const StretchLayout& rt = sc.stretches[static_cast<std::size_t>(a)];
            if (rt.helix || hx.end - hx.first < rt.end - rt.first) continue;
            const double Hr = rt.course.rows[static_cast<std::size_t>(rt.first)];
            std::int64_t nearest = hx.first;
            for (std::int64_t j = hx.first; j < hx.end; ++j)
                if (std::fabs(hx.course.rows[static_cast<std::size_t>(j)] - Hr) < std::fabs(hx.course.rows[static_cast<std::size_t>(nearest)] - Hr)) nearest = j;
            const std::int64_t hint = std::clamp(nearest - rt.first, hx.first - rt.first, hx.end - rt.end);
            for (const std::int64_t p : whole(linspace(static_cast<double>(rt.first + 16), static_cast<double>(rt.end - 50), n.n_rest))) {
                const int Nr = static_cast<int>(std::lround(hx.course.rows[static_cast<std::size_t>(p + 16 + hint)] - rt.course.rows[static_cast<std::size_t>(p + 16)]));
                if (std::abs(Nr) < 48 || std::abs(Nr) > R - 128 - 60) continue;  // too near (a pattern fixed to the detector would register) or off the detector
                const int nr = std::abs(Nr) <= R - nrows - 84 ? nrows : 128;
                for (const std::int64_t row_a : bands(Nr, nr))
                    for (const std::int64_t ca : across) add("resthelix", k, a, helix, same_columns(rt, hx, k, p, hint, ca, nr, static_cast<int>(row_a)));
            }
        }
    }
    // one scan against another with the same place on the rotation stage: the stretches of the same name at equal
    // angle, across the columns both hold
    for (int j = 0; j < static_cast<int>(acq.scans.size()); ++j)
        for (int k = j + 1; k < static_cast<int>(acq.scans.size()); ++k) {
            const ScanLayout& A = acq.scans[static_cast<std::size_t>(j)];
            const ScanLayout& B = acq.scans[static_cast<std::size_t>(k)];
            if (std::isnan(A.axis) || std::isnan(B.axis) || A.moved_on_stage || B.moved_on_stage) continue;
            const int move = static_cast<int>(std::lround(B.axis - A.axis));  // B holds A's content this many columns higher
            const int lo = std::max(0, -move) + 13, hi = std::min(C - W, C - W - move) - 13;
            if (hi < lo) continue;
            const std::vector<std::int64_t> windows = whole(linspace(lo, hi, std::clamp((hi - lo + 2 * W - 1) / W, 1, std::max(1, n.pair_windows))));
            for (int a = 0; a < static_cast<int>(A.stretches.size()); ++a)
                for (int b = 0; b < static_cast<int>(B.stretches.size()); ++b) {
                    const StretchLayout& sa = A.stretches[static_cast<std::size_t>(a)];
                    const StretchLayout& sb = B.stretches[static_cast<std::size_t>(b)];
                    if (sa.name != sb.name) continue;
                    const std::int64_t p_lo = std::max(sa.first, sb.first) + 16, p_hi = std::min(sa.end, sb.end) - 80;
                    if (p_hi < p_lo) continue;
                    const std::vector<std::int64_t> positions =
                        sa.helix ? around(p_lo, p_hi, n.pair_positions) : whole(linspace(static_cast<double>(p_lo), static_cast<double>(p_hi), n.n_pair_rest));
                    for (const std::int64_t p : positions) {
                        const int Nr = static_cast<int>(std::lround(sb.course.rows[static_cast<std::size_t>(p + 16)] - sa.course.rows[static_cast<std::size_t>(p + 16)]));
                        if (std::abs(move) < 48 && std::abs(Nr) < 48) continue;  // a pattern fixed to the detector would register
                        // where the two share too few lit rows for blocks of nrows: blocks of 128 rows at both ends of
                        // the rows they share
                        int nr = nrows;
                        std::vector<std::int64_t> rows_a = bands(Nr, nr);
                        if (rows_a.empty() && nr > 128) nr = 128, rows_a = end_bands_of(Nr, nr, L0, L1);
                        for (const std::int64_t row_a : rows_a)
                            for (const std::int64_t ca : windows)
                                add_between("pair", j, a, k, b,
                                            block_request(j, sa.index, k, sb.index, p, 0, nr, W, static_cast<int>(row_a), static_cast<int>(ca), static_cast<int>(ca) + move, n.block_frames),
                                            true);
                    }
                }
        }
    return out;
}

std::vector<Planned> plan_tiles(const Acquisition& acq, const Parameters& places, const std::vector<std::array<int, 2>>& pairs, const PlanCounts& n) {
    const int R = acq.rows, C = acq.cols, N = acq.per_turn, W = acq.width, S = static_cast<int>(acq.scans.size());
    const int nrows = std::min(256, R / 4);
    if (places.scans.size() != acq.scans.size()) throw Error("geometry calibration: the places and the acquisition differ in their scans");
    if (n.tile_positions < 2 || n.tile_angles < 1 || n.tile_bands < 1 || n.tile_windows < 1) throw Error("geometry calibration: a plan of tiles needs two positions, an angle per turn, a band and a window");
    std::vector<Planned> out;
    for (const auto& pair : pairs) {
        const int j = pair[0], k = pair[1];
        if (j < 0 || k < 0 || j >= S || k >= S || j == k) throw Error("geometry calibration: a pair of tiles names two of the acquisition's scans");
        const ScanLayout& A = acq.scans[static_cast<std::size_t>(j)];
        const ScanLayout& B = acq.scans[static_cast<std::size_t>(k)];
        const ScanParameters& pa = places.scans[static_cast<std::size_t>(j)];
        const ScanParameters& pb = places.scans[static_cast<std::size_t>(k)];
        const int ha = helix_of(A), hb = helix_of(B);
        if (ha < 0 || hb < 0) continue;
        const StretchLayout& sa = A.stretches[static_cast<std::size_t>(ha)];
        const StretchLayout& sb = B.stretches[static_cast<std::size_t>(hb)];
        // where B holds A's content: d_k - d_j as a length and a direction, the heights' difference beyond the record's
        const double d0 = pb.d[0] - pa.d[0], d1 = pb.d[1] - pa.d[1], apart = std::hypot(d0, d1);
        const double phase_deg = std::atan2(d1, d0) * (180.0 / kPi);
        // the rows by which B holds, in its frame q, what A holds in its frame p: the model's, without what a turn does
        const auto higher = [&](std::int64_t q, std::size_t p) {
            return pb.height + (1.0 + pb.axial_scale) * sb.course.rows[q] - pa.height - (1.0 + pa.axial_scale) * sa.course.rows[p];
        };
        const int half_block = n.block_frames / 2;
        // the offset's course over a block's frames (32 and the registration's margins), which the cut must hold
        const double step_deg = std::copysign(360.0 / N, sa.course.angle_deg[sa.end - 1] - sa.course.angle_deg[sa.first]);
        if (step_deg * (sb.course.angle_deg[sb.end - 1] - sb.course.angle_deg[sb.first]) < 0)
            throw Error("geometry calibration: blocks with opposite rotation directions are unsupported");
        const double step = std::fabs(step_deg) * (kPi / 180.0);
        const int edge = 13 + static_cast<int>(std::ceil(apart * step * 30.0));
        // Try equivalent turns of B and prefer the one with the most axial overlap.
        const auto matching_block = [&](std::int64_t p, double offset) -> std::int64_t {
            const auto& angles = sb.course.angle_deg;
            const auto lo = sb.first + 16 + half_block, hi = sb.end - 80 + half_block;  // midpoint and margins of a usable block
            if (lo > hi) return -1;
            const double phase = sa.course.angle_deg[p + half_block] + offset;
            const double tolerance = 0.5 * std::fabs(step_deg) + 1e-7;
            const auto first = static_cast<long>(std::ceil((std::min(angles[lo], angles[hi]) - tolerance - phase) / 360.0));
            const auto last = static_cast<long>(std::floor((std::max(angles[lo], angles[hi]) + tolerance - phase) / 360.0));
            std::int64_t best = -1;
            double distance = std::numeric_limits<double>::infinity();
            for (long turn = first; turn <= last; ++turn) {
                const double target = phase + 360.0 * turn;
                const auto q = nearest_frame(angles, lo, hi, target);
                if (std::fabs(angles[q] - target) > tolerance) continue;
                const double dz = std::fabs(higher(q, p + half_block));
                if (dz < distance || (dz == distance && std::abs(q - half_block - p) < std::abs(best - p)))
                    best = q - half_block, distance = dz;
            }
            return best;
        };
        const std::int64_t p_lo = sa.first + 16, p_hi = sa.end - 80;
        if (p_hi < p_lo) continue;
        // positions evenly around the turn, as the opposite views' (the angles in turn along the helix)
        const std::vector<std::int64_t> positions = around_the_turn(p_lo, p_hi, N, n.tile_angles, n.tile_positions, false);
        const auto bands = [&](int Nr) { return bands_of(Nr, nrows, 0, R, n.tile_bands); };
        const auto windows = [&](int lo, int hi) {
            if (hi < lo) return std::vector<std::int64_t>();
            const int count = std::clamp((hi - lo + 2 * W - 1) / W, 1, n.tile_windows);
            if (count == 1) return std::vector<std::int64_t>{(lo + hi) / 2};
            return whole(linspace(lo, hi, count));
        };
        for (const std::int64_t p : positions) {
            const std::size_t mid = static_cast<std::size_t>(p + half_block);
            const double th = sa.course.angle_deg[mid] * (kPi / 180.0);
            const double sway = d0 * std::cos(th) + d1 * std::sin(th);  // (d_k - d_j) . n(th)
            // at equal angle
            const std::int64_t q_same = matching_block(p, 0);
            if (q_same - 16 >= sb.first && q_same + 80 <= sb.end) {
                const int move = static_cast<int>(std::lround(pb.axis - pa.axis + sway));
                const int Nr = static_cast<int>(std::lround(higher(q_same + half_block, mid)));
                if (std::abs(move) >= 48 || std::abs(Nr) >= 48)  // (else a pattern fixed to the detector would register)
                    for (const std::int64_t row_a : bands(Nr))
                        for (const std::int64_t ca : windows(std::max(0, -move) + edge, std::min(C - W, C - W - move) - edge)) {
                            Planned t;
                            t.kind = "tiles", t.scan_a = j, t.scan_b = k, t.a = ha, t.b = hb, t.from_block = true;
                            t.request = block_request(j, sa.index, k, sb.index, p, q_same - p, nrows, W, static_cast<int>(row_a), static_cast<int>(ca),
                                                      static_cast<int>(ca) + static_cast<int>(std::lround(pb.axis - pa.axis)), n.block_frames);
                            ViewRequest& q = t.request;
                            q.label = t.kind;
                            q.sway_px = apart, q.sway_phase_deg = phase_deg;
                            q.sway_row_deg = acq.row_time * step_deg, q.sway_rows_from_middle = acq.rows_from_middle;
                            out.push_back(t);
                        }
            }
            // half a turn on, mirrored: B's columns (before the reversal) are sum - A's, sum = axis_j + axis_k - (d_k - d_j) . n(th_a)
            const std::int64_t q_opp = matching_block(p, 180);
            if (q_opp - 16 >= sb.first && q_opp + 80 <= sb.end) {
                const int sum = static_cast<int>(std::lround(pa.axis + pb.axis - sway));
                const int Nr = static_cast<int>(std::lround(higher(q_opp + half_block, mid)));
                for (const std::int64_t row_a : bands(Nr))
                    for (const std::int64_t ca : windows(std::max(0, sum - (W - 1) - (C - W)) + edge, std::min(C - W, sum - (W - 1)) - edge)) {
                        Planned t;
                        t.kind = "tiles_opposite", t.scan_a = j, t.scan_b = k, t.a = ha, t.b = hb, t.from_block = true;
                        // (the sway is of B's own angle, half a turn on: there it is +(d_k - d_j) . n, the same statement)
                        t.request = block_request(j, sa.index, k, sb.index, p, q_opp - p, nrows, W, static_cast<int>(row_a), static_cast<int>(ca),
                                                  static_cast<int>(std::lround(pa.axis + pb.axis)) - (W - 1) - static_cast<int>(ca), n.block_frames);
                        ViewRequest& q = t.request;
                        q.label = t.kind;
                        q.angle_offset_deg = 180.0, q.mirror = true;
                        q.sway_px = apart, q.sway_phase_deg = phase_deg;
                        q.sway_row_deg = acq.row_time * step_deg, q.sway_rows_from_middle = acq.rows_from_middle;
                        q.frame_shear = opposite_frame_shear(acq.fan, sb);
                        out.push_back(t);
                    }
            }
        }
    }
    return out;
}

std::vector<Comparison> measure(Session& session, const Acquisition& acq, const std::vector<Planned>& planned, Device device, int patch, std::vector<int>* kept, const Log* progress) {
    session.set_detector_map(DetectorMap{});  // the frames as stored: the map is the model's
    // the blocks in the order of their frames (neighbours read the same part of the files), those whose patches
    // start from the block apart
    std::vector<std::size_t> order(planned.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
        const Planned& a = planned[x];
        const Planned& b = planned[y];
        if (a.from_block != b.from_block) return a.from_block < b.from_block;
        if (a.scan_a != b.scan_a) return a.scan_a < b.scan_a;
        if (a.a != b.a) return a.a < b.a;
        return a.request.frame_a < b.request.frame_a;
    });
    std::vector<Comparison> out;
    if (kept) kept->clear();
    const auto stretch = [&](int scan, int a) -> const StretchLayout& { return acq.scans.at(static_cast<std::size_t>(scan)).stretches.at(static_cast<std::size_t>(a)); };
    // a line about once a minute (progress given): how far the blocks are, and what the reading has cost
    const auto started = std::chrono::steady_clock::now();
    auto last_said = started;
    const RemoteCounts read_before = remote_counts();
    const auto tell = [&](std::size_t done) {
        if (!progress || !*progress) return;
        const auto now = std::chrono::steady_clock::now();
        if (done < order.size() && now - last_said < std::chrono::seconds(60)) return;
        last_said = now;
        const RemoteCounts c = remote_counts();
        std::string read;
        if (c.requests > read_before.requests)
            read = fmt(", %.1f GB read in %llu requests", static_cast<double>(c.bytes - read_before.bytes) * 1e-9, static_cast<unsigned long long>(c.requests - read_before.requests));
        (*progress)(fmt("    ... %zu of %zu blocks measured, %zu patches accepted%s, %.0f s", done, order.size(), out.size(), read.c_str(),
                        std::chrono::duration<double>(now - started).count()));
    };
    for (std::size_t i0 = 0; i0 < order.size();) {
        std::size_t i1 = i0;
        while (i1 < order.size() && i1 - i0 < 400 && planned[order[i1]].from_block == planned[order[i0]].from_block) ++i1;
        std::vector<ViewRequest> reqs;
        for (std::size_t i = i0; i < i1; ++i) reqs.push_back(planned[order[i]].request);
        std::vector<std::pair<std::size_t, PatchMeasurement>> results;
        if (patch) {
            for (const PatchMeasurement& r : session.measure_patches(reqs, patch, patch, acq.row_sign, device, planned[order[i0]].from_block))
                if (r.i >= 0) results.emplace_back(order[i0 + static_cast<std::size_t>(r.request)], r);
        } else {
            const std::vector<ViewMeasurement> got = session.measure(reqs, acq.row_sign, device);
            for (std::size_t i = 0; i < got.size(); ++i) {
                PatchMeasurement r;
                r.m = got[i];
                results.emplace_back(order[i0 + i], r);
            }
        }
        for (const auto& [index, r] : results) {
            const Planned& p = planned[index];
            const ViewMeasurement& m = r.m;
            if (!(m.planned && m.ok && m.correlation > 0.3)) continue;
            if (stretch(p.scan_a, p.a).blocked.holds(static_cast<double>(m.frame_a), m.row_a - 8, m.row_a + m.rows + 8)) continue;
            if (stretch(p.scan_b, p.b).blocked.holds(static_cast<double>(m.frame_b), m.row_a + m.row_offset - 8, m.row_a + m.row_offset + m.rows + 8)) continue;
            Comparison c = comparison_of(acq, p.kind, p.scan_a, p.a, p.scan_b, p.b, p.request, m);
            std::copy(r.curvature, r.curvature + 6, c.curvature);
            out.push_back(c);
            if (kept) kept->push_back(static_cast<int>(index));
        }
        i0 = i1;
        if (i0 < order.size()) tell(i0);
    }
    return out;
}

// ---------------------------------------------------------------- the step

void to_stored_pixels(Acquisition& acq, GeometrySolution& solution, GeometryReport& told, int rows, int cols, int f, double origin) {
    if (f < 1) throw Error("geometry: a calibration is at 1 / f of the stored frames, f at least 1");
    if (solution.parameters.scans.size() != acq.scans.size() || told.scans.size() != acq.scans.size()) throw Error("geometry: the solution, the report and the acquisition differ in their scans");
    const double F = f;
    // the stored rows from the middle row read to the stored middle row: (f - 1) / 2 at a reduced resolution
    const double to_middle = (rows - 1) / 2.0 - (F * (acq.rows - 1) / 2.0 + origin);
    acq.rows = rows, acq.cols = cols;
    // Half-open row indices bound groups of f stored rows. The last group of a pyramid level can be partial.
    for (int& boundary : acq.lit_rows) boundary = static_cast<int>(std::clamp(F * boundary, 0.0, static_cast<double>(rows)));
    acq.pixel_um /= F, acq.row_time /= F, acq.fan /= F, acq.per_depth /= F, acq.width *= f;
    for (ScanLayout& sc : acq.scans) {
        sc.mid_height *= F, sc.axis = sc.axis * F + origin, sc.on_stage[0] *= F, sc.on_stage[1] *= F, sc.across_beam *= F;
        for (StretchLayout& st : sc.stretches) {
            for (double& v : st.course.rows) v *= F;
            st.blocked = Blocked{};  // (its rows were the reduced frames')
        }
    }
    Parameters& p = solution.parameters;
    for (double& v : p.stage.height_once) v *= F;
    for (double& v : p.stage.axis_twice) v *= F;
    p.map.c0 = p.map.c0 * F + origin, p.map.cs *= F, p.map.v0 = p.map.v0 * F + origin, p.map.vs *= F;
    {
        GeometrySolution::RadialMap& r = solution.radial_map;
        r.cubic *= F, r.k /= F * F;
    }
    p.about_height *= F;
    p.row_time /= F;
    for (double& v : p.map.eu) v *= F;
    for (double& v : p.map.ev) v *= F;
    for (ScanParameters& q : p.scans) {
        q.axis = q.axis * F + origin + p.roll * to_middle;
        q.d[0] *= F, q.d[1] *= F, q.height *= F, q.height_once[0] *= F, q.height_once[1] *= F;
        for (double& v : q.stretch_height) v *= F;
    }
    for (std::array<double, 3>& r : solution.residual) r[1] *= F, r[2] *= F;
    for (std::array<double, 3>& r : solution.lens_residual) r[0] *= F, r[1] *= F, r[2] *= F;
    for (GeometrySolution::Left& l : solution.left)
        for (int j = l.kind == "lens" ? 0 : 1; j < 3; ++j) l.rms[j] *= F, l.median[j] *= F;  // (a comparison's first is its frames)
    for (ScanReport& r : told.scans) {
        for (int j = 1; j < 3; ++j) r.mean[j] *= F, r.left[j] *= F, r.once[j][0] *= F, r.once[j][1] *= F, r.twice[j][0] *= F, r.twice[j][1] *= F;
        r.turn_row_time /= F;
        r.row_time /= F, r.rows_apart *= F, r.departure *= F, r.departure_between_views *= F, r.from_anchor *= F;
    }
    for (PairReport& r : told.pairs) {
        for (int j = 1; j < 3; ++j) r.mean[j] *= F, r.left[j] *= F, r.rms[j] *= F, r.median[j] *= F, r.once[j][0] *= F, r.once[j][1] *= F;
        r.row_time /= F, r.row_time_error /= F, r.timing_rows_spread *= F;
    }
    told.row_time_between_scans.row_time /= F, told.row_time_between_scans.error /= F;
    told.axis.range *= F, told.axis.sd *= F, told.axis.mean = told.axis.mean * F + origin + p.roll * to_middle;
}

void save_text(const std::string& text, const std::string& path) { io::write_text_atomic(path, text); }

namespace {

// In a joint fit, a map term indistinguishable from motion stays at its starting value.
void fit_polynomial_map(const Acquisition& acq, int order, Parameters& start, GeometryOptions& how) {
    start.map = geometry::empty_map(acq.rows, acq.cols, order);
    how.freed.push_back("map");
    how.undetermined_map = 0.95;
}

// What the tiles' stage of the step found (calibrate_geometry, a mosaic).
struct TilesFound {
    GeometrySolution solution;
    int orientation = 0;              // of the motors' plane in the model's (places_from_motors)
    std::vector<std::size_t> scores;  // accepted patches of the trial of each orientation
    std::size_t edges = 0, blocks = 0;
};

// A mosaic's tiles placed against each other, after each tile's own views (`own`, measured; `all` receives them
// and the tiles' comparisons with each other). The places start at the record's motors' (places_from_motors),
// which are good to tens of pixels: the tiles' comparisons are planned from them, each block registered whole
// before its patches. In turn:
//   the orientation  of the motors' plane: a few blocks of the anchor's neighbours planned under each of the eight,
//                    the one whose blocks register
//   the comparisons  every pair of neighbouring tiles, at equal angle and half a turn apart (plan_tiles)
//   the solves       solve_tiles
TilesFound place_tiles(Session& session, const Acquisition& acq, const std::vector<Comparison>& own, std::vector<Comparison>& all, const Options& options, int patch, const Log& log) {
    const std::size_t n = acq.scans.size(), anchor = static_cast<std::size_t>(acq.anchor);
    TilesFound found;
    // each tile's own parameters, coarsely: its own views alone
    Parameters start = empty_parameters(acq);
    for (std::size_t k = 0; k < n; ++k)
        if (!std::isnan(acq.scans[k].axis)) start.scans[k].axis = acq.scans[k].axis;
    start.about_height = (acq.rows - 1) / 2.0 - acq.scans[anchor].mid_height;
    const GeometrySolution first = solve_geometry(acq, own, start, GeometryOptions{});
    const auto placed = [&](int o) { return places_from_motors(acq, first.parameters, o); };
    const std::vector<std::array<int, 2>> edges = neighbours(acq).edges;
    if (edges.empty()) throw Error("geometry calibration: no two tiles of the mosaic reconstruct a part of the sample in common");
    found.edges = edges.size();
    // the orientation: the anchor's edges (else the first few), a few positions each
    std::vector<std::array<int, 2>> trial;
    for (const auto& e : edges)
        if (e[0] == acq.anchor || e[1] == acq.anchor) trial.push_back(e);
    if (trial.empty()) trial.assign(edges.begin(), edges.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(edges.size(), 6)));
    PlanCounts few = options.fast ? PlanCounts::fast() : PlanCounts{};
    few.tile_positions = options.fast ? 6 : 8, few.tile_bands = 1, few.tile_windows = 1;
    static const char* const kNamed[kMotorOrientations] = {"(v, -u)", "(v, u)", "(-v, u)", "(-v, -u)", "(u, v)", "(u, -v)", "(-u, v)", "(-u, -v)"};
    bool fast_accepted = false;
    // the patches each edge of the trial accepts with the tiles placed under orientation o
    std::vector<std::vector<std::size_t>> accepted(kMotorOrientations, std::vector<std::size_t>(trial.size(), 0));
    const auto try_orientation = [&](int o) {
        const std::vector<Planned> plan = plan_tiles(acq, placed(o), trial, few);
        std::vector<int> kept;
        measure(session, acq, plan, options.device, patch, &kept);
        std::vector<std::size_t>& per = accepted[static_cast<std::size_t>(o)];
        for (int i : kept) {
            const Planned& b = plan[static_cast<std::size_t>(i)];
            for (std::size_t e = 0; e < trial.size(); ++e)
                if ((trial[e][0] == b.scan_a && trial[e][1] == b.scan_b) || (trial[e][0] == b.scan_b && trial[e][1] == b.scan_a)) {
                    ++per[e];
                    break;
                }
        }
        return kept.size();
    };
    if (options.fast) {
        found.scores.assign(kMotorOrientations, 0);
        found.scores[0] = try_orientation(0);
        if (found.scores[0] >= 32) {
            found.orientation = 0;
            fast_accepted = true;
            say(log, fmt("  the motors' plane in the model's (fast): orientation 0 (%s) accepted with %zu patches; skipping remaining orientations", kNamed[0], found.scores[0]));
        }
    }
    if (!fast_accepted) {
        std::string said;
        if (options.fast) {
            said = fmt("%zu", found.scores[0]);
            for (int o = 1; o < kMotorOrientations; ++o) {
                found.scores[static_cast<std::size_t>(o)] = try_orientation(o);
                said += fmt(", %zu", found.scores[static_cast<std::size_t>(o)]);
            }
        } else {
            for (int o = 0; o < kMotorOrientations; ++o) {
                found.scores.push_back(try_orientation(o));
                said += fmt("%s%zu", o ? ", " : "", found.scores.back());
            }
        }
        const MotorOrientation chosen = choose_motor_orientation(acq, first.parameters, trial, accepted);
        found.orientation = chosen.orientation;
        const std::string versus = chosen.against < 0 ? std::string("no other places a tile elsewhere")
                                                      : fmt("against %s, on the pairs the two place apart %zu to %zu", kNamed[chosen.against], chosen.apart, chosen.rival);
        say(log, fmt("  the motors' plane in the model's: of the eight orientations the patches accepted between the anchor and its neighbours are %s; taken: d = %s of the motors' (u, v) (%s)",
                     said.c_str(), kNamed[found.orientation], versus.c_str()));
        if (!chosen.clear)
            throw Error("geometry calibration: the tiles do not register with their neighbours where the record's motors put them under any orientation of the motors' plane (accepted patches: " + said +
                        "; " + versus + ")");
    }
    const Parameters places = placed(found.orientation);
    const PlanCounts tile_plan_counts = options.fast ? PlanCounts::fast() : PlanCounts{};
    const std::vector<Planned> planned = plan_tiles(acq, places, edges, tile_plan_counts);
    found.blocks = planned.size();
    measure_timing(true);
    const auto t = std::chrono::steady_clock::now();
    const std::vector<Comparison> between = measure(session, acq, planned, options.device, patch, nullptr, &log);
    const MeasureTiming spent = measure_timing();
    std::size_t equal = 0;
    for (const Comparison& c : between) equal += c.kind == "tiles";
    say(log, fmt("  the tiles with each other: %zu pairs of neighbours, %zu blocks planned, %zu patches of %d accepted (%zu at equal angle, %zu half a turn apart) in %.0f s (reading %.0f, converting %.0f, "
                 "registering %.0f)", edges.size(), planned.size(), between.size(), patch, equal, between.size() - equal, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(),
                 spent.read, spent.integrals, spent.registration));
    if (between.size() < 8 * edges.size()) throw Error("geometry calibration: too few patches register between the tiles to place them");
    all = own;
    all.insert(all.end(), between.begin(), between.end());

    std::size_t unknowns_first = 0;
    found.solution = solve_tiles(acq, own, between, places, options, &unknowns_first);
    double moved = 0;
    for (std::size_t k = 0; k < n; ++k) moved = std::max(moved, std::hypot(found.solution.parameters.scans[k].d[0] - places.scans[k].d[0], found.solution.parameters.scans[k].d[1] - places.scans[k].d[1]));
    say(log, fmt("  three solves: all together (%zu unknowns), each tile's own parameters from its own views, the shared terms and the places with a scale per tile (%zu unknowns); the tiles lie up to "
                 "%.1f px of these frames from the motors' places", unknowns_first, found.solution.free.size(), moved));
    return found;
}

}  // namespace

std::array<double, 2> motor_displacement(int orientation, double u, double v) {
    // d = (m0 u + m1 v, m2 u + m3 v)
    static constexpr int kOrientations[kMotorOrientations][4] = {{0, 1, -1, 0}, {0, 1, 1, 0}, {0, -1, 1, 0}, {0, -1, -1, 0}, {1, 0, 0, 1}, {1, 0, 0, -1}, {-1, 0, 0, 1}, {-1, 0, 0, -1}};
    if (orientation < 0 || orientation >= kMotorOrientations) throw Error("geometry calibration: the motors' plane lies in the model's in one of eight ways, 0 to 7");
    const int* m = kOrientations[orientation];
    return {m[0] * u + m[1] * v, m[2] * u + m[3] * v};
}

Parameters places_from_motors(const Acquisition& acq, const Parameters& p, int orientation) {
    if (orientation < 0 || orientation >= kMotorOrientations) throw Error("geometry calibration: the motors' plane lies in the model's in one of eight ways, 0 to 7");
    if (p.scans.size() != acq.scans.size()) throw Error("geometry calibration: the parameters and the acquisition differ in their scans");
    const std::size_t anchor = static_cast<std::size_t>(acq.anchor);
    for (const ScanLayout& sc : acq.scans)
        if (std::isnan(sc.on_stage[0]) || std::isnan(sc.on_stage[1]))
            throw Error("geometry calibration: the record of " + sc.name + " does not name the stages that hold the sample on the rotation: a mosaic's tiles cannot be placed");
    Parameters out = p;
    for (std::size_t k = 0; k < acq.scans.size(); ++k) {
        const double u = acq.scans[k].on_stage[0] - acq.scans[anchor].on_stage[0], v = acq.scans[k].on_stage[1] - acq.scans[anchor].on_stage[1];
        const std::array<double, 2> d = motor_displacement(orientation, u, v);
        out.scans[k].d[0] = d[0], out.scans[k].d[1] = d[1];
        out.scans[k].height = 0;
    }
    return out;
}

MotorOrientation choose_motor_orientation(const Acquisition& acq, const Parameters& p, const std::vector<std::array<int, 2>>& edges, const std::vector<std::vector<std::size_t>>& accepted) {
    if (accepted.size() != static_cast<std::size_t>(kMotorOrientations)) throw Error("geometry calibration: the trial of the motors' plane has one count per orientation, eight");
    for (const auto& per : accepted)
        if (per.size() != edges.size()) throw Error("geometry calibration: the trial of the motors' plane has one count per edge of each orientation");
    const int n = static_cast<int>(acq.scans.size());
    for (const auto& e : edges)
        if (e[0] < 0 || e[0] >= n || e[1] < 0 || e[1] >= n) throw Error("geometry calibration: an edge of the trial names a scan the acquisition does not hold");
    const auto total = [&](int o) {
        std::size_t s = 0;
        for (std::size_t v : accepted[static_cast<std::size_t>(o)]) s += v;
        return s;
    };
    MotorOrientation got;
    for (int o = 1; o < kMotorOrientations; ++o)
        if (total(o) > total(got.orientation)) got.orientation = o;
    got.most = total(got.orientation);
    std::vector<Parameters> placed;
    for (int o = 0; o < kMotorOrientations; ++o) placed.push_back(places_from_motors(acq, p, o));
    const Parameters& best = placed[static_cast<std::size_t>(got.orientation)];
    bool told = true;
    double worst = -std::numeric_limits<double>::infinity();
    for (int o = 0; o < kMotorOrientations; ++o) {
        if (o == got.orientation) continue;
        const Parameters& other = placed[static_cast<std::size_t>(o)];
        const auto elsewhere = [&](int k) {
            const ScanParameters &a = best.scans[static_cast<std::size_t>(k)], &b = other.scans[static_cast<std::size_t>(k)];
            return std::hypot(a.d[0] - b.d[0], a.d[1] - b.d[1]) > 1.0;
        };
        std::size_t apart = 0, rival = 0;
        bool any = false;
        for (std::size_t e = 0; e < edges.size(); ++e) {
            if (!elsewhere(edges[e][0]) && !elsewhere(edges[e][1])) continue;
            any = true;
            apart += accepted[static_cast<std::size_t>(got.orientation)][e], rival += accepted[static_cast<std::size_t>(o)][e];
        }
        double margin = 2.0 * static_cast<double>(rival) - static_cast<double>(apart);
        if (!any) {
            bool moved = false;
            for (int k = 0; k < n; ++k) moved = moved || elsewhere(k);
            if (!moved) continue;   // (the same places: the same orientation)
            told = false;           // (a tile outside the edges placed apart: the trial cannot tell the two apart)
            margin = std::numeric_limits<double>::infinity();
        } else {
            told = told && apart >= 8 && apart >= 2 * rival;
        }
        if (margin > worst) worst = margin, got.against = o, got.apart = apart, got.rival = rival;
    }
    got.clear = got.most >= 16 && told;
    return got;
}

GeometrySolution solve_tiles(const Acquisition& acq, const std::vector<Comparison>& own, const std::vector<Comparison>& between, const Parameters& places, bool radial_map,
                             std::size_t* unknowns_first) {
    Options options;
    options.radial_map = radial_map;
    if (!radial_map) options.order = 0;
    return solve_tiles(acq, own, between, places, options, unknowns_first);
}

GeometrySolution solve_tiles(const Acquisition& acq, const std::vector<Comparison>& own, const std::vector<Comparison>& between, const Parameters& places, const Options& options,
                             std::size_t* unknowns_first) {
    const std::size_t n = acq.scans.size(), anchor = static_cast<std::size_t>(acq.anchor);
    std::vector<Comparison> all = own;
    all.insert(all.end(), between.begin(), between.end());
    std::vector<std::string> at_places, own_parameters, scales;
    for (std::size_t k = 0; k < n; ++k) {
        const std::string scan = "scan" + std::to_string(k) + ".";
        for (const char* c : {"d0", "d1", "height"}) at_places.push_back(scan + c);
        for (const char* c : {"axis", "axis_slope", "axial_scale", "height_once_cos", "height_once_sin"}) own_parameters.push_back(scan + c);
        if (k != anchor) scales.push_back(scan + "column_scale");
    }
    Parameters begin = places;
    GeometryOptions one;
    if (options.polynomial_order() > 0) {
        if (options.radial_map) {
            begin.map = geometry::empty_map(acq.rows, acq.cols, 3);
            one.freed = {"map.eu.i3j0", "map.eu.i1j2", "map.ev.i2j1", "map.ev.i0j3"};
        } else {
            fit_polynomial_map(acq, options.polynomial_order(), begin, one);
        }
    }
    const GeometrySolution a = solve_geometry(acq, all, begin, one);
    if (unknowns_first) *unknowns_first = a.free.size();
    GeometryOptions two;
    two.held = at_places;
    two.held.push_back("roll"), two.held.push_back("stage");
    const GeometrySolution b = solve_geometry(acq, own, a.parameters, two);
    GeometryOptions three = one;
    three.freed.insert(three.freed.end(), scales.begin(), scales.end());
    three.held = own_parameters;
    return solve_geometry(acq, all, b.parameters, three);
}

namespace {

// Two independent scans can constrain a common map without having any object
// features in common. Match only within each scan, never across the two.
Json fit_shared_map(const Record& primary, const Acquisition& acq, const std::vector<Comparison>& comparisons,
                    const Options& options, const PlanCounts& counts, Parameters& start, GeometryOptions& how) {
    Session donor({options.share_detector_with}, options.threads);
    donor.set_darks_flats_cache(options.cache_dir);
    const Record& other = donor.record(0);
    if (primary.path == other.path || (!primary.start_time.empty() && primary.start_time == other.start_time && primary.sample_name == other.sample_name))
        throw Error("shared detector: supply a different acquisition");
    const auto require_same = [&](const std::string& key) {
        const Values& a = primary.technique;
        const Values& b = other.technique;
        if (!a.has(key) || !b.has(key) || a.numbers(key) != b.numbers(key) || a.texts(key) != b.texts(key))
            throw Error("shared detector: missing or different " + key);
    };
    if (primary.detector != other.detector) throw Error("shared detector: different detector names");
    for (const char* field : {"type", "roi", "binning", "flipping", "accumulation"})
        require_same("detector/" + primary.detector + "/" + field);
    for (const char* field : {"optic/name", "optic/magnification", "optic/scintillator"}) require_same(field);

    say(options.log, "independent detector calibration scan " + other.path);
    Acquisition second = read_acquisition(donor, options.device, options.log, options.fast, options.check_blocked);
    if (second.rows != acq.rows || second.cols != acq.cols || second.pixel_um != acq.pixel_um || second.row_sign != acq.row_sign ||
        std::abs(second.period_s - acq.period_s) > 1e-6 * acq.period_s || second.per_turn <= 0 || acq.per_turn <= 0 ||
        std::abs(second.fan / second.per_turn - acq.fan / acq.per_turn) > 1e-12)
        throw Error("shared detector: incompatible geometry or frame period");
    second.row_time = acq.row_time;
    second.rows_from_middle = acq.rows_from_middle;
    const auto matches = measure(donor, second, plan(second, counts), options.device, options.patch);
    const auto opposite = [](const auto& set) { return std::any_of(set.begin(), set.end(), [](const Comparison& c) { return c.opposite; }); };
    if (!opposite(comparisons) || !opposite(matches)) throw Error("shared detector: need opposite views in each scan");

    Acquisition pooled = acq;
    pooled.scans.push_back(second.scans.front());
    pooled.scans.back().frames_per_turn = second.per_turn;
    auto both = comparisons;
    for (Comparison match : matches) {
        match.a.scan = match.b.scan = 1;
        both.push_back(std::move(match));
    }
    Parameters initial = start;
    initial.scans.push_back(empty_parameters(second).scans.front());
    initial.scans.back().axis = second.scans.front().axis;
    const GeometrySolution joint = solve_geometry(pooled, both, initial, how);
    // Only transfer the map. Refit roll, stage harmonics and axis parameters
    // from the primary's own comparisons at its own angular sampling.
    start.map = joint.parameters.map;
    how.freed.clear();
    how.undetermined_map = 0;
    Json held = Json::list();
    for (const auto& name : joint.undetermined) held.add(Json::of(name));
    say(options.log, fmt("  shared map from %zu + %zu patches, %zu terms held; refitting primary motion", comparisons.size(), matches.size(), joint.undetermined.size()));
    return Json::dict().set("master", Json::of(other.path)).set("sample_name", Json::of(other.sample_name))
        .set("start_time", Json::of(other.start_time)).set("frames_per_turn", count(second.per_turn))
        .set("patches", count(static_cast<long long>(matches.size()))).set("undetermined", held);
}

// Angular residuals use the encoder and the fan angle alone. Measure the
// shutter before fitting the axial scale, which can absorb its effect on z.
Json row_time_from_helix(Acquisition& acq, const std::vector<Comparison>& comparisons, int reduced_by, int stored_rows, const Log& log) {
    const auto left = residuals(acq, empty_parameters(acq), comparisons);
    ViewTiming turns, opposite;
    for (std::size_t i = 0; i < comparisons.size(); ++i) {
        const auto& c = comparisons[i];
        if (c.a.scan != c.b.scan || c.a.stretch != c.b.stretch || !acq.scans[c.a.scan].stretches[c.a.stretch].helix) continue;
        if (c.kind == "turn" && !c.opposite) turns.add(acq, c, left[i][0]);
        if (c.kind == "opposite" && c.opposite) opposite.add(acq, c, left[i][0]);
    }
    // Same-direction rays a full turn apart give twice the timing baseline.
    for (const ViewTiming* views : {&turns, &opposite}) {
        if (!views->enough()) continue;
        const std::string source = views == &turns ? "full_turn" : "opposite_views";
        const double frames = acq.row_time - views->correction();
        const double seconds = frames * acq.period_s / reduced_by;
        const double spread = mad_sd(views->corrections) * acq.period_s / reduced_by;
        if (!row_time_fits_frame(seconds, stored_rows, acq.period_s) || !row_time_fits_frame(spread, stored_rows, acq.period_s)) {
            say(log, fmt("  %s: row time %+.3f us or patch spread %.3f us exceeds a frame across the detector", source.c_str(), seconds * 1e6, spread * 1e6));
            continue;
        }
        acq.row_time = frames;
        const auto n = views->corrections.size();
        say(log, fmt("  rows' timing from %s (%zu patches): %+.3f us per stored row, patch spread %.3f us", source.c_str(), n, seconds * 1e6, spread * 1e6));
        return Json::dict().set("from", Json::of(source)).set("patches", count(static_cast<long long>(n)))
            .set("seconds_per_row", num(seconds)).set("patch_spread_seconds_per_row", num(spread))
            .set("median_abs_rows_apart", num(median_of(views->distances) * reduced_by));
    }
    throw Error(fmt("no usable refill or reliable helix row time (%zu full-turn and %zu opposite patches). "
                    "Use a longer overlapping stretch of the helix or supply a measured row time.",
                    turns.corrections.size(), opposite.corrections.size()));
}

}  // namespace

std::string calibrate_geometry(const std::vector<std::string>& scans, const Options& options) {
    const bool share = !options.share_detector_with.empty();
    if (share && (scans.size() != 1 || options.reduce || options.bin != 1 || !options.projections.empty() || options.radial_map || options.polynomial_order() < 2))
        throw Error("shared detector: supply one primary master, raw full-resolution frames and a polynomial map of order >= 2");
    if (scans.empty()) throw Error("the geometry calibration takes the master files of the scans of one sample");
    const Log& log = options.log;
    const auto t_start = std::chrono::steady_clock::now();
    const auto seconds_since = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
    if (options.reduce < 0 || options.reduce > 3) throw Error("geometry calibration: reduce is 0, 1, 2 or 3");
    const FrameGrid grid = FrameGrid::of(options.reduce, options.bin);
    Session session(scans, options.threads, options.reduce, options.projections, options.bin);
    if (options.projections.empty()) session.set_darks_flats_cache(options.cache_dir);
    const int reduced_by = grid.factor;
    if (reduced_by > 1 || !options.projections.empty())
        say(log, fmt("frames %s%s%s; the lines below up to the solve are in those frames' pixels, what is found and written in stored pixels",
                     options.bin > 1 ? "read in bins of " : "at ", options.bin > 1 ? fmt("%d x %d stored pixels", options.bin, options.bin).c_str() : fmt("1/%d of the stored ones", reduced_by).c_str(),
                     options.projections.empty() ? "" : (", from " + options.projections).c_str()));
    // what the frames read from a remote location have cost so far (nothing for frames on disk)
    const auto read_so_far = [&log] {
        const RemoteCounts c = remote_counts();
        if (c.requests)
            say(log, fmt("  read from the remote location so far: %.1f GB in %llu requests", static_cast<double>(c.bytes) * 1e-9, static_cast<unsigned long long>(c.requests)));
    };
    say(log, "layout");
    Acquisition acq = read_acquisition(session, options.device, log, options.fast, options.check_blocked);
    read_so_far();
    if (!(acq.period_s > 0)) throw Error("geometry calibration: the record does not hold the frames' period");
    acq.rows_from_middle = options.rows_from_middle;
    double row_time = options.row_time;
    Json timing;
    bool from_views = false;
    if (std::isnan(row_time)) {
        say(log, "rows' timing");
        timing = Json::parse(row_time_from_refill(session, acq, log));
        if (timing.is(Json::Object)) row_time = timing.find("seconds_per_row")->number;
        else if (options.rows_from_middle || std::any_of(acq.scans.begin(), acq.scans.end(), [](const ScanLayout& sc) { return helix_of(sc) >= 0; })) {
            from_views = true;
            row_time = 0;  // register the views once, then measure their angular offsets before the solve
        } else
            throw Error("no usable refill or helix to measure the rows' timing from: supply the signed row time for this camera configuration");
    } else {
        row_time *= reduced_by;  // given per stored row: a row of the frames read holds that many
    }
    acq.row_time = row_time / acq.period_s;
    if (std::isnan(options.row_time)) read_so_far();
    say(log, "comparisons");
    auto t = std::chrono::steady_clock::now();
    PlanCounts how_many = options.fast ? PlanCounts::fast() : PlanCounts{};
    // Only multiply angles/positions when reading cheap pyramid levels (options.reduce > 0), not when CPU-binning plain frames (options.bin > 1).
    if (!options.fast && options.reduce > 0) {
        how_many.angles_per_turn = std::min(48, how_many.angles_per_turn * reduced_by);
        how_many.max_positions *= reduced_by;
    }
    if (share && !options.fast) {
        how_many.angles_per_turn = 21;
        how_many.n_turn = 9;
    }
    how_many.turn_least = turn_least(reduced_by);
    const std::vector<Planned> planned = plan(acq, how_many);
    if (options.patch < 32) throw Error("geometry calibration: patches of at least 32 x 32");
    const int patch = std::max(32, options.patch / reduced_by);
    measure_timing(true);
    std::vector<Comparison> comparisons = measure(session, acq, planned, options.device, patch, nullptr, &log);
    const MeasureTiming spent = measure_timing();
    std::map<std::string, long long> accepted;
    for (const Comparison& c : comparisons) ++accepted[c.kind];
    std::string said;
    for (const auto& [kind, n] : accepted) said += fmt("%s%s %lld", said.empty() ? "" : ", ", kind.c_str(), n);
    say(log, fmt("  %zu blocks planned, %zu patches of %d accepted (%s) in %.0f s (reading %.0f, converting %.0f, registering %.0f)", planned.size(), comparisons.size(), patch, said.c_str(),
                 seconds_since(t), spent.read, spent.integrals, spent.registration));
    read_so_far();
    const Stretch& first = session.record(0).stretches.at(static_cast<std::size_t>(acq.scans.front().stretches.front().index));
    if (from_views && !acq.rows_from_middle) {
        timing = row_time_from_helix(acq, comparisons, reduced_by, first.rows, log);
        row_time = acq.row_time * acq.period_s;
    } else if (from_views) {
        // (scans at one place on the rotation stage are cut and registered without the rows' timing, so the
        // comparisons stand as measured)
        const RowTimeBetweenScans found = row_time_between_scans(acq, empty_parameters(acq), comparisons);
        if (!found.n)
            throw Error("the rows' timing is not given, no stretch on disk holds a refill, and no two scans at different heights were compared: give the row time (seconds per stored row; 0 if it is not "
                        "known) for this camera configuration");
        acq.row_time = found.row_time, row_time = found.row_time * acq.period_s;
        timing = Json::dict().set("from", Json::of(std::string("the frames between scans at different heights"))).set("patches", count(static_cast<long long>(found.n)))
                     .set("pairs", count(static_cast<long long>(found.pairs))).set("seconds_per_row", num(row_time / reduced_by)).set("error_seconds_per_row", num(found.error * acq.period_s / reduced_by));
        say(log, fmt("  rows' timing from the frames between scans at different heights (%zu patches of %zu pairs of scans): %+.3f +- %.3f us per stored row", found.n, found.pairs, row_time * 1e6 / reduced_by,
                     found.error * acq.period_s * 1e6 / reduced_by));
    }
    if (acq.rows_from_middle)
        say(log, fmt("  the rows' timing counts the rows from the middle row to both ends (%+.3f us per stored row: %s)", row_time * 1e6 / reduced_by,
                     row_time < 0 ? "the first and last row are exposed first" : "the middle row is exposed first"));
    say(log, "solve");
    Parameters start = empty_parameters(acq);
    for (std::size_t k = 0; k < acq.scans.size(); ++k)
        if (!std::isnan(acq.scans[k].axis)) start.scans[k].axis = acq.scans[k].axis;
    GeometryOptions how;
    // A helix may also have stationary turns at its ends. Use the recorded motion, not the scan label.
    const bool single_helix = acq.scans.size() == 1 && helix_of(acq.scans.front()) >= 0;
    const bool mosaic = acq.scans.size() > 1 && std::any_of(acq.scans.begin(), acq.scans.end(), [](const ScanLayout& sc) { return sc.moved_on_stage; });
    if (!mosaic) {
        constexpr int kLeastPairs = 16;
        const ScanLayout& anchor = acq.scans[static_cast<std::size_t>(acq.anchor)];
        for (int k = 0; k < static_cast<int>(acq.scans.size()); ++k) {
            const ScanLayout& sc = acq.scans[static_cast<std::size_t>(k)];
            if (sc.axis_from_opposite_profiles) continue;
            if (std::any_of(comparisons.begin(), comparisons.end(), [&](const Comparison& c) { return c.opposite && c.a.scan == k; })) continue;
            // Same-direction pairs only measure differences between axes.
            if (k == acq.anchor && !accepted.count("opposite"))
                throw Error(fmt("geometry calibration: scan %s: no opposite views registered to measure the axis estimated by the motors at %.1f", sc.name.c_str(), sc.axis));
            const long long pairs = std::count_if(comparisons.begin(), comparisons.end(), [&](const Comparison& c) { return c.a.scan != c.b.scan && (c.a.scan == k || c.b.scan == k); });
            if (pairs >= kLeastPairs) continue;
            throw Error(fmt("geometry calibration: scan %s: only %lld patches register against the other scans (at least %d are needed), so its place is not measured "
                            "(the layout put its axis column at %.1f, the record's motors at %.1f)",
                            sc.name.c_str(), pairs, kLeastPairs, sc.axis, start.scans[static_cast<std::size_t>(acq.anchor)].axis + sc.across_beam - anchor.across_beam));
        }
    }
    if (single_helix && !share && !options.radial_map && !options.order) {
        how.observable_map = true;
    } else if (!mosaic && (options.radial_map || options.polynomial_order() > 0)) {
        fit_polynomial_map(acq, options.radial_map ? 3 : options.polynomial_order(), start, how);
        how.radial_map = options.radial_map;
    }
    // the scans' tilts against the anchor (GeometryOptions::tilts_after), about the sample's origin at the middle of the
    // anchor's frames on disk
    Json shared;
    if (share) shared = fit_shared_map(session.record(0), acq, comparisons, options, how_many, start, how);
    how.tilts_after = true;
    start.about_height = (acq.rows - 1) / 2.0 - acq.scans[static_cast<std::size_t>(acq.anchor)].mid_height;
    // A mosaic (scans at several places on the rotation stage): the tiles are placed against each other (place_tiles)
    std::optional<TilesFound> tiles;
    if (mosaic) {
        const std::vector<Comparison> own = comparisons;
        tiles = place_tiles(session, acq, own, comparisons, options, patch, log);
        accepted.clear();
        for (const Comparison& c : comparisons) ++accepted[c.kind];
    }
    GeometrySolution solution = mosaic ? tiles->solution : solve_geometry(acq, comparisons, start, how);
    if (how.observable_map)
        say(log, fmt("  single helix: observable detector map, %d of %zu modes retained", solution.map_rank, solution.map_spectrum.size()));
    if (!solution.undetermined.empty()) {
        std::string names;
        for (const std::string& n : solution.undetermined) names += (names.empty() ? "" : ", ") + n;
        say(log, "  map terms correlated beyond 0.95 with other unknowns, held at their starting values: " + names);
    }
    if (const GeometrySolution::RadialMap& r = solution.radial_map; r.solved)
        say(log, fmt("  the map's radial terms as one: %+.3f px at %.0f px from the detector's middle (k = %+.3e per px^2)", r.cubic, start.map.cs, r.k));
    if (std::any_of(solution.free.begin(), solution.free.end(), [](const std::string& n) { return n.find(".tilt_") != std::string::npos; }))
        say(log, "  the scans' tilts against the first solved after that, every scan's axial scale kept");
    GeometryReport told = report(acq, solution, comparisons);
    if (reduced_by > 1) {
        to_stored_pixels(acq, solution, told, first.rows, first.cols, reduced_by, grid.origin);
        row_time = acq.row_time * acq.period_s;  // (the same seconds per stored row)
    }
    for (const GeometrySolution::Left& l : solution.left)
        if (l.scan_a >= 0)
            say(log, fmt("  %-9s scan %d%s: %5zu left %.3f frames, %.3f rows, %.3f px rms", l.kind.c_str(), l.scan_a, l.scan_b == l.scan_a ? "" : fmt(" against %d", l.scan_b).c_str(), l.n, l.rms[0], l.rms[1],
                         l.rms[2]));
    for (std::size_t k = 0; k < acq.scans.size(); ++k) {
        const ScanParameters& p = solution.parameters.scans[k];
        say(log, fmt("  scan %zu (%s): axis column %.3f, %+.2e per row of travel; axial scale %+.5f; height %+.3f rows%s", k, acq.scans[k].name.c_str(), p.axis, p.axis_slope, p.axial_scale, p.height,
                     p.rotation[0] != 0 || p.rotation[1] != 0 ? fmt("; tilt %+.1f, %+.1f urad", 1e6 * p.rotation[0], 1e6 * p.rotation[1]).c_str() : ""));
    }
    if (!solution.unused.empty()) {
        std::string names;
        for (const std::string& n : solution.unused) names += (names.empty() ? "" : ", ") + n;
        say(log, "  no comparison gives: " + names);
    }
    say(log, "report");
    const auto polar = [](const double* v) { return std::hypot(v[0], v[1]); };
    for (std::size_t k = 0; k < acq.scans.size(); ++k) {
        const ScanReport& r = told.scans[k];
        const ScanParameters& p = solution.parameters.scans[k];
        if (r.turn_patches)
            say(log, fmt("  %sscan %zu, %zu full-turn patches: %+.3f us per stored row (model %+.3f), timing mismatch %.3f frames, median absolute residual %.3f frames",
                         r.turn_timing_mismatch_frames >= 0.1 ? "warning: check row timing, " : "", k, r.turn_patches, r.turn_row_time * acq.period_s * 1e6,
                         row_time * 1e6, r.turn_timing_mismatch_frames, r.turn_median_abs_frames));
        if (r.stretch >= 0) {
            say(log, fmt("  scan %zu (%s): %zu opposite views of %s leave, once | twice per turn: rows %.3f | %.3f, columns %.3f | %.3f px, frames %.3f | %.3f about %+.3f", k, acq.scans[k].name.c_str(), r.n,
                         acq.scans[k].stretches[static_cast<std::size_t>(r.stretch)].name.c_str(), polar(r.once[1]), polar(r.twice[1]), polar(r.once[2]), polar(r.twice[2]), polar(r.once[0]), polar(r.twice[0]),
                         r.mean[0]));
            if (std::isfinite(r.row_time))
                say(log, fmt("    the views lie %.0f rows apart: by their frames a row is exposed %+.3f us after the one before (the model has %+.3f)", r.rows_apart, r.row_time * acq.period_s * 1e6, row_time * 1e6));
            if (std::isfinite(r.height_slope))
                say(log, fmt("    the recorded height leaves a straight line by %.3f rows rms (%.3f between the views); as the sample's motion it has the slope %.2f +- %.2f (1: it is; 0: the line is)", r.departure,
                             r.departure_between_views, r.height_slope, r.height_slope_error));
        }
        if (std::isfinite(r.from_anchor))
            say(log, fmt("  scan %zu (%s): %.0f px from the anchor; its own views' height once per turn %.3f rows: the axis leans at least %.0f urad towards the beam (its direction less the scan's: %+.0f deg)", k,
                         acq.scans[k].name.c_str(), r.from_anchor, polar(p.height_once), r.pitch * 1e6, r.pitch_phase_deg));
    }
    for (const PairReport& r : told.pairs)
        if (std::isfinite(r.row_time))
            say(log, fmt("  scans %d and %d: the rows the timing counts between their views differ by %.0f rms over %zu patches: by their frames a row is exposed %+.3f +- %.3f us after the one %s (the model has %+.3f)",
                         r.scan_a, r.scan_b, r.timing_rows_spread, r.n, r.row_time * acq.period_s * 1e6, r.row_time_error * acq.period_s * 1e6, acq.rows_from_middle ? "nearer the middle row" : "before", row_time * 1e6));
    if (const RowTimeBetweenScans& t = told.row_time_between_scans; t.n)
        say(log, fmt("  over those %zu pairs (%zu patches): a row is exposed %+.3f +- %.3f us after the one %s", t.pairs, t.n, t.row_time * acq.period_s * 1e6, t.error * acq.period_s * 1e6,
                     acq.rows_from_middle ? "nearer the middle row" : "before"));
    if (told.axis.n > 1)
        say(log, fmt("  over the %d scans with opposite views: axis column %.3f px (%.3f rms), its slope %.2e per row (%.2e rms), axial scale %.0f ppm (%.0f rms, mean %.0f)", told.axis.n, told.axis.range, told.axis.sd,
                     told.axis_slope.range, told.axis_slope.sd, told.axial_scale.range * 1e6, told.axial_scale.sd * 1e6, told.axial_scale.mean * 1e6));
    if (acq.scans.size() > 1) say(log, fmt("  %zu pairs of scans reconstruct a part of the sample in common; %zu triangles of them", told.neighbours.edges.size(), told.neighbours.triangles.size()));
    if (mosaic)
        say(log, fmt("  pitch of the rotation axis towards the beam %+.1f urad at the sample origin; roll %+.1f urad", solution.parameters.pitch * 1e6, solution.parameters.roll * 1e6));
    Json names = Json::list();
    Json identities = Json::list();
    for (std::size_t k = 0; k < scans.size(); ++k) {
        const auto& rec = session.record(static_cast<int>(k));
        names.add(Json::of(io::source::absolute(rec.path)));
        identities.add(Json::dict().set("sample_name", Json::of(rec.sample_name)).set("start_time", Json::of(rec.start_time)));
    }
    Json counts = Json::dict();
    for (const auto& [kind, n] : accepted) counts.set(kind, count(n));
    Json found = Json::parse(solution_json(acq, solution));
    Json parameters = Json::dict(), solve = Json::dict(), map, radial;
    for (const auto& [key, value] : found.object) {
        if (key == "map") map = value;
        else if (key == "roll" || key == "pitch" || key == "stage" || key == "about_height" || key == "scans") parameters.set(key, value);
        else if (key == "radial_map") radial = value;
        else solve.set(key, value);
    }
    // The scans' turns about the axis against the anchor. The model fits no frame offset between scans, and the
    // record states none, but a scan can be turned: PHerc0358's TA holds what HA holds 3.45 frames later (the
    // pairs' frames left, median -3.45; the other July 2025 pairs leave under 0.25). From the anchor along the pairs
    // (at least 16 patches each) a scan is turned by its pair's median frames, in its helix' angle step; a turn
    // under half a frame is left at none.
    if (Json* placed = parameters.find("scans"); placed && placed->is(Json::Array)) {
        const std::size_t S = acq.scans.size();
        std::vector<double> frames(S, std::nan(""));
        frames[static_cast<std::size_t>(acq.anchor)] = 0;
        for (std::size_t pass = 0; pass < S; ++pass)
            for (const GeometrySolution::Left& l : solution.left) {
                if (l.kind != "pair" || l.scan_a < 0 || l.scan_b < 0 || l.scan_a == l.scan_b || l.n < 16 || !std::isfinite(l.median[0])) continue;
                const auto a = static_cast<std::size_t>(l.scan_a), b = static_cast<std::size_t>(l.scan_b);
                // (B's block holds A's content median frames further on: B is turned back by that many)
                if (std::isfinite(frames[a]) && !std::isfinite(frames[b])) frames[b] = frames[a] - l.median[0];
                else if (std::isfinite(frames[b]) && !std::isfinite(frames[a])) frames[a] = frames[b] + l.median[0];
            }
        for (std::size_t k = 0; k < S && k < placed->array.size(); ++k) {
            if (!std::isfinite(frames[k]) || std::fabs(frames[k]) < 0.5) continue;
            const ScanLayout& sc = acq.scans[k];
            const int h = helix_of(sc);
            const Trajectory& t = sc.stretches[static_cast<std::size_t>(h >= 0 ? h : 0)].course;
            if (t.angle_deg.size() < 2) continue;
            const double step = signed_recorded_angle_step(t.angle_deg);  // (per exposure period, as the frames are: gaps counted)
            placed->array[k].put("angle_offset_deg", num(frames[k] * step));
            say(log, fmt("  scan %zu (%s) is turned against the anchor by %+.2f frames (%+.4f deg): the reconstruction turns it back", k, sc.name.c_str(), frames[k], frames[k] * step));
        }
    }
    Json cal = Json::dict();
    cal.set("step", Json::of(std::string("geometry"))).set("model", Json::of(std::string("joint"))).set("scans", names).set("scan_identities", identities).set("seconds", num(std::nearbyint(seconds_since(t_start) * 10) / 10));
    // what the frames were that it was measured on (the values below are in stored pixels whatever they were)
    cal.set("frames", Json::dict().set("reduce", count(options.reduce)).set("bin", count(options.bin)).set("projections", Json::of(options.projections)));
    cal.set("layout", Json::parse(acquisition_json(acq)));
    cal.set("row_time", Json::dict().set("seconds_per_row", num(row_time)).set("frame_period_s", num(acq.period_s)).set("frames_per_row", num(acq.row_time)).set("from_middle", Json::of_bool(acq.rows_from_middle)).set("measured", timing));
    if (share) cal.set("shared_detector", shared);
    if (radial.is(Json::Object)) cal.set("map_radial", radial);  // (what the map below is the terms of)
    cal.set("map", map).set("parameters", parameters).set("solution", solve).set("report", Json::parse(report_json(acq, told)));
    cal.set("comparisons", Json::dict().set("blocks", count(static_cast<long long>(planned.size() + (tiles ? tiles->blocks : 0)))).set("patch", count(patch * reduced_by)).set("accepted", counts));
    if (tiles) {
        const std::string map_model = options.polynomial_order() <= 0 ? "none" : options.radial_map ? "four radial terms" : fmt("polynomial order %d", options.polynomial_order());
        Json scores = Json::list();
        for (std::size_t v : tiles->scores) scores.add(count(static_cast<long long>(v)));
        cal.set("tiles", Json::dict()
                             .set("pairs", count(static_cast<long long>(tiles->edges)))
                             .set("blocks", count(static_cast<long long>(tiles->blocks)))
                             .set("motors_orientation", count(tiles->orientation))  // places_from_motors'
                             .set("orientation_scores", scores)
                             .set("pitch_measured", num(solution.parameters.pitch))
                             .set("detector_map", Json::of(map_model))
                             .set("solves", Json::of(std::string("all comparisons, then each tile's own views, then all comparisons with a scale per tile"))));
    }
    return cal.text();
}

}  // namespace vc_tomography::calibration::geometry_calibration
