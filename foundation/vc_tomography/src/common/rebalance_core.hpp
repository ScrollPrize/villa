#pragma once
// Host-side tables of the half-acquisition rebalance, shared by the CPU and CUDA implementations: the contributions
// of the opposite rays (theta_i + pi; legacy: the nabuxx table of theta_i + k pi), the mirror map of odd k about the
// rotation axis, and the empty-angle holes.
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "common/hd_math.hpp"
#include "vc_tomography/sino.hpp"

namespace vc_tomography::rebalance_core {

// The per-column arithmetic of the balance, rounded alike on both backends (no contraction):
// a row's value at the mirrored column (e: src -1 = none) and the interpolation between two rows.
HR_HD float mapped(const float* row, int src0, int src1, float w0, float w1) {
    float v = 0.f;
    if (src0 >= 0) v = hd::add(v, hd::mul(w0, row[src0]));
    if (src1 >= 0) v = hd::add(v, hd::mul(w1, row[src1]));
    return v;
}
HR_HD float between(float alpha, float a, float b) { return hd::add(hd::mul(hd::sub(1.0f, alpha), a), hd::mul(alpha, b)); }

// a sinogram of `turn` rows per turn (one row per view): an even number of rows a turn, at least a turn of rows
inline void check_turns(int n_proj, int turn) {
    if (turn < 2 || turn % 2 != 0) throw Error("rebalance_turns: the rows of a turn must be an even number");
    if (n_proj < turn) throw Error("rebalance_turns: fewer rows than a turn");
}

struct Contribution {
    int k0, k1;
    float alpha;
    bool has_two, odd;
};

inline bool locate(double pos, int n, Contribution& c) {
    if (pos <= 0.0 + 1e-12) return false;
    if (pos > static_cast<double>(n)) {
        if (pos - n > 1e-8) return false;
        c.k0 = n - 1; c.k1 = -1; c.alpha = 0.f; c.has_two = false;
        return true;
    }
    const int k0 = static_cast<int>(std::floor(pos));
    if (k0 == n) { c.k0 = n - 1; c.k1 = -1; c.alpha = 0.f; c.has_two = false; return true; }
    if (k0 + 1 < n) { c.k0 = k0; c.k1 = k0 + 1; c.alpha = static_cast<float>(pos - k0); c.has_two = true; return true; }
    c.k0 = k0; c.k1 = -1; c.alpha = 0.f; c.has_two = false;
    return true;
}

struct OddMap { int src0, src1; float w0, w1; };

inline std::vector<OddMap> odd_shift_map(int n_cols, float rot_center) {
    const float center = (static_cast<float>(n_cols) - 1.0f) * 0.5f;
    const float delta = 2.0f * (rot_center - center);
    const int s0 = static_cast<int>(std::floor(delta)), s1 = s0 + 1;
    const float alpha = delta - static_cast<float>(s0);
    const bool exact = std::abs(alpha) < 1e-12f;
    std::vector<OddMap> m(n_cols);
    auto src = [&](int c, int shift) {
        const int sc = c - shift;
        return (sc < 0 || sc >= n_cols) ? -1 : n_cols - 1 - sc;
    };
    for (int c = 0; c < n_cols; ++c) {
        m[c].src0 = src(c, s0);
        if (exact) { m[c].src1 = -1; m[c].w0 = 1.f; m[c].w1 = 0.f; }
        else { m[c].src1 = src(c, s1); m[c].w0 = 1.0f - alpha; m[c].w1 = alpha; }
    }
    return m;
}

// table[i]: the contributions to angle i (theta_i = 2 pi i / n_proj, one full turn).
// Default: the opposite view theta_i + pi only, located periodically (every distinct line counted once: itself +
// its mirrored opposite view; theta + 2 pi k is the same grid sample and must not be added again).
// legacy: the reference's table (theta_i + k pi, k = +-1 .. +-3 located on [0, n] without wrapping, endpoint n mapped
// to the last angle), in the reference's order.
inline std::vector<std::vector<Contribution>> contribution_table(int n_proj, bool legacy) {
    std::vector<std::vector<Contribution>> table(n_proj);
    if (!legacy) {
        for (int i = 0; i < n_proj; ++i) {
            const double pos = std::fmod(i + 0.5 * n_proj, static_cast<double>(n_proj));
            const int k0 = static_cast<int>(std::floor(pos));
            const double a = pos - k0;
            Contribution c;
            c.odd = true;
            c.k0 = k0 % n_proj;
            c.has_two = a > 1e-12;
            c.k1 = c.has_two ? (k0 + 1) % n_proj : -1;
            c.alpha = c.has_two ? static_cast<float>(a) : 0.f;
            table[i].push_back(c);
        }
        return table;
    }
    const int n_span = 2;
    const double dtheta = 2.0 * M_PI / n_proj;
    for (int i = 0; i < n_proj; ++i)
        for (int ih = -n_span - 1; ih <= n_span + 1; ++ih) {
            if (ih == 0) continue;
            Contribution c;
            if (!locate((dtheta * i + ih * M_PI) / dtheta, n_proj, c)) continue;
            c.odd = (ih & 1) != 0;
            table[i].push_back(c);
        }
    return table;
}

// runs [s, e) of empty angles (e may exceed n_proj: a run wrapping through angle 0)
inline std::vector<std::pair<int, int>> holes_from(const std::vector<char>& nonempty) {
    const int n_proj = static_cast<int>(nonempty.size());
    std::vector<std::pair<int, int>> holes;
    for (int i = 0; i < n_proj;) {
        if (nonempty[i]) { ++i; continue; }
        const int s = i;
        while (i < n_proj && !nonempty[i]) ++i;
        holes.push_back({s, i});
    }
    if (n_proj && !nonempty[0] && !nonempty[n_proj - 1] && holes.size() >= 2) {
        auto first = holes.front(), last = holes.back();
        holes.erase(holes.begin());
        holes.back() = {last.first, first.second + n_proj};
    }
    return holes;
}

// A sinogram with one row per recorded view over more than one turn (sino.hpp, rebalance_turns): `turn` rows per full
// turn (even), rows i and i + turn at the same angle. table[i]: the other recordings of the lines of row i, i.e. the
// rows i + k turn / 2 (k != 0) inside the sinogram, in ascending order; those of odd k are opposite views (mirrored).
inline std::vector<std::vector<Contribution>> contribution_table_turns(int n_proj, int turn) {
    std::vector<std::vector<Contribution>> table(n_proj);
    const int half = turn / 2;
    for (int i = 0; i < n_proj; ++i)
        for (int k = -(i / half); i + k * half < n_proj; ++k) {
            if (k == 0) continue;
            Contribution c;
            c.k0 = i + k * half;
            c.k1 = -1;
            c.alpha = 0.f;
            c.has_two = false;
            c.odd = (k & 1) != 0;
            table[i].push_back(c);
        }
    return table;
}

// peak[y * n_proj + p] is the largest detector weight for view p at slice height y.
inline TurnHoles turn_holes_from(const std::vector<float>& peak, int n_proj, int n_rows, int turn) {
    TurnHoles out;
    out.all_empty = true;
    std::vector<char> filled(turn, 0), present(turn);
    std::vector<int> best(turn);
    for (int y = 0; y < n_rows; ++y) {
        const float* w = peak.data() + static_cast<std::size_t>(y) * n_proj;
        std::fill(present.begin(), present.end(), 0);
        std::fill(best.begin(), best.end(), -1);
        int occupied = 0;
        for (int p = 0; p < n_proj; ++p) {
            if (w[p] <= 0.f) continue;
            const int a = p % turn;
            if (!present[a]) {
                present[a] = 1;
                best[a] = p;
                ++occupied;
            } else if (w[p] > w[best[a]]) {
                best[a] = p;
            }
        }
        if (!occupied) continue;
        out.all_empty = false;
        if (occupied == turn) continue;
        for (auto [start, end] : holes_from(present)) {
            const int left = best[(start + turn - 1) % turn], right = best[end % turn];
            for (int i = start; i < end; ++i) {
                const int angle = i % turn;
                out.dst.push_back(angle);
                out.left.push_back(left);
                out.right.push_back(right);
                out.height.push_back(y);
                out.fraction.push_back(static_cast<float>(i - start + 1) / (end - start + 1));
                filled[angle] = 1;
            }
        }
    }
    out.filled_angles = static_cast<int>(std::count(filled.begin(), filled.end(), 1));
    if (out.filled_angles) {
        for (char& v : filled) v = !v;
        out.filled_runs = static_cast<int>(holes_from(filled).size());
    }
    return out;
}

}  // namespace vc_tomography::rebalance_core
