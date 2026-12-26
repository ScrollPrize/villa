#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace vc::core::util {

namespace detail {

template <typename T>
constexpr double scalarPart(const T& v) noexcept {
    if constexpr (requires { v.a; }) {
        return static_cast<double>(v.a);
    } else {
        return static_cast<double>(v);
    }
}

template <typename T>
T smoothPositiveHinge(const T& z, double delta) {
    const double zs = scalarPart(z);
    if (zs <= 0.0) {
        return T(0.0);
    }
    if (zs < delta) {
        return (z * z) / T(2.0 * delta);
    }
    return z - T(0.5 * delta);
}

template <typename T>
T hermiteValleyGate(const T& depth, double width) {
    const double ds = scalarPart(depth);
    if (ds <= 0.0) {
        return T(0.0);
    }
    if (ds >= width) {
        return T(1.0);
    }
    const T u = depth / T(width);
    return u * u * (T(3.0) - T(2.0) * u);
}

}  // namespace detail

// AutoDiff-compatible ray-occlusion cost between `candidate` and `target` on
// a reference surface (#1914). Skips the reference sheet wall at `target`,
// integrates smooth positive excess above `threshold_` along the ray, and gates
// each sample by the post-sample valley depth so sitting on the adjacent target
// sheet incurs no penalty while crossing an intervening sheet does.
template <typename VoxelAccessor>
class ReferenceRayOcclusionCost {
public:
    static constexpr double kDefaultSoftMinBeta = 2.0;
    static constexpr double kDefaultOverrunGain = 0.25;

    ReferenceRayOcclusionCost(VoxelAccessor accessor,
                              const std::array<double, 3>& target_xyz,
                              double threshold,
                              double weight,
                              double step,
                              double max_distance,
                              double overrun_gain = kDefaultOverrunGain)
        : accessor_(std::move(accessor)),
          target_(target_xyz),
          threshold_(threshold),
          weight_(weight),
          step_(step > 0.0 ? step : 1.0),
          max_distance_(max_distance),
          overrun_gain_(overrun_gain >= 0.0 ? overrun_gain : 0.0) {}

    template <typename T>
    bool operator()(const T* const candidate, T* residual) const {
        if (!accessor_.valid() || !std::isfinite(weight_) || weight_ <= 0.0) {
            residual[0] = T(0.0);
            return true;
        }

        const double cx = detail::scalarPart(candidate[0]);
        const double cy = detail::scalarPart(candidate[1]);
        const double cz = detail::scalarPart(candidate[2]);
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz) ||
            (cx == -1.0 && cy == -1.0 && cz == -1.0)) {
            residual[0] = T(0.0);
            return true;
        }

        const T ray_vec[3] = {
            candidate[0] - T(target_[0]),
            candidate[1] - T(target_[1]),
            candidate[2] - T(target_[2]),
        };
        const T dist_sq = ray_vec[0] * ray_vec[0] +
                          ray_vec[1] * ray_vec[1] +
                          ray_vec[2] * ray_vec[2];
        const double dist_sq_s = detail::scalarPart(dist_sq);
        if (!std::isfinite(dist_sq_s) || dist_sq_s <= 1e-12) {
            residual[0] = T(0.0);
            return true;
        }

        using std::sqrt;
        const T distance = sqrt(dist_sq);
        const double dist_s = std::sqrt(dist_sq_s);
        if (max_distance_ > 0.0 && dist_s > max_distance_) {
            residual[0] = T(0.0);
            return true;
        }

        const int steps = std::max(1, static_cast<int>(std::ceil(dist_s / step_)));
        const double inv_denom = 1.0 / static_cast<double>(steps + 1);
        const T step_len = distance * T(inv_denom);

        std::vector<T> samples(static_cast<std::size_t>(steps + 2), T(0.0));
        std::vector<std::uint8_t> valid_flags(static_cast<std::size_t>(steps + 2), 0);

        int cached_ix = std::numeric_limits<int>::min();
        int cached_iy = std::numeric_limits<int>::min();
        int cached_iz = std::numeric_limits<int>::min();
        double cached_octant[8] = {};

        for (int i = 0; i <= steps + 1; ++i) {
            const double alpha = static_cast<double>(i) * inv_denom;
            const T px = T(target_[0]) + T(alpha) * ray_vec[0];
            const T py = T(target_[1]) + T(alpha) * ray_vec[1];
            const T pz = T(target_[2]) + T(alpha) * ray_vec[2];
            bool ok = false;
            samples[static_cast<std::size_t>(i)] = sampleTrilinear(
                px, py, pz, cached_ix, cached_iy, cached_iz, cached_octant, ok);
            valid_flags[static_cast<std::size_t>(i)] = ok ? 1 : 0;
        }

        // Skip the reference surface's own lit sheet wall at `target_`.
        int begin_step = 1;
        if (valid_flags[0] && detail::scalarPart(samples[0]) >= threshold_) {
            bool exited_ref_wall = false;
            for (int i = 1; i <= steps; ++i) {
                if (!valid_flags[static_cast<std::size_t>(i)]) {
                    continue;
                }
                if (detail::scalarPart(samples[static_cast<std::size_t>(i)]) < threshold_) {
                    exited_ref_wall = true;
                    begin_step = i;  // first sub-threshold step past the reference sheet wall
                    break;
                }
            }
            if (!exited_ref_wall) {
                residual[0] = T(0.0);
                return true;
            }
        }

        // Integrate C1-smooth positive excess across intervening sheets, gated by
        // the post-sample valley depth so the candidate's own sheet wall stays unpenalized.
        const double hinge_delta = std::max(1e-3, 0.15 * std::max(1.0, std::abs(threshold_)));
        const double valley_width = std::max(1e-3, 0.25 * std::max(1e-3, std::abs(threshold_)));

        T integral = T(0.0);
        for (int i = begin_step; i <= steps; ++i) {
            if (!valid_flags[static_cast<std::size_t>(i)]) {
                continue;
            }
            const T& v_i = samples[static_cast<std::size_t>(i)];
            if (detail::scalarPart(v_i) <= threshold_) {
                continue;
            }

            // Smooth soft-minimum intensity between sample `i` and `candidate` (`steps + 1`).
            double min_after_s = std::numeric_limits<double>::infinity();
            int valid_after = 0;
            for (int j = i + 1; j <= steps + 1; ++j) {
                if (!valid_flags[static_cast<std::size_t>(j)]) {
                    continue;
                }
                min_after_s = std::min(min_after_s, detail::scalarPart(samples[static_cast<std::size_t>(j)]));
                ++valid_after;
            }
            if (valid_after == 0 || min_after_s >= threshold_) {
                continue;
            }

            T sum_exp = T(0.0);
            for (int j = i + 1; j <= steps + 1; ++j) {
                if (!valid_flags[static_cast<std::size_t>(j)]) {
                    continue;
                }
                const T arg = T(-kDefaultSoftMinBeta) * (samples[static_cast<std::size_t>(j)] - T(min_after_s));
                if (detail::scalarPart(arg) > -40.0) {
                    using std::exp;
                    sum_exp = sum_exp + exp(arg);
                }
            }
            using std::log;
            const T soft_min_after = T(min_after_s) - log(sum_exp) / T(kDefaultSoftMinBeta);
            const T valley_gate = detail::hermiteValleyGate(T(threshold_) - soft_min_after, valley_width);
            if (detail::scalarPart(valley_gate) <= 0.0) {
                continue;
            }

            const T excess = detail::smoothPositiveHinge(v_i - T(threshold_), hinge_delta);
            const double alpha_i = static_cast<double>(i) * inv_denom;
            const T overrun = T(1.0 - alpha_i) * distance;
            integral = integral + excess * valley_gate * step_len * (T(1.0) + T(overrun_gain_) * overrun);
        }

        residual[0] = T(weight_) * integral;
        return true;
    }

private:
    template <typename T>
    T sampleTrilinear(const T& x,
                      const T& y,
                      const T& z,
                      int& cached_ix,
                      int& cached_iy,
                      int& cached_iz,
                      double cached_octant[8],
                      bool& valid_out) const {
        const double xs = detail::scalarPart(x);
        const double ys = detail::scalarPart(y);
        const double zs = detail::scalarPart(z);
        if (!std::isfinite(xs) || !std::isfinite(ys) || !std::isfinite(zs)) {
            valid_out = false;
            return T(0.0);
        }

        const int ix = static_cast<int>(std::floor(xs));
        const int iy = static_cast<int>(std::floor(ys));
        const int iz = static_cast<int>(std::floor(zs));
        if (ix != cached_ix || iy != cached_iy || iz != cached_iz) {
            if (!accessor_.sampleOctant(ix, iy, iz, cached_octant)) {
                valid_out = false;
                return T(0.0);
            }
            cached_ix = ix;
            cached_iy = iy;
            cached_iz = iz;
        }
        for (int k = 0; k < 8; ++k) {
            if (!std::isfinite(cached_octant[k])) {
                valid_out = false;
                return T(0.0);
            }
        }

        const T fx = x - T(static_cast<double>(ix));
        const T fy = y - T(static_cast<double>(iy));
        const T fz = z - T(static_cast<double>(iz));
        const T one = T(1.0);

        const T c00 = T(cached_octant[0]) * (one - fx) + T(cached_octant[1]) * fx;
        const T c01 = T(cached_octant[2]) * (one - fx) + T(cached_octant[3]) * fx;
        const T c10 = T(cached_octant[4]) * (one - fx) + T(cached_octant[5]) * fx;
        const T c11 = T(cached_octant[6]) * (one - fx) + T(cached_octant[7]) * fx;
        const T c0 = c00 * (one - fy) + c01 * fy;
        const T c1 = c10 * (one - fy) + c11 * fy;
        valid_out = true;
        return c0 * (one - fz) + c1 * fz;
    }

    VoxelAccessor accessor_;
    std::array<double, 3> target_;
    double threshold_;
    double weight_;
    double step_;
    double max_distance_;
    double overrun_gain_;
};

}  // namespace vc::core::util
