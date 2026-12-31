#include "vc/core/util/SnapSurface.hpp"

#include "vc_object_store/geometry/Geometry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vc::snap {

namespace {

constexpr int32_t kCostScale = 10000;
// Both the residual edge count and each finite capacity fit in signed 32 bits.
constexpr int64_t kInfCap = int64_t{1} << 62;

inline bool isFiniteVec3(const cv::Vec3f& v)
{
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline bool normalizeVec3(cv::Vec3f& v)
{
    if (!isFiniteVec3(v)) {
        return false;
    }
    const double norm = std::sqrt(double(v[0]) * v[0] + double(v[1]) * v[1] + double(v[2]) * v[2]);
    if (!std::isfinite(norm) || norm < 1e-8) {
        return false;
    }
    const float inv = static_cast<float>(1.0 / norm);
    v[0] *= inv;
    v[1] *= inv;
    v[2] *= inv;
    return true;
}

// Returns the component index for column c (or 0 if component_ranges is empty).
int columnComponent(int c, const std::vector<std::pair<int, int>>& component_ranges)
{
    if (component_ranges.empty()) {
        return 0;
    }
    for (int i = 0; i < static_cast<int>(component_ranges.size()); ++i) {
        if (c >= component_ranges[i].first && c < component_ranges[i].second) {
            return i;
        }
    }
    return -1;
}

inline bool sameComponent(int c1, int c2, const std::vector<std::pair<int, int>>& component_ranges)
{
    if (component_ranges.empty()) {
        return true;
    }
    const int id1 = columnComponent(c1, component_ranges);
    return id1 >= 0 && id1 == columnComponent(c2, component_ranges);
}

class CsrDinic {
public:
    struct RawEdge {
        int32_t u;
        int32_t v;
        int64_t cap_uv;
        int64_t cap_vu;
    };

    struct Edge {
        int32_t to;
        int32_t rev;
        int64_t cap;
    };

    explicit CsrDinic(int32_t num_nodes) : n_(num_nodes) {}

    void reserveEdges(std::size_t count)
    {
        raw_.reserve(count);
    }

    void addDirected(int32_t u, int32_t v, int64_t cap)
    {
        if (cap <= 0) {
            return;
        }
        raw_.push_back({u, v, cap, 0});
    }

    void addSymmetric(int32_t u, int32_t v, int64_t cap)
    {
        if (cap <= 0) {
            return;
        }
        raw_.push_back({u, v, cap, cap});
    }

    void build()
    {
        if (raw_.size() > std::numeric_limits<int32_t>::max() / 2) {
            throw std::length_error("Too many graph edges, reduce tile size or search radius");
        }
        head_.assign(static_cast<std::size_t>(n_) + 1, 0);
        for (const auto& e : raw_) {
            ++head_[static_cast<std::size_t>(e.u) + 1];
            ++head_[static_cast<std::size_t>(e.v) + 1];
        }
        for (int32_t i = 0; i < n_; ++i) {
            head_[static_cast<std::size_t>(i) + 1] += head_[static_cast<std::size_t>(i)];
        }
        edges_.resize(static_cast<std::size_t>(head_[static_cast<std::size_t>(n_)]));
        std::vector<int32_t> cur(head_.begin(), head_.begin() + n_);
        for (const auto& e : raw_) {
            const int32_t idx_u = cur[static_cast<std::size_t>(e.u)]++;
            const int32_t idx_v = cur[static_cast<std::size_t>(e.v)]++;
            edges_[static_cast<std::size_t>(idx_u)] = {e.v, idx_v, e.cap_uv};
            edges_[static_cast<std::size_t>(idx_v)] = {e.u, idx_u, e.cap_vu};
        }
        raw_.clear();
        raw_.shrink_to_fit();
    }

    int64_t maxFlow(int32_t s, int32_t t)
    {
        level_.assign(static_cast<std::size_t>(n_), -1);
        iter_.assign(static_cast<std::size_t>(n_), 0);
        queue_.resize(static_cast<std::size_t>(n_));

        int64_t total_flow = 0;
        while (bfs(s, t)) {
            for (int32_t i = 0; i < n_; ++i) {
                iter_[static_cast<std::size_t>(i)] = head_[static_cast<std::size_t>(i)];
            }
            while (true) {
                const int64_t pushed = dfs(s, t, kInfCap - total_flow);
                if (pushed == 0) {
                    break;
                }
                total_flow += pushed;
                if (total_flow == kInfCap) {
                    return total_flow;
                }
            }
        }
        return total_flow;
    }

    [[nodiscard]] bool inSourceSet(int32_t node) const
    {
        return level_[static_cast<std::size_t>(node)] >= 0;
    }

private:
    bool bfs(int32_t s, int32_t t)
    {
        std::fill(level_.begin(), level_.end(), -1);
        int32_t qh = 0;
        int32_t qt = 0;
        level_[static_cast<std::size_t>(s)] = 0;
        queue_[static_cast<std::size_t>(qt++)] = s;
        while (qh < qt) {
            const int32_t u = queue_[static_cast<std::size_t>(qh++)];
            const int32_t next_lvl = level_[static_cast<std::size_t>(u)] + 1;
            const int32_t begin = head_[static_cast<std::size_t>(u)];
            const int32_t end = head_[static_cast<std::size_t>(u) + 1];
            for (int32_t ei = begin; ei < end; ++ei) {
                const Edge& e = edges_[static_cast<std::size_t>(ei)];
                if (e.cap > 0 && level_[static_cast<std::size_t>(e.to)] < 0) {
                    level_[static_cast<std::size_t>(e.to)] = next_lvl;
                    queue_[static_cast<std::size_t>(qt++)] = e.to;
                }
            }
        }
        return level_[static_cast<std::size_t>(t)] >= 0;
    }

    int64_t dfs(int32_t u, int32_t t, int64_t pushed)
    {
        if (u == t || pushed == 0) {
            return pushed;
        }
        const int32_t end = head_[static_cast<std::size_t>(u) + 1];
        const int32_t target_lvl = level_[static_cast<std::size_t>(u)] + 1;
        for (int32_t& ei = iter_[static_cast<std::size_t>(u)]; ei < end; ++ei) {
            Edge& e = edges_[static_cast<std::size_t>(ei)];
            if (e.cap > 0 && level_[static_cast<std::size_t>(e.to)] == target_lvl) {
                const int64_t tr = dfs(e.to, t, std::min(pushed, e.cap));
                if (tr > 0) {
                    e.cap -= tr;
                    edges_[static_cast<std::size_t>(e.rev)].cap += tr;
                    return tr;
                }
            }
        }
        return 0;
    }

    int32_t n_ = 0;
    std::vector<RawEdge> raw_;
    std::vector<int32_t> head_;
    std::vector<Edge> edges_;
    std::vector<int32_t> level_;
    std::vector<int32_t> iter_;
    std::vector<int32_t> queue_;
};

inline int32_t scaleCost(double value)
{
    const double scaled = std::round(value * double(kCostScale));
    if (!std::isfinite(scaled) || std::abs(scaled) > std::numeric_limits<int32_t>::max() / 2) {
        throw std::invalid_argument("Cost outside the supported fixed-point range");
    }
    return static_cast<int32_t>(scaled);
}

struct SubgridResult {
    std::vector<int32_t> layers;  // (r1-r0) * (c1-c0), -1 for invalid
    int64_t flow = 0;
};

SubgridResult solveSubgridExact(
    int full_width,
    int num_layers,
    const float* unary_costs,
    const uint8_t* valid_mask,
    int r0,
    int r1,
    int c0,
    int c1,
    int max_step_delta,
    float smooth_weight,
    const int32_t* pinned_global,
    const std::vector<int32_t>* pinned_local,
    const std::vector<std::pair<int, int>>& component_ranges)
{
    const int sh = r1 - r0;
    const int sw = c1 - c0;
    SubgridResult res;
    res.layers.assign(static_cast<std::size_t>(sh) * static_cast<std::size_t>(sw), -1);

    if (sh <= 0 || sw <= 0 || num_layers <= 0) {
        return res;
    }

    std::vector<int32_t> vid(static_cast<std::size_t>(sh) * static_cast<std::size_t>(sw), -1);
    std::vector<std::pair<int, int>> id_to_rc;
    id_to_rc.reserve(static_cast<std::size_t>(sh) * static_cast<std::size_t>(sw));
    const std::size_t max_vertices = (std::numeric_limits<int32_t>::max() - 2) / num_layers;

    for (int lr = 0; lr < sh; ++lr) {
        const int r = r0 + lr;
        for (int lc = 0; lc < sw; ++lc) {
            const int c = c0 + lc;
            const std::size_t gidx = static_cast<std::size_t>(r) * full_width + c;
            if (valid_mask[gidx] != 0) {
                if (id_to_rc.size() >= max_vertices) {
                    throw std::length_error("Too many graph nodes, reduce tile size or search radius");
                }
                const int32_t id = static_cast<int32_t>(id_to_rc.size());
                vid[static_cast<std::size_t>(lr) * sw + lc] = id;
                id_to_rc.emplace_back(lr, lc);
            }
        }
    }

    const int32_t num_valid = static_cast<int32_t>(id_to_rc.size());
    if (num_valid == 0) {
        return res;
    }

    if (smooth_weight < 0.0f) {
        throw std::invalid_argument("Graph cut requires a nonnegative smoothness weight");
    }
    const int32_t smooth_cap = scaleCost(smooth_weight);

    if (num_layers == 1) {
        for (int32_t id = 0; id < num_valid; ++id) {
            const auto [lr, lc] = id_to_rc[static_cast<std::size_t>(id)];
            const std::size_t gidx = static_cast<std::size_t>(r0 + lr) * full_width + (c0 + lc);
            scaleCost(unary_costs[gidx]);
            res.layers[static_cast<std::size_t>(lr) * sw + lc] = 0;
        }
        return res;
    }

    const int32_t K = num_layers;
    const int32_t S = num_valid * K;
    const int32_t T = S + 1;
    const int32_t delta = std::max(0, max_step_delta);

    CsrDinic dinic(T + 1);
    // Estimate edge count: ~2K unary/mono + ~6K neighbor edges per valid vertex.
    dinic.reserveEdges(static_cast<std::size_t>(num_valid) * static_cast<std::size_t>(K) * 6);

    auto node = [K](int32_t v, int32_t k) -> int32_t {
        return v * K + k;
    };

    for (int32_t id = 0; id < num_valid; ++id) {
        const auto [lr, lc] = id_to_rc[static_cast<std::size_t>(id)];
        const int r = r0 + lr;
        const int c = c0 + lc;
        const std::size_t gidx = static_cast<std::size_t>(r) * full_width + c;
        const std::size_t lidx = static_cast<std::size_t>(lr) * sw + lc;

        // Layer 0 is always in S.
        dinic.addDirected(S, node(id, 0), kInfCap);

        // Column monotonicity: (v, k) -> (v, k - 1) cap +INF.
        for (int32_t k = 1; k < K; ++k) {
            dinic.addDirected(node(id, k), node(id, k - 1), kInfCap);
        }

        int32_t pin = -1;
        if (pinned_global != nullptr && pinned_global[gidx] >= 0) {
            pin = pinned_global[gidx];
        } else if (pinned_local != nullptr && (*pinned_local)[lidx] >= 0) {
            pin = (*pinned_local)[lidx];
        }

        if (pin >= 0) {
            if (pin > 0) {
                dinic.addDirected(S, node(id, pin), kInfCap);
            }
            if (pin + 1 < K) {
                dinic.addDirected(node(id, pin + 1), T, kInfCap);
            }
        }

        // Telescoping unary weights: c(v, k) = E(v, k) - E(v, k - 1) for k >= 1.
        const float* costs = unary_costs + gidx * static_cast<std::size_t>(K);
        int32_t prev_cost = scaleCost(costs[0]);
        for (int32_t k = 1; k < K; ++k) {
            const int32_t cur_cost = scaleCost(costs[k]);
            const int32_t diff = cur_cost - prev_cost;
            prev_cost = cur_cost;
            if (diff < 0) {
                dinic.addDirected(S, node(id, k), -diff);
            } else if (diff > 0) {
                dinic.addDirected(node(id, k), T, diff);
            }
        }
    }

    // 4-connected neighbor edges (right and down so each undirected pair is added once).
    for (int lr = 0; lr < sh; ++lr) {
        const int r = r0 + lr;
        for (int lc = 0; lc < sw; ++lc) {
            const int c = c0 + lc;
            const int32_t u = vid[static_cast<std::size_t>(lr) * sw + lc];
            if (u < 0) {
                continue;
            }
            const std::array<std::pair<int, int>, 2> nbrs = {{{lr, lc + 1}, {lr + 1, lc}}};
            for (const auto& [nr, nc] : nbrs) {
                if (nr >= sh || nc >= sw) {
                    continue;
                }
                const int gc_n = c0 + nc;
                if (nr == lr && !sameComponent(c, gc_n, component_ranges)) {
                    continue;
                }
                const int32_t v = vid[static_cast<std::size_t>(nr) * sw + nc];
                if (v < 0) {
                    continue;
                }

                // Hard Lipschitz constraint: |k*(u) - k*(v)| <= delta.
                if (delta < K) {
                    for (int32_t k = delta; k < K; ++k) {
                        dinic.addDirected(node(u, k), node(v, k - delta), kInfCap);
                        dinic.addDirected(node(v, k), node(u, k - delta), kInfCap);
                    }
                }

                // Soft L1 smoothness: smooth_cap * |k*(u) - k*(v)|.
                if (smooth_cap > 0) {
                    for (int32_t k = 1; k < K; ++k) {
                        dinic.addSymmetric(node(u, k), node(v, k), smooth_cap);
                    }
                }
            }
        }
    }

    dinic.build();
    res.flow = dinic.maxFlow(S, T);
    if (res.flow == kInfCap) {
        if (!pinned_local) {
            throw std::invalid_argument("Pinned layers violate the neighbor step limit");
        }
        return res;
    }

    for (int32_t id = 0; id < num_valid; ++id) {
        const auto [lr, lc] = id_to_rc[static_cast<std::size_t>(id)];
        int32_t best_k = 0;
        for (int32_t k = K - 1; k >= 0; --k) {
            if (dinic.inSourceSet(node(id, k))) {
                best_k = k;
                break;
            }
        }
        res.layers[static_cast<std::size_t>(lr) * sw + lc] = best_k;
    }

    return res;
}

// Repair incompatible tile seams with the midpoint of the two Lipschitz envelopes.
void enforceLipschitz(
    std::vector<int32_t>& result,
    int height,
    int width,
    int num_layers,
    int max_step_delta,
    const int32_t* pinned_layer,
    const std::vector<std::pair<int, int>>& component_ranges)
{
    const int32_t delta = std::max(0, max_step_delta);
    if (delta >= num_layers || height <= 0 || width <= 0 || num_layers <= 1) {
        return;
    }
    const std::size_t total = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    constexpr std::array<std::pair<int, int>, 4> kDirs = {{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};

    // Upper Lipschitz envelope: u(v) = min_w (init(w) + delta * dist(v, w)).
    auto computeUpperEnvelope = [&](const std::vector<int32_t>& init) -> std::vector<int32_t> {
        std::vector<int32_t> env = init;
        std::vector<std::vector<std::size_t>> buckets(static_cast<std::size_t>(num_layers));
        for (std::size_t idx = 0; idx < total; ++idx) {
            if (result[idx] >= 0) {
                env[idx] = std::clamp(env[idx], 0, num_layers - 1);
                buckets[static_cast<std::size_t>(env[idx])].push_back(idx);
            }
        }
        for (int32_t lvl = 0; lvl < num_layers; ++lvl) {
            const std::size_t bidx = static_cast<std::size_t>(lvl);
            for (std::size_t bi = 0; bi < buckets[bidx].size(); ++bi) {
                const std::size_t idx = buckets[bidx][bi];
                if (env[idx] < lvl) {
                    continue;
                }
                const int r = static_cast<int>(idx / static_cast<std::size_t>(width));
                const int c = static_cast<int>(idx % static_cast<std::size_t>(width));
                const int32_t next_lvl = std::min(num_layers - 1, lvl + delta);
                for (const auto& [dr, dc] : kDirs) {
                    const int nr = r + dr;
                    const int nc = c + dc;
                    if (nr < 0 || nr >= height || nc < 0 || nc >= width) {
                        continue;
                    }
                    if (dr == 0 && !sameComponent(c, nc, component_ranges)) {
                        continue;
                    }
                    const std::size_t nidx = static_cast<std::size_t>(nr) * width + nc;
                    if (result[nidx] < 0) {
                        continue;
                    }
                    if (env[nidx] > next_lvl) {
                        env[nidx] = next_lvl;
                        buckets[static_cast<std::size_t>(next_lvl)].push_back(nidx);
                    }
                }
            }
        }
        return env;
    };

    // Lower Lipschitz envelope: l(v) = max_w (init(w) - delta * dist(v, w)).
    auto computeLowerEnvelope = [&](const std::vector<int32_t>& init) -> std::vector<int32_t> {
        std::vector<int32_t> env = init;
        std::vector<std::vector<std::size_t>> buckets(static_cast<std::size_t>(num_layers));
        for (std::size_t idx = 0; idx < total; ++idx) {
            if (result[idx] >= 0) {
                env[idx] = std::clamp(env[idx], 0, num_layers - 1);
                buckets[static_cast<std::size_t>(env[idx])].push_back(idx);
            }
        }
        for (int32_t lvl = num_layers - 1; lvl >= 0; --lvl) {
            const std::size_t bidx = static_cast<std::size_t>(lvl);
            for (std::size_t bi = 0; bi < buckets[bidx].size(); ++bi) {
                const std::size_t idx = buckets[bidx][bi];
                if (env[idx] > lvl) {
                    continue;
                }
                const int r = static_cast<int>(idx / static_cast<std::size_t>(width));
                const int c = static_cast<int>(idx % static_cast<std::size_t>(width));
                const int32_t next_lvl = std::max<int32_t>(0, lvl - delta);
                for (const auto& [dr, dc] : kDirs) {
                    const int nr = r + dr;
                    const int nc = c + dc;
                    if (nr < 0 || nr >= height || nc < 0 || nc >= width) {
                        continue;
                    }
                    if (dr == 0 && !sameComponent(c, nc, component_ranges)) {
                        continue;
                    }
                    const std::size_t nidx = static_cast<std::size_t>(nr) * width + nc;
                    if (result[nidx] < 0) {
                        continue;
                    }
                    if (env[nidx] < next_lvl) {
                        env[nidx] = next_lvl;
                        buckets[static_cast<std::size_t>(next_lvl)].push_back(nidx);
                    }
                }
            }
        }
        return env;
    };

    std::vector<int32_t> base = result;
    if (pinned_layer != nullptr) {
        bool has_pin = false;
        std::vector<int32_t> pin_hi_init(total, num_layers - 1);
        std::vector<int32_t> pin_lo_init(total, 0);
        for (std::size_t idx = 0; idx < total; ++idx) {
            if (result[idx] >= 0 && pinned_layer[idx] >= 0) {
                const int32_t p = pinned_layer[idx];
                pin_hi_init[idx] = p;
                pin_lo_init[idx] = p;
                has_pin = true;
            }
        }
        if (has_pin) {
            const auto u_pin = computeUpperEnvelope(pin_hi_init);
            const auto l_pin = computeLowerEnvelope(pin_lo_init);
            for (std::size_t idx = 0; idx < total; ++idx) {
                if (result[idx] < 0) {
                    continue;
                }
                if (l_pin[idx] > u_pin[idx]) {
                    throw std::invalid_argument("Pinned layers violate the neighbor step limit");
                }
                base[idx] = std::clamp(base[idx], l_pin[idx], u_pin[idx]);
            }
        }
    }

    // Symmetric midpoint floor((u + l) / 2) is provably delta-Lipschitz on every edge
    // and preserves every mutually feasible pin exactly.
    const auto u = computeUpperEnvelope(base);
    const auto l = computeLowerEnvelope(base);
    for (std::size_t idx = 0; idx < total; ++idx) {
        if (result[idx] >= 0) {
            result[idx] = std::clamp((u[idx] + l[idx]) / 2, 0, num_layers - 1);
        }
    }
}

// Normalize raw volume samples according to dtype into [0, 1].
inline float normalizeByDtype(float val, const vcr::ElementType& type)
{
    if (!std::isfinite(val)) {
        return 0.0f;
    }
    if (type.kind == 'u' && type.itemsize == 1) {
        return std::clamp(val / 255.0f, 0.0f, 1.0f);
    }
    if (type.kind == 'u' && type.itemsize == 2) {
        return std::clamp(val / 65535.0f, 0.0f, 1.0f);
    }
    if (type.kind == 'f') {
        return std::clamp(val, 0.0f, 1.0f);
    }
    return std::clamp(val, 0.0f, 1.0f);
}

// Compute robust [p05, p99] normalization bounds over finite samples for CT modes.
std::pair<float, float> computeCtRange(const std::vector<float>& values, const vcr::ElementType& type)
{
    std::vector<float> finite_vals;
    const std::size_t total = values.size();
    const std::size_t stride = std::max<std::size_t>(1, total / 200000);
    finite_vals.reserve(std::min<std::size_t>(total, 200000));
    for (std::size_t i = 0; i < total; i += stride) {
        if (std::isfinite(values[i])) {
            finite_vals.push_back(values[i]);
        }
    }
    if (finite_vals.size() < 16) {
        if (type.kind == 'u' && type.itemsize == 1) {
            return {0.0f, 255.0f};
        }
        if (type.kind == 'u' && type.itemsize == 2) {
            return {0.0f, 65535.0f};
        }
        return {0.0f, 1.0f};
    }
    const std::size_t i05 = finite_vals.size() / 20;
    const std::size_t i99 = (finite_vals.size() * 99) / 100;
    std::nth_element(finite_vals.begin(), finite_vals.begin() + static_cast<std::ptrdiff_t>(i05), finite_vals.end());
    const float lo = finite_vals[i05];
    std::nth_element(finite_vals.begin(), finite_vals.begin() + static_cast<std::ptrdiff_t>(i99), finite_vals.end());
    const float hi = finite_vals[i99];
    if (hi - lo < 1e-4f) {
        return {lo, lo + 1.0f};
    }
    return {lo, hi};
}

}  // namespace

SnapMode parseSnapMode(const std::string& name)
{
    if (name == "prediction" || name == "pred") {
        return SnapMode::Prediction;
    }
    if (name == "ct-peak" || name == "ct_peak" || name == "peak") {
        return SnapMode::CtPeak;
    }
    if (name == "ct-recto" || name == "ct_recto" || name == "recto") {
        return SnapMode::CtRecto;
    }
    throw std::invalid_argument("Unknown snap mode: " + name + " (expected prediction, ct-peak, or ct-recto)");
}

const char* snapModeName(SnapMode mode)
{
    switch (mode) {
        case SnapMode::Prediction:
            return "prediction";
        case SnapMode::CtPeak:
            return "ct-peak";
        case SnapMode::CtRecto:
            return "ct-recto";
    }
    return "prediction";
}

nlohmann::json SnapReport::toJson() const
{
    return nlohmann::json{
        {"valid_vertices", valid_vertices},
        {"snapped_vertices", snapped_vertices},
        {"before_mean_signal", before_mean_signal},
        {"after_mean_signal", after_mean_signal},
        {"before_on_sheet_frac", before_on_sheet_frac},
        {"after_on_sheet_frac", after_on_sheet_frac},
        {"mean_abs_shift_voxels", mean_abs_shift_voxels},
        {"p95_abs_shift_voxels", p95_abs_shift_voxels},
        {"max_abs_shift_voxels", max_abs_shift_voxels},
        {"max_neighbor_step_layers", max_neighbor_step_layers},
        {"max_neighbor_step_voxels", max_neighbor_step_voxels},
        {"elapsed_seconds", elapsed_seconds},
    };
}

ConsistentNormalField computeConsistentNormals(const QuadSurface& surface)
{
    const cv::Mat_<cv::Vec3f>* pts = surface.rawPointsPtr();
    const int H = pts->rows;
    const int W = pts->cols;

    ConsistentNormalField out;
    out.normals = cv::Mat_<cv::Vec3f>(H, W, cv::Vec3f(NAN, NAN, NAN));
    out.valid = cv::Mat_<uint8_t>(H, W, uint8_t(0));
    if (H == 0 || W == 0) {
        return out;
    }

    // Build vcr::grid::Surface with patchNormalFallback = true (matching vc_render_tifxyz).
    std::vector<uint8_t> grid_valid;
    const vcr::grid::Vertices verts = surface.gridVertices(grid_valid, pts);
    vcr::grid::SurfaceOptions grid_opts = surface.gridOptions();
    grid_opts.patchNormalFallback = true;
    grid_opts.vertexNormals = (grid_opts.interpolation == vcr::grid::Interpolation::Linear);
    vcr::grid::Surface grid_surf(verts, std::move(grid_opts));

    vcr::grid::Raster raster;
    raster.x0 = 0.0;
    raster.y0 = 0.0;
    raster.sx = 1.0;
    raster.sy = 1.0;
    raster.width = W;
    raster.height = H;

    std::vector<float> sampled_normals(static_cast<std::size_t>(H) * W * 3, NAN);
    grid_surf.resample(raster, nullptr, sampled_normals.data());

    const auto& comps = surface.components();

    auto isPtValid = [&](int r, int c) -> bool {
        if (r < 0 || r >= H || c < 0 || c >= W) {
            return false;
        }
        return vc::geometry::validSurfacePoint((*pts)(r, c));
    };

    // Populate initial unit normals from vcr::grid::Surface, with finite-difference fallback
    // for valid vertices that do not belong to a full 2x2 valid quad.
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            if (!isPtValid(r, c)) {
                continue;
            }
            const std::size_t base = (static_cast<std::size_t>(r) * W + c) * 3;
            cv::Vec3f n(sampled_normals[base], sampled_normals[base + 1], sampled_normals[base + 2]);
            if (normalizeVec3(n)) {
                out.normals(r, c) = n;
                out.valid(r, c) = 1;
                continue;
            }

            // Finite-difference fallback tangent cross product (col_tangent x row_tangent).
            cv::Vec3f du(0, 0, 0);
            bool has_u = false;
            const bool has_left = isPtValid(r, c - 1) && sameComponent(c, c - 1, comps);
            const bool has_right = isPtValid(r, c + 1) && sameComponent(c, c + 1, comps);
            if (has_left && has_right) {
                du = (*pts)(r, c + 1) - (*pts)(r, c - 1);
                has_u = true;
            } else if (has_right) {
                du = (*pts)(r, c + 1) - (*pts)(r, c);
                has_u = true;
            } else if (has_left) {
                du = (*pts)(r, c) - (*pts)(r, c - 1);
                has_u = true;
            }

            cv::Vec3f dv(0, 0, 0);
            bool has_v = false;
            const bool has_up = isPtValid(r - 1, c);
            const bool has_down = isPtValid(r + 1, c);
            if (has_up && has_down) {
                dv = (*pts)(r + 1, c) - (*pts)(r - 1, c);
                has_v = true;
            } else if (has_down) {
                dv = (*pts)(r + 1, c) - (*pts)(r, c);
                has_v = true;
            } else if (has_up) {
                dv = (*pts)(r, c) - (*pts)(r - 1, c);
                has_v = true;
            }

            if (has_u && has_v) {
                cv::Vec3f cross = du.cross(dv);
                if (normalizeVec3(cross)) {
                    out.normals(r, c) = cross;
                    out.valid(r, c) = 1;
                }
            }
        }
    }

    std::vector<uint8_t> visited(static_cast<std::size_t>(H) * W, 0);
    std::queue<std::pair<int, int>> q;
    constexpr std::array<std::pair<int, int>, 4> kDirs = {{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};

    for (int sr = 0; sr < H; ++sr) {
        for (int sc = 0; sc < W; ++sc) {
            const std::size_t sidx = static_cast<std::size_t>(sr) * W + sc;
            if (visited[sidx] || !out.valid(sr, sc)) {
                continue;
            }
            visited[sidx] = 1;
            q.emplace(sr, sc);

            while (!q.empty()) {
                const auto [r, c] = q.front();
                q.pop();
                const cv::Vec3f nu = out.normals(r, c);

                for (const auto& [dr, dc] : kDirs) {
                    const int nr = r + dr;
                    const int nc = c + dc;
                    if (nr < 0 || nr >= H || nc < 0 || nc >= W) {
                        continue;
                    }
                    if (dr == 0 && !sameComponent(c, nc, comps)) {
                        continue;
                    }
                    const std::size_t nidx = static_cast<std::size_t>(nr) * W + nc;
                    if (visited[nidx] || !isPtValid(nr, nc)) {
                        continue;
                    }
                    if (out.valid(nr, nc)) {
                        cv::Vec3f& nv = out.normals(nr, nc);
                        if (nu.dot(nv) < 0.0f) {
                            nv = -nv;
                        }
                    } else {
                        out.normals(nr, nc) = nu;
                        out.valid(nr, nc) = 1;
                    }
                    visited[nidx] = 1;
                    q.emplace(nr, nc);
                }
            }
        }
    }

    return out;
}

std::vector<int32_t> solveOptimalSurfaceGrid(
    int height,
    int width,
    int num_layers,
    const float* unary_costs,
    const uint8_t* valid_mask,
    const GridSolveOptions& options,
    const int32_t* pinned_layer,
    const std::vector<std::pair<int, int>>& component_ranges)
{
    const std::size_t total_px = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    std::vector<int32_t> result(total_px, -1);
    if (height <= 0 || width <= 0 || num_layers <= 0 || unary_costs == nullptr || valid_mask == nullptr) {
        return result;
    }

    // Greedy per-vertex argmin baseline (for A/B comparisons).
    if (options.greedy_baseline) {
        for (std::size_t i = 0; i < total_px; ++i) {
            if (valid_mask[i] == 0) {
                continue;
            }
            if (pinned_layer != nullptr && pinned_layer[i] >= 0) {
                result[i] = std::clamp(pinned_layer[i], 0, num_layers - 1);
                continue;
            }
            const float* costs = unary_costs + i * static_cast<std::size_t>(num_layers);
            int32_t best_k = 0;
            float best_c = costs[0];
            for (int32_t k = 1; k < num_layers; ++k) {
                if (costs[k] < best_c) {
                    best_c = costs[k];
                    best_k = k;
                }
            }
            result[i] = best_k;
        }
        return result;
    }

    std::size_t valid_count = 0;
    for (std::size_t i = 0; i < total_px; ++i) {
        if (valid_mask[i] != 0) {
            if (pinned_layer && pinned_layer[i] >= num_layers) {
                throw std::invalid_argument("Pinned layer outside the search range");
            }
            ++valid_count;
        }
    }
    if (valid_count == 0) {
        return result;
    }

    const int tile_size = options.tile_size;
    const bool use_global = (tile_size <= 0) ||
                            (height <= tile_size && width <= tile_size) ||
                            (valid_count <= static_cast<std::size_t>(tile_size) * static_cast<std::size_t>(tile_size));

    if (use_global) {
        auto sub = solveSubgridExact(
            width, num_layers, unary_costs, valid_mask,
            0, height, 0, width,
            options.max_step_delta, options.smooth_weight,
            pinned_layer, nullptr, component_ranges);
        return sub.layers;
    }

    // Tiled solve with deterministic seam pinning and overlap halo.
    const int overlap = std::max(0, options.tile_overlap);
    const int tiles_y = (height + tile_size - 1) / tile_size;
    const int tiles_x = (width + tile_size - 1) / tile_size;
    bool had_unpinned_fallback = false;

    for (int ty = 0; ty < tiles_y; ++ty) {
        const int r0 = ty * tile_size;
        const int r1 = std::min(height, r0 + tile_size);
        for (int tx = 0; tx < tiles_x; ++tx) {
            const int c0 = tx * tile_size;
            const int c1 = std::min(width, c0 + tile_size);

            // Include a 1-pixel border on top/left (if already solved) to pin the seam,
            // plus full lookahead halo on bottom/right.
            const int hr0 = (r0 > 0) ? (r0 - 1) : 0;
            const int hc0 = (c0 > 0) ? (c0 - 1) : 0;
            const int hr1 = std::min(height, r1 + overlap);
            const int hc1 = std::min(width, c1 + overlap);
            const int sh = hr1 - hr0;
            const int sw = hc1 - hc0;

            std::vector<int32_t> seam_pins(static_cast<std::size_t>(sh) * sw, -1);
            if (r0 > 0) {
                for (int c = c0; c < c1; ++c) {
                    const int32_t prev_k = result[static_cast<std::size_t>(r0 - 1) * width + c];
                    if (prev_k >= 0) {
                        seam_pins[static_cast<std::size_t>(0) * sw + (c - hc0)] = prev_k;
                    }
                }
            }
            if (c0 > 0) {
                for (int r = r0; r < r1; ++r) {
                    const int32_t prev_k = result[static_cast<std::size_t>(r) * width + (c0 - 1)];
                    if (prev_k >= 0) {
                        seam_pins[static_cast<std::size_t>(r - hr0) * sw + 0] = prev_k;
                    }
                }
            }
            if (r0 > 0 && c0 > 0) {
                const int32_t corner_k = result[static_cast<std::size_t>(r0 - 1) * width + (c0 - 1)];
                if (corner_k >= 0) {
                    seam_pins[0] = corner_k;
                }
            }

            auto sub = solveSubgridExact(
                width, num_layers, unary_costs, valid_mask,
                hr0, hr1, hc0, hc1,
                options.max_step_delta, options.smooth_weight,
                pinned_layer, &seam_pins, component_ranges);

            if (sub.flow == kInfCap) {
                had_unpinned_fallback = true;
                const int fr0 = std::max(0, r0 - overlap);
                const int fc0 = std::max(0, c0 - overlap);
                auto fallback = solveSubgridExact(
                    width, num_layers, unary_costs, valid_mask,
                    fr0, hr1, fc0, hc1,
                    options.max_step_delta, options.smooth_weight,
                    pinned_layer, nullptr, component_ranges);
                const int fsw = hc1 - fc0;
                for (int r = r0; r < r1; ++r) {
                    for (int c = c0; c < c1; ++c) {
                        const std::size_t gidx = static_cast<std::size_t>(r) * width + c;
                        if (valid_mask[gidx] != 0) {
                            result[gidx] = fallback.layers[static_cast<std::size_t>(r - fr0) * fsw + (c - fc0)];
                        }
                    }
                }
            } else {
                for (int r = r0; r < r1; ++r) {
                    for (int c = c0; c < c1; ++c) {
                        const std::size_t gidx = static_cast<std::size_t>(r) * width + c;
                        if (valid_mask[gidx] != 0) {
                            result[gidx] = sub.layers[static_cast<std::size_t>(r - hr0) * sw + (c - hc0)];
                        }
                    }
                }
            }
        }
    }

    if (had_unpinned_fallback) {
        enforceLipschitz(result, height, width, num_layers, options.max_step_delta, pinned_layer,
                         component_ranges);
    }

    return result;
}

vcr::zarr::LevelPlacement surfaceFramePlacement(int volume_base_level)
{
    if (volume_base_level < 0 || volume_base_level > 16) {
        throw std::invalid_argument("volume_base_level must be in [0, 16]");
    }
    const double factor = std::ldexp(1.0, volume_base_level);
    vcr::zarr::LevelPlacement placement;
    for (int a = 0; a < 3; ++a) {
        // Surface voxel p sits at volume level-0 coordinate (p - (f - 1) / 2) / f: the inverse of
        // the block-reduced placement level0 = f * index + (f - 1) / 2.
        placement.scale[static_cast<std::size_t>(a)] = 1.0 / factor;
        placement.offset[static_cast<std::size_t>(a)] = -(factor - 1.0) / (2.0 * factor);
    }
    return placement;
}

SnapReport snapSurface(
    QuadSurface& surface,
    const vcr::zarr::OpenedArray& volume_level,
    const vcr::zarr::LevelPlacement& working_placement,
    const SnapOptions& options,
    const cv::Mat_<uint8_t>* pinned_mask,
    cv::Mat_<float>* shifts_out)
{
    const vcr::grid::Level level = vcr::zarr::gridLevel(volume_level, working_placement);
    return snapSurface(surface, level, options, pinned_mask, shifts_out);
}

SnapReport snapSurface(
    QuadSurface& surface,
    const vcr::grid::Level& level,
    const SnapOptions& options,
    const cv::Mat_<uint8_t>* pinned_mask,
    cv::Mat_<float>* shifts_out)
{
    const auto t_start = std::chrono::steady_clock::now();

    if (options.search_radius < 0.0f) {
        throw std::invalid_argument("search_radius must be >= 0");
    }
    if (options.step <= 0.0f) {
        throw std::invalid_argument("step must be > 0");
    }
    if (options.max_step_delta < 0) {
        throw std::invalid_argument("max_step_delta must be >= 0");
    }
    if (level.array == nullptr) {
        throw std::invalid_argument("volume level array is null");
    }

    cv::Mat_<cv::Vec3f>* pts = surface.rawPointsPtr();
    const int H = pts->rows;
    const int W = pts->cols;
    const std::size_t total_px = static_cast<std::size_t>(H) * static_cast<std::size_t>(W);

    cv::Mat_<float> shifts(H, W, 0.0f);
    if (shifts_out != nullptr) {
        *shifts_out = shifts;
    }

    SnapReport report;
    if (H == 0 || W == 0) {
        report.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return report;
    }

    const ConsistentNormalField nf = computeConsistentNormals(surface);
    const uint8_t* valid_mask = nf.valid.ptr();
    report.valid_vertices = cv::countNonZero(nf.valid);
    if (report.valid_vertices == 0) {
        report.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return report;
    }

    const int half_steps = (options.search_radius > 0.0f)
        ? static_cast<int>(std::floor(double(options.search_radius) / double(options.step) + 1e-5))
        : 0;
    const int K = 2 * half_steps + 1;
    const int k0 = half_steps;
    std::vector<float> offsets(static_cast<std::size_t>(K), 0.0f);
    for (int k = 0; k < K; ++k) {
        offsets[static_cast<std::size_t>(k)] = static_cast<float>(k - k0) * options.step;
    }

    cv::Mat_<cv::Vec3f> snapped = pts->clone();
    vcr::grid::Points grid_pts;
    grid_pts.xyz = snapped.ptr<float>();
    grid_pts.normals = nf.normals.ptr<float>();
    grid_pts.width = W;
    grid_pts.height = H;

    vcr::grid::Request req;
    req.levels = {level};
    req.order = options.sample_order;
    req.offsets = offsets;
    req.pixels = valid_mask;

    const vcr::grid::Result sampled = vcr::grid::sample(grid_pts, req);

    std::vector<float> unary_costs(total_px * static_cast<std::size_t>(K), 0.0f);
    std::vector<float> scores(total_px * static_cast<std::size_t>(K), 0.0f);
    std::vector<double> kernel{1.0};
    if (options.signal_sigma > 0.0f) {
        const double sigma_layers = double(options.signal_sigma);
        const int rad = std::max(1, static_cast<int>(std::ceil(3.0 * sigma_layers)));
        kernel.assign(static_cast<std::size_t>(2 * rad + 1), 0.0);
        for (int o = -rad; o <= rad; ++o) {
            kernel[static_cast<std::size_t>(o + rad)] = std::exp(-0.5 * (o * o) / (sigma_layers * sigma_layers));
        }
    }

    float ct_lo = 0.0f;
    float ct_hi = 1.0f;
    if (options.mode == SnapMode::CtPeak || options.mode == SnapMode::CtRecto) {
        std::tie(ct_lo, ct_hi) = computeCtRange(sampled.values, level.type);
    }
    const float ct_inv_span = 1.0f / std::max(1e-5f, ct_hi - ct_lo);

    auto signal = [&](const vcr::grid::Result& samples, std::size_t idx, int k) {
        auto intensity = [&](int layer) {
            const float raw = samples.values[static_cast<std::size_t>(layer) * total_px + idx];
            if (options.mode == SnapMode::Prediction) {
                return normalizeByDtype(raw, level.type);
            }
            return std::isfinite(raw) ? std::clamp((raw - ct_lo) * ct_inv_span, 0.0f, 1.0f) : 0.0f;
        };
        const float value = intensity(k);
        if (options.mode != SnapMode::CtRecto) {
            return value;
        }
        const float gradient = intensity(std::min(k + 1, samples.layers - 1)) - intensity(std::max(k - 1, 0));
        return 0.6f * std::clamp(2.0f * gradient, 0.0f, 1.0f) + 0.4f * value;
    };

    std::vector<float> sig_row(K);
    for (std::size_t idx = 0; idx < total_px; ++idx) {
        if (valid_mask[idx] == 0) {
            continue;
        }
        float* cost_row = unary_costs.data() + idx * static_cast<std::size_t>(K);
        for (int k = 0; k < K; ++k) {
            sig_row[k] = signal(sampled, idx, k);
        }

        float* score_row = scores.data() + idx * static_cast<std::size_t>(K);
        if (kernel.size() > 1) {
            const int rad = static_cast<int>(kernel.size() / 2);
            for (int k = 0; k < K; ++k) {
                double acc = 0.0;
                double wsum = 0.0;
                for (int o = -rad; o <= rad; ++o) {
                    const int kk = k + o;
                    if (kk < 0 || kk >= K) {
                        continue;
                    }
                    const double w = kernel[static_cast<std::size_t>(o + rad)];
                    acc += w * sig_row[kk];
                    wsum += w;
                }
                score_row[k] = static_cast<float>(acc / wsum);
            }
        } else {
            std::copy(sig_row.begin(), sig_row.end(), score_row);
        }

        for (int k = 0; k < K; ++k) {
            const float norm_t = (options.search_radius > 0.0f)
                ? (offsets[static_cast<std::size_t>(k)] / options.search_radius)
                : 0.0f;
            cost_row[k] = -score_row[k] + options.anchor_weight * norm_t * norm_t;
        }
    }

    std::vector<int32_t> pinned_layers;
    const int32_t* pinned_ptr = nullptr;
    if (pinned_mask != nullptr && pinned_mask->rows == H && pinned_mask->cols == W) {
        pinned_layers.assign(total_px, -1);
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                if ((*pinned_mask)(r, c) != 0) {
                    pinned_layers[static_cast<std::size_t>(r) * W + c] = k0;
                }
            }
        }
        pinned_ptr = pinned_layers.data();
    }

    GridSolveOptions solve_opts;
    solve_opts.max_step_delta = options.max_step_delta;
    solve_opts.smooth_weight = options.smooth_weight;
    solve_opts.tile_size = options.tile_size;
    solve_opts.tile_overlap = options.tile_overlap;
    solve_opts.greedy_baseline = options.greedy_baseline;

    const std::vector<int32_t> best_layers = solveOptimalSurfaceGrid(
        H, W, K, unary_costs.data(), valid_mask, solve_opts, pinned_ptr, surface.components());

    std::vector<float> abs_shifts;
    abs_shifts.reserve(report.valid_vertices);

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * W + c;
            if (valid_mask[idx] == 0) {
                continue;
            }
            const int32_t k_star = best_layers[idx];
            if (k_star < 0 || k_star >= K) {
                continue;
            }
            const float* score_row = scores.data() + idx * static_cast<std::size_t>(K);

            float t_star = offsets[static_cast<std::size_t>(k_star)];
            const bool is_pinned = (pinned_ptr != nullptr && pinned_ptr[idx] >= 0);
            if (options.subvoxel && !is_pinned && k_star > 0 && k_star < K - 1) {
                const float sm = score_row[k_star - 1];
                const float s0 = score_row[k_star];
                const float sp = score_row[k_star + 1];
                if (s0 > sm && s0 > sp) {
                    const float denom = sm - 2.0f * s0 + sp;
                    if (denom < -1e-7f) {
                        const float delta = std::clamp(0.5f * (sm - sp) / denom, -0.5f, 0.5f);
                        t_star = std::clamp(
                            t_star + delta * options.step,
                            -options.search_radius,
                            options.search_radius);
                    }
                }
            }

            snapped(r, c) += t_star * nf.normals(r, c);
            if (!vc::geometry::validSurfacePoint(snapped(r, c))) {
                throw std::runtime_error("Snap would produce an invalid surface point at row " +
                                         std::to_string(r) + ", column " + std::to_string(c));
            }
            shifts(r, c) = t_star;
            abs_shifts.push_back(std::abs(t_star));
            ++report.snapped_vertices;
        }
    }

    req.offsets = {0.0f};
    if (options.mode == SnapMode::CtRecto && K > 1) {
        req.offsets = {-options.step, 0.0f, options.step};
    }
    const auto after = vcr::grid::sample(grid_pts, req);
    double sum_before_sig = 0.0;
    double sum_after_sig = 0.0;
    std::size_t before_on_sheet = 0;
    std::size_t after_on_sheet = 0;
    const auto& comps = surface.components();
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * W + c;
            if (!valid_mask[idx]) {
                continue;
            }
            const float s_before = signal(sampled, idx, k0);
            const float s_after = signal(after, idx, after.layers / 2);
            sum_before_sig += s_before;
            sum_after_sig += s_after;
            before_on_sheet += s_before >= options.on_sheet_threshold;
            after_on_sheet += s_after >= options.on_sheet_threshold;

            auto measure = [&](int nr, int nc) {
                if (!nf.valid(nr, nc)) {
                    return;
                }
                const int32_t other = best_layers[static_cast<std::size_t>(nr) * W + nc];
                report.max_neighbor_step_layers = std::max(report.max_neighbor_step_layers,
                                                           std::abs(best_layers[idx] - other));
                report.max_neighbor_step_voxels = std::max(report.max_neighbor_step_voxels,
                                                           std::abs(double(shifts(r, c)) - shifts(nr, nc)));
            };
            if (c + 1 < W && sameComponent(c, c + 1, comps)) {
                measure(r, c + 1);
            }
            if (r + 1 < H) {
                measure(r + 1, c);
            }
        }
    }

    if (report.snapped_vertices > 0) {
        const double inv_n = 1.0 / static_cast<double>(report.snapped_vertices);
        report.before_mean_signal = sum_before_sig * inv_n;
        report.after_mean_signal = sum_after_sig * inv_n;
        report.before_on_sheet_frac = static_cast<double>(before_on_sheet) * inv_n;
        report.after_on_sheet_frac = static_cast<double>(after_on_sheet) * inv_n;

        double sum_shift = 0.0;
        float max_shift = 0.0f;
        for (float s : abs_shifts) {
            sum_shift += s;
            max_shift = std::max(max_shift, s);
        }
        report.mean_abs_shift_voxels = sum_shift * inv_n;
        report.max_abs_shift_voxels = max_shift;

        const std::size_t p95_idx = std::min(
            abs_shifts.size() - 1,
            static_cast<std::size_t>(std::floor(0.95 * static_cast<double>(abs_shifts.size()))));
        std::nth_element(
            abs_shifts.begin(),
            abs_shifts.begin() + static_cast<std::ptrdiff_t>(p95_idx),
            abs_shifts.end());
        report.p95_abs_shift_voxels = abs_shifts[p95_idx];
    }

    snapped.copyTo(*pts);
    surface.invalidateCache();
    report.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return report;
}

}  // namespace vc::snap
