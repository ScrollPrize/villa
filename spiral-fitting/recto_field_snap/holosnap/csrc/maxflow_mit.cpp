// SPDX-License-Identifier: MIT
// Copyright (c) 2026 HoloSnap Contributors
// Clean-room MIT C++20 implementation of:
//   1. Phase-1 Highest-Label Push-Relabel (HLPR) Exact s-t Minimum Cut
//      with Gap Heuristic + Periodic Global Relabeling (int64 capacities)
//   2. Dinic Blocking-Flow Exact Max-Flow / Min-Cut (int64 capacities)
//   3. Fused Cylindrical Ishikawa Multi-Surface Graph Builder + Solver
//   4. Batched O(N_rays * W) Pool-Adjacent-Violators (PAVA) Non-Crossing Projector

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define HOLOSNAP_API extern "C" __declspec(dllexport)
#else
#define HOLOSNAP_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct Edge {
    int32_t to;
    int32_t rev;
    int64_t cap;
};

class CSRGraph {
public:
    int32_t n = 0;
    std::vector<int32_t> row_ptr;
    std::vector<Edge> edges;

    void build(
        int32_t n_nodes,
        int64_t n_pairs,
        const int32_t* u_arr,
        const int32_t* v_arr,
        const int64_t* cap_arr,
        const int64_t* rev_cap_arr
    ) {
        n = n_nodes;
        std::vector<int32_t> deg(n, 0);
        for (int64_t i = 0; i < n_pairs; ++i) {
            int32_t u = u_arr[i];
            int32_t v = v_arr[i];
            if (u == v || (cap_arr[i] <= 0 && rev_cap_arr[i] <= 0)) {
                continue;
            }
            deg[u]++;
            deg[v]++;
        }
        row_ptr.assign(n + 1, 0);
        for (int32_t i = 0; i < n; ++i) {
            row_ptr[i + 1] = row_ptr[i] + deg[i];
        }
        edges.resize(row_ptr[n]);
        std::vector<int32_t> cur = row_ptr;
        for (int64_t i = 0; i < n_pairs; ++i) {
            int32_t u = u_arr[i];
            int32_t v = v_arr[i];
            int64_t cf = cap_arr[i] > 0 ? cap_arr[i] : 0;
            int64_t cr = rev_cap_arr[i] > 0 ? rev_cap_arr[i] : 0;
            if (u == v || (cf == 0 && cr == 0)) {
                continue;
            }
            int32_t pos_u = cur[u]++;
            int32_t pos_v = cur[v]++;
            edges[pos_u] = Edge{v, pos_v, cf};
            edges[pos_v] = Edge{u, pos_u, cr};
        }
    }
};

int64_t solve_hlpr_mincut_csr(
    CSRGraph& g,
    int32_t source,
    int32_t sink,
    uint8_t* out_in_source
) {
    const int32_t n = g.n;
    if (n <= 0 || source == sink) {
        return 0;
    }

    std::vector<int64_t> excess(n, 0);
    std::vector<int32_t> height(n, n);
    std::vector<int32_t> cur_arc(n, 0);

    // Intrusive doubly-linked list of non-terminal nodes at each height 1..n-1 for O(1) gap pruning
    std::vector<int32_t> head_h(n, -1);
    std::vector<int32_t> prev_h(n, -1);
    std::vector<int32_t> next_h(n, -1);
    int32_t highest_occupied_h = 0;

    auto list_insert = [&](int32_t u, int32_t h) {
        if (h <= 0 || h >= n) return;
        int32_t old_head = head_h[h];
        prev_h[u] = -1;
        next_h[u] = old_head;
        if (old_head != -1) {
            prev_h[old_head] = u;
        }
        head_h[h] = u;
        if (h > highest_occupied_h) {
            highest_occupied_h = h;
        }
    };

    auto list_remove = [&](int32_t u, int32_t h) {
        if (h <= 0 || h >= n) return;
        int32_t p = prev_h[u];
        int32_t nx = next_h[u];
        if (p != -1) {
            next_h[p] = nx;
        } else if (head_h[h] == u) {
            head_h[h] = nx;
        }
        if (nx != -1) {
            prev_h[nx] = p;
        }
        prev_h[u] = -1;
        next_h[u] = -1;
    };

    std::vector<std::vector<int32_t>> active_buckets(n);
    int32_t max_active_h = -1;
    std::vector<int32_t> bfs_q(n);
    const int64_t relabel_threshold = static_cast<int64_t>(g.edges.size()) + static_cast<int64_t>(n);
    int64_t work_since_relabel = 0;

    // Saturate all outgoing edges from source
    for (int32_t idx = g.row_ptr[source]; idx < g.row_ptr[source + 1]; ++idx) {
        Edge& e = g.edges[idx];
        if (e.cap > 0 && e.to != source) {
            int64_t c = e.cap;
            e.cap = 0;
            g.edges[e.rev].cap += c;
            excess[e.to] += c;
            excess[source] -= c;
        }
    }

    auto global_relabel = [&]() {
        std::fill(height.begin(), height.end(), n);
        std::fill(head_h.begin(), head_h.end(), -1);
        std::fill(prev_h.begin(), prev_h.end(), -1);
        std::fill(next_h.begin(), next_h.end(), -1);
        for (int32_t h = 0; h < n; ++h) {
            active_buckets[h].clear();
        }
        highest_occupied_h = 0;
        max_active_h = -1;
        work_since_relabel = 0;

        height[sink] = 0;
        int32_t qh = 0, qt = 0;
        bfs_q[qt++] = sink;

        while (qh < qt) {
            int32_t v = bfs_q[qh++];
            int32_t nh = height[v] + 1;
            if (nh >= n) continue;
            for (int32_t idx = g.row_ptr[v]; idx < g.row_ptr[v + 1]; ++idx) {
                const Edge& ew = g.edges[idx];
                int32_t u = ew.to;
                if (u != source && height[u] == n && g.edges[ew.rev].cap > 0) {
                    height[u] = nh;
                    cur_arc[u] = g.row_ptr[u];
                    bfs_q[qt++] = u;
                    list_insert(u, nh);
                    if (excess[u] > 0) {
                        active_buckets[nh].push_back(u);
                        if (nh > max_active_h) {
                            max_active_h = nh;
                        }
                    }
                }
            }
        }
        height[source] = n;
    };

    global_relabel();

    while (max_active_h >= 0) {
        if (active_buckets[max_active_h].empty()) {
            max_active_h--;
            continue;
        }
        int32_t u = active_buckets[max_active_h].back();
        active_buckets[max_active_h].pop_back();

        if (excess[u] <= 0 || height[u] != max_active_h || height[u] >= n) {
            continue;
        }

        const int32_t row_end = g.row_ptr[u + 1];
        while (excess[u] > 0 && height[u] < n) {
            int32_t& idx = cur_arc[u];
            while (idx < row_end) {
                Edge& e = g.edges[idx];
                if (e.cap > 0 && height[u] == height[e.to] + 1) {
                    int64_t pushed = std::min(excess[u], e.cap);
                    int32_t v = e.to;
                    bool become_active = (excess[v] == 0) && (v != source) && (v != sink) && (height[v] < n);
                    e.cap -= pushed;
                    g.edges[e.rev].cap += pushed;
                    excess[u] -= pushed;
                    excess[v] += pushed;
                    if (become_active) {
                        active_buckets[height[v]].push_back(v);
                        if (height[v] > max_active_h) {
                            max_active_h = height[v];
                        }
                    }
                    if (excess[u] == 0) {
                        break;
                    }
                }
                ++idx;
            }

            if (excess[u] > 0) {
                int32_t old_h = height[u];
                list_remove(u, old_h);

                int32_t min_nh = n;
                for (int32_t j = g.row_ptr[u]; j < row_end; ++j) {
                    const Edge& e = g.edges[j];
                    if (e.cap > 0 && e.to != source && height[e.to] + 1 < min_nh) {
                        min_nh = height[e.to] + 1;
                    }
                }
                work_since_relabel += (row_end - g.row_ptr[u]) + 8;

                if (head_h[old_h] == -1 && old_h > 0 && old_h < n) {
                    // Gap at old_h: lift all nodes at heights old_h+1 .. highest_occupied_h to n
                    for (int32_t h = old_h + 1; h <= highest_occupied_h; ++h) {
                        int32_t w = head_h[h];
                        while (w != -1) {
                            int32_t nxt = next_h[w];
                            prev_h[w] = -1;
                            next_h[w] = -1;
                            height[w] = n;
                            w = nxt;
                        }
                        head_h[h] = -1;
                        active_buckets[h].clear();
                    }
                    highest_occupied_h = old_h - 1;
                    height[u] = n;
                    break;
                } else {
                    height[u] = min_nh;
                    cur_arc[u] = g.row_ptr[u];
                    if (min_nh < n) {
                        list_insert(u, min_nh);
                        if (min_nh > max_active_h) {
                            max_active_h = min_nh;
                        }
                    } else {
                        break;
                    }
                }
            }
        }

        if (work_since_relabel >= relabel_threshold) {
            global_relabel();
        }
    }

    // Final exact backward BFS from sink to extract canonical V_T and V_S = V \ V_T
    if (out_in_source != nullptr) {
        std::fill(out_in_source, out_in_source + n, static_cast<uint8_t>(1));
        out_in_source[sink] = 0;
        int32_t qh = 0, qt = 0;
        bfs_q[qt++] = sink;
        while (qh < qt) {
            int32_t v = bfs_q[qh++];
            for (int32_t idx = g.row_ptr[v]; idx < g.row_ptr[v + 1]; ++idx) {
                const Edge& ew = g.edges[idx];
                int32_t u = ew.to;
                if (u != source && out_in_source[u] != 0 && g.edges[ew.rev].cap > 0) {
                    out_in_source[u] = 0;
                    bfs_q[qt++] = u;
                }
            }
        }
        out_in_source[source] = 1;
    }

    return excess[sink];
}

int64_t solve_dinic_csr(
    CSRGraph& g,
    int32_t source,
    int32_t sink,
    uint8_t* out_in_source
) {
    const int32_t n = g.n;
    std::vector<int32_t> level(n, -1);
    std::vector<int32_t> cur_arc(n, 0);
    std::vector<int32_t> bfs_q(n);

    auto bfs = [&]() -> bool {
        std::fill(level.begin(), level.end(), -1);
        level[source] = 0;
        int32_t qh = 0, qt = 0;
        bfs_q[qt++] = source;
        while (qh < qt) {
            int32_t u = bfs_q[qh++];
            if (u == sink) continue;
            for (int32_t idx = g.row_ptr[u]; idx < g.row_ptr[u + 1]; ++idx) {
                const Edge& e = g.edges[idx];
                if (e.cap > 0 && level[e.to] < 0) {
                    level[e.to] = level[u] + 1;
                    bfs_q[qt++] = e.to;
                }
            }
        }
        return level[sink] >= 0;
    };

    // Zero-recursion path-stack DFS (immune to 1 MB Windows worker-thread stack limits)
    struct PathNode {
        int32_t u;
        int32_t edge_from_parent;
    };
    std::vector<PathNode> st;
    st.reserve(4096);

    int64_t max_flow = 0;
    if (source == sink) {
        return 0;
    }
    while (bfs()) {
        for (int32_t i = 0; i < n; ++i) {
            cur_arc[i] = g.row_ptr[i];
        }
        st.clear();
        st.push_back({source, -1});
        while (!st.empty()) {
            int32_t u = st.back().u;
            if (u == sink) {
                int64_t tr = (1LL << 60);
                size_t sat_pos = 1;
                for (size_t i = 1; i < st.size(); ++i) {
                    int64_t c = g.edges[st[i].edge_from_parent].cap;
                    if (c < tr) {
                        tr = c;
                        sat_pos = i;
                    }
                }
                for (size_t i = 1; i < st.size(); ++i) {
                    Edge& e = g.edges[st[i].edge_from_parent];
                    e.cap -= tr;
                    g.edges[e.rev].cap += tr;
                }
                max_flow += tr;
                st.resize(sat_pos);
                continue;
            }
            const int32_t row_end = g.row_ptr[u + 1];
            int32_t& idx = cur_arc[u];
            bool advanced = false;
            while (idx < row_end) {
                const Edge& e = g.edges[idx];
                if (e.cap > 0 && level[e.to] == level[u] + 1) {
                    st.push_back({e.to, idx});
                    advanced = true;
                    break;
                }
                ++idx;
            }
            if (!advanced) {
                level[u] = -1;
                st.pop_back();
                if (!st.empty()) {
                    ++cur_arc[st.back().u];
                }
            }
        }
    }

    if (out_in_source != nullptr) {
        for (int32_t i = 0; i < n; ++i) {
            out_in_source[i] = (level[i] >= 0) ? 1 : 0;
        }
    }
    return max_flow;
}

}  // namespace

HOLOSNAP_API int64_t holosnap_hlpr_mincut_i64(
    int32_t n_nodes,
    int32_t source,
    int32_t sink,
    int64_t n_pairs,
    const int32_t* u_arr,
    const int32_t* v_arr,
    const int64_t* cap_arr,
    const int64_t* rev_cap_arr,
    uint8_t* out_in_source
) {
    CSRGraph g;
    g.build(n_nodes, n_pairs, u_arr, v_arr, cap_arr, rev_cap_arr);
    return solve_hlpr_mincut_csr(g, source, sink, out_in_source);
}

HOLOSNAP_API int64_t holosnap_dinic_maxflow_i64(
    int32_t n_nodes,
    int32_t source,
    int32_t sink,
    int64_t n_pairs,
    const int32_t* u_arr,
    const int32_t* v_arr,
    const int64_t* cap_arr,
    const int64_t* rev_cap_arr,
    uint8_t* out_in_source
) {
    CSRGraph g;
    g.build(n_nodes, n_pairs, u_arr, v_arr, cap_arr, rev_cap_arr);
    return solve_dinic_csr(g, source, sink, out_in_source);
}

// Fused C++20 Cylindrical Ishikawa Multi-Surface Graph Builder + HLPR Solver
// Columns indexed p = ((w * N_theta) + a) * N_z + b, for w in [0, W), a in [0, N_theta), b in [0, N_z).
// Each column has K levels (k = 0 .. K-1) encoded via M = K - 1 indicator nodes:
//   node_id(p, j) = p * M + (j - 1), for j = 1 .. K - 1.
//   source = num_cols * M, sink = num_cols * M + 1.
HOLOSNAP_API int64_t holosnap_solve_cylindrical_ishikawa_i64(
    int32_t W,
    int32_t N_theta,
    int32_t N_z,
    int32_t K,
    const int64_t* unary_costs,        // shape (W * N_theta * N_z * K), >= 0
    const int64_t* w_theta,            // shape (W * (N_theta - 1) * N_z), >= 0
    const int32_t* shift_theta,        // shape (W * (N_theta - 1) * N_z)
    const int64_t* w_seam,             // shape ((W - 1) * N_z) for (w, N_theta-1, b) <-> (w+1, 0, b), >= 0
    const int32_t* shift_seam,         // shape ((W - 1) * N_z)
    const int64_t* w_z,                // shape (W * N_theta * (N_z - 1)), >= 0
    const int32_t* shift_z,            // shape (W * N_theta * (N_z - 1))
    const int32_t* dk_min_radial,      // shape ((W - 1) * N_theta * N_z): k_{w+1} >= k_w + dk_min
    int64_t inf_cap,
    int32_t use_dinic,
    int32_t* out_labels                // shape (W * N_theta * N_z), output k_p in [0, K-1]
) {
    const int32_t num_cols = W * N_theta * N_z;
    const int32_t M = K - 1;
    if (num_cols <= 0 || M <= 0) {
        if (num_cols > 0 && out_labels != nullptr) {
            std::fill(out_labels, out_labels + num_cols, 0);
        }
        return 0;
    }

    const int32_t source = num_cols * M;
    const int32_t sink = source + 1;
    const int32_t n_nodes = sink + 1;

    std::vector<int32_t> u_vec;
    std::vector<int32_t> v_vec;
    std::vector<int64_t> cf_vec;
    std::vector<int64_t> cr_vec;

    const int64_t est_edges = static_cast<int64_t>(num_cols) * static_cast<int64_t>(5 * K);
    u_vec.reserve(est_edges);
    v_vec.reserve(est_edges);
    cf_vec.reserve(est_edges);
    cr_vec.reserve(est_edges);

    auto push_arc = [&](int32_t u, int32_t v, int64_t cf, int64_t cr) {
        if (u == v || (cf <= 0 && cr <= 0)) return;
        u_vec.push_back(u);
        v_vec.push_back(v);
        cf_vec.push_back(cf);
        cr_vec.push_back(cr);
    };

    auto col_node = [&](int32_t p, int32_t idx) -> int32_t {
        if (idx <= 0) return source;
        if (idx >= K) return sink;
        return p * M + (idx - 1);
    };

    // Accumulate terminal arcs (source -> x and x -> sink) cleanly per indicator node to reduce multi-edges
    std::vector<int64_t> src_to_node(num_cols * M, 0);
    std::vector<int64_t> node_to_snk(num_cols * M, 0);
    int64_t direct_src_to_snk = 0;

    auto add_directed = [&](int32_t u, int32_t v, int64_t cap) {
        if (cap <= 0 || u == v) return;
        if (u == source && v == sink) {
            direct_src_to_snk += cap;
        } else if (u == source && v < source) {
            src_to_node[v] += cap;
        } else if (u < source && v == sink) {
            node_to_snk[u] += cap;
        } else if (u != sink && v != source) {
            push_arc(u, v, cap, 0);
        }
    };

    // 1. Intra-column unary + prefix-ordering chains:
    //    S -> v_{p,1}: c(0)
    //    v_{p,j} -> v_{p,j+1}: c(j) forward, inf_cap reverse (v_{p,j+1} -> v_{p,j})
    //    v_{p,K-1} -> T: c(K-1)
    for (int32_t p = 0; p < num_cols; ++p) {
        const int64_t* c = unary_costs + static_cast<int64_t>(p) * K;
        src_to_node[p * M + 0] += c[0];
        for (int32_t j = 1; j < M; ++j) {
            push_arc(p * M + (j - 1), p * M + j, c[j], inf_cap);
        }
        node_to_snk[p * M + (M - 1)] += c[K - 1];
    }

    // Helper for exact shifted-L1 smoothness: alpha * |(k_p - k_q) - s|
    // Sum over m in [min(1, 1 - s), max(K - 1, K - 1 - s)] of |I(k_p >= m + s) - I(k_q >= m)|
    auto add_shifted_l1 = [&](int32_t p, int32_t q, int64_t alpha, int32_t s) {
        if (alpha <= 0) return;
        const int32_t m_lo = std::min(1, 1 - s);
        const int32_t m_hi = std::max(M, M - s);
        for (int32_t m = m_lo; m <= m_hi; ++m) {
            int32_t up = col_node(p, m + s);
            int32_t uq = col_node(q, m);
            if (up == uq) continue;
            if (up < source && uq < source) {
                push_arc(up, uq, alpha, alpha);
            } else {
                // Only valid S -> V_T direction can cross cut
                if (up == source) {
                    add_directed(source, uq, alpha);
                } else if (uq == source) {
                    add_directed(source, up, alpha);
                } else if (up == sink) {
                    add_directed(uq, sink, alpha);
                } else if (uq == sink) {
                    add_directed(up, sink, alpha);
                }
            }
        }
    };

    // 2. Interior azimuthal smoothness (w, a, b) <-> (w, a + 1, b)
    if (N_theta > 1 && w_theta != nullptr) {
        for (int32_t w = 0; w < W; ++w) {
            for (int32_t a = 0; a < N_theta - 1; ++a) {
                for (int32_t b = 0; b < N_z; ++b) {
                    int64_t eidx = (static_cast<int64_t>(w) * (N_theta - 1) + a) * N_z + b;
                    int32_t p = (w * N_theta + a) * N_z + b;
                    int32_t q = (w * N_theta + (a + 1)) * N_z + b;
                    int32_t s = (shift_theta != nullptr) ? shift_theta[eidx] : 0;
                    add_shifted_l1(p, q, w_theta[eidx], s);
                }
            }
        }
    }

    // 3. Monodromy seam stitching (w, N_theta - 1, b) <-> (w + 1, 0, b)
    if (W > 1 && w_seam != nullptr) {
        for (int32_t w = 0; w < W - 1; ++w) {
            for (int32_t b = 0; b < N_z; ++b) {
                int64_t eidx = static_cast<int64_t>(w) * N_z + b;
                int32_t p = (w * N_theta + (N_theta - 1)) * N_z + b;
                int32_t q = ((w + 1) * N_theta + 0) * N_z + b;
                int32_t s = (shift_seam != nullptr) ? shift_seam[eidx] : 0;
                add_shifted_l1(p, q, w_seam[eidx], s);
            }
        }
    }

    // 4. Axial z smoothness (w, a, b) <-> (w, a, b + 1)
    if (N_z > 1 && w_z != nullptr) {
        for (int32_t w = 0; w < W; ++w) {
            for (int32_t a = 0; a < N_theta; ++a) {
                for (int32_t b = 0; b < N_z - 1; ++b) {
                    int64_t eidx = (static_cast<int64_t>(w) * N_theta + a) * (N_z - 1) + b;
                    int32_t p = (w * N_theta + a) * N_z + b;
                    int32_t q = p + 1;
                    int32_t s = (shift_z != nullptr) ? shift_z[eidx] : 0;
                    add_shifted_l1(p, q, w_z[eidx], s);
                }
            }
        }
    }

    // 5. Hard inter-winding non-crossing arcs: k_{w+1} >= k_w + dk_min
    if (W > 1 && dk_min_radial != nullptr) {
        for (int32_t w = 0; w < W - 1; ++w) {
            for (int32_t a = 0; a < N_theta; ++a) {
                for (int32_t b = 0; b < N_z; ++b) {
                    int64_t ridx = (static_cast<int64_t>(w) * N_theta + a) * N_z + b;
                    int32_t dk = dk_min_radial[ridx];
                    int32_t p = (w * N_theta + a) * N_z + b;
                    int32_t p_up = ((w + 1) * N_theta + a) * N_z + b;
                    if (dk > 0) {
                        // Even k_p = 0 requires k_{p_up} >= dk
                        if (dk >= K) {
                            direct_src_to_snk += inf_cap;
                        } else {
                            src_to_node[p_up * M + (dk - 1)] += inf_cap;
                        }
                    }
                    for (int32_t j = 1; j <= M; ++j) {
                        int32_t j_up = j + dk;
                        if (j_up <= 0) continue;
                        if (j_up >= K) {
                            node_to_snk[p * M + (j - 1)] += inf_cap;
                        } else {
                            push_arc(p * M + (j - 1), p_up * M + (j_up - 1), inf_cap, 0);
                        }
                    }
                }
            }
        }
    }

    // Flush aggregated terminal arcs
    for (int32_t u = 0; u < num_cols * M; ++u) {
        if (src_to_node[u] > 0) {
            push_arc(source, u, src_to_node[u], 0);
        }
        if (node_to_snk[u] > 0) {
            push_arc(u, sink, node_to_snk[u], 0);
        }
    }
    if (direct_src_to_snk > 0) {
        push_arc(source, sink, direct_src_to_snk, 0);
    }

    std::vector<int64_t>().swap(src_to_node);
    std::vector<int64_t>().swap(node_to_snk);

    CSRGraph g;
    g.build(
        n_nodes,
        static_cast<int64_t>(u_vec.size()),
        u_vec.data(),
        v_vec.data(),
        cf_vec.data(),
        cr_vec.data()
    );
    std::vector<int32_t>().swap(u_vec);
    std::vector<int32_t>().swap(v_vec);
    std::vector<int64_t>().swap(cf_vec);
    std::vector<int64_t>().swap(cr_vec);

    std::vector<uint8_t> in_src(n_nodes, 0);
    int64_t flow = use_dinic
        ? solve_dinic_csr(g, source, sink, in_src.data())
        : solve_hlpr_mincut_csr(g, source, sink, in_src.data());

    if (out_labels != nullptr) {
        for (int32_t p = 0; p < num_cols; ++p) {
            int32_t k = 0;
            const int32_t base = p * M;
            for (int32_t j = 0; j < M; ++j) {
                k += static_cast<int32_t>(in_src[base + j] != 0);
            }
            out_labels[p] = k;
        }
    }
    return flow;
}

// Batched exact O(N_rays * W) Pool-Adjacent-Violators (PAVA) for strict radial separation:
//   min_r  0.5 * sum_w weight[ray, w] * (r[ray, w] - target[ray, w])^2
//   s.t.   r[ray, w + 1] - r[ray, w] >= min_gaps[ray, w]   for w = 0 .. W - 2.
HOLOSNAP_API void holosnap_pava_noncrossing_batch_f64(
    int64_t n_rays,
    int32_t W,
    const double* targets,     // shape (n_rays, W)
    const double* weights,     // optional shape (n_rays, W), nullptr => uniform 1.0
    const double* min_gaps,    // optional shape (n_rays, W - 1), nullptr => scalar d_min
    double scalar_d_min,
    double* out_radii          // shape (n_rays, W)
) {
    if (n_rays <= 0 || W <= 0) return;

    std::vector<double> stk_ws(W);
    std::vector<double> stk_wt(W);
    std::vector<int32_t> stk_len(W);
    std::vector<double> prefix_gap(W, 0.0);

    for (int64_t ray = 0; ray < n_rays; ++ray) {
        const double* t_row = targets + ray * W;
        const double* w_row = (weights != nullptr) ? (weights + ray * W) : nullptr;
        double* out_row = out_radii + ray * W;

        prefix_gap[0] = 0.0;
        if (min_gaps != nullptr) {
            const double* g_row = min_gaps + ray * (W - 1);
            for (int32_t w = 0; w < W - 1; ++w) {
                prefix_gap[w + 1] = prefix_gap[w] + g_row[w];
            }
        } else {
            for (int32_t w = 0; w < W - 1; ++w) {
                prefix_gap[w + 1] = (w + 1) * scalar_d_min;
            }
        }

        int32_t top = 0;
        for (int32_t w = 0; w < W; ++w) {
            double wt = (w_row != nullptr) ? std::max(w_row[w], 1e-12) : 1.0;
            double y = t_row[w] - prefix_gap[w];
            double ws = wt * y;
            int32_t cnt = 1;

            while (top > 0 && stk_ws[top - 1] * wt > ws * stk_wt[top - 1]) {
                --top;
                ws += stk_ws[top];
                wt += stk_wt[top];
                cnt += stk_len[top];
            }
            stk_ws[top] = ws;
            stk_wt[top] = wt;
            stk_len[top] = cnt;
            ++top;
        }

        int32_t w_idx = 0;
        for (int32_t b = 0; b < top; ++b) {
            double val = stk_ws[b] / stk_wt[b];
            int32_t cnt = stk_len[b];
            for (int32_t c = 0; c < cnt; ++c) {
                out_row[w_idx] = val + prefix_gap[w_idx];
                ++w_idx;
            }
        }
    }
}
