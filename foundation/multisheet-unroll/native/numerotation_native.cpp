// Numérotation globale des feuilles — Noyau natif C++17 haute performance (M3 Max).
// 100% déterministe, sans UB, parallélisé sans race condition.
// Contient :
//   1. num_build_nappes       : appariements symétriques mutuels (parallèles sur z) + DSU + conflits
//   2. num_split_conflicting  : coupe minimale exacte par Dinic max-flow C++17 sur toutes nappes conflictuelles
//   3. num_compute_cos_theta  : calcul rapide des pentes (gz, gx) et cos(theta) par segment
//   4. num_collect_core_votes : votes verticaux air (+1), même feuille (0), piles collées (k par boucles)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

struct DSU {
    std::vector<int32_t> p;
    explicit DSU(int32_t n) : p(n) {
        for (int32_t i = 0; i < n; ++i) p[i] = i;
    }
    int32_t find(int32_t x) {
        while (p[x] != x) {
            p[x] = p[p[x]];
            x = p[x];
        }
        return x;
    }
    void unite(int32_t a, int32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) {
            if (a < b) p[b] = a;
            else p[a] = b;
        }
    }
};

#include "core_utils.hpp"

using vesuvius::parallel_for;

inline bool coherent_ep(float e1, float e2) {
    return (e2 <= 1.6f * e1 + 1.0f) && (e1 <= 1.6f * e2 + 1.0f);
}

inline int32_t unique_match_in_col(
    const int32_t *ptr,
    const float *y_arr,
    const uint8_t *allowed,
    int64_t col,
    float y_ref,
    float arete
) {
    int32_t a = ptr[col], b = ptr[col + 1];
    int32_t found = -1;
    for (int32_t k = a; k < b; ++k) {
        if (allowed && !allowed[k]) continue;
        if (std::fabs(y_arr[k] - y_ref) <= arete) {
            if (found >= 0) return -2;
            found = k;
        }
    }
    return found;
}

// ---- Dinic Max-Flow (capacités entières) pour coupe minimale rapide en C++17
struct Dinic {
    struct Edge {
        int32_t to;
        int32_t rev;
        int32_t cap;
    };
    int32_t N;
    std::vector<std::vector<Edge>> g;
    std::vector<int32_t> level, it;

    explicit Dinic(int32_t n) : N(n), g(n), level(n), it(n) {}

    void add_edge(int32_t u, int32_t v, int32_t cap) {
        Edge a{v, static_cast<int32_t>(g[v].size()), cap};
        Edge b{u, static_cast<int32_t>(g[u].size()), 0};
        g[u].push_back(a);
        g[v].push_back(b);
    }

    bool bfs(int32_t s, int32_t t) {
        std::fill(level.begin(), level.end(), -1);
        std::vector<int32_t> q;
        q.reserve(N);
        level[s] = 0;
        q.push_back(s);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int32_t u = q[qi];
            for (const auto &e : g[u]) {
                if (e.cap > 0 && level[e.to] < 0) {
                    level[e.to] = level[u] + 1;
                    q.push_back(e.to);
                }
            }
        }
        return level[t] >= 0;
    }

    int32_t dfs(int32_t u, int32_t t, int32_t pushed) {
        if (pushed == 0 || u == t) return pushed;
        for (int32_t &cid = it[u]; cid < static_cast<int32_t>(g[u].size()); ++cid) {
            Edge &e = g[u][cid];
            if (e.cap > 0 && level[e.to] == level[u] + 1) {
                int32_t tr = dfs(e.to, t, std::min(pushed, e.cap));
                if (tr > 0) {
                    e.cap -= tr;
                    g[e.to][e.rev].cap += tr;
                    return tr;
                }
            }
        }
        return 0;
    }

    int32_t max_flow(int32_t s, int32_t t) {
        int32_t flow = 0;
        constexpr int32_t INF = 1 << 20;
        while (bfs(s, t)) {
            std::fill(it.begin(), it.end(), 0);
            while (int32_t pushed = dfs(s, t, INF)) {
                flow += pushed;
            }
        }
        return flow;
    }

    std::vector<uint8_t> reachable_from(int32_t s) const {
        std::vector<uint8_t> vis(N, 0);
        std::vector<int32_t> q;
        q.reserve(N);
        vis[s] = 1;
        q.push_back(s);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int32_t u = q[qi];
            for (const auto &e : g[u]) {
                if (e.cap > 0 && !vis[e.to]) {
                    vis[e.to] = 1;
                    q.push_back(e.to);
                }
            }
        }
        return vis;
    }
};

}  // namespace

extern "C" {

struct NumLinksHandle {
    std::vector<int32_t> edge_u;
    std::vector<int32_t> edge_v;
    std::vector<int32_t> comp_id;
    std::vector<int32_t> comp_size;
    std::vector<uint8_t> comp_conflict;
    int32_t n_comp;
};

struct NumBuildSegIn {
    const int32_t *ptr;
    const float *lo;
    const float *hi;
    const uint8_t *allowed;
    int32_t nz;
    int32_t nx;
    int32_t n_items;
    int32_t mode;      // 0 = single-face, 1 = dual-face coherent
    int32_t nthreads;
    float arete;
};

NumLinksHandle *num_build_nappes(const NumBuildSegIn *in) {
    const int32_t nz = in->nz, nx = in->nx, n = in->n_items;
    const float arete = in->arete;
    const int32_t *ptr = in->ptr;
    const float *lo = in->lo;
    const float *hi = in->hi;
    const uint8_t *allowed = in->allowed;
    const bool check_ep = (in->mode == 1 && hi != nullptr);
    const int nt = std::max(1, std::min(in->nthreads > 0 ? in->nthreads : 8, 12));

    // Recherche d'arêtes en parallèle par bandes de z (déterministe car concaténation dans l'ordre tid)
    std::vector<std::vector<std::pair<int32_t, int32_t>>> part_edges(nt);
    if (nt <= 1 || nz < nt * 2) {
        part_edges.resize(1);
        for (int32_t z = 0; z < nz; ++z) {
            for (int32_t x = 0; x < nx; ++x) {
                int64_t c1 = static_cast<int64_t>(z) * nx + x;
                int32_t a1 = ptr[c1], b1 = ptr[c1 + 1];
                if (a1 == b1) continue;
                int64_t nbrs[2] = {(x + 1 < nx) ? (c1 + 1) : -1, (z + 1 < nz) ? (c1 + nx) : -1};
                for (int dn = 0; dn < 2; ++dn) {
                    int64_t c2 = nbrs[dn];
                    if (c2 < 0 || ptr[c2] == ptr[c2 + 1]) continue;
                    for (int32_t i = a1; i < b1; ++i) {
                        if (!allowed[i]) continue;
                        int32_t k = unique_match_in_col(ptr, lo, check_ep ? nullptr : allowed, c2, lo[i], arete);
                        if (k < 0 || !allowed[k]) continue;
                        int32_t back = unique_match_in_col(ptr, lo, check_ep ? nullptr : allowed, c1, lo[k], arete);
                        if (back != i) continue;
                        if (check_ep && !coherent_ep(hi[i] - lo[i], hi[k] - lo[k])) continue;
                        part_edges[0].emplace_back(i, k);
                    }
                }
            }
        }
    } else {
        parallel_for(nz, nt, [&](int tid, int z0, int z1) {
            auto &pe = part_edges[tid];
            pe.reserve(static_cast<size_t>(n / nt) * 2 + 64);
            for (int32_t z = z0; z < z1; ++z) {
                for (int32_t x = 0; x < nx; ++x) {
                    int64_t c1 = static_cast<int64_t>(z) * nx + x;
                    int32_t a1 = ptr[c1], b1 = ptr[c1 + 1];
                    if (a1 == b1) continue;
                    int64_t nbrs[2] = {(x + 1 < nx) ? (c1 + 1) : -1, (z + 1 < nz) ? (c1 + nx) : -1};
                    for (int dn = 0; dn < 2; ++dn) {
                        int64_t c2 = nbrs[dn];
                        if (c2 < 0 || ptr[c2] == ptr[c2 + 1]) continue;
                        for (int32_t i = a1; i < b1; ++i) {
                            if (!allowed[i]) continue;
                            int32_t k = unique_match_in_col(ptr, lo, check_ep ? nullptr : allowed, c2, lo[i], arete);
                            if (k < 0 || !allowed[k]) continue;
                            int32_t back = unique_match_in_col(ptr, lo, check_ep ? nullptr : allowed, c1, lo[k], arete);
                            if (back != i) continue;
                            if (check_ep && !coherent_ep(hi[i] - lo[i], hi[k] - lo[k])) continue;
                            pe.emplace_back(i, k);
                        }
                    }
                }
            }
        });
    }

    size_t tot_e = 0;
    for (const auto &pe : part_edges) tot_e += pe.size();

    auto *H = new NumLinksHandle();
    H->edge_u.reserve(tot_e);
    H->edge_v.reserve(tot_e);
    DSU dsu(n);

    for (const auto &pe : part_edges) {
        for (const auto &uv : pe) {
            H->edge_u.push_back(uv.first);
            H->edge_v.push_back(uv.second);
            dsu.unite(uv.first, uv.second);
        }
    }

    std::vector<int32_t> root_to_id(n, -1);
    H->comp_id.assign(n, -1);
    int32_t ncomp = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (!allowed[i]) continue;
        int32_t r = dsu.find(i);
        if (root_to_id[r] < 0) root_to_id[r] = ncomp++;
        H->comp_id[i] = root_to_id[r];
    }
    H->n_comp = ncomp;
    H->comp_size.assign(ncomp, 0);
    H->comp_conflict.assign(ncomp, 0);

    for (int32_t i = 0; i < n; ++i) {
        int32_t cid = H->comp_id[i];
        if (cid >= 0) H->comp_size[cid]++;
    }

    for (int32_t z = 0; z < nz; ++z) {
        for (int32_t x = 0; x < nx; ++x) {
            int64_t c1 = static_cast<int64_t>(z) * nx + x;
            int32_t a1 = ptr[c1], b1 = ptr[c1 + 1];
            for (int32_t i = a1; i < b1; ++i) {
                int32_t ci = H->comp_id[i];
                if (ci < 0) continue;
                for (int32_t j = i + 1; j < b1; ++j) {
                    if (H->comp_id[j] == ci) H->comp_conflict[ci] = 1;
                }
            }
            int64_t nbrs[2] = {(x + 1 < nx) ? (c1 + 1) : -1, (z + 1 < nz) ? (c1 + nx) : -1};
            for (int dn = 0; dn < 2; ++dn) {
                int64_t c2 = nbrs[dn];
                if (c2 < 0) continue;
                int32_t a2 = ptr[c2], b2 = ptr[c2 + 1];
                for (int32_t i = a1; i < b1; ++i) {
                    int32_t ci = H->comp_id[i];
                    if (ci < 0 || H->comp_conflict[ci]) continue;
                    for (int32_t j = a2; j < b2; ++j) {
                        if (H->comp_id[j] == ci && std::fabs(lo[i] - lo[j]) > arete) {
                            H->comp_conflict[ci] = 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    return H;
}

void num_nappes_counts(const NumLinksHandle *H, int32_t *out3) {
    out3[0] = static_cast<int32_t>(H->edge_u.size());
    out3[1] = H->n_comp;
    out3[2] = static_cast<int32_t>(H->comp_id.size());
}

void num_nappes_copy(
    const NumLinksHandle *H,
    int32_t *edge_u,
    int32_t *edge_v,
    int32_t *comp_id,
    int32_t *comp_size,
    uint8_t *comp_conflict
) {
    if (!H->edge_u.empty()) {
        std::memcpy(edge_u, H->edge_u.data(), H->edge_u.size() * sizeof(int32_t));
        std::memcpy(edge_v, H->edge_v.data(), H->edge_v.size() * sizeof(int32_t));
    }
    if (!H->comp_id.empty()) std::memcpy(comp_id, H->comp_id.data(), H->comp_id.size() * sizeof(int32_t));
    if (!H->comp_size.empty()) {
        std::memcpy(comp_size, H->comp_size.data(), H->comp_size.size() * sizeof(int32_t));
        std::memcpy(comp_conflict, H->comp_conflict.data(), H->comp_conflict.size());
    }
}

void num_nappes_free(NumLinksHandle *H) { delete H; }

// ---- Coupe minimale native C++17 (Dinic) sur TOUTES les nappes conflictuelles en une seule passe !
struct SplitIn {
    const int32_t *edge_u;
    const int32_t *edge_v;
    int32_t n_edges;
    const int32_t *col_of_item;
    const float *y_arr;
    int32_t *comp_id;          // modifié en place !
    const int32_t *comp_size;
    const uint8_t *comp_conflict;
    int32_t n_items;
    int32_t n_comp;
    int32_t nz;
    int32_t nx;
    int32_t seed_item;
    int32_t min_nappe_cols;
    int32_t disque;
    float arete;
};

int32_t num_split_all_conflicting(const SplitIn *in, int32_t *out_cuts_count) {
    const int32_t n = in->n_items, nz = in->nz, nx = in->nx;
    const float arete = in->arete;
    int32_t *cid = in->comp_id;
    const int32_t seed_item = in->seed_item;
    const int32_t seed_cid = (seed_item >= 0 && seed_item < n) ? cid[seed_item] : -1;

    // Construire l'adjacence CSR seulement si au moins une nappe conflictuelle éligible existe
    std::vector<int32_t> conf_ids;
    for (int32_t c = 0; c < in->n_comp; ++c) {
        if (in->comp_conflict[c] && (in->comp_size[c] >= in->min_nappe_cols || c == seed_cid)) {
            conf_ids.push_back(c);
        }
    }
    *out_cuts_count = 0;
    if (conf_ids.empty()) return in->n_comp;

    // Grouper les items par composante conflictuelle (table plate sans hash)
    const size_t n_conf = conf_ids.size();
    std::vector<int32_t> conf_idx(in->n_comp, -1);
    std::vector<std::vector<int32_t>> items_by_conf(n_conf);
    for (size_t ci = 0; ci < n_conf; ++ci) {
        conf_idx[conf_ids[ci]] = static_cast<int32_t>(ci);
        items_by_conf[ci].reserve(in->comp_size[conf_ids[ci]]);
    }
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = cid[i];
        if (c >= 0 && c < in->n_comp) {
            int32_t idx = conf_idx[c];
            if (idx >= 0) items_by_conf[idx].push_back(i);
        }
    }

    // Construire CSR global des arêtes touchant ces composantes (lookup O(1) plat)
    std::vector<int32_t> deg(n, 0);
    for (int32_t e = 0; e < in->n_edges; ++e) {
        int32_t u = in->edge_u[e], v = in->edge_v[e];
        int32_t cu = cid[u];
        if (cu >= 0 && cu < in->n_comp && conf_idx[cu] >= 0) {
            deg[u]++;
            deg[v]++;
        }
    }
    std::vector<int32_t> adj_ptr(n + 1, 0);
    for (int32_t i = 0; i < n; ++i) adj_ptr[i + 1] = adj_ptr[i] + deg[i];
    std::vector<int32_t> adj_idx(adj_ptr[n]);
    std::vector<int32_t> cur = adj_ptr;
    for (int32_t e = 0; e < in->n_edges; ++e) {
        int32_t u = in->edge_u[e], v = in->edge_v[e];
        int32_t cu = cid[u];
        if (cu >= 0 && cu < in->n_comp && conf_idx[cu] >= 0) {
            adj_idx[cur[u]++] = v;
            adj_idx[cur[v]++] = u;
        }
    }

    struct SplitResult {
        std::vector<std::vector<int32_t>> groups;
        int32_t cuts = 0;
    };
    std::vector<SplitResult> results(n_conf);
    const int64_t ncol = static_cast<int64_t>(nz) * nx;

    auto process_one = [&](size_t ci) {
        int32_t c_target = conf_ids[ci];
        const auto &nodes = items_by_conf[ci];
        const int32_t M = static_cast<int32_t>(nodes.size());
        if (M == 0) return;

        // Mapping global -> local (hash compact de taille M au lieu d'allouer n=1.8M par thread)
        std::unordered_map<int32_t, int32_t> g2l;
        g2l.reserve(static_cast<size_t>(M) * 2);
        for (int32_t i = 0; i < M; ++i) g2l.emplace(nodes[i], i);

        // Adjacence locale
        std::vector<std::vector<int32_t>> ladj(M);
        for (int32_t i = 0; i < M; ++i) {
            int32_t u = nodes[i];
            int32_t pa = adj_ptr[u], pb = adj_ptr[u + 1];
            ladj[i].reserve(pb - pa);
            for (int32_t p = pa; p < pb; ++p) {
                auto it = g2l.find(adj_idx[p]);
                if (it != g2l.end()) ladj[i].push_back(it->second);
            }
        }

        // Choisir seed local
        int32_t s_loc = -1;
        if (c_target == seed_cid) {
            auto it = g2l.find(seed_item);
            if (it != g2l.end()) s_loc = it->second;
        }

        // Table plate des colonnes pour ce composant (col_head/next_in_col)
        std::vector<int32_t> col_head(ncol, -1);
        std::vector<int32_t> next_in_col(M, -1);
        std::vector<int32_t> touched_cols;
        touched_cols.reserve(M);

        auto build_col_lists = [&](const std::vector<uint8_t> *mask) {
            for (int32_t c : touched_cols) col_head[c] = -1;
            touched_cols.clear();
            for (int32_t i = 0; i < M; ++i) {
                if (mask && !(*mask)[i]) continue;
                int32_t col = in->col_of_item[nodes[i]];
                if (col_head[col] < 0) touched_cols.push_back(col);
                next_in_col[i] = col_head[col];
                col_head[col] = i;
            }
        };

        if (s_loc < 0) {
            build_col_lists(nullptr);
            std::vector<int32_t> dist(M, -1);
            std::vector<int32_t> q;
            q.reserve(M);
            for (int32_t col : touched_cols) {
                int32_t h = col_head[col];
                if (h >= 0 && next_in_col[h] >= 0) {
                    for (int32_t li = h; li >= 0; li = next_in_col[li]) {
                        if (dist[li] < 0) { dist[li] = 0; q.push_back(li); }
                    }
                }
            }
            if (!q.empty()) {
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    int32_t u = q[qi];
                    for (int32_t v : ladj[u]) {
                        if (dist[v] < 0) { dist[v] = dist[u] + 1; q.push_back(v); }
                    }
                }
                s_loc = 0;
                int32_t best_d = -2;
                for (int32_t i = 0; i < M; ++i) {
                    int32_t d = (dist[i] < 0) ? 1000000 : dist[i];
                    if (d > best_d) { best_d = d; s_loc = i; }
                }
            } else {
                s_loc = M / 2;
            }
        }

        // Ensemble actif + BFS profondeurs depuis s_loc
        std::vector<uint8_t> active(M, 1);
        std::vector<int32_t> prof(M, -1);
        std::vector<int32_t> q_bfs;
        q_bfs.reserve(M);
        auto run_bfs = [&]() {
            std::fill(prof.begin(), prof.end(), -1);
            if (!active[s_loc]) return;
            q_bfs.clear();
            prof[s_loc] = 0;
            q_bfs.push_back(s_loc);
            for (size_t qi = 0; qi < q_bfs.size(); ++qi) {
                int32_t u = q_bfs[qi];
                for (int32_t v : ladj[u]) {
                    if (active[v] && prof[v] < 0) {
                        prof[v] = prof[u] + 1;
                        q_bfs.push_back(v);
                    }
                }
            }
            for (int32_t i = 0; i < M; ++i) {
                if (prof[i] < 0) active[i] = 0;
            }
        };
        run_bfs();

        int32_t local_cuts = 0;
        for (int iter = 0; iter < 12; ++iter) {
            build_col_lists(&active);
            int32_t n_act = 0;
            for (int32_t i = 0; i < M; ++i) if (active[i]) n_act++;
            if (n_act == 0) break;

            std::vector<uint8_t> is_loin(M, 0);
            int32_t n_loin = 0;
            int32_t min_d = 1 << 29;
            auto mark_loin = [&](int32_t li) {
                if (!is_loin[li]) {
                    is_loin[li] = 1;
                    n_loin++;
                    if (prof[li] < min_d) min_d = prof[li];
                }
            };

            for (int32_t col : touched_cols) {
                int32_t h = col_head[col];
                if (next_in_col[h] >= 0) {
                    for (int32_t i = h; i >= 0; i = next_in_col[i]) {
                        for (int32_t j = next_in_col[i]; j >= 0; j = next_in_col[j]) {
                            if (prof[i] >= prof[j]) mark_loin(i);
                            if (prof[j] >= prof[i]) mark_loin(j);
                        }
                    }
                }
                int32_t z = col / nx, x = col % nx;
                int32_t nbrs[2] = {(z + 1 < nz) ? (col + nx) : -1, (x + 1 < nx) ? (col + 1) : -1};
                for (int dn = 0; dn < 2; ++dn) {
                    int32_t nb = nbrs[dn];
                    if (nb < 0 || col_head[nb] < 0) continue;
                    for (int32_t i = h; i >= 0; i = next_in_col[i]) {
                        float yi = in->y_arr[nodes[i]];
                        for (int32_t j = col_head[nb]; j >= 0; j = next_in_col[j]) {
                            if (std::fabs(yi - in->y_arr[nodes[j]]) > arete) {
                                if (prof[i] >= prof[j]) mark_loin(i);
                                if (prof[j] >= prof[i]) mark_loin(j);
                            }
                        }
                    }
                }
            }
            if (n_loin == 0) break;

            if (min_d == 0) {
                for (int32_t i = 0; i < M; ++i) {
                    if (is_loin[i]) active[i] = 0;
                }
            } else {
                int32_t R = std::max(0, std::min(in->disque, min_d - 1));
                std::vector<int32_t> act_list;
                act_list.reserve(n_act);
                std::vector<int32_t> l2d(M, -1);
                for (int32_t i = 0; i < M; ++i) {
                    if (active[i]) {
                        l2d[i] = static_cast<int32_t>(act_list.size());
                        act_list.push_back(i);
                    }
                }
                int32_t K = static_cast<int32_t>(act_list.size());
                int32_t S_n = K, T_n = K + 1;
                constexpr int32_t INF = 1 << 20;
                Dinic dinic(K + 2);
                int32_t n_src = 0;
                for (int32_t ui = 0; ui < K; ++ui) {
                    int32_t li = act_list[ui];
                    if (prof[li] <= R && !is_loin[li]) {
                        dinic.add_edge(S_n, ui, INF);
                        n_src++;
                    }
                    if (is_loin[li]) {
                        dinic.add_edge(ui, T_n, INF);
                    }
                    for (int32_t lj : ladj[li]) {
                        int32_t uj = l2d[lj];
                        if (uj >= 0) dinic.add_edge(ui, uj, 1);
                    }
                }
                if (n_src == 0) {
                    std::fill(active.begin(), active.end(), 0);
                    break;
                }
                dinic.max_flow(S_n, T_n);
                auto vis = dinic.reachable_from(S_n);
                int32_t kept_cnt = 0;
                for (int32_t ui = 0; ui < K; ++ui) {
                    if (!vis[ui]) active[act_list[ui]] = 0;
                    else kept_cnt++;
                }
                if (kept_cnt >= K) {
                    for (int32_t i = 0; i < M; ++i) {
                        if (is_loin[i]) active[i] = 0;
                    }
                }
                local_cuts++;
            }
            if (!active[s_loc]) break;
            run_bfs();
        }

        auto &res = results[ci];
        res.cuts = local_cuts;

        int32_t kept_final = 0;
        for (int32_t i = 0; i < M; ++i) if (active[i]) kept_final++;
        if (kept_final >= in->min_nappe_cols || (c_target == seed_cid && active[s_loc])) {
            std::vector<int32_t> grp;
            grp.reserve(kept_final);
            for (int32_t i = 0; i < M; ++i) if (active[i]) grp.push_back(nodes[i]);
            res.groups.push_back(std::move(grp));
        }

        // Récupérer les composantes connexes propres dans !active
        std::vector<uint8_t> vis_rem(M, 0);
        std::vector<int32_t> comp_q;
        comp_q.reserve(M);
        for (int32_t c : touched_cols) col_head[c] = -1;
        touched_cols.clear();

        for (int32_t i = 0; i < M; ++i) {
            if (active[i] || vis_rem[i]) continue;
            comp_q.clear();
            vis_rem[i] = 1;
            comp_q.push_back(i);
            for (size_t qi = 0; qi < comp_q.size(); ++qi) {
                int32_t u = comp_q[qi];
                for (int32_t v : ladj[u]) {
                    if (!active[v] && !vis_rem[v]) {
                        vis_rem[v] = 1;
                        comp_q.push_back(v);
                    }
                }
            }
            if (static_cast<int32_t>(comp_q.size()) < in->min_nappe_cols) continue;
            bool ok_sub = true;
            for (int32_t li : comp_q) {
                int32_t col = in->col_of_item[nodes[li]];
                if (col_head[col] >= 0) { ok_sub = false; break; }
                col_head[col] = li;
                touched_cols.push_back(col);
            }
            if (ok_sub) {
                for (int32_t col : touched_cols) {
                    float yi = in->y_arr[nodes[col_head[col]]];
                    int32_t z = col / nx, x = col % nx;
                    if (x + 1 < nx && col_head[col + 1] >= 0) {
                        if (std::fabs(yi - in->y_arr[nodes[col_head[col + 1]]]) > arete) { ok_sub = false; break; }
                    }
                    if (z + 1 < nz && col_head[col + nx] >= 0) {
                        if (std::fabs(yi - in->y_arr[nodes[col_head[col + nx]]]) > arete) { ok_sub = false; break; }
                    }
                }
            }
            for (int32_t col : touched_cols) col_head[col] = -1;
            touched_cols.clear();

            if (ok_sub) {
                std::vector<int32_t> grp;
                grp.reserve(comp_q.size());
                for (int32_t li : comp_q) grp.push_back(nodes[li]);
                res.groups.push_back(std::move(grp));
            }
        }
    };

    if (n_conf <= 1) {
        process_one(0);
    } else {
        int nt = std::min(8, static_cast<int>(n_conf));
        std::atomic<size_t> next_ci{0};
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    size_t ci = next_ci.fetch_add(1, std::memory_order_relaxed);
                    if (ci >= n_conf) break;
                    process_one(ci);
                }
            });
        }
        for (auto &th : pool) th.join();
    }

    int32_t next_cid = in->n_comp;
    int32_t total_cuts = 0;
    for (size_t ci = 0; ci < n_conf; ++ci) {
        for (int32_t u : items_by_conf[ci]) cid[u] = -1;
        total_cuts += results[ci].cuts;
        for (const auto &grp : results[ci].groups) {
            for (int32_t u : grp) cid[u] = next_cid;
            next_cid++;
        }
    }

    *out_cuts_count = total_cuts;
    return next_cid;
}

// Vertical air/same-sheet votes between dual-face core sheets
struct CoreVoteEdge {
    int32_t u;
    int32_t v;
    int32_t kind;     // 0 = même feuille (LO+HI), 1 = air +1, 2 = pile collée (LO=u, HI=v)
    int32_t count;
    float weight;
    float sum_ratio;
};

struct CoreVotesHandle {
    std::vector<CoreVoteEdge> edges;
    int64_t n_air_votes;
    int64_t n_same_votes;
    int64_t n_stack_obs;
};

struct CoreVotesIn {
    const int32_t *seg_ptr;
    const float *seg_lo;
    const float *seg_hi;
    const uint8_t *seg_clo;
    const uint8_t *seg_chi;
    const uint8_t *seg_inc;
    const int32_t *seg_core;
    const int32_t *seg_lo_cc;
    const int32_t *seg_hi_cc;
    const float *e_loc_map;
    const float *cos_seg;
    int32_t nz;
    int32_t nx;
    int32_t n_core;
    float thick_stack_ratio;
    float air_min_gap;
};

CoreVotesHandle *num_collect_core_votes(const CoreVotesIn *in) {
    const int64_t ncol = static_cast<int64_t>(in->nz) * in->nx;

    struct Acc {
        int32_t count = 0;
        float weight = 0.0f;
        float sum_ratio = 0.0f;
    };
    auto key = [](int32_t u, int32_t v) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32) | static_cast<uint32_t>(v);
    };

    std::unordered_map<uint64_t, Acc> map_air, map_stack;
    map_air.reserve(8192);
    map_stack.reserve(4096);

    std::unordered_map<int32_t, std::unordered_map<int32_t, int32_t>> lo_cc_to_core, hi_cc_to_core;
    for (int64_t c = 0; c < ncol; ++c) {
        int32_t sa = in->seg_ptr[c], sb = in->seg_ptr[c + 1];
        for (int32_t s = sa; s < sb; ++s) {
            int32_t cid = in->seg_core[s];
            if (cid < 0) continue;
            int32_t lcc = in->seg_lo_cc[s];
            int32_t hcc = in->seg_hi_cc[s];
            if (lcc >= 0) lo_cc_to_core[lcc][cid] += 1;
            if (hcc >= 0) hi_cc_to_core[hcc][cid] += 1;
        }
    }

    auto *H = new CoreVotesHandle();
    H->n_air_votes = 0;
    H->n_same_votes = 0;
    H->n_stack_obs = 0;

    std::unordered_map<int32_t, int32_t> dom_lo, dom_hi;
    auto build_dom = [](const auto &mp, auto &dom) {
        for (const auto &kv : mp) {
            int32_t best_c = -1, best_n = 0, tot = 0;
            for (const auto &ck : kv.second) {
                tot += ck.second;
                if (ck.second > best_n) { best_n = ck.second; best_c = ck.first; }
            }
            if (best_c >= 0 && best_n * 10 >= tot * 8) dom[kv.first] = best_c;
        }
    };
    build_dom(lo_cc_to_core, dom_lo);
    build_dom(hi_cc_to_core, dom_hi);

    for (int64_t c = 0; c < ncol; ++c) {
        int32_t sa = in->seg_ptr[c], sb = in->seg_ptr[c + 1];
        if (sa == sb) continue;
        float eloc = std::max(in->e_loc_map[c], 2.0f);

        int32_t prev_core = -1;
        float prev_hi = -1e9f;
        uint8_t prev_chi = 0;
        bool prev_inc = false;

        for (int32_t s = sa; s < sb; ++s) {
            if (in->seg_inc[s]) {
                prev_inc = true;
                prev_core = -1;
                continue;
            }
            float ylo = in->seg_lo[s], yhi = in->seg_hi[s];
            int32_t cid = in->seg_core[s];
            float ep_corr = (yhi - ylo) * in->cos_seg[s];
            float ratio = ep_corr / eloc;

            if (!prev_inc && prev_core >= 0 && cid >= 0 && prev_core != cid) {
                float gap = ylo - prev_hi;
                if (gap > 0.0f && gap < 60.0f) {
                    float w = (prev_chi == 1 && in->seg_clo[s] == 1 && gap >= in->air_min_gap) ? 2.0f : 0.6f;
                    auto &acc = map_air[key(prev_core, cid)];
                    acc.count += 1;
                    acc.weight += w;
                    acc.sum_ratio += gap / eloc;
                    H->n_air_votes += 1;
                }
            }

            if (ratio > in->thick_stack_ratio) {
                auto it_l = dom_lo.find(in->seg_lo_cc[s]);
                auto it_h = dom_hi.find(in->seg_hi_cc[s]);
                if (it_l != dom_lo.end() && it_h != dom_hi.end()) {
                    auto &acc = map_stack[key(it_l->second, it_h->second)];
                    acc.count += 1;
                    acc.weight += 1.0f;
                    acc.sum_ratio += ratio;
                    H->n_stack_obs += 1;
                }
            }

            prev_inc = false;
            prev_core = cid;
            prev_hi = yhi;
            prev_chi = in->seg_chi[s];
        }
    }

    std::unordered_map<uint64_t, int32_t> share_lo, share_hi;
    auto collect_shared = [](const auto &cc_map, auto &out_pair) {
        for (const auto &kv : cc_map) {
            if (kv.second.size() < 2 || kv.second.size() > 32) continue;
            std::vector<std::pair<int32_t, int32_t>> items(kv.second.begin(), kv.second.end());
            for (size_t i = 0; i < items.size(); ++i) {
                for (size_t j = i + 1; j < items.size(); ++j) {
                    int32_t a = std::min(items[i].first, items[j].first);
                    int32_t b = std::max(items[i].first, items[j].first);
                    int32_t w = std::min(items[i].second, items[j].second);
                    uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
                    out_pair[k] += w;
                }
            }
        }
    };
    collect_shared(lo_cc_to_core, share_lo);
    collect_shared(hi_cc_to_core, share_hi);

    for (const auto &kv : share_lo) {
        auto it = share_hi.find(kv.first);
        if (it != share_hi.end()) {
            int32_t u = static_cast<int32_t>(kv.first >> 32);
            int32_t v = static_cast<int32_t>(kv.first & 0xFFFFFFFFu);
            int32_t w = std::min(kv.second, it->second);
            H->edges.push_back({u, v, 0, w, static_cast<float>(w) * 3.0f, 1.0f});
            H->n_same_votes += w;
        }
    }

    for (const auto &kv : map_air) {
        int32_t u = static_cast<int32_t>(kv.first >> 32);
        int32_t v = static_cast<int32_t>(kv.first & 0xFFFFFFFFu);
        H->edges.push_back({u, v, 1, kv.second.count, kv.second.weight, kv.second.sum_ratio});
    }
    for (const auto &kv : map_stack) {
        int32_t u = static_cast<int32_t>(kv.first >> 32);
        int32_t v = static_cast<int32_t>(kv.first & 0xFFFFFFFFu);
        H->edges.push_back({u, v, 2, kv.second.count, kv.second.weight, kv.second.sum_ratio});
    }
    return H;
}

void num_core_votes_counts(const CoreVotesHandle *H, int64_t *out4) {
    out4[0] = static_cast<int64_t>(H->edges.size());
    out4[1] = H->n_same_votes;
    out4[2] = H->n_stack_obs;
    out4[3] = H->n_air_votes;
}

void num_core_votes_copy(
    const CoreVotesHandle *H,
    int32_t *u_out, int32_t *v_out, int32_t *kind_out,
    int32_t *count_out, float *weight_out, float *sum_ratio_out
) {
    for (size_t i = 0; i < H->edges.size(); ++i) {
        u_out[i] = H->edges[i].u;
        v_out[i] = H->edges[i].v;
        kind_out[i] = H->edges[i].kind;
        count_out[i] = H->edges[i].count;
        weight_out[i] = H->edges[i].weight;
        sum_ratio_out[i] = H->edges[i].sum_ratio;
    }
}

void num_core_votes_free(CoreVotesHandle *H) { delete H; }

// ---- Fermeture par les deux rives en C++17 (rapide : ~5 ms au lieu de 920 ms en Python !)
struct ClosureIn {
    const float *S;
    const float *mil_map;
    const int32_t *lo_ptr;
    const float *lo_y;
    const uint8_t *lo_cls;
    const uint8_t *lo_inc;
    const int32_t *hi_ptr;
    const float *hi_y;
    const uint8_t *hi_cls;
    const uint8_t *hi_inc;
    const int32_t *tro_ptr;
    const float *tro_y;
    const float *EL_sheet;
    double *H_lo;     // in/out (nz * nx)
    uint8_t *E;       // in/out (nz * nx)
    float *marge;     // in/out (nz * nx)
    int32_t nz;
    int32_t ny;
    int32_t nx;
    int32_t pont;
    int32_t enable_troughs;
    int32_t mesure_mode;   // 1 = R/J/D/CREUX/FAIBLE, 0 = P seul
    float tol;
    float arete;
    float pente;
};

int32_t num_closure_pass(const ClosureIn *in) {
    const int32_t nz = in->nz, ny = in->ny, nx = in->nx;
    const int64_t ncol = static_cast<int64_t>(nz) * nx;
    const float tol = in->tol, arete = in->arete, pente = in->pente;
    const int32_t pont = in->pont;

    std::vector<double> h0(ncol, NAN), e0(ncol, NAN), h1(ncol, NAN), e1(ncol, NAN);
    std::vector<float> d0(ncol, 1e9f), d1(ncol, 1e9f);

    auto is_rive = [&](uint8_t st) { return st == 1 || st == 2 || st == 3 || st == 5 || st == 6; };

    // Axe 1 (lignes z, le long de x)
    for (int32_t z = 0; z < nz; ++z) {
        int32_t prev = -1;
        for (int32_t x = 0; x < nx; ++x) {
            int64_t c = static_cast<int64_t>(z) * nx + x;
            if (is_rive(in->E[c])) {
                if (prev >= 0) {
                    int32_t g = x - prev;
                    if (g > 1 && g <= pont + 1) {
                        double ha = in->H_lo[static_cast<int64_t>(z) * nx + prev];
                        double hb = in->H_lo[c];
                        if (std::fabs(hb - ha) <= pente * g) {
                            double ea = in->EL_sheet[static_cast<int64_t>(z) * nx + prev];
                            double eb = in->EL_sheet[c];
                            for (int32_t k = prev + 1; k < x; ++k) {
                                int64_t ck = static_cast<int64_t>(z) * nx + k;
                                if (in->E[ck] == 0) {
                                    double t = static_cast<double>(k - prev) / g;
                                    h1[ck] = ha + t * (hb - ha);
                                    e1[ck] = ea + t * (eb - ea);
                                    d1[ck] = static_cast<float>(std::min(k - prev, x - k));
                                }
                            }
                        }
                    }
                }
                prev = x;
            }
        }
    }

    // Axe 0 (colonnes x, le long de z)
    for (int32_t x = 0; x < nx; ++x) {
        int32_t prev = -1;
        for (int32_t z = 0; z < nz; ++z) {
            int64_t c = static_cast<int64_t>(z) * nx + x;
            if (is_rive(in->E[c])) {
                if (prev >= 0) {
                    int32_t g = z - prev;
                    if (g > 1 && g <= pont + 1) {
                        double ha = in->H_lo[static_cast<int64_t>(prev) * nx + x];
                        double hb = in->H_lo[c];
                        if (std::fabs(hb - ha) <= pente * g) {
                            double ea = in->EL_sheet[static_cast<int64_t>(prev) * nx + x];
                            double eb = in->EL_sheet[c];
                            for (int32_t k = prev + 1; k < z; ++k) {
                                int64_t ck = static_cast<int64_t>(k) * nx + x;
                                if (in->E[ck] == 0) {
                                    double t = static_cast<double>(k - prev) / g;
                                    h0[ck] = ha + t * (hb - ha);
                                    e0[ck] = ea + t * (eb - ea);
                                    d0[ck] = static_cast<float>(std::min(k - prev, z - k));
                                }
                            }
                        }
                    }
                }
                prev = z;
            }
        }
    }

    std::vector<double> Ht(ncol, NAN);
    std::vector<uint8_t> Et(ncol, 0);
    std::vector<float> Mt(ncol, 1e9f);

    for (int32_t z = 0; z < nz; ++z) {
        for (int32_t x = 0; x < nx; ++x) {
            int64_t c = static_cast<int64_t>(z) * nx + x;
            if (in->E[c] != 0) continue;
            bool f0 = std::isfinite(h0[c]), f1 = std::isfinite(h1[c]);
            if (!f0 && !f1) continue;
            if (f0 && f1 && std::fabs(h0[c] - h1[c]) > tol) continue;
            double hp = (f0 && f1) ? 0.5 * (h0[c] + h1[c]) : (f0 ? h0[c] : h1[c]);
            double ep = (f0 && f1) ? 0.5 * (e0[c] + e1[c]) : (f0 ? e0[c] : e1[c]);
            float db = std::min(d0[c], d1[c]);

            double val = NAN;
            uint8_t st = 0;
            float mg = 1e9f;

            if (in->mesure_mode != 0) {
                // 1. Face LO indépendante
                int32_t la = in->lo_ptr[c], lb = in->lo_ptr[c + 1];
                int32_t cnt_lo = 0, best_lo = -1;
                for (int32_t i = la; i < lb; ++i) {
                    if (!in->lo_inc[i] && std::fabs(static_cast<double>(in->lo_y[i]) - hp) <= tol) {
                        cnt_lo++;
                        best_lo = i;
                    }
                }
                if (cnt_lo > 1) continue;
                if (cnt_lo == 1) {
                    val = static_cast<double>(in->lo_y[best_lo]);
                    uint8_t cls = in->lo_cls[best_lo];
                    st = (cls == 1) ? 1 : ((cls == 2) ? 2 : 6);
                    mg = (cls == 1) ? 0.25f : ((cls == 2) ? 0.60f : 0.85f);
                } else {
                    // 2. Face HI indépendante (D)
                    int32_t ha = in->hi_ptr[c], hb = in->hi_ptr[c + 1];
                    int32_t cnt_hi = 0, best_hi = -1;
                    for (int32_t i = ha; i < hb; ++i) {
                        if (!in->hi_inc[i] && in->hi_cls[i] == 1 &&
                            std::fabs(static_cast<double>(in->hi_y[i]) - (hp + ep)) <= tol) {
                            cnt_hi++;
                            best_hi = i;
                        }
                    }
                    if (cnt_hi > 1) continue;
                    if (cnt_hi == 1) {
                        val = static_cast<double>(in->hi_y[best_hi]) - ep;
                        st = 3;
                        mg = 0.90f;
                    } else if (in->enable_troughs) {
                        // 3. Creux interne
                        int32_t ta = in->tro_ptr[c], tb = in->tro_ptr[c + 1];
                        int32_t cnt_t = 0, best_t = -1;
                        for (int32_t i = ta; i < tb; ++i) {
                            if (std::fabs(static_cast<double>(in->tro_y[i]) - hp) <= tol) {
                                cnt_t++;
                                best_t = i;
                            }
                        }
                        if (cnt_t == 1) {
                            val = static_cast<double>(in->tro_y[best_t]);
                            st = 5;
                            mg = std::min(1.4f, 0.75f + 0.08f * db);
                        }
                    }
                }
            } else {
                // 4. Papier présent sans face mesurée valide (P) : uniquement quand mesure_mode == 0
                int32_t y1 = static_cast<int32_t>(std::llround(hp + 1.0));
                int32_t y2 = static_cast<int32_t>(std::llround(hp + ep * 0.5));
                float mil = in->mil_map[c];
                if (y1 >= 0 && y1 < ny && y2 >= 0 && y2 < ny) {
                    size_t base = static_cast<size_t>(z) * ny * nx + x;
                    if (in->S[base + static_cast<size_t>(y1) * nx] >= mil &&
                        in->S[base + static_cast<size_t>(y2) * nx] >= mil) {
                        val = hp;
                        st = 4;
                        mg = 0.55f + 0.20f * db;
                    }
                }
            }

            if (st == 0) continue;
            Ht[c] = val;
            Et[c] = st;
            Mt[c] = mg;
        }
    }

    // Cohérence 2D stricte : retirer tout candidat créant un saut > ARETE
    while (true) {
        int32_t rem = 0;
        std::vector<uint8_t> viol(ncol, 0);
        for (int32_t z = 0; z < nz; ++z) {
            for (int32_t x = 0; x < nx; ++x) {
                int64_t c = static_cast<int64_t>(z) * nx + x;
                bool lc = (in->E[c] > 0) || (Et[c] > 0);
                if (!lc) continue;
                double hc = (in->E[c] > 0) ? in->H_lo[c] : Ht[c];
                if (x + 1 < nx) {
                    int64_t c2 = c + 1;
                    bool l2 = (in->E[c2] > 0) || (Et[c2] > 0);
                    if (l2) {
                        double h2 = (in->E[c2] > 0) ? in->H_lo[c2] : Ht[c2];
                        if (std::fabs(hc - h2) > arete) {
                            if (Et[c] > 0) viol[c] = 1;
                            if (Et[c2] > 0) viol[c2] = 1;
                        }
                    }
                }
                if (z + 1 < nz) {
                    int64_t c2 = c + nx;
                    bool l2 = (in->E[c2] > 0) || (Et[c2] > 0);
                    if (l2) {
                        double h2 = (in->E[c2] > 0) ? in->H_lo[c2] : Ht[c2];
                        if (std::fabs(hc - h2) > arete) {
                            if (Et[c] > 0) viol[c] = 1;
                            if (Et[c2] > 0) viol[c2] = 1;
                        }
                    }
                }
            }
        }
        for (int64_t c = 0; c < ncol; ++c) {
            if (viol[c]) {
                Et[c] = 0;
                Ht[c] = NAN;
                Mt[c] = 1e9f;
                rem++;
            }
        }
        if (rem == 0) break;
    }

    int32_t added = 0;
    for (int64_t c = 0; c < ncol; ++c) {
        if (Et[c] > 0) {
            in->H_lo[c] = Ht[c];
            in->E[c] = Et[c];
            in->marge[c] = Mt[c];
            added++;
        }
    }
    return added;
}

// Slope-validated bidirectional bridges between core sheets
// Pour chaque nappe-cœur, calcule (gz, gx) sur ses colonnes ; depuis chaque bord à pente mesurée,
// projette jusqu'à PONT+1 pas le long de ±z et ±x ; si l'arrivée tombe à <= TOL d'une autre nappe-cœur v
// avec épaisseur cohérente ET que le retour depuis v avec sa pente mesurée retombe à <= TOL sur u,
// vote "validé" pour (u, v) ; si un pont échoue au retour, vote "contredit" (bloque la réunion).

struct BridgeEdge {
    int32_t u;
    int32_t v;
    int32_t valides;
    int32_t contredits;
};

struct BridgesHandle {
    std::vector<BridgeEdge> edges;
};

struct BridgesIn {
    const int32_t *seg_ptr;
    const float *seg_lo;
    const float *seg_hi;
    const uint8_t *seg_clo;
    const int32_t *seg_core;
    int32_t nz;
    int32_t ny;
    int32_t nx;
    int32_t n_core;
    int32_t pont;
    float tol;
};

BridgesHandle *num_find_bidirectional_bridges(const BridgesIn *in) {
    const int32_t nz = in->nz, ny = in->ny, nx = in->nx;
    const int64_t ncol = static_cast<int64_t>(nz) * nx;
    const int32_t pont = in->pont;
    const float tol = in->tol;

    // Calculer pour chaque segment de cœur sa pente (gz, gx) via ses voisins dans la même nappe-cœur
    const int32_t nseg = in->seg_ptr[ncol];
    std::vector<float> gz(nseg, NAN), gx(nseg, NAN);
    std::vector<uint8_t> has_z_p(nseg, 0), has_z_m(nseg, 0), has_x_p(nseg, 0), has_x_m(nseg, 0);

    auto find_same_core = [&](int64_t col, int32_t cid) -> int32_t {
        int32_t a = in->seg_ptr[col], b = in->seg_ptr[col + 1];
        for (int32_t k = a; k < b; ++k) {
            if (in->seg_core[k] == cid) return k;
        }
        return -1;
    };

    for (int32_t z = 0; z < nz; ++z) {
        for (int32_t x = 0; x < nx; ++x) {
            int64_t c = static_cast<int64_t>(z) * nx + x;
            int32_t a = in->seg_ptr[c], b = in->seg_ptr[c + 1];
            for (int32_t s = a; s < b; ++s) {
                int32_t cid = in->seg_core[s];
                if (cid < 0) continue;
                float ys = in->seg_lo[s];
                float dz_sum = 0.0f; int dz_n = 0;
                if (z + 1 < nz) {
                    int32_t k = find_same_core(c + nx, cid);
                    if (k >= 0) { dz_sum += (in->seg_lo[k] - ys); dz_n++; has_z_p[s] = 1; }
                }
                if (z > 0) {
                    int32_t k = find_same_core(c - nx, cid);
                    if (k >= 0) { dz_sum += (ys - in->seg_lo[k]); dz_n++; has_z_m[s] = 1; }
                }
                if (dz_n > 0) gz[s] = std::clamp(dz_sum / dz_n, -1.5f, 1.5f);

                float dx_sum = 0.0f; int dx_n = 0;
                if (x + 1 < nx) {
                    int32_t k = find_same_core(c + 1, cid);
                    if (k >= 0) { dx_sum += (in->seg_lo[k] - ys); dx_n++; has_x_p[s] = 1; }
                }
                if (x > 0) {
                    int32_t k = find_same_core(c - 1, cid);
                    if (k >= 0) { dx_sum += (ys - in->seg_lo[k]); dx_n++; has_x_m[s] = 1; }
                }
                if (dx_n > 0) gx[s] = std::clamp(dx_sum / dx_n, -1.5f, 1.5f);
            }
        }
    }

    auto unique_lo_cand = [&](int64_t col, float yp) -> int32_t {
        int32_t a = in->seg_ptr[col], b = in->seg_ptr[col + 1];
        int32_t found = -1;
        for (int32_t k = a; k < b; ++k) {
            if (std::fabs(in->seg_lo[k] - yp) <= tol) {
                if (found >= 0) return -2;
                found = k;
            }
        }
        return found;
    };

    auto key = [](int32_t u, int32_t v) -> uint64_t {
        int32_t a = std::min(u, v), b = std::max(u, v);
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
    };

    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> counts;  // {valides, contredits}
    counts.reserve(4096);

    const int dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    int32_t chain_c[16];
    float chain_y[16];
    int32_t chain_k[16];

    for (int32_t z = 0; z < nz; ++z) {
        for (int32_t x = 0; x < nx; ++x) {
            int64_t c = static_cast<int64_t>(z) * nx + x;
            int32_t a = in->seg_ptr[c], b = in->seg_ptr[c + 1];
            for (int32_t s = a; s < b; ++s) {
                int32_t ra = in->seg_core[s];
                if (ra < 0) continue;
                float ep_a = in->seg_hi[s] - in->seg_lo[s];

                for (int d = 0; d < 4; ++d) {
                    int dz = dirs[d][0], dx = dirs[d][1];
                    // Exiger que le voisin du côté opposé soit dans la même nappe-cœur (pente mesurée)
                    // et que le voisin devant ne soit PAS déjà dans la même nappe-cœur
                    bool has_back = (dz == 1) ? has_z_m[s] : ((dz == -1) ? has_z_p[s] : ((dx == 1) ? has_x_m[s] : has_x_p[s]));
                    bool has_fwd  = (dz == 1) ? has_z_p[s] : ((dz == -1) ? has_z_m[s] : ((dx == 1) ? has_x_p[s] : has_x_m[s]));
                    if (!has_back || has_fwd) continue;

                    float g = (dz != 0) ? (dz * gz[s]) : (dx * gx[s]);
                    if (!std::isfinite(g)) continue;

                    float y = in->seg_lo[s];
                    int clen = 0;
                    int32_t s_end = -1;
                    for (int step = 1; step <= pont + 1; ++step) {
                        int zc = z + step * dz, xc = x + step * dx;
                        if (zc < 0 || zc >= nz || xc < 0 || xc >= nx) break;
                        float yp = y + g;
                        if (yp < 6.0f || yp >= ny - 6.0f) break;
                        int64_t cc = static_cast<int64_t>(zc) * nx + xc;
                        int32_t kk = unique_lo_cand(cc, yp);
                        if (kk >= 0 && in->seg_core[kk] >= 0) {
                            if (step >= 2 && in->seg_core[kk] != ra) {
                                s_end = kk;
                            }
                            break;
                        }
                        if (step > pont) break;
                        if (kk >= 0 && in->seg_clo[kk] == 1) {
                            y = in->seg_lo[kk];
                            chain_c[clen] = static_cast<int32_t>(cc);
                            chain_y[clen] = y;
                            chain_k[clen] = kk;
                            clen++;
                        } else {
                            y = yp;
                            chain_c[clen] = static_cast<int32_t>(cc);
                            chain_y[clen] = y;
                            chain_k[clen] = -1;
                            clen++;
                        }
                    }

                    if (s_end < 0 || clen < 1 || clen > pont) continue;
                    int32_t rb = in->seg_core[s_end];
                    // Validation depuis l'autre rive (rb -> ra)
                    bool has_back_b = (dz == 1) ? has_z_p[s_end] : ((dz == -1) ? has_z_m[s_end] : ((dx == 1) ? has_x_p[s_end] : has_x_m[s_end]));
                    if (!has_back_b) continue;
                    float gb = (dz != 0) ? (-dz * gz[s_end]) : (-dx * gx[s_end]);
                    if (!std::isfinite(gb)) continue;

                    float yb = in->seg_lo[s_end];
                    bool ok_ret = true;
                    for (int ci = clen - 1; ci >= 0; --ci) {
                        float ypb = yb + gb;
                        int32_t kk = unique_lo_cand(chain_c[ci], ypb);
                        if (kk >= 0 && in->seg_clo[kk] == 1) {
                            yb = in->seg_lo[kk];
                            if (chain_k[ci] >= 0 && chain_k[ci] != kk) { ok_ret = false; break; }
                            if (chain_k[ci] < 0 && std::fabs(chain_y[ci] - yb) > tol) { ok_ret = false; break; }
                        } else {
                            yb = ypb;
                            if (std::fabs(chain_y[ci] - yb) > tol) { ok_ret = false; break; }
                        }
                    }
                    if (ok_ret && std::fabs(in->seg_lo[s] - (yb + gb)) > tol) ok_ret = false;
                    if (ok_ret && !coherent_ep(ep_a, in->seg_hi[s_end] - in->seg_lo[s_end])) ok_ret = false;

                    auto &pr = counts[key(ra, rb)];
                    if (ok_ret) pr.first += 1;
                    else pr.second += 1;
                }
            }
        }
    }

    auto *H = new BridgesHandle();
    H->edges.reserve(counts.size());
    for (const auto &kv : counts) {
        int32_t u = static_cast<int32_t>(kv.first >> 32);
        int32_t v = static_cast<int32_t>(kv.first & 0xFFFFFFFFu);
        H->edges.push_back({u, v, kv.second.first, kv.second.second});
    }
    return H;
}

int32_t num_bridges_count(const BridgesHandle *H) { return static_cast<int32_t>(H->edges.size()); }

void num_bridges_copy(const BridgesHandle *H, int32_t *u_out, int32_t *v_out, int32_t *val_out, int32_t *con_out) {
    for (size_t i = 0; i < H->edges.size(); ++i) {
        u_out[i] = H->edges[i].u;
        v_out[i] = H->edges[i].v;
        val_out[i] = H->edges[i].valides;
        con_out[i] = H->edges[i].contredits;
    }
}

void num_bridges_free(BridgesHandle *H) { delete H; }

// Single-face contact packet propagation
struct ContactPacketsIn {
    const uint8_t *cand_mask;
    const uint8_t *valid_seg;
    const uint8_t *other_core;
    const int32_t *edge_u;
    const int32_t *edge_v;
    int32_t n_edges;
    const int32_t *col_seg;
    const float *h_arr;
    const float *h_hi_arr;   // nullptr si non renseigné
    double *H_lo;
    double *H_hi;            // nullptr si h_hi_arr == nullptr
    uint8_t *E;
    float *marge;
    int32_t nseg;
    int32_t nz;
    int32_t nx;
    uint8_t state_code;
    float marge_val;
    float arete;
};

int32_t num_add_contact_packets(const ContactPacketsIn *in) {
    const int32_t nseg = in->nseg, nz = in->nz, nx = in->nx;
    const int64_t ncol = static_cast<int64_t>(nz) * nx;
    const float arete = in->arete;

    // Compacter uniquement les segments candidats (souvent ~1-5 % de nseg)
    std::vector<int32_t> seg_to_c(nseg, -1);
    std::vector<int32_t> c_to_seg;
    c_to_seg.reserve(nseg / 16 + 64);
    for (int32_t i = 0; i < nseg; ++i) {
        if (in->cand_mask[i]) {
            seg_to_c[i] = static_cast<int32_t>(c_to_seg.size());
            c_to_seg.push_back(i);
        }
    }
    const int32_t ncand = static_cast<int32_t>(c_to_seg.size());
    if (ncand == 0) return 0;

    DSU dsu(ncand);
    for (int32_t e = 0; e < in->n_edges; ++e) {
        int32_t cu = seg_to_c[in->edge_u[e]];
        if (cu < 0) continue;
        int32_t cv = seg_to_c[in->edge_v[e]];
        if (cv >= 0) dsu.unite(cu, cv);
    }

    std::vector<int32_t> root_to_lab(ncand, -1);
    std::vector<int32_t> c_lab(ncand, -1);
    int32_t nlab = 0;
    for (int32_t i = 0; i < ncand; ++i) {
        int32_t r = dsu.find(i);
        if (root_to_lab[r] < 0) root_to_lab[r] = nlab++;
        c_lab[i] = root_to_lab[r];
    }

    std::vector<uint8_t> touche(nlab, 0), mauvais(nlab, 0);
    for (int32_t e = 0; e < in->n_edges; ++e) {
        int32_t u = in->edge_u[e], v = in->edge_v[e];
        int32_t cu = seg_to_c[u], cv = seg_to_c[v];
        if (cu >= 0) {
            int32_t l = c_lab[cu];
            if (in->valid_seg[v]) touche[l] = 1;
            if (in->other_core[v]) mauvais[l] = 1;
        }
        if (cv >= 0) {
            int32_t l = c_lab[cv];
            if (in->valid_seg[u]) touche[l] = 1;
            if (in->other_core[u]) mauvais[l] = 1;
        }
    }

    std::vector<int32_t> pris;
    pris.reserve(ncand / 4 + 64);
    for (int32_t i = 0; i < ncand; ++i) {
        int32_t l = c_lab[i];
        if (touche[l] && !mauvais[l]) pris.push_back(i);
    }
    if (pris.empty()) return 0;

    std::vector<uint8_t> bad_lab(nlab, 0);
    std::vector<int32_t> col_cnt(ncol, 0);
    std::vector<double> Hc(ncol, NAN);
    std::vector<uint8_t> Ec(ncol, 0);
    std::vector<int32_t> used_cols;
    used_cols.reserve(pris.size());

    while (!pris.empty()) {
        // Compter occurrences de colonne et vérifier occupation E[c] > 0
        used_cols.clear();
        bool any_bad = false;
        for (int32_t ci : pris) {
            int32_t col = in->col_seg[c_to_seg[ci]];
            if (col_cnt[col] == 0) used_cols.push_back(col);
            col_cnt[col]++;
        }
        for (int32_t ci : pris) {
            int32_t col = in->col_seg[c_to_seg[ci]];
            if (col_cnt[col] > 1 || in->E[col] > 0) {
                bad_lab[c_lab[ci]] = 1;
                any_bad = true;
            }
        }
        for (int32_t col : used_cols) col_cnt[col] = 0;

        if (!any_bad) {
            // Placer sur grille locale et élaguer les déchirures 2D (> ARETE)
            for (int32_t ci : pris) {
                int32_t s = c_to_seg[ci];
                int32_t col = in->col_seg[s];
                Hc[col] = static_cast<double>(in->h_arr[s]);
                Ec[col] = in->state_code;
            }
            int32_t rem_tot = 0;
            std::vector<int32_t> to_clear;
            to_clear.reserve(256);
            while (true) {
                to_clear.clear();
                for (int32_t col : used_cols) {
                    if (Ec[col] == 0) continue;
                    double h1 = Hc[col];
                    int32_t z = col / nx, x = col % nx;
                    bool viol = false;
                    const int32_t nbrs[4] = {
                        (x + 1 < nx) ? (col + 1) : -1,
                        (x > 0) ? (col - 1) : -1,
                        (z + 1 < nz) ? (col + nx) : -1,
                        (z > 0) ? (col - nx) : -1
                    };
                    for (int dn = 0; dn < 4; ++dn) {
                        int32_t nb = nbrs[dn];
                        if (nb < 0) continue;
                        if (in->E[nb] > 0) {
                            if (std::fabs(h1 - in->H_lo[nb]) > arete) { viol = true; break; }
                        } else if (Ec[nb] > 0) {
                            if (std::fabs(h1 - Hc[nb]) > arete) { viol = true; break; }
                        }
                    }
                    if (viol) to_clear.push_back(col);
                }
                if (to_clear.empty()) break;
                for (int32_t col : to_clear) {
                    Ec[col] = 0;
                    Hc[col] = NAN;
                }
                rem_tot += static_cast<int32_t>(to_clear.size());
            }

            if (rem_tot == 0) {
                int32_t added = 0;
                for (int32_t ci : pris) {
                    int32_t s = c_to_seg[ci];
                    int32_t col = in->col_seg[s];
                    if (Ec[col] > 0) {
                        in->H_lo[col] = Hc[col];
                        if (in->h_hi_arr != nullptr && in->H_hi != nullptr) {
                            in->H_hi[col] = static_cast<double>(in->h_hi_arr[s]);
                        }
                        in->E[col] = in->state_code;
                        in->marge[col] = in->marge_val;
                        added++;
                    }
                }
                return added;
            }
            // Marquer les paquets contenant au moins un pixel élagué
            for (int32_t ci : pris) {
                int32_t col = in->col_seg[c_to_seg[ci]];
                if (Ec[col] == 0) bad_lab[c_lab[ci]] = 1;
            }
            for (int32_t col : used_cols) { Ec[col] = 0; Hc[col] = NAN; }
        }

        std::vector<int32_t> next_pris;
        next_pris.reserve(pris.size());
        for (int32_t ci : pris) {
            if (!bad_lab[c_lab[ci]]) next_pris.push_back(ci);
        }
        pris.swap(next_pris);
    }
    return 0;
}

// Slope cos(theta) computation for steep sheets
void num_compute_cos_theta(
    const int32_t *seg_ptr,
    const int32_t *core_id,
    const float *y_arr,
    int32_t nz,
    int32_t nx,
    int32_t nseg,
    int32_t n_core,
    float pente,
    float *cos_out,
    uint8_t *steep_out
) {
    for (int32_t i = 0; i < nseg; ++i) cos_out[i] = 1.0f;
    if (n_core <= 0) return;
    std::memset(steep_out, 0, static_cast<size_t>(n_core));

    std::vector<int32_t> counts(n_core, 0);
    for (int32_t i = 0; i < nseg; ++i) {
        int32_t c = core_id[i];
        if (c >= 0 && c < n_core) counts[c]++;
    }
    std::vector<int32_t> steep_cnt(n_core, 0);
    const float pente2 = pente * pente;

    auto find_same = [&](int64_t col, int32_t cid) -> int32_t {
        int32_t a = seg_ptr[col], b = seg_ptr[col + 1];
        for (int32_t k = a; k < b; ++k) {
            if (core_id[k] == cid) return k;
        }
        return -1;
    };

    for (int32_t z = 0; z < nz; ++z) {
        for (int32_t x = 0; x < nx; ++x) {
            int64_t c = static_cast<int64_t>(z) * nx + x;
            int32_t a = seg_ptr[c], b = seg_ptr[c + 1];
            for (int32_t s = a; s < b; ++s) {
                int32_t cid = core_id[s];
                if (cid < 0 || cid >= n_core || counts[cid] < 100) continue;
                float ys = y_arr[s];

                float dz_f = NAN, dz_b = NAN;
                if (z + 1 < nz) {
                    int32_t k = find_same(c + nx, cid);
                    if (k >= 0) dz_f = y_arr[k] - ys;
                }
                if (z > 0) {
                    int32_t k = find_same(c - nx, cid);
                    if (k >= 0) dz_b = ys - y_arr[k];
                }
                float gz = 0.0f;
                if (std::isfinite(dz_f) && std::isfinite(dz_b)) gz = 0.5f * (dz_f + dz_b);
                else if (std::isfinite(dz_f)) gz = dz_f;
                else if (std::isfinite(dz_b)) gz = dz_b;

                float dx_f = NAN, dx_b = NAN;
                if (x + 1 < nx) {
                    int32_t k = find_same(c + 1, cid);
                    if (k >= 0) dx_f = y_arr[k] - ys;
                }
                if (x > 0) {
                    int32_t k = find_same(c - 1, cid);
                    if (k >= 0) dx_b = ys - y_arr[k];
                }
                float gx = 0.0f;
                if (std::isfinite(dx_f) && std::isfinite(dx_b)) gx = 0.5f * (dx_f + dx_b);
                else if (std::isfinite(dx_f)) gx = dx_f;
                else if (std::isfinite(dx_b)) gx = dx_b;

                float slope2 = gz * gz + gx * gx;
                cos_out[s] = 1.0f / std::sqrt(1.0f + slope2);
                if (slope2 >= pente2) steep_cnt[cid]++;
            }
        }
    }
    for (int32_t cid = 0; cid < n_core; ++cid) {
        if (steep_cnt[cid] >= 5) steep_out[cid] = 1;
    }
}

// 2D connected components on grid with edge threshold |dH| <= arete
int32_t num_grid_cc_2d(
    const double *H,
    const uint8_t *V,
    int32_t nz,
    int32_t nx,
    double arete,
    int32_t *labels_out
) {
    const int32_t ncol = nz * nx;
    DSU dsu(ncol);
    for (int32_t z = 0; z < nz; ++z) {
        int32_t row = z * nx;
        for (int32_t x = 0; x < nx; ++x) {
            int32_t c = row + x;
            if (!V[c]) continue;
            double h = H[c];
            if (x + 1 < nx && V[c + 1] && std::fabs(h - H[c + 1]) <= arete) {
                dsu.unite(c, c + 1);
            }
            if (z + 1 < nz && V[c + nx] && std::fabs(h - H[c + nx]) <= arete) {
                dsu.unite(c, c + nx);
            }
        }
    }
    std::vector<int32_t> root_to_id(ncol, -1);
    int32_t ncomp = 0;
    for (int32_t c = 0; c < ncol; ++c) {
        if (!V[c]) {
            labels_out[c] = -1;
            continue;
        }
        int32_t r = dsu.find(c);
        if (root_to_id[r] < 0) root_to_id[r] = ncomp++;
        labels_out[c] = root_to_id[r];
    }
    return ncomp;
}

// H_hi completion for columns with only H_lo anchored
void num_complete_h_hi(
    const uint8_t *V,
    const float *H_lo,
    const float *EL_sheet,
    const int32_t *hi_ptr,
    const float *hi_y,
    const uint8_t *hi_inc,
    int32_t nz,
    int32_t nx,
    double *H_hi
) {
    const int32_t ncol = nz * nx;
    for (int32_t c = 0; c < ncol; ++c) {
        if (!V[c] || std::isfinite(H_hi[c])) continue;
        float yl = H_lo[c];
        float el = EL_sheet[c];
        int32_t ah = hi_ptr[c], bh = hi_ptr[c + 1];
        double best_h = NAN;
        float best_d = 3.0f;
        for (int32_t i = ah; i < bh; ++i) {
            if (hi_inc[i]) continue;
            float yh = hi_y[i];
            if (yh > yl + 1.0f) {
                float d = std::fabs((yh - yl) - el);
                if (d < best_d) {
                    best_d = d;
                    best_h = static_cast<double>(yh);
                }
            }
        }
        H_hi[c] = std::isfinite(best_h) ? best_h : static_cast<double>(yl + el);
    }
}

// Independent direct sheet census by raw profile ridges
int32_t num_recensement_direct(
    const int32_t *samp_idx,
    int32_t n_samp,
    const int32_t *col_seg,
    const float *seg_lo,
    const float *seg_hi,
    const int32_t *ridge_ptr,
    const float *ridge_y
) {
    int32_t hits = 0;
    for (int32_t k = 0; k < n_samp; ++k) {
        int32_t si = samp_idx[k];
        int32_t c = col_seg[si];
        float yl = seg_lo[si] - 0.5f;
        float yh = seg_hi[si] + 0.5f;
        int32_t ra = ridge_ptr[c], rb = ridge_ptr[c + 1];
        for (int32_t rj = ra; rj < rb; ++rj) {
            float ry = ridge_y[rj];
            if (yl <= ry && ry <= yh) {
                hits++;
                break;
            }
        }
    }
    return hits;
}

// ---- Helper interne : élagage 2D strict (> arete) sur (Hc, Ec) contre (H_lo, E)
static int32_t prune_tears_2d_inplace(
    const double *H_base,
    const uint8_t *E_base,
    double *Hc,
    uint8_t *Ec,
    float *Mc,
    int32_t nz,
    int32_t nx,
    float arete
) {
    int32_t removed = 0;
    std::vector<int32_t> viol;
    viol.reserve(512);
    while (true) {
        viol.clear();
        for (int32_t z = 0; z < nz; ++z) {
            int32_t row = z * nx;
            for (int32_t x = 0; x < nx; ++x) {
                int32_t c = row + x;
                if (Ec[c] == 0) continue;
                double h1 = Hc[c];
                bool bad = false;
                const int32_t nbrs[4] = {
                    (x + 1 < nx) ? (c + 1) : -1,
                    (x > 0) ? (c - 1) : -1,
                    (z + 1 < nz) ? (c + nx) : -1,
                    (z > 0) ? (c - nx) : -1
                };
                for (int dn = 0; dn < 4; ++dn) {
                    int32_t nb = nbrs[dn];
                    if (nb < 0) continue;
                    if (E_base[nb] > 0) {
                        if (std::fabs(h1 - H_base[nb]) > arete) { bad = true; break; }
                    } else if (Ec[nb] > 0) {
                        if (std::fabs(h1 - Hc[nb]) > arete) { bad = true; break; }
                    }
                }
                if (bad) viol.push_back(c);
            }
        }
        if (viol.empty()) break;
        for (int32_t c : viol) {
            Ec[c] = 0;
            Hc[c] = NAN;
            Mc[c] = 1e9f;
        }
        removed += static_cast<int32_t>(viol.size());
    }
    return removed;
}

// Loop-counted fused stack projection
struct ProjectStacksIn {
    const int32_t *seg_ptr;
    const float *seg_lo;
    const float *seg_hi;
    const uint8_t *seg_clo;
    const uint8_t *seg_inc;
    const int32_t *core_nid;
    const int32_t *lo_cc;
    const int32_t *hi_cc;
    const int32_t *sheet_num;
    const int32_t *tro_ptr;
    const float *tro_y;
    const int32_t *tro_seg;
    const float *EL_map;
    const float *dist_open;
    const int32_t *stack_u;
    const int32_t *stack_v;
    const int32_t *stack_k;
    int32_t n_stacks;
    int32_t nseg;
    int32_t n_core;
    int32_t n_lo_cc;
    int32_t n_hi_cc;
    int32_t nz;
    int32_t nx;
    float arete;
    double *H_lo;
    double *H_hi;
    uint8_t *E;
    float *marge;
};

void num_project_stacks(const ProjectStacksIn *in, int32_t *out_creux_interp) {
    out_creux_interp[0] = 0;
    out_creux_interp[1] = 0;
    if (in->n_stacks <= 0) return;

    const int32_t nz = in->nz, nx = in->nx, nseg = in->nseg;
    const int64_t ncol = static_cast<int64_t>(nz) * nx;

    // Construire dom_lo et dom_hi en C++17 (map cc -> core dominant >= 80%)
    auto build_dom = [&](const int32_t *cc_arr, int32_t n_cc) -> std::vector<int32_t> {
        std::vector<int32_t> dom(std::max(n_cc, 1), -1);
        std::vector<int32_t> tot_cc(std::max(n_cc, 1), 0);
        std::unordered_map<uint64_t, int32_t> pair_cnt;
        pair_cnt.reserve(static_cast<size_t>(n_cc) * 2 + 64);
        for (int32_t i = 0; i < nseg; ++i) {
            int32_t cr = in->core_nid[i];
            int32_t cc = cc_arr[i];
            if (cr >= 0 && cc >= 0 && cc < n_cc) {
                tot_cc[cc]++;
                uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cc)) << 32) | static_cast<uint32_t>(cr);
                pair_cnt[key]++;
            }
        }
        for (const auto &kv : pair_cnt) {
            int32_t cc = static_cast<int32_t>(kv.first >> 32);
            int32_t cr = static_cast<int32_t>(kv.first & 0xFFFFFFFFu);
            if (kv.second * 10 >= tot_cc[cc] * 8) {
                dom[cc] = cr;
            }
        }
        return dom;
    };

    auto dom_lo = build_dom(in->lo_cc, in->n_lo_cc);
    auto dom_hi = build_dom(in->hi_cc, in->n_hi_cc);

    std::unordered_map<uint64_t, int32_t> rel_stacks;
    rel_stacks.reserve(static_cast<size_t>(in->n_stacks) * 2 + 16);
    for (int32_t i = 0; i < in->n_stacks; ++i) {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(in->stack_u[i])) << 32) | static_cast<uint32_t>(in->stack_v[i]);
        rel_stacks[key] = in->stack_k[i];
    }

    std::vector<double> Hc(ncol, NAN), Hhi_c(ncol, NAN);
    std::vector<uint8_t> Ec(ncol, 0);
    std::vector<float> Mc(ncol, 1e9f);

    for (int64_t c = 0; c < ncol; ++c) {
        if (in->E[c] > 0) continue;
        int32_t sa = in->seg_ptr[c], sb = in->seg_ptr[c + 1];
        float el = in->EL_map[c];
        float dist_o = in->dist_open[c];
        int32_t ta = in->tro_ptr[c], tb = in->tro_ptr[c + 1];

        for (int32_t s = sa; s < sb; ++s) {
            if (in->seg_inc[s]) continue;
            int32_t lcc = in->lo_cc[s], hcc = in->hi_cc[s];
            if (lcc < 0 || lcc >= in->n_lo_cc || hcc < 0 || hcc >= in->n_hi_cc) continue;
            int32_t u_lo = dom_lo[lcc], v_hi = dom_hi[hcc];
            if (u_lo < 0 || v_hi < 0) continue;
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(u_lo)) << 32) | static_cast<uint32_t>(v_hi);
            auto it = rel_stacks.find(key);
            if (it == rel_stacks.end()) continue;

            int32_t k = it->second;
            double ylo = static_cast<double>(in->seg_lo[s]);
            double yhi = static_cast<double>(in->seg_hi[s]);
            int32_t rank = -in->sheet_num[u_lo];

            auto best_trough = [&](double y_target, bool &found) -> double {
                found = false;
                double best_y = 0.0, best_d = 2.5000001;
                for (int32_t ti = ta; ti < tb; ++ti) {
                    if (in->tro_seg[ti] != s) continue;
                    double ty = static_cast<double>(in->tro_y[ti]);
                    double d = std::fabs(ty - y_target);
                    if (d <= 2.5 && (!found || d < best_d)) {
                        found = true;
                        best_d = d;
                        best_y = ty;
                    }
                }
                return best_y;
            };

            if (rank == 0) {
                Hc[c] = ylo;
                Ec[c] = (in->seg_clo[s] == 1) ? 1 : 2;
                Mc[c] = (in->seg_clo[s] == 1) ? 0.35f : 0.65f;
                double y_eh = ylo + (yhi - ylo) / k;
                bool f_h = false;
                double ty_h = best_trough(y_eh, f_h);
                Hhi_c[c] = f_h ? ty_h : (ylo + el);
            } else if (rank == k - 1) {
                Hhi_c[c] = yhi;
                double y_el = yhi - (yhi - ylo) / k;
                bool f_l = false;
                double ty_l = best_trough(y_el, f_l);
                if (f_l) {
                    Hc[c] = ty_l;
                    Ec[c] = 5;
                    Mc[c] = std::min(1.4f, 0.70f + 0.05f * dist_o);
                } else {
                    Hc[c] = yhi - el;
                    Ec[c] = 3;
                    Mc[c] = 0.95f;
                }
            } else {
                double y_el = ylo + (static_cast<double>(rank) / k) * (yhi - ylo);
                double y_eh = ylo + (static_cast<double>(rank + 1) / k) * (yhi - ylo);
                bool f_l = false, f_h = false;
                double ty_l = best_trough(y_el, f_l);
                double ty_h = best_trough(y_eh, f_h);
                if (f_l) {
                    Hc[c] = ty_l;
                    Hhi_c[c] = f_h ? ty_h : (ty_l + el);
                    Ec[c] = 5;
                    Mc[c] = 0.75f + 0.08f * dist_o;
                } else {
                    Hc[c] = y_el;
                    Hhi_c[c] = y_eh;
                    Ec[c] = 4;
                    Mc[c] = 1.0f + 0.15f * dist_o;
                }
            }
            break;
        }
    }

    prune_tears_2d_inplace(in->H_lo, in->E, Hc.data(), Ec.data(), Mc.data(), nz, nx, in->arete);
    int32_t n_creux = 0, n_interp = 0;
    for (int64_t c = 0; c < ncol; ++c) {
        if (Ec[c] > 0) {
            in->H_lo[c] = Hc[c];
            if (std::isfinite(Hhi_c[c])) in->H_hi[c] = Hhi_c[c];
            in->E[c] = Ec[c];
            in->marge[c] = Mc[c];
            if (Ec[c] == 5 || Ec[c] == 1 || Ec[c] == 2) n_creux++;
            else if (Ec[c] == 4 || Ec[c] == 3) n_interp++;
        }
    }
    out_creux_interp[0] = n_creux;
    out_creux_interp[1] = n_interp;
}

// Weak/thin sheet recovery (loop gap -1)
int32_t num_project_weak_sheets(
    const int32_t *col_seg,
    const int32_t *core_nid,
    const int32_t *sheet_num,
    const float *seg_lo,
    const float *seg_hi,
    const int32_t *lo_ptr,
    const float *lo_y,
    const uint8_t *lo_inc,
    int32_t nseg,
    int32_t nz,
    int32_t nx,
    float arete,
    double *H_lo,
    uint8_t *E,
    float *marge
) {
    const int64_t ncol = static_cast<int64_t>(nz) * nx;
    std::vector<float> y_m1(ncol, NAN), y_p1(ncol, NAN);
    bool has_m1 = false, has_p1 = false;
    for (int32_t s = 0; s < nseg; ++s) {
        int32_t cr = core_nid[s];
        if (cr < 0) continue;
        int32_t sn = sheet_num[cr];
        if (sn == -1) { y_m1[col_seg[s]] = seg_hi[s]; has_m1 = true; }
        else if (sn == 1) { y_p1[col_seg[s]] = seg_lo[s]; has_p1 = true; }
    }
    if (!has_m1 || !has_p1) return 0;

    std::vector<double> Hc(ncol, NAN);
    std::vector<uint8_t> Ec(ncol, 0);
    std::vector<float> Mc(ncol, 1e9f);
    for (int64_t c = 0; c < ncol; ++c) {
        if (E[c] > 0) continue;
        float ym = y_m1[c], yp = y_p1[c];
        if (!std::isfinite(ym) || !std::isfinite(yp) || !(yp > ym + 3.0f)) continue;
        double ya = static_cast<double>(ym) + 1.0;
        double yb = static_cast<double>(yp) - 1.0;
        int32_t la = lo_ptr[c], lb = lo_ptr[c + 1];
        int32_t cnt = 0, best_i = -1;
        for (int32_t i = la; i < lb; ++i) {
            if (lo_inc[i] == 0) {
                double ly = static_cast<double>(lo_y[i]);
                if (ya <= ly && ly <= yb) {
                    cnt++;
                    best_i = i;
                }
            }
        }
        if (cnt == 1) {
            Hc[c] = static_cast<double>(lo_y[best_i]);
            Ec[c] = 6;
            Mc[c] = 0.85f;
        }
    }
    prune_tears_2d_inplace(H_lo, E, Hc.data(), Ec.data(), Mc.data(), nz, nx, arete);
    int32_t added = 0;
    for (int64_t c = 0; c < ncol; ++c) {
        if (Ec[c] > 0) {
            H_lo[c] = Hc[c];
            E[c] = Ec[c];
            marge[c] = Mc[c];
            added++;
        }
    }
    return added;
}

// Bounded multi-source 2D BFS (radius <= max_dist)
// Pour chaque colonne c à distance L1 <= max_dist d'une colonne occupée (E > 0), calcule
// dist_out[c] (distance L1) et nearest_col_out[c] (index de la colonne occupée la plus proche).
void num_bounded_nearest_2d(
    const uint8_t *E,
    int32_t nz,
    int32_t nx,
    int32_t max_dist,
    int16_t *dist_out,
    int32_t *nearest_col_out
) {
    const int32_t ncol = nz * nx;
    const int16_t INF_D = static_cast<int16_t>(max_dist + 1);
    std::vector<int32_t> q;
    q.reserve(ncol / 2);

    for (int32_t c = 0; c < ncol; ++c) {
        if (E[c] > 0) {
            dist_out[c] = 0;
            nearest_col_out[c] = c;
            // N'enfiler que les pixels de bord (au moins 1 voisin vide)
            int32_t z = c / nx, x = c % nx;
            bool border = (x > 0 && E[c - 1] == 0) || (x + 1 < nx && E[c + 1] == 0)
                       || (z > 0 && E[c - nx] == 0) || (z + 1 < nz && E[c + nx] == 0);
            if (border) q.push_back(c);
        } else {
            dist_out[c] = INF_D;
            nearest_col_out[c] = -1;
        }
    }

    for (size_t qi = 0; qi < q.size(); ++qi) {
        int32_t c = q[qi];
        int16_t d = dist_out[c];
        if (d >= max_dist) continue;
        int16_t nd = static_cast<int16_t>(d + 1);
        int32_t src = nearest_col_out[c];
        int32_t z = c / nx, x = c % nx;
        if (x > 0 && dist_out[c - 1] > nd) { dist_out[c - 1] = nd; nearest_col_out[c - 1] = src; q.push_back(c - 1); }
        if (x + 1 < nx && dist_out[c + 1] > nd) { dist_out[c + 1] = nd; nearest_col_out[c + 1] = src; q.push_back(c + 1); }
        if (z > 0 && dist_out[c - nx] > nd) { dist_out[c - nx] = nd; nearest_col_out[c - nx] = src; q.push_back(c - nx); }
        if (z + 1 < nz && dist_out[c + nx] > nd) { dist_out[c + nx] = nd; nearest_col_out[c + nx] = src; q.push_back(c + nx); }
    }
}

}  // extern "C"
