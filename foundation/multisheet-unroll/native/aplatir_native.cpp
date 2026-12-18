// Scaffold ARAP flattener with parallel Jacobi-preconditioned CG.
// Each line search limits the update using signed triangle areas on the mesh and scaffold.

#include "core_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace {

using vesuvius::parallel_for;

// Smallest positive root t > 0 of det([e1 + t*d1, e2 + t*d2]) = 0 with det(e1, e2) > 0.
inline double max_step_triangle(
    double e1x, double e1y, double e2x, double e2y,
    double d1x, double d1y, double d2x, double d2y
) {
    const double a = d1x * d2y - d1y * d2x;
    const double b = (e1x * d2y - e1y * d2x) + (d1x * e2y - d1y * e2x);
    const double c = e1x * e2y - e1y * e2x;
    if (c <= 0.0) return 0.0;
    if (std::fabs(a) < 1e-18) {
        return (b < -1e-18) ? (-c / b) : 1e30;
    }
    const double disc = b * b - 4.0 * a * c;
    if (disc < 0.0) return 1e30;
    const double sq = std::sqrt(disc);
    const double t1 = (-b - sq) / (2.0 * a);
    const double t2 = (-b + sq) / (2.0 * a);
    double best = 1e30;
    if (t1 > 0.0 && t1 < best) best = t1;
    if (t2 > 0.0 && t2 < best) best = t2;
    return best;
}

// Local ARAP step: optimal SO(2) rotation per triangle and global RHS assembly.
void arap_local_rhs(
    int32_t n_verts,
    int32_t n_tris,
    const int32_t *tris,
    const double *ref_e,
    const double *w_edge,
    const double *uv,
    double *rhs_out,
    int32_t nthreads
) {
    const int nt = std::max(1, std::min(nthreads > 0 ? nthreads : 8, 12));
    std::vector<double> t_rhs(static_cast<size_t>(n_tris) * 6, 0.0);
    parallel_for(n_tris, nt, [&](int /*tid*/, int a, int b) {
        for (int32_t k = a; k < b; ++k) {
            const int32_t v0 = tris[3 * k + 0];
            const int32_t v1 = tris[3 * k + 1];
            const int32_t v2 = tris[3 * k + 2];
            const int32_t vi[3] = {v0, v1, v2};
            const int32_t vj[3] = {v1, v2, v0};
            const double *re = &ref_e[static_cast<size_t>(k) * 6];
            const double *we = &w_edge[static_cast<size_t>(k) * 3];

            double c_rot = 0.0, s_rot = 0.0;
            for (int s = 0; s < 3; ++s) {
                const double dx = uv[2 * vj[s]] - uv[2 * vi[s]];
                const double dy = uv[2 * vj[s] + 1] - uv[2 * vi[s] + 1];
                const double rx = re[2 * s], ry = re[2 * s + 1];
                const double w = we[s];
                c_rot += w * (rx * dx + ry * dy);
                s_rot += w * (rx * dy - ry * dx);
            }
            const double sc = std::hypot(c_rot, s_rot);
            if (sc < 1e-15) { c_rot = 1.0; s_rot = 0.0; }
            else { c_rot /= sc; s_rot /= sc; }

            double *tr = &t_rhs[static_cast<size_t>(k) * 6];
            for (int s = 0; s < 3; ++s) {
                const double rx = re[2 * s], ry = re[2 * s + 1];
                const double w = we[s];
                tr[2 * s]     = w * (c_rot * rx - s_rot * ry);
                tr[2 * s + 1] = w * (s_rot * rx + c_rot * ry);
            }
        }
    });

    std::memset(rhs_out, 0, static_cast<size_t>(n_verts) * 2 * sizeof(double));
    for (int32_t k = 0; k < n_tris; ++k) {
        const int32_t v0 = tris[3 * k + 0];
        const int32_t v1 = tris[3 * k + 1];
        const int32_t v2 = tris[3 * k + 2];
        const double *tr = &t_rhs[static_cast<size_t>(k) * 6];
        rhs_out[2 * v1]     += tr[0]; rhs_out[2 * v1 + 1] += tr[1];
        rhs_out[2 * v0]     -= tr[0]; rhs_out[2 * v0 + 1] -= tr[1];
        rhs_out[2 * v2]     += tr[2]; rhs_out[2 * v2 + 1] += tr[3];
        rhs_out[2 * v1]     -= tr[2]; rhs_out[2 * v1 + 1] -= tr[3];
        rhs_out[2 * v0]     += tr[4]; rhs_out[2 * v0 + 1] += tr[5];
        rhs_out[2 * v2]     -= tr[4]; rhs_out[2 * v2 + 1] -= tr[5];
    }
}

// Analytic upper bound t_max preserving det(J_t) > 0 on all real + scaffold triangles.
double max_bijective_step(
    int32_t n_tris,
    const int32_t *tris,
    const double *uv,
    const double *uv_target,
    int32_t nthreads
) {
    const int nt = std::max(1, std::min(nthreads > 0 ? nthreads : 8, 12));
    std::vector<double> t_min(nt, 1e30);
    parallel_for(n_tris, nt, [&](int tid, int a, int b) {
        double tm = 1e30;
        for (int32_t k = a; k < b; ++k) {
            const int32_t v0 = tris[3 * k + 0];
            const int32_t v1 = tris[3 * k + 1];
            const int32_t v2 = tris[3 * k + 2];
            const double e1x = uv[2 * v1] - uv[2 * v0], e1y = uv[2 * v1 + 1] - uv[2 * v0 + 1];
            const double e2x = uv[2 * v2] - uv[2 * v0], e2y = uv[2 * v2 + 1] - uv[2 * v0 + 1];
            const double d1x = (uv_target[2 * v1] - uv[2 * v1]) - (uv_target[2 * v0] - uv[2 * v0]);
            const double d1y = (uv_target[2 * v1 + 1] - uv[2 * v1 + 1]) - (uv_target[2 * v0 + 1] - uv[2 * v0 + 1]);
            const double d2x = (uv_target[2 * v2] - uv[2 * v2]) - (uv_target[2 * v0] - uv[2 * v0]);
            const double d2y = (uv_target[2 * v2 + 1] - uv[2 * v2 + 1]) - (uv_target[2 * v0 + 1] - uv[2 * v0 + 1]);
            const double tk = max_step_triangle(e1x, e1y, e2x, e2y, d1x, d1y, d2x, d2y);
            if (tk < tm) tm = tk;
        }
        t_min[tid] = tm;
    });
    double best = 1e30;
    for (int t = 0; t < nt; ++t) if (t_min[t] < best) best = t_min[t];
    return best;
}

}  // namespace

extern "C" {

struct ArapPcgIn {
    int32_t n_verts;
    int32_t n_real_tris;
    int32_t n_all_tris;
    const int32_t *tris;       // [n_all_tris * 3]
    double *ref_e;             // [n_all_tris * 6] (re-centered on scaffold when t_max < 0.8)
    const double *w_edge;      // [n_all_tris * 3]
    const uint8_t *is_fixed;   // [n_verts]
    double *uv;                // [n_verts * 2] in/out
    int32_t max_arap_iters;
    int32_t max_pcg_iters;
    double pcg_rel_tol;
    double tol_step;
    int32_t nthreads;
};

int32_t aplatir_bijectif_arap_pcg(const ArapPcgIn *in) {
    const int32_t nv = in->n_verts;
    const int32_t nt = in->n_all_tris;
    const int32_t nr = in->n_real_tris;
    const int nthreads = std::max(1, std::min(in->nthreads > 0 ? in->nthreads : 8, 12));

    std::vector<std::vector<std::pair<int32_t, double>>> adj(nv);
    std::vector<double> diag(nv, 0.0);
    for (int32_t i = 0; i < nv; ++i) adj[i].reserve(8);

    auto add_edge_w = [&](int32_t a, int32_t b, double w) {
        diag[a] += w;
        diag[b] += w;
        auto add_one = [&](int32_t u, int32_t v) {
            for (auto &kv : adj[u]) {
                if (kv.first == v) { kv.second -= w; return; }
            }
            adj[u].emplace_back(v, -w);
        };
        add_one(a, b);
        add_one(b, a);
    };

    for (int32_t k = 0; k < nt; ++k) {
        const int32_t v0 = in->tris[3 * k + 0];
        const int32_t v1 = in->tris[3 * k + 1];
        const int32_t v2 = in->tris[3 * k + 2];
        const double *we = &in->w_edge[static_cast<size_t>(k) * 3];
        add_edge_w(v0, v1, we[0]);
        add_edge_w(v1, v2, we[1]);
        add_edge_w(v2, v0, we[2]);
    }

    std::vector<int32_t> row_ptr(nv + 1, 0);
    for (int32_t i = 0; i < nv; ++i) row_ptr[i + 1] = row_ptr[i] + static_cast<int32_t>(adj[i].size());
    std::vector<int32_t> col_idx(row_ptr[nv]);
    std::vector<double> col_val(row_ptr[nv]);
    std::vector<double> inv_diag(nv, 0.0);
    for (int32_t i = 0; i < nv; ++i) {
        int32_t p = row_ptr[i];
        for (const auto &kv : adj[i]) {
            col_idx[p] = kv.first;
            col_val[p] = kv.second;
            ++p;
        }
        inv_diag[i] = (!in->is_fixed[i] && diag[i] > 1e-15) ? (1.0 / diag[i]) : 0.0;
    }
    adj.clear();
    adj.shrink_to_fit();

    std::vector<double> rhs(static_cast<size_t>(nv) * 2, 0.0);
    std::vector<double> x(static_cast<size_t>(nv) * 2, 0.0);
    std::vector<double> r(static_cast<size_t>(nv) * 2, 0.0);
    std::vector<double> z(static_cast<size_t>(nv) * 2, 0.0);
    std::vector<double> p_vec(static_cast<size_t>(nv) * 2, 0.0);
    std::vector<double> Ap(static_cast<size_t>(nv) * 2, 0.0);

    std::vector<double> t_dot1(nthreads, 0.0), t_dot2(nthreads, 0.0);
    std::vector<double> t_dot3(nthreads, 0.0), t_dot4(nthreads, 0.0);

    auto matvec = [&](const double *vin, double *vout) {
        parallel_for(nv, nthreads, [&](int /*tid*/, int a, int b) {
            for (int32_t i = a; i < b; ++i) {
                if (in->is_fixed[i]) {
                    vout[2 * i] = 0.0;
                    vout[2 * i + 1] = 0.0;
                    continue;
                }
                double sx = diag[i] * vin[2 * i];
                double sy = diag[i] * vin[2 * i + 1];
                const int32_t pa = row_ptr[i], pb = row_ptr[i + 1];
                for (int32_t k = pa; k < pb; ++k) {
                    const int32_t j = col_idx[k];
                    const double w = col_val[k];
                    sx += w * vin[2 * j];
                    sy += w * vin[2 * j + 1];
                }
                vout[2 * i] = sx;
                vout[2 * i + 1] = sy;
            }
        });
    };

    int32_t it_done = 0;
    for (int32_t it = 0; it < in->max_arap_iters; ++it) {
        it_done = it + 1;
        arap_local_rhs(nv, nt, in->tris, in->ref_e, in->w_edge, in->uv, rhs.data(), nthreads);
        std::memcpy(x.data(), in->uv, static_cast<size_t>(nv) * 2 * sizeof(double));

        matvec(x.data(), Ap.data());
        std::fill(t_dot1.begin(), t_dot1.end(), 0.0);
        std::fill(t_dot2.begin(), t_dot2.end(), 0.0);
        std::fill(t_dot3.begin(), t_dot3.end(), 0.0);
        std::fill(t_dot4.begin(), t_dot4.end(), 0.0);

        parallel_for(nv, nthreads, [&](int tid, int a, int b) {
            double rzx = 0.0, rzy = 0.0, b2x = 0.0, b2y = 0.0;
            for (int32_t i = a; i < b; ++i) {
                if (in->is_fixed[i]) {
                    r[2 * i] = 0.0; r[2 * i + 1] = 0.0;
                    z[2 * i] = 0.0; z[2 * i + 1] = 0.0;
                    p_vec[2 * i] = 0.0; p_vec[2 * i + 1] = 0.0;
                    continue;
                }
                const double rx = rhs[2 * i] - Ap[2 * i];
                const double ry = rhs[2 * i + 1] - Ap[2 * i + 1];
                const double id = inv_diag[i];
                const double zx = id * rx, zy = id * ry;
                r[2 * i] = rx; r[2 * i + 1] = ry;
                z[2 * i] = zx; z[2 * i + 1] = zy;
                p_vec[2 * i] = zx; p_vec[2 * i + 1] = zy;
                rzx += rx * zx; rzy += ry * zy;
                b2x += rx * rx; b2y += ry * ry;
            }
            t_dot1[tid] = rzx; t_dot2[tid] = rzy;
            t_dot3[tid] = b2x; t_dot4[tid] = b2y;
        });

        double rz_x = 0.0, rz_y = 0.0, r0_x = 0.0, r0_y = 0.0;
        for (int t = 0; t < nthreads; ++t) {
            rz_x += t_dot1[t]; rz_y += t_dot2[t];
            r0_x += t_dot3[t]; r0_y += t_dot4[t];
        }
        const double tol2_x = std::max(1e-24, in->pcg_rel_tol * in->pcg_rel_tol * r0_x);
        const double tol2_y = std::max(1e-24, in->pcg_rel_tol * in->pcg_rel_tol * r0_y);

        // u and v share the same Laplacian and are solved simultaneously per CSR pass.
        for (int32_t pit = 0; pit < in->max_pcg_iters; ++pit) {
            if (rz_x < 1e-26 && rz_y < 1e-26) break;
            matvec(p_vec.data(), Ap.data());

            std::fill(t_dot1.begin(), t_dot1.end(), 0.0);
            std::fill(t_dot2.begin(), t_dot2.end(), 0.0);
            parallel_for(nv, nthreads, [&](int tid, int a, int b) {
                double pax = 0.0, pay = 0.0;
                for (int32_t i = a; i < b; ++i) {
                    if (in->is_fixed[i]) continue;
                    pax += p_vec[2 * i] * Ap[2 * i];
                    pay += p_vec[2 * i + 1] * Ap[2 * i + 1];
                }
                t_dot1[tid] = pax; t_dot2[tid] = pay;
            });
            double pAp_x = 0.0, pAp_y = 0.0;
            for (int t = 0; t < nthreads; ++t) { pAp_x += t_dot1[t]; pAp_y += t_dot2[t]; }

            const double alpha_x = (pAp_x > 1e-28) ? (rz_x / pAp_x) : 0.0;
            const double alpha_y = (pAp_y > 1e-28) ? (rz_y / pAp_y) : 0.0;

            std::fill(t_dot1.begin(), t_dot1.end(), 0.0);
            std::fill(t_dot2.begin(), t_dot2.end(), 0.0);
            std::fill(t_dot3.begin(), t_dot3.end(), 0.0);
            std::fill(t_dot4.begin(), t_dot4.end(), 0.0);
            parallel_for(nv, nthreads, [&](int tid, int a, int b) {
                double nrzx = 0.0, nrzy = 0.0, r2x = 0.0, r2y = 0.0;
                for (int32_t i = a; i < b; ++i) {
                    if (in->is_fixed[i]) continue;
                    x[2 * i]     += alpha_x * p_vec[2 * i];
                    x[2 * i + 1] += alpha_y * p_vec[2 * i + 1];
                    const double rx = r[2 * i] - alpha_x * Ap[2 * i];
                    const double ry = r[2 * i + 1] - alpha_y * Ap[2 * i + 1];
                    const double id = inv_diag[i];
                    const double zx = id * rx, zy = id * ry;
                    r[2 * i] = rx; r[2 * i + 1] = ry;
                    z[2 * i] = zx; z[2 * i + 1] = zy;
                    nrzx += rx * zx; nrzy += ry * zy;
                    r2x += rx * rx; r2y += ry * ry;
                }
                t_dot1[tid] = nrzx; t_dot2[tid] = nrzy;
                t_dot3[tid] = r2x;  t_dot4[tid] = r2y;
            });

            double rz_new_x = 0.0, rz_new_y = 0.0, r2_x = 0.0, r2_y = 0.0;
            for (int t = 0; t < nthreads; ++t) {
                rz_new_x += t_dot1[t]; rz_new_y += t_dot2[t];
                r2_x += t_dot3[t]; r2_y += t_dot4[t];
            }
            if (r2_x <= tol2_x && r2_y <= tol2_y) break;

            const double beta_x = (rz_x > 1e-28) ? (rz_new_x / rz_x) : 0.0;
            const double beta_y = (rz_y > 1e-28) ? (rz_new_y / rz_y) : 0.0;
            parallel_for(nv, nthreads, [&](int /*tid*/, int a, int b) {
                for (int32_t i = a; i < b; ++i) {
                    if (in->is_fixed[i]) continue;
                    p_vec[2 * i]     = z[2 * i]     + beta_x * p_vec[2 * i];
                    p_vec[2 * i + 1] = z[2 * i + 1] + beta_y * p_vec[2 * i + 1];
                }
            });
            rz_x = rz_new_x;
            rz_y = rz_new_y;
        }

        const double t_max = max_bijective_step(nt, in->tris, in->uv, x.data(), nthreads);
        const double step = std::min(1.0, 0.85 * t_max);
        if (step <= 1e-12) break;

        std::vector<double> t_maxchg(nthreads, 0.0);
        parallel_for(nv, nthreads, [&](int tid, int a, int b) {
            double mc = 0.0;
            for (int32_t i = a; i < b; ++i) {
                if (in->is_fixed[i]) continue;
                const double dx = step * (x[2 * i] - in->uv[2 * i]);
                const double dy = step * (x[2 * i + 1] - in->uv[2 * i + 1]);
                in->uv[2 * i] += dx;
                in->uv[2 * i + 1] += dy;
                const double ad = std::max(std::fabs(dx), std::fabs(dy));
                if (ad > mc) mc = ad;
            }
            t_maxchg[tid] = mc;
        });
        double max_chg = 0.0;
        for (int t = 0; t < nthreads; ++t) if (t_maxchg[t] > max_chg) max_chg = t_maxchg[t];

        // Re-center scaffold rest edges when step is barrier-limited to prevent drag on real mesh.
        if (t_max < 0.8) {
            parallel_for(nt - nr, nthreads, [&](int /*tid*/, int a, int b) {
                for (int32_t kk = a; kk < b; ++kk) {
                    const int32_t k = nr + kk;
                    const int32_t v0 = in->tris[3 * k + 0];
                    const int32_t v1 = in->tris[3 * k + 1];
                    const int32_t v2 = in->tris[3 * k + 2];
                    double *re = &in->ref_e[static_cast<size_t>(k) * 6];
                    re[0] = in->uv[2 * v1] - in->uv[2 * v0];
                    re[1] = in->uv[2 * v1 + 1] - in->uv[2 * v0 + 1];
                    re[2] = in->uv[2 * v2] - in->uv[2 * v1];
                    re[3] = in->uv[2 * v2 + 1] - in->uv[2 * v1 + 1];
                    re[4] = in->uv[2 * v0] - in->uv[2 * v2];
                    re[5] = in->uv[2 * v0 + 1] - in->uv[2 * v2 + 1];
                }
            });
        }

        if (max_chg < in->tol_step && it >= 8) break;
    }
    return it_done;
}

}  // extern "C"
