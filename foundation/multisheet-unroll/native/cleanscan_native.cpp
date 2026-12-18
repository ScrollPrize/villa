// CleanScan — Noyau natif C++17 (IEEE-754 strict, déterministe, multi-cœurs Apple Silicon).
// Implémente :
//   1. Filtrage gaussien 3D séparable (sigma=0.7, mode=reflect, parité SciPy < 1e-5)
//   2. Détection indépendante des faces basses (LO) et hautes (HI) avec seuil local (z, x),
//      garde-bord 4 voxels, masquage d'inclusions minérales, détection de faces faibles (cas 1-6)
//   3. Détection des creux de densité internes dans les piles épaisses (section 2.3 & 2.4)
//   4. Recensement direct indépendant par crêtes du profil brut (cas 26)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

inline int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
}

std::vector<float> make_gauss_kernel(float sigma, float truncate = 4.0f) {
    int radius = std::max(1, static_cast<int>(std::floor(truncate * sigma + 0.5f)));
    std::vector<float> k(2 * radius + 1);
    double sum = 0.0;
    double inv2s2 = 1.0 / (2.0 * double(sigma) * double(sigma));
    for (int i = -radius; i <= radius; ++i) {
        double v = std::exp(-double(i * i) * inv2s2);
        k[i + radius] = static_cast<float>(v);
        sum += v;
    }
    for (float &v : k) v = static_cast<float>(double(v) / sum);
    return k;
}

#include "core_utils.hpp"

using vesuvius::parallel_for;

}  // namespace

extern "C" {

// 1. Filtre gaussien 3D séparable sur brut uint8 [nz, ny, nx] -> S float32 [nz, ny, nx]
void cs_gaussian_3d_u8(
    const uint8_t *brut,
    float *out,
    int nz,
    int ny,
    int nx,
    float sigma,
    int nthreads
) {
    auto k = make_gauss_kernel(sigma);
    const int rad = static_cast<int>(k.size()) / 2;
    const size_t total = static_cast<size_t>(nz) * ny * nx;
    std::vector<float> tmp1(total);
    std::vector<float> tmp2(total);

    // Passe X (sur chaque (z, y))
    parallel_for(nz, nthreads, [&](int z0, int z1) {
        for (int z = z0; z < z1; ++z) {
            for (int y = 0; y < ny; ++y) {
                const size_t base = (static_cast<size_t>(z) * ny + y) * nx;
                const uint8_t *src = brut + base;
                float *dst = tmp1.data() + base;
                for (int x = 0; x < nx; ++x) {
                    float acc = 0.0f;
                    if (x >= rad && x < nx - rad) {
                        for (int r = -rad; r <= rad; ++r) {
                            acc += k[r + rad] * static_cast<float>(src[x + r]);
                        }
                    } else {
                        for (int r = -rad; r <= rad; ++r) {
                            acc += k[r + rad] * static_cast<float>(src[reflect_idx(x + r, nx)]);
                        }
                    }
                    dst[x] = acc;
                }
            }
        }
    });

    // Passe Y (sur chaque z)
    parallel_for(nz, nthreads, [&](int z0, int z1) {
        for (int z = z0; z < z1; ++z) {
            const size_t zbase = static_cast<size_t>(z) * ny * nx;
            for (int y = 0; y < ny; ++y) {
                float *dst = tmp2.data() + zbase + static_cast<size_t>(y) * nx;
                std::memset(dst, 0, sizeof(float) * nx);
                for (int r = -rad; r <= rad; ++r) {
                    const float w = k[r + rad];
                    const int yr = reflect_idx(y + r, ny);
                    const float *src = tmp1.data() + zbase + static_cast<size_t>(yr) * nx;
                    for (int x = 0; x < nx; ++x) {
                        dst[x] += w * src[x];
                    }
                }
            }
        }
    });

    // Passe Z (sur chaque z)
    parallel_for(nz, nthreads, [&](int z0, int z1) {
        const size_t plane = static_cast<size_t>(ny) * nx;
        for (int z = z0; z < z1; ++z) {
            float *dst = out + static_cast<size_t>(z) * plane;
            std::memset(dst, 0, sizeof(float) * plane);
            for (int r = -rad; r <= rad; ++r) {
                const float w = k[r + rad];
                const int zr = reflect_idx(z + r, nz);
                const float *src = tmp2.data() + static_cast<size_t>(zr) * plane;
                for (size_t i = 0; i < plane; ++i) {
                    dst[i] += w * src[i];
                }
            }
        }
    });
}

// 2. Extraction CleanScan par colonne (z, x) :
//    - faces basses indépendantes LO (air -> papier)
//    - faces hautes indépendantes HI (papier -> air)
//    - segments appariés (lo_y, hi_y, clo, chi, is_inclusion)
//    - creux de densité internes dans les segments épais
//    - recensement direct indépendant (crêtes sur profil lissé 1D)
//
// Deux passes : passe 1 calcule les comptes par colonne (exact), passe 2 remplit les tableaux CSR.

struct FaceRec {
    float y;
    uint8_t cls;      // 1 = bordée d'air, 2 = joint mince, 3 = faible
    uint8_t inclusion;
};

struct SegRec {
    float lo;
    float hi;
    uint8_t clo;
    uint8_t chi;
    uint8_t inclusion;
    float peak;
};

struct TroughRec {
    float y;
    float prom;
    int32_t seg_local;
};

struct ColData {
    std::vector<FaceRec> los;
    std::vector<FaceRec> his;
    std::vector<SegRec> segs;
    std::vector<TroughRec> troughs;
    std::vector<float> ridges;
};

static void analyze_column(
    const uint8_t *brut,
    const float *S,
    int /*nz*/,
    int ny,
    int nx,
    int z,
    int x,
    float M,
    float NA,
    float NP,
    float incl_thr,
    float weak_pap_frac,
    float creux_min_drop,
    float ridge_min_val,
    float ridge_min_prom,
    ColData &out
) {
    out.los.clear();
    out.his.clear();
    out.segs.clear();
    out.troughs.clear();
    out.ridges.clear();

    const size_t stride_y = static_cast<size_t>(nx);
    const size_t base = static_cast<size_t>(z) * ny * nx + x;

    // Charger la colonne 1D en cache L1 (ny ~ 241)
    float s[512];
    uint8_t b[512];
    uint8_t znear[512];
    const int n = std::min(ny, 512);
    for (int y = 0; y < n; ++y) {
        size_t idx = base + static_cast<size_t>(y) * stride_y;
        s[y] = S[idx];
        b[y] = brut[idx];
    }

    // Garde-bord 4 voxels : aucun bord de lecture (b==0) à <= 3 voxels
    for (int y = 0; y < n; ++y) {
        uint8_t bad = (y < 4 || y >= n - 4) ? 1 : 0;
        if (!bad) {
            for (int d = -3; d <= 3; ++d) {
                if (b[y + d] == 0) {
                    bad = 1;
                    break;
                }
            }
        }
        znear[y] = bad;
    }

    const float span = std::max(NP - NA, 1.0f);
    const float weak_np = M + weak_pap_frac * (NP - M);

    // ---- 2a. Détection indépendante des faces basses (LO : s[y] < M <= s[y+1])
    for (int y = 4; y < n - 4; ++y) {
        if (s[y] < M && s[y + 1] >= M) {
            if (b[y] == 0 || b[y - 1] == 0 || b[y - 2] == 0 || b[y - 3] == 0) continue;
            float pmax = std::max({s[y + 1], s[y + 2], s[y + 3]});
            if (pmax < weak_np) continue;
            float denom = std::max(s[y + 1] - s[y], 1e-3f);
            float y_lo = static_cast<float>(y) + (M - s[y]) / denom;
            float amin = std::min({s[y], s[y - 1], s[y - 2]});
            uint8_t cls;
            if (pmax >= NP) {
                cls = (amin <= NA) ? 1 : 2;
            } else {
                cls = 3;  // face faible (feuille fine)
            }
            uint8_t inc = (b[y + 1] >= incl_thr || b[y + 2] >= incl_thr || pmax >= incl_thr) ? 1 : 0;
            out.los.push_back({y_lo, cls, inc});
        }
    }

    // ---- 2b. Détection indépendante des faces hautes (HI : s[y] >= M > s[y+1])
    for (int y = 4; y < n - 4; ++y) {
        if (s[y] >= M && s[y + 1] < M) {
            if (b[y + 1] == 0 || b[y + 2] == 0 || b[y + 3] == 0 || b[y + 4] == 0) continue;
            float pmax = std::max({s[y], s[y - 1], s[y - 2]});
            if (pmax < weak_np) continue;
            float denom = std::max(s[y] - s[y + 1], 1e-3f);
            float y_hi = static_cast<float>(y) + (s[y] - M) / denom;
            float amin = std::min({s[y + 1], s[y + 2], s[y + 3]});
            uint8_t cls;
            if (pmax >= NP) {
                cls = (amin <= NA) ? 1 : 2;
            } else {
                cls = 3;
            }
            uint8_t inc = (b[y] >= incl_thr || b[y - 1] >= incl_thr || pmax >= incl_thr) ? 1 : 0;
            out.his.push_back({y_hi, cls, inc});
        }
    }

    // ---- 2c. Appariement LO -> premier HI suivant (conserve segments complets + détection d'inclusions)
    size_t ih = 0;
    for (size_t il = 0; il < out.los.size(); ++il) {
        const auto &lo = out.los[il];
        while (ih < out.his.size() && out.his[ih].y <= lo.y) ++ih;
        if (ih >= out.his.size()) break;
        // Vérifier qu'il n'y a pas un autre LO avant ce HI
        if (il + 1 < out.los.size() && out.los[il + 1].y < out.his[ih].y) continue;
        const auto &hi = out.his[ih];

        int yi0 = std::max(0, static_cast<int>(std::ceil(lo.y)));
        int yi1 = std::min(n - 1, static_cast<int>(std::floor(hi.y)));
        float peak = 0.0f;
        int sat_cnt = 0;
        int total_cnt = std::max(1, yi1 - yi0 + 1);
        for (int y = yi0; y <= yi1; ++y) {
            if (s[y] > peak) peak = s[y];
            if (static_cast<float>(b[y]) >= incl_thr || s[y] >= incl_thr) ++sat_cnt;
        }
        uint8_t is_inc = (peak >= incl_thr && (sat_cnt * 2 >= total_cnt || peak >= 245.0f)) ? 1 : 0;
        int seg_idx = static_cast<int>(out.segs.size());
        out.segs.push_back({lo.y, hi.y, lo.cls, hi.cls, is_inc, peak});

        // ---- 2d. Creux de densité internes dans les segments épais (>= 5 vox, non inclusion)
        if (!is_inc && (hi.y - lo.y) >= 5.0f) {
            int ya = std::max(4, static_cast<int>(std::ceil(lo.y)) + 2);
            int yb = std::min(n - 5, static_cast<int>(std::floor(hi.y)) - 2);
            for (int y = ya; y <= yb; ++y) {
                if (s[y] <= s[y - 1] && s[y] <= s[y + 1] && (s[y] < s[y - 1] || s[y] < s[y + 1])) {
                    // Pic gauche dans [yi0, y-1] et pic droit dans [y+1, yi1]
                    float lmax = s[y];
                    for (int k = y - 1; k >= yi0; --k) {
                        if (s[k] > lmax) lmax = s[k];
                    }
                    float rmax = s[y];
                    for (int k = y + 1; k <= yi1; ++k) {
                        if (s[k] > rmax) rmax = s[k];
                    }
                    float prom = (std::min(lmax, rmax) - s[y]) / span;
                    if (prom >= creux_min_drop) {
                        // Raffinement parabolique sous-voxel
                        float denom_p = (s[y - 1] - 2.0f * s[y] + s[y + 1]);
                        float delta = (std::abs(denom_p) > 1e-4f)
                                          ? std::clamp(0.5f * (s[y - 1] - s[y + 1]) / denom_p, -0.5f, 0.5f)
                                          : 0.0f;
                        out.troughs.push_back({static_cast<float>(y) + delta, prom, seg_idx});
                    }
                }
            }
        }
        ++ih;
    }

    // ---- 2e. Recensement direct indépendant (crêtes sur profil brut lissé 1D, hors seuils LO/HI)
    float r1[512];
    const float w0 = 0.27901f, w1 = 0.24197f, w2 = 0.11852f;  // Gaussien 1D sigma=1.0
    for (int y = 0; y < n; ++y) {
        float acc = w0 * b[y]
                  + w1 * (b[reflect_idx(y - 1, n)] + b[reflect_idx(y + 1, n)])
                  + w2 * (b[reflect_idx(y - 2, n)] + b[reflect_idx(y + 2, n)]);
        r1[y] = acc;
    }
    int last_ridge = -10;
    for (int y = 4; y < n - 4; ++y) {
        if (znear[y]) continue;
        if (r1[y] >= ridge_min_val && r1[y] >= r1[y - 1] && r1[y] >= r1[y + 1] && (r1[y] > r1[y - 1] || r1[y] > r1[y + 1])) {
            if (static_cast<float>(b[y]) >= incl_thr) continue;
            // Proéminence locale dans une fenêtre ±8 voxels
            float lmin = r1[y], rmin = r1[y];
            for (int k = std::max(4, y - 8); k < y; ++k) lmin = std::min(lmin, r1[k]);
            for (int k = y + 1; k <= std::min(n - 5, y + 8); ++k) rmin = std::min(rmin, r1[k]);
            float prom = r1[y] - std::max(lmin, rmin);
            if (prom >= ridge_min_prom && (y - last_ridge) >= 3) {
                float denom_p = (r1[y - 1] - 2.0f * r1[y] + r1[y + 1]);
                float delta = (std::abs(denom_p) > 1e-4f)
                                  ? std::clamp(0.5f * (r1[y - 1] - r1[y + 1]) / denom_p, -0.5f, 0.5f)
                                  : 0.0f;
                out.ridges.push_back(static_cast<float>(y) + delta);
                last_ridge = y;
            }
        }
    }
}

struct ExtractHandle {
    int64_t ncol;
    std::vector<int32_t> lo_ptr, hi_ptr, seg_ptr, tro_ptr, ridge_ptr;
    std::vector<float> lo_y, hi_y;
    std::vector<uint8_t> lo_cls, hi_cls, lo_inc, hi_inc;
    std::vector<float> seg_lo, seg_hi, seg_peak;
    std::vector<uint8_t> seg_clo, seg_chi, seg_inc;
    std::vector<float> tro_y, tro_prom;
    std::vector<int32_t> tro_seg;
    std::vector<float> ridge_y;
};

struct CsExtractIn {
    const uint8_t *brut;
    const float *S;
    const float *milieu_map;
    const float *n_air_map;
    const float *n_pap_map;
    int32_t nz;
    int32_t ny;
    int32_t nx;
    int32_t nthreads;
    float incl_thr;
    float weak_pap_frac;
    float creux_min_drop;
    float ridge_min_val;
    float ridge_min_prom;
};

struct CsExtractOut {
    int32_t *lo_ptr; float *lo_y; uint8_t *lo_cls; uint8_t *lo_inc;
    int32_t *hi_ptr; float *hi_y; uint8_t *hi_cls; uint8_t *hi_inc;
    int32_t *seg_ptr; float *seg_lo; float *seg_hi; float *seg_peak;
    uint8_t *seg_clo; uint8_t *seg_chi; uint8_t *seg_inc;
    int32_t *tro_ptr; float *tro_y; float *tro_prom; int32_t *tro_seg;
    int32_t *ridge_ptr; float *ridge_y;
};

ExtractHandle *cs_extract_all(const CsExtractIn *in) {
    const int nz = in->nz, ny = in->ny, nx = in->nx;
    const int64_t ncol = static_cast<int64_t>(nz) * nx;
    std::vector<ColData> cols(ncol);

    parallel_for(nz, in->nthreads, [&](int z0, int z1) {
        for (int z = z0; z < z1; ++z) {
            for (int x = 0; x < nx; ++x) {
                int64_t c = static_cast<int64_t>(z) * nx + x;
                analyze_column(
                    in->brut, in->S, nz, ny, nx, z, x,
                    in->milieu_map[c], in->n_air_map[c], in->n_pap_map[c],
                    in->incl_thr, in->weak_pap_frac, in->creux_min_drop,
                    in->ridge_min_val, in->ridge_min_prom, cols[c]
                );
            }
        }
    });

    auto *H = new ExtractHandle();
    H->ncol = ncol;
    H->lo_ptr.resize(ncol + 1, 0);
    H->hi_ptr.resize(ncol + 1, 0);
    H->seg_ptr.resize(ncol + 1, 0);
    H->tro_ptr.resize(ncol + 1, 0);
    H->ridge_ptr.resize(ncol + 1, 0);

    for (int64_t c = 0; c < ncol; ++c) {
        H->lo_ptr[c + 1] = H->lo_ptr[c] + static_cast<int32_t>(cols[c].los.size());
        H->hi_ptr[c + 1] = H->hi_ptr[c] + static_cast<int32_t>(cols[c].his.size());
        H->seg_ptr[c + 1] = H->seg_ptr[c] + static_cast<int32_t>(cols[c].segs.size());
        H->tro_ptr[c + 1] = H->tro_ptr[c] + static_cast<int32_t>(cols[c].troughs.size());
        H->ridge_ptr[c + 1] = H->ridge_ptr[c] + static_cast<int32_t>(cols[c].ridges.size());
    }

    const int32_t nlo = H->lo_ptr[ncol];
    const int32_t nhi = H->hi_ptr[ncol];
    const int32_t nseg = H->seg_ptr[ncol];
    const int32_t ntro = H->tro_ptr[ncol];
    const int32_t nrid = H->ridge_ptr[ncol];

    H->lo_y.resize(nlo); H->lo_cls.resize(nlo); H->lo_inc.resize(nlo);
    H->hi_y.resize(nhi); H->hi_cls.resize(nhi); H->hi_inc.resize(nhi);
    H->seg_lo.resize(nseg); H->seg_hi.resize(nseg); H->seg_peak.resize(nseg);
    H->seg_clo.resize(nseg); H->seg_chi.resize(nseg); H->seg_inc.resize(nseg);
    H->tro_y.resize(ntro); H->tro_prom.resize(ntro); H->tro_seg.resize(ntro);
    H->ridge_y.resize(nrid);

    for (int64_t c = 0; c < ncol; ++c) {
        int32_t k = H->lo_ptr[c];
        for (const auto &r : cols[c].los) {
            H->lo_y[k] = r.y; H->lo_cls[k] = r.cls; H->lo_inc[k] = r.inclusion; ++k;
        }
        k = H->hi_ptr[c];
        for (const auto &r : cols[c].his) {
            H->hi_y[k] = r.y; H->hi_cls[k] = r.cls; H->hi_inc[k] = r.inclusion; ++k;
        }
        int32_t sbase = H->seg_ptr[c];
        k = sbase;
        for (const auto &r : cols[c].segs) {
            H->seg_lo[k] = r.lo; H->seg_hi[k] = r.hi; H->seg_peak[k] = r.peak;
            H->seg_clo[k] = r.clo; H->seg_chi[k] = r.chi; H->seg_inc[k] = r.inclusion; ++k;
        }
        k = H->tro_ptr[c];
        for (const auto &r : cols[c].troughs) {
            H->tro_y[k] = r.y; H->tro_prom[k] = r.prom; H->tro_seg[k] = sbase + r.seg_local; ++k;
        }
        k = H->ridge_ptr[c];
        for (float v : cols[c].ridges) {
            H->ridge_y[k] = v; ++k;
        }
    }
    return H;
}

void cs_extract_counts(const ExtractHandle *H, int32_t *out5) {
    out5[0] = H->lo_ptr[H->ncol];
    out5[1] = H->hi_ptr[H->ncol];
    out5[2] = H->seg_ptr[H->ncol];
    out5[3] = H->tro_ptr[H->ncol];
    out5[4] = H->ridge_ptr[H->ncol];
}

void cs_extract_copy(const ExtractHandle *H, const CsExtractOut *o) {
    const size_t nc1 = static_cast<size_t>(H->ncol + 1);
    std::memcpy(o->lo_ptr, H->lo_ptr.data(), nc1 * sizeof(int32_t));
    std::memcpy(o->hi_ptr, H->hi_ptr.data(), nc1 * sizeof(int32_t));
    std::memcpy(o->seg_ptr, H->seg_ptr.data(), nc1 * sizeof(int32_t));
    std::memcpy(o->tro_ptr, H->tro_ptr.data(), nc1 * sizeof(int32_t));
    std::memcpy(o->ridge_ptr, H->ridge_ptr.data(), nc1 * sizeof(int32_t));

    if (!H->lo_y.empty()) {
        std::memcpy(o->lo_y, H->lo_y.data(), H->lo_y.size() * sizeof(float));
        std::memcpy(o->lo_cls, H->lo_cls.data(), H->lo_cls.size());
        std::memcpy(o->lo_inc, H->lo_inc.data(), H->lo_inc.size());
    }
    if (!H->hi_y.empty()) {
        std::memcpy(o->hi_y, H->hi_y.data(), H->hi_y.size() * sizeof(float));
        std::memcpy(o->hi_cls, H->hi_cls.data(), H->hi_cls.size());
        std::memcpy(o->hi_inc, H->hi_inc.data(), H->hi_inc.size());
    }
    if (!H->seg_lo.empty()) {
        std::memcpy(o->seg_lo, H->seg_lo.data(), H->seg_lo.size() * sizeof(float));
        std::memcpy(o->seg_hi, H->seg_hi.data(), H->seg_hi.size() * sizeof(float));
        std::memcpy(o->seg_peak, H->seg_peak.data(), H->seg_peak.size() * sizeof(float));
        std::memcpy(o->seg_clo, H->seg_clo.data(), H->seg_clo.size());
        std::memcpy(o->seg_chi, H->seg_chi.data(), H->seg_chi.size());
        std::memcpy(o->seg_inc, H->seg_inc.data(), H->seg_inc.size());
    }
    if (!H->tro_y.empty()) {
        std::memcpy(o->tro_y, H->tro_y.data(), H->tro_y.size() * sizeof(float));
        std::memcpy(o->tro_prom, H->tro_prom.data(), H->tro_prom.size() * sizeof(float));
        std::memcpy(o->tro_seg, H->tro_seg.data(), H->tro_seg.size() * sizeof(int32_t));
    }
    if (!H->ridge_y.empty()) {
        std::memcpy(o->ridge_y, H->ridge_y.data(), H->ridge_y.size() * sizeof(float));
    }
}

// Generate chunk XYZ coordinates for straightened slab extraction
// et packe le résultat FP32 -> uint8 avec masque de bornes (évite les copies NumPy sur 38,75M pts).
void cs_fill_redressement_pts(
    float *pts_out,
    const float *plane_nu,
    const float *origins_v,
    int k,
    int per_slice,
    int nthreads
) {
    parallel_for(k, nthreads, [&](int a, int b) {
        for (int s = a; s < b; ++s) {
            const float ox = origins_v[3 * s + 0];
            const float oy = origins_v[3 * s + 1];
            const float oz = origins_v[3 * s + 2];
            float *dst = pts_out + static_cast<size_t>(s) * per_slice * 3;
            for (int i = 0; i < per_slice; ++i) {
                dst[3 * i + 0] = ox + plane_nu[3 * i + 0];
                dst[3 * i + 1] = oy + plane_nu[3 * i + 1];
                dst[3 * i + 2] = oz + plane_nu[3 * i + 2];
            }
        }
    });
}

int64_t cs_pack_redressement_u8(
    const float *vals,
    const float *pts,
    uint8_t *out_u8,
    int64_t n_pts,
    float lo0, float lo1, float lo2,
    float hi0, float hi1, float hi2,
    int nthreads
) {
    int t = std::max(1, std::min(nthreads, 16));
    std::vector<int64_t> hors_part(t, 0);
    std::vector<std::thread> pool;
    pool.reserve(t);
    for (int tid = 0; tid < t; ++tid) {
        int64_t a = (n_pts * tid) / t;
        int64_t b = (n_pts * (tid + 1)) / t;
        pool.emplace_back([&, tid, a, b]() {
            int64_t h = 0;
            for (int64_t i = a; i < b; ++i) {
                const float x = pts[3 * i + 0];
                const float y = pts[3 * i + 1];
                const float z = pts[3 * i + 2];
                if (x >= lo0 && x <= hi0 && y >= lo1 && y <= hi1 && z >= lo2 && z <= hi2) {
                    float v = std::nearbyintf(vals[i]);
                    if (v < 0.0f) v = 0.0f;
                    else if (v > 255.0f) v = 255.0f;
                    out_u8[i] = static_cast<uint8_t>(v);
                } else {
                    out_u8[i] = 0;
                    ++h;
                }
            }
            hors_part[tid] = h;
        });
    }
    for (auto &th : pool) th.join();
    int64_t total_h = 0;
    for (int64_t h : hors_part) total_h += h;
    return total_h;
}

void cs_extract_free(ExtractHandle *H) {
    delete H;
}

}  // extern "C"
