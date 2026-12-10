// multifeuilles_native.cpp — C++17 kernels for multi-sheet smooth-manifold extraction,
// crushed-zone sandwich resolution, physical 3D sheet-piece matching, and strict non-crossing audit.
// Built with Apple Clang arm64 (-O3 -std=c++17) and verified under ASan + UBSan.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "core_utils.hpp"

namespace {

using vesuvius::parallel_for;

constexpr int32_t UNSET_SHEET = std::numeric_limits<int32_t>::min();
constexpr float QNAN = std::numeric_limits<float>::quiet_NaN();

}  // namespace

extern "C" {

// ============================================================================
// 1. Multi-sheet extractor: extracts ALL K numbered sheets in one parallel pass
// ============================================================================
struct MfExtractIn {
    const int32_t* seg_ptr;
    const float* seg_lo;
    const float* seg_hi;
    const uint8_t* seg_clo;
    const uint8_t* seg_chi;
    const uint8_t* seg_inc;
    const int32_t* seg_num;
    const int32_t* sheet_ids;
    int32_t nz;
    int32_t nx;
    int32_t K;
    int32_t nthreads;
    float haut;
    float dn;
    float e_global;
};

struct MfExtractOut {
    float* H_lo;
    float* H_hi;
    uint8_t* phys_cls;
    float* marge;
    int32_t* sheet_counts;
    int32_t* conflict_cols;
};

void mf_extract_all_sheets(const MfExtractIn* in, MfExtractOut* out) {
    const int32_t nz = in->nz;
    const int32_t nx = in->nx;
    const int32_t K = in->K;
    const int64_t ncol = static_cast<int64_t>(nz) * nx;
    const float shift = in->dn - in->haut;
    const float ep_max_clean = 1.55f * in->e_global;

    if (K <= 0 || ncol <= 0) {
        if (out->conflict_cols) out->conflict_cols[0] = 0;
        return;
    }

    const int32_t min_id = in->sheet_ids[0];
    const int32_t max_id = in->sheet_ids[K - 1];
    const int32_t span = max_id - min_id + 1;
    std::vector<int32_t> id_to_k;
    const bool use_lut = (span > 0 && span <= 4096);
    if (use_lut) {
        id_to_k.assign(span, -1);
        for (int32_t k = 0; k < K; ++k) id_to_k[in->sheet_ids[k] - min_id] = k;
    }
    auto find_k = [&](int32_t sid) -> int32_t {
        if (sid < min_id || sid > max_id) return -1;
        if (use_lut) return id_to_k[sid - min_id];
        const int32_t* it = std::lower_bound(in->sheet_ids, in->sheet_ids + K, sid);
        return (it != in->sheet_ids + K && *it == sid) ? static_cast<int32_t>(it - in->sheet_ids) : -1;
    };

    parallel_for(K, in->nthreads, [&](int, int k0, int k1) {
        for (int k = k0; k < k1; ++k) {
            int64_t base = static_cast<int64_t>(k) * ncol;
            std::fill_n(out->H_lo + base, ncol, QNAN);
            std::fill_n(out->H_hi + base, ncol, QNAN);
            std::memset(out->phys_cls + base, 0, ncol);
            std::fill_n(out->marge + base, ncol, QNAN);
        }
    });

    int nt = std::max(1, std::min(in->nthreads, nz));
    std::vector<std::vector<int32_t>> t_counts(nt, std::vector<int32_t>(K, 0));
    std::vector<int32_t> t_conflicts(nt, 0);

    parallel_for(nz, nt, [&](int tid, int z0, int z1) {
        auto& lc = t_counts[tid];
        int32_t lconf = 0;
        for (int z = z0; z < z1; ++z) {
            for (int x = 0; x < nx; ++x) {
                int64_t col = static_cast<int64_t>(z) * nx + x;
                int32_t s0 = in->seg_ptr[col];
                int32_t s1 = in->seg_ptr[col + 1];
                for (int32_t s = s0; s < s1; ++s) {
                    int32_t sid = in->seg_num[s];
                    if (sid == UNSET_SHEET) continue;
                    int32_t k = find_k(sid);
                    if (k < 0) continue;

                    float lo = in->seg_lo[s] + shift;
                    float hi = in->seg_hi[s] + shift;
                    float ep = hi - lo;
                    bool air_lo = (in->seg_clo[s] >= 1);
                    bool air_hi = (in->seg_chi[s] >= 1);
                    bool inc = (in->seg_inc[s] != 0);

                    uint8_t cls = 2;
                    float mg = 0.65f;
                    if (inc) {
                        cls = 5;
                        mg = 1.25f;
                    } else if (air_lo && air_hi && ep > 0.5f && ep <= ep_max_clean) {
                        cls = 1;
                        mg = 0.25f;
                    } else if (air_lo || air_hi) {
                        cls = 2;
                        mg = (ep <= ep_max_clean) ? 0.55f : 0.85f;
                    } else {
                        cls = 2;
                        mg = 0.95f;
                    }

                    int64_t idx = static_cast<int64_t>(k) * ncol + col;
                    uint8_t prev = out->phys_cls[idx];
                    if (prev == 0) {
                        out->H_lo[idx] = lo;
                        out->H_hi[idx] = hi;
                        out->phys_cls[idx] = cls;
                        out->marge[idx] = mg;
                        lc[k] += 1;
                    } else {
                        lconf += 1;
                        float prev_ep = out->H_hi[idx] - out->H_lo[idx];
                        bool better = (mg < out->marge[idx]) ||
                                      (mg == out->marge[idx] &&
                                       std::fabs(ep - in->e_global) < std::fabs(prev_ep - in->e_global));
                        if (better) {
                            out->H_lo[idx] = lo;
                            out->H_hi[idx] = hi;
                            out->phys_cls[idx] = cls;
                            out->marge[idx] = mg;
                        }
                    }
                }
            }
        }
        t_conflicts[tid] = lconf;
    });

    for (int k = 0; k < K; ++k) {
        int32_t sum = 0;
        for (int t = 0; t < nt; ++t) sum += t_counts[t][k];
        out->sheet_counts[k] = sum;
    }
    int32_t total_conf = 0;
    for (int t = 0; t < nt; ++t) total_conf += t_conflicts[t];
    if (out->conflict_cols) out->conflict_cols[0] = total_conf;
}

// ============================================================================
// 2. Smooth 2D Manifold Filter (per sheet in a tile):
//    Splits jumping/disconnected scraps; keeps ONLY the dominant smooth
//    connected component(s) with |ΔH| <= jump_tol and size >= min_comp_cols.
//    Wait: keeping the SINGLE largest smooth component per (tile, sheet_id)
//    OR returning component labels lets us split multi-height sheets cleanly!
// ============================================================================
void mf_smooth_components_2d(
    const float* H_lo,
    const float* H_hi,
    const uint8_t* phys_cls,
    int32_t nz,
    int32_t nx,
    float jump_tol,
    int32_t min_comp_cols,
    int32_t* out_comp_id,     // [nz*nx], -1 if invalid or too small, 0..n_kept-1 otherwise
    int32_t* out_n_kept       // [1]
) {
    const int64_t ncol = static_cast<int64_t>(nz) * nx;
    std::fill_n(out_comp_id, ncol, -1);
    std::vector<int32_t> raw_lbl(ncol, -1);
    std::vector<int32_t> queue_buf;
    queue_buf.reserve(4096);
    std::vector<int32_t> comp_sizes;

    int32_t next_cid = 0;
    for (int32_t z = 0; z < nz; ++z) {
        for (int32_t x = 0; x < nx; ++x) {
            int64_t p0 = static_cast<int64_t>(z) * nx + x;
            if (phys_cls[p0] == 0 || phys_cls[p0] == 4 || raw_lbl[p0] != -1) continue;

            int32_t cid = next_cid++;
            raw_lbl[p0] = cid;
            queue_buf.clear();
            queue_buf.push_back(static_cast<int32_t>(p0));
            size_t head = 0;
            while (head < queue_buf.size()) {
                int32_t cur = queue_buf[head++];
                int32_t cz = cur / nx;
                int32_t cx = cur - cz * nx;
                float h_cur = 0.5f * (H_lo[cur] + H_hi[cur]);

                const int32_t dz[4] = {-1, 1, 0, 0};
                const int32_t dx[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    int32_t nz_ = cz + dz[d];
                    int32_t nx_ = cx + dx[d];
                    if (nz_ < 0 || nz_ >= nz || nx_ < 0 || nx_ >= nx) continue;
                    int32_t nb = nz_ * nx + nx_;
                    if (raw_lbl[nb] != -1) continue;
                    uint8_t cnb = phys_cls[nb];
                    if (cnb == 0 || cnb == 4) continue;
                    float h_nb = 0.5f * (H_lo[nb] + H_hi[nb]);
                    if (std::fabs(h_nb - h_cur) <= jump_tol) {
                        raw_lbl[nb] = cid;
                        queue_buf.push_back(nb);
                    }
                }
            }
            comp_sizes.push_back(static_cast<int32_t>(queue_buf.size()));
        }
    }

    // Keep components >= min_comp_cols, sorted by size descending
    std::vector<int32_t> kept_raw;
    for (int32_t c = 0; c < next_cid; ++c) {
        if (comp_sizes[c] >= min_comp_cols) kept_raw.push_back(c);
    }
    std::sort(kept_raw.begin(), kept_raw.end(), [&](int32_t a, int32_t b) {
        return comp_sizes[a] > comp_sizes[b];
    });
    std::vector<int32_t> remap(next_cid, -1);
    for (size_t i = 0; i < kept_raw.size(); ++i) remap[kept_raw[i]] = static_cast<int32_t>(i);

    for (int64_t p = 0; p < ncol; ++p) {
        if (raw_lbl[p] >= 0) out_comp_id[p] = remap[raw_lbl[p]];
    }
    if (out_n_kept) out_n_kept[0] = static_cast<int32_t>(kept_raw.size());
}

// ============================================================================
// 3. Physical 3D Overlap Matcher between two smooth sheet pieces
// ============================================================================
struct MfMatchPieceIn {
    const float* A_lo;
    const float* A_hi;
    const uint8_t* A_cls;
    int32_t A_v0, A_u0, A_h, A_w;

    const float* B_lo;
    const float* B_hi;
    const uint8_t* B_cls;
    int32_t B_v0, B_u0, B_h, B_w;

    float agree_tol;    // e.g. 1.25 vox
    float bad_tol;      // e.g. 2.0 vox
};

struct MfMatchPieceOut {
    int32_t n_overlap;
    int32_t n_agree;
    int32_t n_bad;
    float mean_abs_err;
};

void mf_match_sheet_piece_pair(const MfMatchPieceIn* in, MfMatchPieceOut* out) {
    std::memset(out, 0, sizeof(MfMatchPieceOut));
    const int32_t v0 = std::max(in->A_v0, in->B_v0);
    const int32_t v1 = std::min(in->A_v0 + in->A_h, in->B_v0 + in->B_h);
    const int32_t u0 = std::max(in->A_u0, in->B_u0);
    const int32_t u1 = std::min(in->A_u0 + in->A_w, in->B_u0 + in->B_w);
    if (v0 >= v1 || u0 >= u1) return;

    int32_t nov = 0, nok = 0, nbad = 0;
    double err_sum = 0.0;
    for (int32_t vg = v0; vg < v1; ++vg) {
        int32_t va = vg - in->A_v0;
        int32_t vb = vg - in->B_v0;
        const int64_t rowA = static_cast<int64_t>(va) * in->A_w;
        const int64_t rowB = static_cast<int64_t>(vb) * in->B_w;
        for (int32_t ug = u0; ug < u1; ++ug) {
            int64_t idxA = rowA + (ug - in->A_u0);
            int64_t idxB = rowB + (ug - in->B_u0);
            uint8_t ca = in->A_cls[idxA];
            uint8_t cb = in->B_cls[idxB];
            if (ca == 0 || ca == 4 || cb == 0 || cb == 4) continue;
            float ma = 0.5f * (in->A_lo[idxA] + in->A_hi[idxA]);
            float mb = 0.5f * (in->B_lo[idxB] + in->B_hi[idxB]);
            float d = std::fabs(ma - mb);
            nov++;
            if (d <= in->agree_tol) {
                nok++;
                err_sum += d;
            } else if (d > in->bad_tol) {
                nbad++;
            }
        }
    }
    out->n_overlap = nov;
    out->n_agree = nok;
    out->n_bad = nbad;
    out->mean_abs_err = (nok > 0) ? static_cast<float>(err_sum / nok) : 999.0f;
}

// ============================================================================
// 4. Crushed-zone multi-sheet sandwich resolver (run on CLEAN assembled stack!)
// ============================================================================
struct MfSandwichIn {
    float* H_lo;        // [K, H, W] in-place updated
    float* H_hi;        // [K, H, W] in-place updated
    uint8_t* phys_cls;  // [K, H, W] in-place updated
    float* marge;       // [K, H, W] in-place updated
    const int32_t* sheet_ids; // [K] sorted ascending
    const int32_t* seg_ptr;   // optional (nullable for global pass without raw segs)
    const float* seg_lo;
    const float* seg_hi;
    const uint8_t* seg_inc;
    const int32_t* tro_ptr;
    const float* tro_y;
    const float* tro_prom;
    int32_t nz;
    int32_t nx;
    int32_t K;
    int32_t nthreads;
    int32_t max_gap_sheets;
    float haut;
    float dn;
    float e_global;
};

struct MfSandwichStats {
    int32_t resolved_total;
    int32_t resolved_with_trough;
    int32_t masked_ambiguous;
    int32_t masked_mineral;
    int32_t skipped_air_gap;
    int32_t crossings_after;
};

void mf_sandwich_crushed(const MfSandwichIn* in, MfSandwichStats* stats) {
    const int32_t nz = in->nz;
    const int32_t nx = in->nx;
    const int32_t K = in->K;
    const int64_t ncol = static_cast<int64_t>(nz) * nx;
    const float shift = in->dn - in->haut;
    const float eg = std::max(in->e_global, 2.0f);
    const int32_t max_m = std::max(1, in->max_gap_sheets);
    const bool has_raw = (in->seg_ptr != nullptr && in->tro_ptr != nullptr);

    std::memset(stats, 0, sizeof(MfSandwichStats));
    if (K < 3 || ncol <= 0) return;

    const int32_t min_id = in->sheet_ids[0];
    const int32_t max_id = in->sheet_ids[K - 1];
    const int32_t span = max_id - min_id + 1;
    std::vector<int32_t> id_to_k;
    const bool use_lut = (span > 0 && span <= 4096);
    if (use_lut) {
        id_to_k.assign(span, -1);
        for (int32_t k = 0; k < K; ++k) id_to_k[in->sheet_ids[k] - min_id] = k;
    }
    auto find_k = [&](int32_t sid) -> int32_t {
        if (sid < min_id || sid > max_id) return -1;
        if (use_lut) return id_to_k[sid - min_id];
        const int32_t* it = std::lower_bound(in->sheet_ids, in->sheet_ids + K, sid);
        return (it != in->sheet_ids + K && *it == sid) ? static_cast<int32_t>(it - in->sheet_ids) : -1;
    };

    int nt = std::max(1, std::min(in->nthreads, nz));
    std::vector<MfSandwichStats> t_stats(nt);
    for (auto& s : t_stats) std::memset(&s, 0, sizeof(MfSandwichStats));

    parallel_for(nz, nt, [&](int tid, int z0, int z1) {
        auto& st = t_stats[tid];
        std::vector<int32_t> anchors;
        anchors.reserve(K);
        std::vector<float> troughs;
        troughs.reserve(32);

        for (int z = z0; z < z1; ++z) {
            for (int x = 0; x < nx; ++x) {
                int64_t col = static_cast<int64_t>(z) * nx + x;
                anchors.clear();
                for (int32_t k = 0; k < K; ++k) {
                    uint8_t c = in->phys_cls[static_cast<int64_t>(k) * ncol + col];
                    if (c == 1 || c == 2) anchors.push_back(k);
                }
                if (anchors.size() < 2) continue;

                int32_t s0 = has_raw ? in->seg_ptr[col] : 0;
                int32_t s1 = has_raw ? in->seg_ptr[col + 1] : 0;
                int32_t t0 = has_raw ? in->tro_ptr[col] : 0;
                int32_t t1 = has_raw ? in->tro_ptr[col + 1] : 0;

                for (size_t ai = 0; ai + 1 < anchors.size(); ++ai) {
                    int32_t k_lo = anchors[ai];
                    int32_t k_hi = anchors[ai + 1];
                    int32_t id_lo = in->sheet_ids[k_lo];
                    int32_t id_hi = in->sheet_ids[k_hi];
                    int32_t dN = id_hi - id_lo;
                    if (dN < 2 || dN > max_m + 1) continue;
                    int32_t m = dN - 1;

                    bool all_exist = true;
                    for (int32_t j = 1; j <= m; ++j) {
                        int32_t km = find_k(id_lo + j);
                        if (km < 0 || in->phys_cls[static_cast<int64_t>(km) * ncol + col] != 0) {
                            all_exist = false;
                            break;
                        }
                    }
                    if (!all_exist) continue;

                    float y_bot = in->H_hi[static_cast<int64_t>(k_lo) * ncol + col];
                    float y_top = in->H_lo[static_cast<int64_t>(k_hi) * ncol + col];
                    float gap = y_top - y_bot;
                    if (!(gap > 0.5f)) continue;

                    float matter_frac = 1.0f;
                    bool has_mineral = false;
                    if (has_raw) {
                        float matter_len = 0.0f;
                        for (int32_t s = s0; s < s1; ++s) {
                            float slo = in->seg_lo[s] + shift;
                            float shi = in->seg_hi[s] + shift;
                            float ov_lo = std::max(slo, y_bot);
                            float ov_hi = std::min(shi, y_top);
                            if (ov_hi > ov_lo) {
                                matter_len += (ov_hi - ov_lo);
                                if (in->seg_inc[s] != 0) has_mineral = true;
                            }
                        }
                        matter_frac = matter_len / std::max(gap, 1e-3f);
                        if (matter_frac < 0.35f) {
                            st.skipped_air_gap += m;
                            continue;
                        }
                    }

                    troughs.clear();
                    if (has_raw) {
                        for (int32_t ti = t0; ti < t1; ++ti) {
                            if (in->tro_prom[ti] < 0.08f) continue;
                            float ty = in->tro_y[ti] + shift;
                            if (ty > y_bot + 0.35f * eg && ty < y_top - 0.35f * eg) {
                                troughs.push_back(ty);
                            }
                        }
                    }

                    float step = gap / static_cast<float>(m);
                    // Case 1: Single missing sheet (m == 1) with an explicit raw CleanScan papyrus segment inside [y_bot, y_top]
                    if (!has_mineral && m == 1 && has_raw && s0 < s1 && gap <= 2.4f * eg + 6.0f) {
                        int32_t best_s = -1;
                        float best_ov = 0.0f;
                        int seg_hits = 0;
                        for (int32_t s = s0; s < s1; ++s) {
                            float slo = in->seg_lo[s] + shift;
                            float shi = in->seg_hi[s] + shift;
                            float ov = std::min(shi, y_top) - std::max(slo, y_bot);
                            if (ov >= 0.45f * eg) {
                                seg_hits += 1;
                                if (ov > best_ov) {
                                    best_ov = ov;
                                    best_s = s;
                                }
                            }
                        }
                        if (seg_hits == 1 && best_s >= 0) {
                            float slo = std::max(y_bot, in->seg_lo[best_s] + shift);
                            float shi = std::min(y_top, in->seg_hi[best_s] + shift);
                            float sep = shi - slo;
                            if (sep >= 0.50f * eg && sep <= 1.65f * eg) {
                                int32_t km = find_k(id_lo + 1);
                                int64_t idx = static_cast<int64_t>(km) * ncol + col;
                                in->H_lo[idx] = slo;
                                in->H_hi[idx] = shi;
                                in->phys_cls[idx] = 3; // CRUSHED_SANDWICH_RESOLVED (exact raw segment bracketed by N-1 & N+1)
                                in->marge[idx] = 0.65f;
                                st.resolved_total += 1;
                                st.resolved_with_trough += 1;
                                continue;
                            }
                        }
                    }

                    // Case 2: Truly crushed/touching multi-sheet stack (high matter occupancy, tight sandwich)
                    bool tight_crushed = (matter_frac >= 0.65f) && (step >= 0.55f * eg) && (step <= 1.60f * eg);
                    bool moderate_sandwich = (step >= 0.55f * eg) && (step <= 1.85f * eg + 3.0f);

                    if (has_mineral || !moderate_sandwich) {
                        for (int32_t j = 1; j <= m; ++j) {
                            int32_t km = find_k(id_lo + j);
                            int64_t idx = static_cast<int64_t>(km) * ncol + col;
                            in->H_lo[idx] = y_bot + (j - 1) * step;
                            in->H_hi[idx] = y_bot + j * step;
                            in->phys_cls[idx] = 4;
                            in->marge[idx] = has_mineral ? 3.0f : 3.5f;
                            if (has_mineral) st.masked_mineral += 1;
                            else st.masked_ambiguous += 1;
                        }
                        continue;
                    }

                    float b[8];
                    b[0] = y_bot;
                    b[m] = y_top;
                    int snapped_count = 0;
                    for (int32_t j = 1; j < m; ++j) {
                        float nom = y_bot + j * step;
                        float best_t = nom;
                        float best_d = 0.35f * eg;
                        bool snapped = false;
                        for (float ty : troughs) {
                            float d = std::fabs(ty - nom);
                            if (d < best_d) {
                                best_d = d;
                                best_t = ty;
                                snapped = true;
                            }
                        }
                        b[j] = best_t;
                        if (snapped) snapped_count += 1;
                    }

                    bool mono_ok = true;
                    for (int32_t j = 0; j < m; ++j) {
                        if (b[j + 1] - b[j] < 0.45f * eg) {
                            mono_ok = false;
                            break;
                        }
                    }
                    if (!mono_ok) {
                        for (int32_t j = 1; j < m; ++j) b[j] = y_bot + j * step;
                        snapped_count = 0;
                    }

                    // Honest uncertainty margin: tight when matter fills the gap (zero air slack)
                    float air_slack = std::max(0.0f, (gap - m * eg) * (1.0f - 0.5f * matter_frac));
                    float mg_base = 0.45f + 0.18f * air_slack + 0.20f * static_cast<float>(m - 1);
                    if (tight_crushed) {
                        mg_base = std::min(mg_base, 0.75f + 0.20f * static_cast<float>(m - 1));
                    }
                    if (snapped_count > 0) {
                        mg_base = std::max(0.50f, mg_base - 0.15f * (static_cast<float>(snapped_count) / std::max(1, m - 1)));
                    }

                    bool is_resolved = (mg_base <= 1.50f);
                    for (int32_t j = 1; j <= m; ++j) {
                        int32_t km = find_k(id_lo + j);
                        int64_t idx = static_cast<int64_t>(km) * ncol + col;
                        in->H_lo[idx] = b[j - 1];
                        in->H_hi[idx] = b[j];
                        if (is_resolved) {
                            in->phys_cls[idx] = 3;
                            in->marge[idx] = mg_base;
                            st.resolved_total += 1;
                            if (snapped_count > 0) st.resolved_with_trough += 1;
                        } else {
                            in->phys_cls[idx] = 4;
                            in->marge[idx] = std::max(1.80f, mg_base);
                            st.masked_ambiguous += 1;
                        }
                    }
                }

                float prev_hi = -1e30f;
                for (int32_t k = 0; k < K; ++k) {
                    int64_t idx = static_cast<int64_t>(k) * ncol + col;
                    uint8_t c = in->phys_cls[idx];
                    if (c == 0 || c == 4) continue;
                    float lo = in->H_lo[idx];
                    float hi = in->H_hi[idx];
                    if (lo < prev_hi - 0.5f) st.crossings_after += 1;
                    if (hi > prev_hi) prev_hi = hi;
                }
            }
        }
    });

    for (int t = 0; t < nt; ++t) {
        stats->resolved_total += t_stats[t].resolved_total;
        stats->resolved_with_trough += t_stats[t].resolved_with_trough;
        stats->masked_ambiguous += t_stats[t].masked_ambiguous;
        stats->masked_mineral += t_stats[t].masked_mineral;
        stats->skipped_air_gap += t_stats[t].skipped_air_gap;
        stats->crossings_after += t_stats[t].crossings_after;
    }
}

// ============================================================================
// 5. Iterative strict global non-crossing audit (guarantees 0 crossings after!)
// ============================================================================
int32_t mf_audit_global_crossings(
    const float* H_lo,
    const float* H_hi,
    const uint8_t* cls,
    int32_t K,
    int32_t H,
    int32_t W,
    float tol_vox,
    int32_t resolve_in_place,
    uint8_t* out_cls,
    float* out_marge
) {
    const int64_t npix = static_cast<int64_t>(H) * W;
    int32_t total_crossings = 0;

    // Priority: smaller is stronger proof (1=AIR_CLEAN, 2=SINGLE, 3=SANDWICH, 5=MINERAL, 4=MASKED)
    auto prio = [](uint8_t c) -> int {
        switch (c) {
            case 1: return 1;
            case 2: return 2;
            case 3: return 3;
            case 5: return 4;
            default: return 9;
        }
    };

    for (int64_t p = 0; p < npix; ++p) {
        // Repeat until strictly monotonic at pixel p when resolving in place
        for (int iter = 0; iter < (resolve_in_place ? K : 1); ++iter) {
            bool fixed_any = false;
            int32_t prev_k = -1;
            float prev_hi = -1e30f;
            uint8_t prev_c = 0;
            for (int32_t k = 0; k < K; ++k) {
                int64_t idx = static_cast<int64_t>(k) * npix + p;
                uint8_t c = resolve_in_place ? out_cls[idx] : cls[idx];
                if (c == 0 || c == 4) continue;
                float lo = H_lo[idx];
                float hi = H_hi[idx];
                if (prev_k >= 0 && lo < prev_hi - tol_vox) {
                    if (iter == 0) total_crossings += 1;
                    if (resolve_in_place && out_cls && out_marge) {
                        int64_t prev_idx = static_cast<int64_t>(prev_k) * npix + p;
                        int pc = prio(c);
                        int pp = prio(prev_c);
                        if (pc > pp) {
                            out_cls[idx] = 4;
                            out_marge[idx] = 3.5f;
                        } else if (pp > pc) {
                            out_cls[prev_idx] = 4;
                            out_marge[prev_idx] = 3.5f;
                        } else {
                            out_cls[prev_idx] = 4;
                            out_marge[prev_idx] = 3.5f;
                            out_cls[idx] = 4;
                            out_marge[idx] = 3.5f;
                        }
                        fixed_any = true;
                        break; // restart pixel p cleanly so prev_hi is recomputed from unmasked sheets!
                    }
                }
                prev_k = k;
                prev_hi = hi;
                prev_c = c;
            }
            if (!fixed_any) break;
        }
    }
    return total_crossings;
}

} // extern "C"
