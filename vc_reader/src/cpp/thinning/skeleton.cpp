#include "common.hpp"
#include "../thread_pool.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) && !defined(__CUDACC__)
#include <arm_neon.h>
#elif (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)) && !defined(__CUDACC__)
#include <emmintrin.h>
#endif

namespace vcr::thinning {
Algorithm algorithmFromName(std::string_view name) {
    if (name == "zhang_suen") return Algorithm::ZhangSuen;
    if (name == "guo_hall") return Algorithm::GuoHall;
    if (name == "zhang_suen_guo_hall") return Algorithm::ZhangSuenGuoHall;
    throw std::invalid_argument("method must be zhang_suen, guo_hall, or zhang_suen_guo_hall");
}

namespace {

static_assert(std::endian::native == std::endian::little, "bit-packed thinning assumes little-endian loads");

// Bit k is set when byte k of p[0..8) is nonzero (same SWAR pack as components/label.cpp).
inline std::uint64_t nonzero_bits8(const std::uint8_t* p) {
    std::uint64_t w;
    std::memcpy(&w, p, 8);
    constexpr std::uint64_t low = 0x7f7f7f7f7f7f7f7fULL;
    const auto high = (((w & low) + low) | w) >> 7 & 0x0101010101010101ULL;
    return (high * 0x0102040810204080ULL) >> 56;
}

inline void pack_row(const std::uint8_t* src, std::size_t cols, std::uint64_t* dst) {
    std::size_t x = 0, w = 0;
    for (; x + 64 <= cols; x += 64, ++w) {
#if defined(__ARM_NEON) && !defined(__CUDACC__)
        static constexpr std::uint8_t kBitMask[16] = {
            1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
        };
        const uint8x16_t bm = vld1q_u8(kBitMask);
        const uint8x16_t ff = vdupq_n_u8(0xff);
        const uint8x16_t m0 = vandq_u8(vtstq_u8(vld1q_u8(src + x), ff), bm);
        const uint8x16_t m1 = vandq_u8(vtstq_u8(vld1q_u8(src + x + 16), ff), bm);
        const uint8x16_t m2 = vandq_u8(vtstq_u8(vld1q_u8(src + x + 32), ff), bm);
        const uint8x16_t m3 = vandq_u8(vtstq_u8(vld1q_u8(src + x + 48), ff), bm);
        const uint8x16_t p01 = vpaddq_u8(m0, m1);
        const uint8x16_t p23 = vpaddq_u8(m2, m3);
        const uint8x16_t q = vpaddq_u8(p01, p23);
        const uint8x16_t r = vpaddq_u8(q, q);
        dst[w] = vgetq_lane_u64(vreinterpretq_u64_u8(r), 0);
#elif (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)) && !defined(__CUDACC__)
        const __m128i z = _mm_setzero_si128();
        const std::uint64_t m0 = static_cast<std::uint16_t>(
            ~_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x)), z)));
        const std::uint64_t m1 = static_cast<std::uint16_t>(
            ~_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x + 16)), z)));
        const std::uint64_t m2 = static_cast<std::uint16_t>(
            ~_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x + 32)), z)));
        const std::uint64_t m3 = static_cast<std::uint16_t>(
            ~_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x + 48)), z)));
        dst[w] = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
#else
        std::uint64_t v = 0;
        for (std::size_t k = 0; k < 64; k += 8) v |= nonzero_bits8(src + x + k) << k;
        dst[w] = v;
#endif
    }
    if (x < cols) {
        const std::size_t rem = cols - x;
        std::uint64_t v = 0;
        std::size_t k = 0;
        for (; k + 8 <= rem; k += 8) v |= nonzero_bits8(src + x + k) << k;
        for (; k < rem; ++k) v |= std::uint64_t(src[x + k] != 0) << k;
        dst[w] = v;
    }
}

inline void unpack_row(const std::uint64_t* src, std::size_t cols, std::uint8_t* dst) {
    static const auto kByteTo8 = [] {
        std::array<std::uint64_t, 256> t{};
        for (unsigned b = 0; b < 256; ++b) {
            std::uint64_t v = 0;
            for (unsigned k = 0; k < 8; ++k) {
                if ((b >> k) & 1u) v |= std::uint64_t(0xffu) << (k * 8);
            }
            t[b] = v;
        }
        return t;
    }();
    std::size_t x = 0, w = 0;
    for (; x + 64 <= cols; x += 64, ++w) {
        const std::uint64_t word = src[w];
        if (word == 0) {
            std::memset(dst + x, 0, 64);
            continue;
        }
        for (std::size_t b = 0; b < 8; ++b) {
            const std::uint64_t out8 = kByteTo8[(word >> (b * 8)) & 0xffu];
            std::memcpy(dst + x + b * 8, &out8, 8);
        }
    }
    if (x < cols) {
        const std::uint64_t word = src[w];
        const std::size_t rem = cols - x;
        std::size_t k = 0;
        for (; k + 8 <= rem; k += 8) {
            const std::uint64_t out8 = kByteTo8[(word >> k) & 0xffu];
            std::memcpy(dst + x + k, &out8, 8);
        }
        for (; k < rem; ++k) dst[x + k] = ((word >> k) & 1ULL) ? 255 : 0;
    }
}

// Bit-parallel evaluation of detail::remove(code, phase, algorithm) for 64 pixels at once.
// Neighbours follow rules.hpp clockwise order: N(0), NE(1), E(2), SE(3), S(4), SW(5), W(6), NW(7).
template <Algorithm Alg, int Phase>
inline std::uint64_t remove_word(
    std::uint64_t cur,
    std::uint64_t n0, std::uint64_t n1, std::uint64_t n2, std::uint64_t n3,
    std::uint64_t n4, std::uint64_t n5, std::uint64_t n6, std::uint64_t n7)
{
    if constexpr (Alg == Algorithm::GuoHall) {
        const std::uint64_t preserve = (Phase == 0)
            ? ((n4 | n5 | ~n7) & n6)
            : ((n0 | n1 | ~n3) & n2);
        const std::uint64_t cand = cur & ~preserve;
        if (cand == 0) return 0;

        const std::uint64_t a0 = n7 | n0;
        const std::uint64_t a1 = n1 | n2;
        const std::uint64_t a2 = n3 | n4;
        const std::uint64_t a3 = n5 | n6;
        const std::uint64_t g0 = (~n0) & a1;
        const std::uint64_t g1 = (~n2) & a2;
        const std::uint64_t g2 = (~n4) & a3;
        const std::uint64_t g3 = (~n6) & a0;
        const std::uint64_t u0 = g0 | g1, d0 = g0 & g1;
        const std::uint64_t u1 = g2 | g3, d1 = g2 & g3;
        const std::uint64_t one_trans = (u0 | u1) & ~(d0 | d1 | (u0 & u1));
        const std::uint64_t cand2 = cand & one_trans;
        if (cand2 == 0) return 0;

        const std::uint64_t a_ge2 = ((a0 | a1) & (a2 | a3)) | (a0 & a1) | (a2 & a3);
        const std::uint64_t a_eq4 = a0 & a1 & a2 & a3;
        const std::uint64_t b0 = n0 | n1;
        const std::uint64_t b1 = n2 | n3;
        const std::uint64_t b2 = n4 | n5;
        const std::uint64_t b3 = n6 | n7;
        const std::uint64_t b_ge2 = ((b0 | b1) & (b2 | b3)) | (b0 & b1) | (b2 & b3);
        const std::uint64_t b_eq4 = b0 & b1 & b2 & b3;
        return cand2 & a_ge2 & b_ge2 & ~(a_eq4 & b_eq4);
    } else {
        // Interior foreground words satisfy preserve == cur in both phases and exit immediately.
        const std::uint64_t preserve = (Phase == 0)
            ? ((n2 & n4) & (n0 | n6))
            : ((n0 & n6) & (n2 | n4));
        const std::uint64_t cand = cur & ~preserve;
        if (cand == 0) return 0;

        const std::uint64_t t0 = (~n0) & n1;
        const std::uint64_t t1 = (~n1) & n2;
        const std::uint64_t t2 = (~n2) & n3;
        const std::uint64_t t3 = (~n3) & n4;
        const std::uint64_t t4 = (~n4) & n5;
        const std::uint64_t t5 = (~n5) & n6;
        const std::uint64_t t6 = (~n6) & n7;
        const std::uint64_t t7 = (~n7) & n0;
        const std::uint64_t a0 = t0 | t1, d0 = t0 & t1;
        const std::uint64_t a1 = t2 | t3, d1 = t2 & t3;
        const std::uint64_t a2 = t4 | t5, d2 = t4 & t5;
        const std::uint64_t a3 = t6 | t7, d3 = t6 & t7;
        const std::uint64_t b0 = a0 | a1, e0 = d0 | d1 | (a0 & a1);
        const std::uint64_t b1 = a2 | a3, e1 = d2 | d3 | (a2 & a3);
        const std::uint64_t one_trans = (b0 | b1) & ~(e0 | e1 | (b0 & b1));
        const std::uint64_t cand2 = cand & one_trans;
        if (cand2 == 0) return 0;

        // 2 <= sum(n0..n7) <= 6 <=> (sum >= 2) && !(sum >= 7).
        const std::uint64_t p0 = n0 | n1, q0 = n0 & n1;
        const std::uint64_t p1 = n2 | n3, q1 = n2 & n3;
        const std::uint64_t p2 = n4 | n5, q2 = n4 & n5;
        const std::uint64_t p3 = n6 | n7, q3 = n6 & n7;
        const std::uint64_t r0 = p0 | p1, g0 = q0 | q1 | (p0 & p1);
        const std::uint64_t r1 = p2 | p3, g1 = q2 | q3 | (p2 & p3);
        const std::uint64_t ge2 = g0 | g1 | (r0 & r1);
        const std::uint64_t ge3_a = p0 & p1 & (q0 | q1);
        const std::uint64_t ge3_b = p2 & p3 & (q2 | q3);
        const std::uint64_t ge7 = ge3_a & ge3_b & ((q0 & q1) | (q2 & q3));
        return cand2 & ge2 & ~ge7;
    }
}

struct SliceScratch {
    // (rows + 2) rows x (words + 2) uint64_t with zero sentinel borders on all four sides.
    std::vector<std::uint64_t> bits;
    std::vector<std::uint64_t> prev_buf;
    std::vector<std::uint64_t> cur_buf;
    // Per-phase dirty bitsets: rows x ceil(words / 64) uint64_t (1 bit per 64-pixel word).
    std::vector<std::uint64_t> dirty0, dirty1, dirty_tmp;
};

template <Algorithm Alg, int Phase>
bool thin_phase(
    std::uint64_t* bits,
    std::size_t rows,
    std::size_t cols,
    std::size_t words,
    std::size_t stride_w,
    std::size_t dblocks,
    bool preserveBorder,
    const std::uint64_t* dirty_in,
    std::uint64_t* dirty_next,
    std::uint64_t* dirty_other,
    std::vector<std::uint64_t>& prev_buf,
    std::vector<std::uint64_t>& cur_buf,
    std::size_t& active_y_lo,
    std::size_t& active_y_hi)
{
    const std::size_t y_begin = preserveBorder ? 1 : 0;
    const std::size_t y_end = preserveBorder ? (rows > 0 ? rows - 1 : 0) : rows;
    if (y_begin >= y_end || active_y_lo >= active_y_hi) return false;

    const std::size_t scan_lo = std::max(y_begin, active_y_lo);
    const std::size_t scan_hi = std::min(y_end, active_y_hi);
    std::fill_n(dirty_next, rows * dblocks, 0ULL);

    const std::uint64_t first_word_mask = preserveBorder ? ~std::uint64_t(1) : ~std::uint64_t(0);
    const std::uint64_t last_word_mask = preserveBorder
        ? ~(std::uint64_t(1) << ((cols - 1) & 63))
        : ~std::uint64_t(0);

    bool any_changed = false;
    bool prev_from_buf = false;
    std::size_t new_y_lo = y_end, new_y_hi = y_begin;

    for (std::size_t y = scan_lo; y < scan_hi; ++y) {
        const std::uint64_t* din = dirty_in + y * dblocks;
        bool has_dirty = false;
        for (std::size_t b = 0; b < dblocks; ++b) {
            if (din[b] != 0) {
                has_dirty = true;
                break;
            }
        }
        if (!has_dirty) {
            prev_from_buf = false;
            continue;
        }

        // Row pointers start at the left zero sentinel (index 0); word w lives at w + 1,
        // with left/right neighbours at w and w + 2 (always non-negative and in bounds).
        const std::uint64_t* prev = prev_from_buf ? prev_buf.data() : (bits + y * stride_w);
        std::uint64_t* cur_mut = bits + (y + 1) * stride_w;
        const std::uint64_t* cur = cur_mut;
        const std::uint64_t* next = bits + (y + 2) * stride_w;

        bool row_changed = false;
        const std::size_t ym = (y > y_begin) ? (y - 1) : y;
        const std::size_t yp = (y + 1 < y_end) ? (y + 1) : y;

        for (std::size_t b = 0; b < dblocks; ++b) {
            std::uint64_t dm = din[b];
            while (dm != 0) {
                const std::size_t w = (b << 6) + static_cast<std::size_t>(std::countr_zero(dm));
                dm &= dm - 1;
                const std::size_t wi = w + 1;
                const std::uint64_t cw = cur[wi];
                if (cw == 0) continue;

                const std::uint64_t pw = prev[wi];
                const std::uint64_t nw = next[wi];
                const std::uint64_t n0 = pw;
                const std::uint64_t n1 = (pw >> 1) | (prev[wi + 1] << 63);
                const std::uint64_t n2 = (cw >> 1) | (cur[wi + 1] << 63);
                const std::uint64_t n3 = (nw >> 1) | (next[wi + 1] << 63);
                const std::uint64_t n4 = nw;
                const std::uint64_t n5 = (nw << 1) | (next[w] >> 63);
                const std::uint64_t n6 = (cw << 1) | (cur[w] >> 63);
                const std::uint64_t n7 = (pw << 1) | (prev[w] >> 63);

                std::uint64_t rem = remove_word<Alg, Phase>(cw, n0, n1, n2, n3, n4, n5, n6, n7);
                if (w == 0) rem &= first_word_mask;
                if (w + 1 == words) rem &= last_word_mask;
                if (rem != 0) {
                    if (!row_changed) {
                        std::memcpy(cur_buf.data(), cur_mut, stride_w * sizeof(std::uint64_t));
                        cur = cur_buf.data();
                        row_changed = true;
                    }
                    cur_mut[wi] = cw & ~rem;
                    const bool left_edge = (rem & 1ULL) != 0 && w > 0;
                    const bool right_edge = (rem >> 63) != 0 && (w + 1 < words);
                    const std::uint64_t bit_w = 1ULL << (w & 63);
                    for (std::size_t yy = ym; yy <= yp; ++yy) {
                        std::uint64_t* dn = dirty_next + yy * dblocks;
                        std::uint64_t* do_ = dirty_other + yy * dblocks;
                        dn[b] |= bit_w;
                        do_[b] |= bit_w;
                        if (left_edge) {
                            const std::size_t wm = w - 1;
                            const std::uint64_t bm = 1ULL << (wm & 63);
                            dn[wm >> 6] |= bm;
                            do_[wm >> 6] |= bm;
                        }
                        if (right_edge) {
                            const std::size_t wp = w + 1;
                            const std::uint64_t bp = 1ULL << (wp & 63);
                            dn[wp >> 6] |= bp;
                            do_[wp >> 6] |= bp;
                        }
                    }
                }
            }
        }

        if (row_changed) {
            any_changed = true;
            std::swap(prev_buf, cur_buf);
            prev_from_buf = true;
            if (ym < new_y_lo) new_y_lo = ym;
            if (yp + 1 > new_y_hi) new_y_hi = yp + 1;
        } else {
            prev_from_buf = false;
        }
    }

    if (any_changed) {
        active_y_lo = new_y_lo;
        active_y_hi = new_y_hi;
    } else {
        active_y_lo = y_end;
        active_y_hi = y_begin;
    }
    return any_changed;
}

template <Algorithm Alg>
void thin_bits(std::uint64_t* bits, std::size_t rows, std::size_t cols,
               std::size_t words, std::size_t stride_w, std::size_t dblocks,
               bool preserveBorder, SliceScratch& sc)
{
    if (preserveBorder && (rows <= 2 || cols <= 2)) return;
    const std::size_t y_begin = preserveBorder ? 1 : 0;
    const std::size_t y_end = preserveBorder ? (rows > 0 ? rows - 1 : 0) : rows;
    std::fill(sc.dirty0.begin(), sc.dirty0.end(), 0ULL);
    std::fill(sc.dirty1.begin(), sc.dirty1.end(), 0ULL);

    std::size_t y_lo0 = y_end, y_hi0 = y_begin;
    for (std::size_t y = y_begin; y < y_end; ++y) {
        const std::uint64_t* row = bits + (y + 1) * stride_w + 1;
        bool row_any = false;
        for (std::size_t w = 0; w < words; ++w) {
            if (row[w] != 0) {
                const std::uint64_t bit = 1ULL << (w & 63);
                sc.dirty0[y * dblocks + (w >> 6)] |= bit;
                sc.dirty1[y * dblocks + (w >> 6)] |= bit;
                row_any = true;
            }
        }
        if (row_any) {
            if (y < y_lo0) y_lo0 = y;
            y_hi0 = y + 1;
        }
    }
    if (y_lo0 >= y_hi0) return;
    std::size_t y_lo1 = y_lo0, y_hi1 = y_hi0;

    while (true) {
        std::size_t next_lo0 = y_lo0, next_hi0 = y_hi0;
        const bool c0 = thin_phase<Alg, 0>(bits, rows, cols, words, stride_w, dblocks, preserveBorder,
                                           sc.dirty0.data(), sc.dirty_tmp.data(), sc.dirty1.data(),
                                           sc.prev_buf, sc.cur_buf, next_lo0, next_hi0);
        sc.dirty0.swap(sc.dirty_tmp);
        y_lo0 = next_lo0;
        y_hi0 = next_hi0;
        if (c0) {
            y_lo1 = std::min(y_lo1, next_lo0);
            y_hi1 = std::max(y_hi1, next_hi0);
        }

        std::size_t next_lo1 = y_lo1, next_hi1 = y_hi1;
        const bool c1 = thin_phase<Alg, 1>(bits, rows, cols, words, stride_w, dblocks, preserveBorder,
                                           sc.dirty1.data(), sc.dirty_tmp.data(), sc.dirty0.data(),
                                           sc.prev_buf, sc.cur_buf, next_lo1, next_hi1);
        sc.dirty1.swap(sc.dirty_tmp);
        y_lo1 = next_lo1;
        y_hi1 = next_hi1;
        if (c1) {
            y_lo0 = std::min(y_lo0, next_lo1);
            y_hi0 = std::max(y_hi0, next_hi1);
        }
        if (!c0 && !c1) break;
    }
}

void skeleton_range(const std::uint8_t* input, std::uint8_t* output,
                    std::size_t rows, std::size_t cols, std::size_t z_begin, std::size_t z_end,
                    Algorithm algorithm, bool preserveBorder)
{
    const std::size_t words = (cols + 63) / 64;
    const std::size_t stride_w = words + 2;
    const std::size_t dblocks = (words + 63) / 64;
    const std::size_t slice_px = rows * cols;
    SliceScratch sc;
    sc.bits.assign((rows + 2) * stride_w, 0ULL);
    sc.prev_buf.assign(stride_w, 0ULL);
    sc.cur_buf.assign(stride_w, 0ULL);
    sc.dirty0.assign(rows * dblocks, 0ULL);
    sc.dirty1.assign(rows * dblocks, 0ULL);
    sc.dirty_tmp.assign(rows * dblocks, 0ULL);

    for (std::size_t z = z_begin; z < z_end; ++z) {
        const auto* src = input + z * slice_px;
        auto* dst = output + z * slice_px;
        std::fill_n(sc.bits.data(), stride_w, 0ULL);
        std::fill_n(sc.bits.data() + (rows + 1) * stride_w, stride_w, 0ULL);
        for (std::size_t y = 0; y < rows; ++y) {
            std::uint64_t* row = sc.bits.data() + (y + 1) * stride_w;
            row[0] = 0ULL;
            pack_row(src + y * cols, cols, row + 1);
            row[words + 1] = 0ULL;
        }
        if (algorithm == Algorithm::GuoHall) {
            thin_bits<Algorithm::GuoHall>(sc.bits.data(), rows, cols, words, stride_w, dblocks, preserveBorder, sc);
        } else {
            thin_bits<Algorithm::ZhangSuen>(sc.bits.data(), rows, cols, words, stride_w, dblocks, preserveBorder, sc);
            if (algorithm == Algorithm::ZhangSuenGuoHall) {
                thin_bits<Algorithm::GuoHall>(sc.bits.data(), rows, cols, words, stride_w, dblocks, preserveBorder, sc);
            }
        }
        for (std::size_t y = 0; y < rows; ++y) {
            unpack_row(sc.bits.data() + (y + 1) * stride_w + 1, cols, dst + y * cols);
        }
    }
}

ThreadPool& pool() {
    static StaticPool workers(std::max(1u, std::thread::hardware_concurrency()) - 1);
    return *workers.pool;
}

} // namespace

void skeleton(const std::uint8_t* input, std::uint8_t* output, std::size_t rows, std::size_t cols,
              std::size_t slices, Algorithm algorithm, bool preserveBorder) {
    const auto n = detail::validate(input, rows, cols, slices);
    detail::validateAlgorithm(algorithm);
    if (n && !output) throw std::invalid_argument("null skeleton output");
    if (!n) return;
    if (preserveBorder && (rows <= 2 || cols <= 2)) {
        for (std::size_t i = 0; i < n; ++i) output[i] = input[i] ? 255 : 0;
        return;
    }

    // Parallelize across independent YX slices only when buffers are either identical
    // (in-place per-slice aliasing) or completely disjoint, avoiding thread-pool startup
    // on single-slice or small volumes.
    const bool safe_parallel_buffers = (input == output) ||
        std::less_equal<const void*>{}(output + n, input) ||
        std::less_equal<const void*>{}(input + n, output);
    if (safe_parallel_buffers && slices >= 2 && n >= 262144) {
        const std::size_t threads = pool().size() + 1;
        if (threads > 1) {
            const std::size_t chunks = std::min(threads, slices);
            pool().parallel_for(chunks, [&](std::size_t c) {
                const std::size_t z0 = slices * c / chunks;
                const std::size_t z1 = slices * (c + 1) / chunks;
                skeleton_range(input, output, rows, cols, z0, z1, algorithm, preserveBorder);
            });
            return;
        }
    }
    skeleton_range(input, output, rows, cols, 0, slices, algorithm, preserveBorder);
}
} // namespace vcr::thinning
