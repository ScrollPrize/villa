#include "vc_object_store/TrackCrossings.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace vc::track_crossings {
namespace {
struct PairRange { size_t begin, end; };
struct PairEdge {
    int32_t first, second, first_local, second_local;
    double first_position, second_position, clearance;
};
struct RadixWindow {
    unsigned shift;
    unsigned bits;
    size_t bucket_count;
    uint64_t mask;
};

void report(const Progress& callback, const char* phase, uint64_t done, uint64_t total)
{
    if (callback) callback(phase, done, total);
}

constexpr unsigned kRadixBits = 11;
constexpr size_t kMaxBuckets = size_t{1} << kRadixBits;
constexpr unsigned kMaxWindows = 6; // ceil(64 / 11)

// Decompose the differing bit mask into disjoint LSB-to-MSB windows of width <= kRadixBits.
// Skipping constant bits preserves exact stable sort order while avoiding redundant passes.
size_t build_lsd_windows(uint64_t diff_mask, std::array<RadixWindow, kMaxWindows>& out)
{
    size_t count = 0;
    uint64_t remaining = diff_mask;
    constexpr uint64_t full_mask = (uint64_t{1} << kRadixBits) - 1;
    while (remaining != 0) {
        const unsigned shift = static_cast<unsigned>(std::countr_zero(remaining));
        const uint64_t local = (remaining >> shift) & full_mask;
        const unsigned bits = static_cast<unsigned>(std::bit_width(local));
        const size_t buckets = size_t{1} << bits;
        out[count++] = {shift, bits, buckets, buckets - 1};
        remaining &= ~(full_mask << shift);
    }
    return count;
}

// Stable LSD radix sort of a single cache-local bucket using a fused multi-pass histogram.
void sort_bucket_lsd_inplace(
    uint64_t* keys, uint32_t* order, size_t n, uint64_t lower_mask,
    std::vector<uint64_t>& tmp_keys, std::vector<uint32_t>& tmp_order)
{
    if (n <= 1 || lower_mask == 0)
        return;

    if (n <= 32) {
        for (size_t i = 1; i < n; ++i) {
            const uint64_t k = keys[i];
            const uint32_t o = order[i];
            size_t j = i;
            while (j > 0 && keys[j - 1] > k) {
                keys[j] = keys[j - 1];
                order[j] = order[j - 1];
                --j;
            }
            keys[j] = k;
            order[j] = o;
        }
        return;
    }

    const uint64_t first_key = keys[0];
    uint64_t local_diff = 0;
    for (size_t i = 1; i < n; ++i)
        local_diff |= (keys[i] ^ first_key);
    local_diff &= lower_mask;
    if (local_diff == 0)
        return;

    std::array<RadixWindow, kMaxWindows> windows{};
    const size_t num_passes = build_lsd_windows(local_diff, windows);

    // Compute all pass histograms in one linear scan over keys.
    std::array<std::array<uint32_t, kMaxBuckets>, kMaxWindows> hist;
    for (size_t p = 0; p < num_passes; ++p)
        std::fill_n(hist[p].data(), windows[p].bucket_count, uint32_t{0});

    for (size_t i = 0; i < n; ++i) {
        const uint64_t k = keys[i];
        for (size_t p = 0; p < num_passes; ++p)
            ++hist[p][(k >> windows[p].shift) & windows[p].mask];
    }

    for (size_t p = 0; p < num_passes; ++p) {
        uint32_t sum = 0;
        const size_t bc = windows[p].bucket_count;
        uint32_t* h = hist[p].data();
        for (size_t b = 0; b < bc; ++b) {
            const uint32_t c = h[b];
            h[b] = sum;
            sum += c;
        }
    }

    if (tmp_order.size() < n)
        tmp_order.resize(n);

    if (num_passes == 1) {
        const unsigned shift = windows[0].shift;
        const uint64_t mask = windows[0].mask;
        uint32_t* h = hist[0].data();
        uint32_t* dst_o = tmp_order.data();
        for (size_t i = 0; i < n; ++i)
            dst_o[h[(keys[i] >> shift) & mask]++] = order[i];
        std::memcpy(order, dst_o, n * sizeof(uint32_t));
        return;
    }

    if (tmp_keys.size() < n)
        tmp_keys.resize(n);

    uint64_t* src_k = keys;
    uint32_t* src_o = order;
    uint64_t* dst_k = tmp_keys.data();
    uint32_t* dst_o = tmp_order.data();

    for (size_t p = 0; p + 1 < num_passes; ++p) {
        const unsigned shift = windows[p].shift;
        const uint64_t mask = windows[p].mask;
        uint32_t* h = hist[p].data();
        for (size_t i = 0; i < n; ++i) {
            const uint64_t k = src_k[i];
            const uint32_t pos = h[(k >> shift) & mask]++;
            dst_k[pos] = k;
            dst_o[pos] = src_o[i];
        }
        std::swap(src_k, dst_k);
        std::swap(src_o, dst_o);
    }

    // Final pass: only scatter order (keys are no longer needed).
    {
        const size_t p = num_passes - 1;
        const unsigned shift = windows[p].shift;
        const uint64_t mask = windows[p].mask;
        uint32_t* h = hist[p].data();
        for (size_t i = 0; i < n; ++i)
            dst_o[h[(src_k[i] >> shift) & mask]++] = src_o[i];
    }

    if (dst_o != order)
        std::memcpy(order, dst_o, n * sizeof(uint32_t));
}

// Cooperative parallel LSD fallback for rare heavily skewed buckets (preserves stability).
void sort_large_bucket_parallel(
    uint64_t* keys, uint32_t* order, size_t n, uint64_t lower_mask, int workers)
{
    if (n <= 1 || lower_mask == 0)
        return;

    const uint64_t first_key = keys[0];
    std::vector<uint64_t> thread_diff(static_cast<size_t>(workers), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
    for (int thread = 0; thread < workers; ++thread) {
        const size_t begin = n * static_cast<size_t>(thread) / static_cast<size_t>(workers);
        const size_t end = n * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
        uint64_t diff = 0;
        for (size_t i = begin; i < end; ++i)
            diff |= (keys[i] ^ first_key);
        thread_diff[static_cast<size_t>(thread)] = diff;
    }
    uint64_t local_diff = 0;
    for (uint64_t d : thread_diff)
        local_diff |= d;
    local_diff &= lower_mask;
    if (local_diff == 0)
        return;

    std::array<RadixWindow, kMaxWindows> windows{};
    const size_t num_passes = build_lsd_windows(local_diff, windows);

    auto tmp_order = std::make_unique_for_overwrite<uint32_t[]>(n);
    std::unique_ptr<uint64_t[]> tmp_keys;
    if (num_passes > 1)
        tmp_keys = std::make_unique_for_overwrite<uint64_t[]>(n);

    std::vector<uint64_t> positions(static_cast<size_t>(workers) * kMaxBuckets);

    uint64_t* src_k = keys;
    uint32_t* src_o = order;
    uint64_t* dst_k = tmp_keys.get();
    uint32_t* dst_o = tmp_order.get();

    for (size_t p = 0; p < num_passes; ++p) {
        const unsigned shift = windows[p].shift;
        const size_t bc = windows[p].bucket_count;
        const uint64_t mask = windows[p].mask;
        const bool is_last = (p + 1 == num_passes);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
        for (int thread = 0; thread < workers; ++thread) {
            const size_t begin = n * static_cast<size_t>(thread) / static_cast<size_t>(workers);
            const size_t end = n * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
            uint64_t* local = positions.data() + static_cast<size_t>(thread) * kMaxBuckets;
            std::fill_n(local, bc, uint64_t{0});
            for (size_t i = begin; i < end; ++i)
                ++local[(src_k[i] >> shift) & mask];
        }

        uint64_t destination = 0;
        for (size_t b = 0; b < bc; ++b) {
            for (int thread = 0; thread < workers; ++thread) {
                uint64_t& slot = positions[static_cast<size_t>(thread) * kMaxBuckets + b];
                const uint64_t bs = slot;
                slot = destination;
                destination += bs;
            }
        }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
        for (int thread = 0; thread < workers; ++thread) {
            const size_t begin = n * static_cast<size_t>(thread) / static_cast<size_t>(workers);
            const size_t end = n * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
            uint64_t* local = positions.data() + static_cast<size_t>(thread) * kMaxBuckets;
            if (is_last) {
                for (size_t i = begin; i < end; ++i) {
                    const size_t out = static_cast<size_t>(local[(src_k[i] >> shift) & mask]++);
                    dst_o[out] = src_o[i];
                }
            } else {
                for (size_t i = begin; i < end; ++i) {
                    const uint64_t k = src_k[i];
                    const size_t out = static_cast<size_t>(local[(k >> shift) & mask]++);
                    dst_k[out] = k;
                    dst_o[out] = src_o[i];
                }
            }
        }

        if (!is_last) {
            std::swap(src_k, dst_k);
            std::swap(src_o, dst_o);
        }
    }

    if (dst_o != order)
        std::memcpy(order, dst_o, n * sizeof(uint32_t));
}

// Portable parallel radix sort of crossing events by (first, second).
// Local indices (first_local, second_local) are sorted per pair range during consolidation.
void sort_events_by_pair(std::vector<Event>& events, int workers)
{
    const size_t n = events.size();
    if (n <= 1)
        return;

    auto pair_less = [](const Event& a, const Event& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    };

    if (n < 4096) {
        std::sort(events.begin(), events.end(), pair_less);
        return;
    }

    auto event_key = [](const Event& e) -> uint64_t {
        return (uint64_t{static_cast<uint32_t>(e.first)} << 32)
            | uint64_t{static_cast<uint32_t>(e.second)};
    };

    const uint64_t k0 = event_key(events[0]);
    std::vector<uint64_t> thread_diff(static_cast<size_t>(workers), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
    for (int thread = 0; thread < workers; ++thread) {
        const size_t begin = n * static_cast<size_t>(thread) / static_cast<size_t>(workers);
        const size_t end = n * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
        uint64_t diff = 0;
        for (size_t i = begin; i < end; ++i)
            diff |= (event_key(events[i]) ^ k0);
        thread_diff[static_cast<size_t>(thread)] = diff;
    }
    uint64_t global_diff = 0;
    for (uint64_t d : thread_diff)
        global_diff |= d;
    if (global_diff == 0)
        return;

    std::array<RadixWindow, kMaxWindows> windows{};
    const size_t num_passes = build_lsd_windows(global_diff, windows);

    std::vector<Event> scratch(n);
    std::vector<uint64_t> positions(static_cast<size_t>(workers) * kMaxBuckets);

    Event* src = events.data();
    Event* dst = scratch.data();

    for (size_t p = 0; p < num_passes; ++p) {
        const unsigned shift = windows[p].shift;
        const size_t bc = windows[p].bucket_count;
        const uint64_t mask = windows[p].mask;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
        for (int thread = 0; thread < workers; ++thread) {
            const size_t begin = n * static_cast<size_t>(thread) / static_cast<size_t>(workers);
            const size_t end = n * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
            uint64_t* local = positions.data() + static_cast<size_t>(thread) * kMaxBuckets;
            std::fill_n(local, bc, uint64_t{0});
            for (size_t i = begin; i < end; ++i)
                ++local[(event_key(src[i]) >> shift) & mask];
        }

        uint64_t destination = 0;
        for (size_t b = 0; b < bc; ++b) {
            for (int thread = 0; thread < workers; ++thread) {
                uint64_t& slot = positions[static_cast<size_t>(thread) * kMaxBuckets + b];
                const uint64_t bs = slot;
                slot = destination;
                destination += bs;
            }
        }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
        for (int thread = 0; thread < workers; ++thread) {
            const size_t begin = n * static_cast<size_t>(thread) / static_cast<size_t>(workers);
            const size_t end = n * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
            uint64_t* local = positions.data() + static_cast<size_t>(thread) * kMaxBuckets;
            for (size_t i = begin; i < end; ++i) {
                const size_t out = static_cast<size_t>(
                    local[(event_key(src[i]) >> shift) & mask]++);
                dst[out] = src[i];
            }
        }

        std::swap(src, dst);
    }

    if (src != events.data())
        events.swap(scratch);
}

} // namespace
void validateParameters(const Parameters& p)
{
    if (!std::isfinite(p.minAngleDegrees) || p.minAngleDegrees < 0 || p.minAngleDegrees > 90
        || !std::isfinite(p.tangentRadius) || p.tangentRadius <= 0 || p.clusterIndexRadius < 0)
        throw std::invalid_argument("invalid track crossing angle, tangent radius, or cluster radius");
}
void validateTracks(std::span<const int32_t> coordinates, std::span<const int64_t> offsets)
{
    if (coordinates.size() % 3 || offsets.empty() || offsets.front() != 0
        || offsets.back() < 0 || uint64_t(offsets.back()) != coordinates.size() / 3)
        throw std::invalid_argument("track offsets do not match ZYX coordinates");
    if (offsets.size() - 1 > size_t(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("too many tracks for crossing indices");
    for (size_t i = 1; i < offsets.size(); ++i)
        if (offsets[i] < offsets[i-1] || offsets[i] - offsets[i-1] > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument("invalid track offset or track too long for point indices");
}
int effective_workers(int requested)
{
    if (requested < 1)
        throw std::runtime_error("workers must be positive");
#ifdef _OPENMP
    return std::min(requested, omp_get_num_procs());
#else
    return 1;
#endif
}

std::vector<uint32_t> parallel_argsort(
    std::span<const uint64_t> packed, int workers, const Progress& progress)
{
    workers = effective_workers(workers);
    const size_t count = packed.size();
    if (count > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
        throw std::runtime_error(
            "native packed-key radix sort supports at most UINT32_MAX points");

    if (count == 0) {
        report(progress, "radix sorting packed voxel keys", 0, 1);
        report(progress, "radix sorting packed voxel keys", 1, 1);
        return {};
    }

    const uint64_t* input = packed.data();
    const uint64_t first_key = input[0];
    std::vector<uint64_t> thread_diff(static_cast<size_t>(workers), 0);
    std::vector<uint8_t> thread_invalid(static_cast<size_t>(workers), 0);

    // Single parallel pass: validate 60-bit bound and discover active differing bits.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
    for (int thread = 0; thread < workers; ++thread) {
        const size_t begin = count * static_cast<size_t>(thread) / static_cast<size_t>(workers);
        const size_t end = count * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
        uint64_t diff = 0;
        uint8_t bad = 0;
        constexpr uint64_t limit = uint64_t{1} << 60;
        for (size_t index = begin; index < end; ++index) {
            const uint64_t key = input[index];
            if (key >= limit) bad = 1;
            diff |= (key ^ first_key);
        }
        thread_diff[static_cast<size_t>(thread)] = diff;
        thread_invalid[static_cast<size_t>(thread)] = bad;
    }

    for (uint8_t bad : thread_invalid) {
        if (bad)
            throw std::invalid_argument("packed voxel keys must fit in 60 bits");
    }

    uint64_t global_diff = 0;
    for (uint64_t d : thread_diff)
        global_diff |= d;

    // Trivial case: all keys identical -> identity permutation preserves stability.
    if (global_diff == 0) {
        report(progress, "radix sorting packed voxel keys", 0, 1);
        std::vector<uint32_t> order(count);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
        for (int64_t index = 0; index < static_cast<int64_t>(count); ++index)
            order[static_cast<size_t>(index)] = static_cast<uint32_t>(index);
        report(progress, "radix sorting packed voxel keys", 1, 1);
        return order;
    }

    const unsigned lo_bit = static_cast<unsigned>(std::countr_zero(global_diff));
    const unsigned hi_bit = 63u - static_cast<unsigned>(std::countl_zero(global_diff));

    // Single-pass direct scatter when all differing bits fit in one radix window (4N bytes peak).
    if (hi_bit - lo_bit + 1 <= kRadixBits) {
        report(progress, "radix sorting packed voxel keys", 0, 1);
        const unsigned shift = lo_bit;
        const unsigned bits = hi_bit - lo_bit + 1;
        const size_t bucket_count = size_t{1} << bits;
        const uint64_t mask = bucket_count - 1;
        std::vector<uint64_t> positions(static_cast<size_t>(workers) * bucket_count, 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
        for (int thread = 0; thread < workers; ++thread) {
            const size_t begin = count * static_cast<size_t>(thread) / static_cast<size_t>(workers);
            const size_t end = count * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
            uint64_t* local = positions.data() + static_cast<size_t>(thread) * bucket_count;
            for (size_t index = begin; index < end; ++index)
                ++local[(input[index] >> shift) & mask];
        }

        uint64_t destination = 0;
        for (size_t bucket = 0; bucket < bucket_count; ++bucket) {
            for (int thread = 0; thread < workers; ++thread) {
                uint64_t& slot = positions[static_cast<size_t>(thread) * bucket_count + bucket];
                const uint64_t bucket_size = slot;
                slot = destination;
                destination += bucket_size;
            }
        }

        std::vector<uint32_t> order(count);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
        for (int thread = 0; thread < workers; ++thread) {
            const size_t begin = count * static_cast<size_t>(thread) / static_cast<size_t>(workers);
            const size_t end = count * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
            uint64_t* local = positions.data() + static_cast<size_t>(thread) * bucket_count;
            for (size_t index = begin; index < end; ++index) {
                const size_t out = static_cast<size_t>(local[(input[index] >> shift) & mask]++);
                order[out] = static_cast<uint32_t>(index);
            }
        }
        report(progress, "radix sorting packed voxel keys", 1, 1);
        return order;
    }

    // Small arrays: skip MSD partitioning overhead and sort directly in cache.
    if (count <= 8192) {
        report(progress, "radix sorting packed voxel keys", 0, 1);
        auto keys_a = std::make_unique_for_overwrite<uint64_t[]>(count);
        std::vector<uint32_t> order_a(count);
        std::memcpy(keys_a.get(), input, count * sizeof(uint64_t));
        for (size_t i = 0; i < count; ++i)
            order_a[i] = static_cast<uint32_t>(i);
        std::vector<uint64_t> tmp_keys;
        std::vector<uint32_t> tmp_order;
        sort_bucket_lsd_inplace(
            keys_a.get(), order_a.data(), count, global_diff, tmp_keys, tmp_order);
        report(progress, "radix sorting packed voxel keys", 1, 1);
        return order_a;
    }

    // Multi-pass MSD bucket partition (top active <=11 bits) + L1/L2-cache-resident active-bit LSD.
    // Cuts peak sort workspace from ~24N bytes to ~12N bytes and keeps subsequent passes in cache.
    report(progress, "radix sorting packed voxel keys", 0, 2);

    const unsigned win_lo = (hi_bit + 1 >= kRadixBits) ? (hi_bit + 1 - kRadixBits) : 0u;
    const uint64_t active_in_win = (global_diff >> win_lo) & ((uint64_t{1} << kRadixBits) - 1);
    const unsigned trim = static_cast<unsigned>(std::countr_zero(active_in_win));
    const unsigned msd_shift = win_lo + trim;
    const unsigned msd_bits = (hi_bit - msd_shift) + 1;
    const size_t msd_buckets = size_t{1} << msd_bits;
    const uint64_t msd_mask = msd_buckets - 1;

    std::vector<uint64_t> positions(static_cast<size_t>(workers) * msd_buckets, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
    for (int thread = 0; thread < workers; ++thread) {
        const size_t begin = count * static_cast<size_t>(thread) / static_cast<size_t>(workers);
        const size_t end = count * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
        uint64_t* local = positions.data() + static_cast<size_t>(thread) * msd_buckets;
        for (size_t index = begin; index < end; ++index)
            ++local[(input[index] >> msd_shift) & msd_mask];
    }

    std::vector<size_t> bucket_offsets(msd_buckets + 1, 0);
    uint64_t destination = 0;
    for (size_t bucket = 0; bucket < msd_buckets; ++bucket) {
        bucket_offsets[bucket] = static_cast<size_t>(destination);
        for (int thread = 0; thread < workers; ++thread) {
            uint64_t& slot = positions[static_cast<size_t>(thread) * msd_buckets + bucket];
            const uint64_t bucket_size = slot;
            slot = destination;
            destination += bucket_size;
        }
    }
    bucket_offsets[msd_buckets] = count;

    auto keys_a = std::make_unique_for_overwrite<uint64_t[]>(count);
    std::vector<uint32_t> order_a(count);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
    for (int thread = 0; thread < workers; ++thread) {
        const size_t begin = count * static_cast<size_t>(thread) / static_cast<size_t>(workers);
        const size_t end = count * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
        uint64_t* local = positions.data() + static_cast<size_t>(thread) * msd_buckets;
        for (size_t index = begin; index < end; ++index) {
            const uint64_t k = input[index];
            const size_t out = static_cast<size_t>(local[(k >> msd_shift) & msd_mask]++);
            keys_a[out] = k;
            order_a[out] = static_cast<uint32_t>(index);
        }
    }
    std::vector<uint64_t>().swap(positions);
    report(progress, "radix sorting packed voxel keys", 1, 2);

    const uint64_t lower_mask = (msd_shift == 0)
        ? uint64_t{0}
        : (global_diff & ((uint64_t{1} << msd_shift) - 1));

    if (lower_mask != 0) {
        // Any heavily skewed bucket is sorted cooperatively across all workers; normal buckets
        // are sorted independently in L1/L2 cache with small reusable per-thread scratch buffers.
        const size_t large_threshold = (workers > 1)
            ? std::max<size_t>(size_t{1} << 18, count / static_cast<size_t>(workers * 4))
            : std::numeric_limits<size_t>::max();
        std::vector<size_t> normal_buckets;
        std::vector<size_t> large_buckets;
        normal_buckets.reserve(msd_buckets);
        for (size_t b = 0; b < msd_buckets; ++b) {
            const size_t sz = bucket_offsets[b + 1] - bucket_offsets[b];
            if (sz <= 1) continue;
            if (sz > large_threshold)
                large_buckets.push_back(b);
            else
                normal_buckets.push_back(b);
        }

        if (!normal_buckets.empty()) {
            std::atomic_flag failed{};
            std::exception_ptr sort_error;
#ifdef _OPENMP
#pragma omp parallel num_threads(workers)
#endif
            {
                std::vector<uint64_t> tmp_keys;
                std::vector<uint32_t> tmp_order;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (int64_t idx = 0; idx < static_cast<int64_t>(normal_buckets.size()); ++idx) {
                    if (failed.test())
                        continue;
                    const size_t b = normal_buckets[static_cast<size_t>(idx)];
                    const size_t beg = bucket_offsets[b];
                    const size_t sz = bucket_offsets[b + 1] - beg;
                    try {
                        sort_bucket_lsd_inplace(
                            keys_a.get() + beg, order_a.data() + beg, sz, lower_mask,
                            tmp_keys, tmp_order);
                    } catch (...) {
                        if (!failed.test_and_set())
                            sort_error = std::current_exception();
                    }
                }
            }
            if (sort_error)
                std::rethrow_exception(sort_error);
        }

        for (size_t b : large_buckets) {
            const size_t beg = bucket_offsets[b];
            const size_t sz = bucket_offsets[b + 1] - beg;
            sort_large_bucket_parallel(
                keys_a.get() + beg, order_a.data() + beg, sz, lower_mask, workers);
        }
    }

    keys_a.reset();
    report(progress, "radix sorting packed voxel keys", 2, 2);
    return order_a;
}

Tangent track_tangent(const int32_t* coordinates, const int64_t* offsets,
                      int32_t track, int32_t local, double radius)
{
    const int64_t begin = offsets[track];
    const int64_t end = offsets[track + 1];
    const int64_t center = begin + local;
    int64_t left = center;
    int64_t right = center;

    if (radius > 0.0) {
        const double cz = static_cast<double>(coordinates[3 * center]);
        const double cy = static_cast<double>(coordinates[3 * center + 1]);
        const double cx = static_cast<double>(coordinates[3 * center + 2]);
        const bool use_sq = (radius > 1e-150 && radius < 1e150);
        const double r2 = use_sq ? radius * radius : 0.0;
        const double r2_lo = use_sq ? r2 * (1.0 - 1e-12) : -1.0;
        const double r2_hi = use_sq ? r2 * (1.0 + 1e-12) : std::numeric_limits<double>::infinity();

        auto within_radius = [&](int64_t index) -> bool {
            const double dz = static_cast<double>(coordinates[3 * index]) - cz;
            const double dy = static_cast<double>(coordinates[3 * index + 1]) - cy;
            const double dx = static_cast<double>(coordinates[3 * index + 2]) - cx;
            const double d2 = dz * dz + dy * dy + dx * dx;
            if (d2 < r2_lo) return true;
            if (d2 > r2_hi) return false;
            return std::sqrt(d2) < radius;
        };

        // At center, distance == 0 < radius is guaranteed, so take one step if in bounds.
        if (left > begin) {
            --left;
            while (left > begin && within_radius(left))
                --left;
        }
        if (right + 1 < end) {
            ++right;
            while (right + 1 < end && within_radius(right))
                ++right;
        }
    }
    if (left == right)
        return {};

    const double dz = static_cast<double>(coordinates[3 * right])
        - coordinates[3 * left];
    const double dy = static_cast<double>(coordinates[3 * right + 1])
        - coordinates[3 * left + 1];
    const double dx = static_cast<double>(coordinates[3 * right + 2])
        - coordinates[3 * left + 2];
    const double norm = std::sqrt(dz * dz + dy * dy + dx * dx);
    if (norm == 0.0)
        return {};
    return {dz / norm, dy / norm, dx / norm, true};
}

EventBuffer scan_crossing_events(
    std::span<const int32_t> coordinates, std::span<const int64_t> offsets,
    std::span<const int8_t> family_codes, std::span<const uint64_t> packed,
    std::span<const uint32_t> order, int workers, const Progress& progress,
    const Parameters& params)
{
    workers = effective_workers(workers);
    validateParameters(params);
    validateTracks(coordinates, offsets);
    const size_t point_count = order.size();
    const size_t track_count = family_codes.size();
    if ((coordinates.size() / 3) != point_count || packed.size() != point_count)
        throw std::runtime_error("coordinates, packed keys, and order must be parallel");
    if (offsets.size() != track_count + 1
        || static_cast<uint64_t>(offsets[track_count]) != point_count)
        throw std::runtime_error("track offsets do not match coordinates");
    if (track_count > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("native crossing scan supports at most INT32_MAX tracks");

    const uint32_t* order_data = order.data();
    const int8_t* family_data = family_codes.data();

    // Parallel validation of order indices and family codes.
    {
        std::vector<uint8_t> bad_order(static_cast<size_t>(workers), 0);
        std::vector<uint8_t> bad_family(static_cast<size_t>(workers), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
        for (int thread = 0; thread < workers; ++thread) {
            const size_t o_beg = point_count * static_cast<size_t>(thread) / static_cast<size_t>(workers);
            const size_t o_end = point_count * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
            uint8_t bo = 0;
            for (size_t i = o_beg; i < o_end; ++i) {
                if (order_data[i] >= point_count) bo = 1;
            }
            bad_order[static_cast<size_t>(thread)] = bo;

            const size_t f_beg = track_count * static_cast<size_t>(thread) / static_cast<size_t>(workers);
            const size_t f_end = track_count * static_cast<size_t>(thread + 1) / static_cast<size_t>(workers);
            uint8_t bf = 0;
            for (size_t i = f_beg; i < f_end; ++i) {
                if (family_data[i] < -1 || family_data[i] > 1) bf = 1;
            }
            bad_family[static_cast<size_t>(thread)] = bf;
        }
        for (uint8_t b : bad_order)
            if (b) throw std::invalid_argument("crossing sort index is outside coordinates");
        for (uint8_t b : bad_family)
            if (b) throw std::invalid_argument("crossing family code must be -1, 0 or 1");
    }

    const int32_t* coordinate_data = coordinates.data();
    const int64_t* offset_data = offsets.data();
    const uint64_t* packed_data = packed.data();

    // Coarse point-to-track block index (1 int32 per 1024 points = ~0.004 bytes/point).
    // Narrows flat-point lookup from O(log T) across the full offsets table to ~1 cache line.
    constexpr unsigned kBlockShift = 10;
    const size_t num_blocks = (point_count + (size_t{1} << kBlockShift) - 1) >> kBlockShift;
    std::vector<int32_t> block_track(num_blocks + 1);
    {
        size_t t = 0;
        for (size_t b = 0; b < num_blocks; ++b) {
            const int64_t p = static_cast<int64_t>(b) << kBlockShift;
            while (t < track_count && offset_data[t + 1] <= p)
                ++t;
            block_track[b] = static_cast<int32_t>(t);
        }
        block_track[num_blocks] = static_cast<int32_t>(track_count);
    }
    const int32_t* block_track_data = block_track.data();
    const int32_t track_count_i32 = static_cast<int32_t>(track_count);

    auto find_track = [offset_data, block_track_data, track_count_i32](int64_t flat) -> int32_t {
        const size_t blk = static_cast<size_t>(flat >> kBlockShift);
        const int32_t lo = block_track_data[blk];
        const int32_t hi = block_track_data[blk + 1];
        if (lo == hi)
            return lo;
        const int32_t search_end = (hi < track_count_i32) ? (hi + 1) : track_count_i32;
        const auto* found = std::upper_bound(
            offset_data + 1 + lo, offset_data + 1 + search_end, flat);
        return static_cast<int32_t>(found - (offset_data + 1));
    };

    constexpr size_t chunk_size = 500'000;
    std::vector<std::pair<size_t, size_t>> tasks;
    for (size_t begin = 0; begin < point_count;) {
        size_t end = std::min(begin + chunk_size, point_count);
        while (end < point_count
               && packed_data[order_data[end - 1]] == packed_data[order_data[end]])
            ++end;
        tasks.emplace_back(begin, end);
        begin = end;
    }

    EventBuffer result;
    const size_t tasks_per_batch = std::max<size_t>(static_cast<size_t>(workers) * 2, 1);
    const double angle_cutoff = std::cos(params.minAngleDegrees * std::acos(-1.0) / 180.0);
    uint64_t completed = 0;
    report(progress, "finding exact crossings", 0, point_count);

    for (size_t batch_begin = 0; batch_begin < tasks.size();
         batch_begin += tasks_per_batch) {
        const size_t batch_end = std::min(
            batch_begin + tasks_per_batch, tasks.size());
        std::vector<std::vector<Event>> batch_events(batch_end - batch_begin);

        {

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(workers)
#endif
            for (int64_t task_index = static_cast<int64_t>(batch_begin);
                 task_index < static_cast<int64_t>(batch_end); ++task_index) {
                const auto [position_begin, position_end] = tasks[static_cast<size_t>(task_index)];
                auto& local_events = batch_events[static_cast<size_t>(task_index) - batch_begin];
                std::vector<std::pair<int32_t, int32_t>> unique;
                std::vector<Tangent> tangents;

                for (size_t position = position_begin; position < position_end;) {
                    size_t group_end = position + 1;
                    const uint64_t key = packed_data[order_data[position]];
                    while (group_end < position_end
                           && packed_data[order_data[group_end]] == key)
                        ++group_end;
                    const size_t group_len = group_end - position;
                    if (group_len < 2) {
                        position = group_end;
                        continue;
                    }

                    // Fast path for 2-point voxel collisions: reject same-track and same-family
                    // pairs without sorting, temporary vectors, or tangent computation.
                    if (group_len == 2) {
                        const int64_t flat0 = order_data[position];
                        const int64_t flat1 = order_data[position + 1];
                        const int32_t track0 = find_track(flat0);
                        const int32_t track1 = find_track(flat1);
                        if (track0 != track1) {
                            const int8_t fam0 = family_data[track0];
                            const int8_t fam1 = family_data[track1];
                            if (fam0 >= 0 && fam1 >= 0 && fam0 != fam1) {
                                int32_t first_track = track0;
                                int32_t second_track = track1;
                                int32_t first_local = static_cast<int32_t>(flat0 - offset_data[track0]);
                                int32_t second_local = static_cast<int32_t>(flat1 - offset_data[track1]);
                                if (first_track > second_track) {
                                    std::swap(first_track, second_track);
                                    std::swap(first_local, second_local);
                                }
                                const Tangent t0 = track_tangent(
                                    coordinate_data, offset_data,
                                    first_track, first_local, params.tangentRadius);
                                if (t0.valid) {
                                    const Tangent t1 = track_tangent(
                                        coordinate_data, offset_data,
                                        second_track, second_local, params.tangentRadius);
                                    if (t1.valid) {
                                        const double dot = t0.z * t1.z + t0.y * t1.y + t0.x * t1.x;
                                        if (std::abs(dot) <= angle_cutoff) {
                                            local_events.push_back({
                                                first_track, second_track,
                                                first_local, second_local});
                                        }
                                    }
                                }
                            }
                        }
                        position = group_end;
                        continue;
                    }

                    unique.clear();
                    unique.reserve(group_len);
                    bool has_fam0 = false;
                    bool has_fam1 = false;
                    for (size_t item = position; item < group_end; ++item) {
                        const int64_t flat = order_data[item];
                        const int32_t track = find_track(flat);
                        const int8_t fam = family_data[track];
                        if (fam < 0)
                            continue;
                        if (fam == 0) has_fam0 = true;
                        else has_fam1 = true;
                        const int32_t local = static_cast<int32_t>(
                            flat - offset_data[track]);
                        unique.emplace_back(track, local);
                    }
                    // Skip sort, dedup, and all tangent walks unless both families are present.
                    if (!has_fam0 || !has_fam1) {
                        position = group_end;
                        continue;
                    }

                    std::sort(unique.begin(), unique.end());
                    auto output = unique.begin();
                    for (auto input = unique.begin(); input != unique.end();) {
                        const int32_t track = input->first;
                        int32_t local = input->second;
                        do {
                            local = std::min(local, input->second);
                            ++input;
                        } while (input != unique.end() && input->first == track);
                        *output++ = {track, local};
                    }
                    unique.erase(output, unique.end());
                    if (unique.size() < 2) {
                        position = group_end;
                        continue;
                    }

                    tangents.resize(unique.size());
                    for (size_t index = 0; index < unique.size(); ++index) {
                        tangents[index] = track_tangent(
                            coordinate_data, offset_data,
                            unique[index].first, unique[index].second, params.tangentRadius);
                    }
                    for (size_t first = 0; first < unique.size(); ++first) {
                        if (!tangents[first].valid)
                            continue;
                        for (size_t second = first + 1; second < unique.size(); ++second) {
                            if (family_data[unique[first].first]
                                    == family_data[unique[second].first]
                                || !tangents[second].valid)
                                continue;
                            const double dot = tangents[first].z * tangents[second].z
                                + tangents[first].y * tangents[second].y
                                + tangents[first].x * tangents[second].x;
                            if (std::abs(dot) > angle_cutoff)
                                continue;
                            local_events.push_back({
                                unique[first].first, unique[second].first,
                                unique[first].second, unique[second].second});
                        }
                    }
                    position = group_end;
                }
            }
        }

        size_t added = 0;
        for (const auto& events : batch_events)
            added += events.size();
        const size_t required = result.events.size() + added;
        if (required > result.events.capacity()) {
            const size_t grown = result.events.capacity()
                + result.events.capacity() / 2;
            result.events.reserve(std::max(required, grown));
        }
        for (auto& events : batch_events) {
            result.events.insert(
                result.events.end(),
                std::make_move_iterator(events.begin()),
                std::make_move_iterator(events.end()));
        }
        for (size_t task = batch_begin; task < batch_end; ++task)
            completed += tasks[task].second - tasks[task].first;
        report(progress, "finding exact crossings", completed, point_count);
    }
    return result;
}

Crossings consolidate_crossing_events(
    EventBuffer& buffer, std::span<const int32_t> coordinates, std::span<const int64_t> offsets,
    std::span<const uint64_t> source_ids, int workers, const Progress& progress,
    const Parameters& params)
{
    workers = effective_workers(workers);
    validateParameters(params);
    validateTracks(coordinates, offsets);
    const size_t track_count = source_ids.size();
    const size_t point_count = (coordinates.size() / 3);
    if (offsets.size() != track_count + 1
        || static_cast<uint64_t>(offsets[track_count]) != point_count)
        throw std::runtime_error("track offsets do not match coordinates");

    const int64_t* offset_data = offsets.data();
    {
        const size_t event_count = buffer.events.size();
        const Event* ev_data = buffer.events.data();
        const int val_workers = (event_count >= 16384) ? workers : 1;
        std::vector<uint8_t> bad(static_cast<size_t>(val_workers), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(val_workers) if(val_workers > 1)
#endif
        for (int thread = 0; thread < val_workers; ++thread) {
            const size_t beg = event_count * static_cast<size_t>(thread) / static_cast<size_t>(val_workers);
            const size_t end = event_count * static_cast<size_t>(thread + 1) / static_cast<size_t>(val_workers);
            uint8_t b = 0;
            for (size_t i = beg; i < end; ++i) {
                const Event& event = ev_data[i];
                if (event.first < 0 || event.second <= event.first
                    || static_cast<size_t>(event.second) >= track_count
                    || event.first_local < 0 || event.second_local < 0
                    || event.first_local >= offset_data[event.first + 1] - offset_data[event.first]
                    || event.second_local >= offset_data[event.second + 1] - offset_data[event.second]) {
                    b = 1;
                }
            }
            bad[static_cast<size_t>(thread)] = b;
        }
        for (uint8_t b : bad) {
            if (b)
                throw std::invalid_argument("crossing event index is outside its tracks");
        }
    }

    // Fast path when no crossing events exist: skip arclength allocation and scans.
    if (buffer.events.empty()) {
        report(progress, "sorting crossing events", 0, 0);
        report(progress, "computing track arclengths", 0, track_count);
        report(progress, "computing track arclengths", track_count, track_count);
        report(progress, "consolidating track pairs", 0, 0);
        report(progress, "encoding crossing CSR", 0, 0);
        return {std::vector<int64_t>(track_count + 1, 0), {}, {}, {}, {}, {}, 0, 0};
    }

    report(progress, "sorting crossing events", 0, buffer.events.size());
    sort_events_by_pair(buffer.events, workers);
    report(progress, "sorting crossing events",
           buffer.events.size(), buffer.events.size());

    std::vector<PairRange> ranges;
    ranges.reserve(buffer.events.size());
    std::vector<int64_t> compact_offset(track_count, -1);
    for (size_t begin = 0; begin < buffer.events.size();) {
        const int32_t first = buffer.events[begin].first;
        const int32_t second = buffer.events[begin].second;
        size_t end = begin + 1;
        while (end < buffer.events.size()
               && buffer.events[end].first == first
               && buffer.events[end].second == second)
            ++end;
        compact_offset[static_cast<size_t>(first)] = 0;
        compact_offset[static_cast<size_t>(second)] = 0;
        ranges.push_back({begin, end});
        begin = end;
    }

    // Allocate and compute cumulative arclengths only for tracks participating in crossings.
    std::vector<int32_t> active_tracks;
    int64_t active_point_count = 0;
    for (size_t t = 0; t < track_count; ++t) {
        if (compact_offset[t] < 0)
            continue;
        compact_offset[t] = active_point_count;
        active_point_count += offset_data[t + 1] - offset_data[t];
        active_tracks.push_back(static_cast<int32_t>(t));
    }

    report(progress, "computing track arclengths", 0, track_count);
    auto arclength = std::make_unique_for_overwrite<double[]>(static_cast<size_t>(active_point_count));
    const int32_t* coordinate_data = coordinates.data();

    // Runtime-initialized exact sqrt lookup table for small integer squared steps (0..63),
    // covering 26-connected voxel steps bit-identically without per-step sqrt latency.
    double sqrt_lut[64];
    for (int k = 0; k < 64; ++k)
        sqrt_lut[k] = std::sqrt(static_cast<double>(k));

    constexpr size_t track_batch = 1'000'000;
#ifdef _OPENMP
    const int arc_workers = (active_point_count >= 65536) ? workers : 1;
#endif
    for (size_t batch_begin = 0; batch_begin < active_tracks.size();
         batch_begin += track_batch) {
        const size_t batch_end = std::min(batch_begin + track_batch, active_tracks.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(arc_workers) if(arc_workers > 1)
#endif
        for (int64_t idx = static_cast<int64_t>(batch_begin);
             idx < static_cast<int64_t>(batch_end); ++idx) {
            const int32_t track = active_tracks[static_cast<size_t>(idx)];
            const int64_t begin = offset_data[track];
            const int64_t end = offset_data[track + 1];
            if (begin == end)
                continue;
            double* dst = arclength.get() + compact_offset[static_cast<size_t>(track)];
            dst[0] = 0.0;
            const int64_t len = end - begin;
            for (int64_t local = 1; local < len; ++local) {
                const int64_t point = begin + local;
                const double dz = static_cast<double>(coordinate_data[3 * point])
                    - coordinate_data[3 * (point - 1)];
                const double dy = static_cast<double>(coordinate_data[3 * point + 1])
                    - coordinate_data[3 * (point - 1) + 1];
                const double dx = static_cast<double>(coordinate_data[3 * point + 2])
                    - coordinate_data[3 * (point - 1) + 2];
                const double d2 = dz * dz + dy * dy + dx * dx;
                const double step = (d2 <= 63.0)
                    ? sqrt_lut[static_cast<int>(d2)]
                    : std::sqrt(d2);
                dst[local] = dst[local - 1] + step;
            }
        }
    }
    report(progress, "computing track arclengths", track_count, track_count);

    std::vector<PairEdge> pair_edges(ranges.size());
    uint64_t accepted_events = 0;
    report(progress, "consolidating track pairs", 0, ranges.size());
    const size_t pair_batch = std::max<size_t>(static_cast<size_t>(workers) * 100'000, 100'000);
#ifdef _OPENMP
    const int pair_workers = (ranges.size() >= 4096) ? workers : 1;
#endif
    const int64_t* compact_offset_data = compact_offset.data();
    for (size_t batch_begin = 0; batch_begin < ranges.size();
         batch_begin += pair_batch) {
        const size_t batch_end = std::min(batch_begin + pair_batch, ranges.size());
        uint64_t batch_accepted_events = 0;
        {

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pair_workers) if(pair_workers > 1) reduction(+ : batch_accepted_events)
#endif
            for (int64_t range_index = static_cast<int64_t>(batch_begin);
                 range_index < static_cast<int64_t>(batch_end); ++range_index) {
                const PairRange range = ranges[static_cast<size_t>(range_index)];
                // Sort events within this (first, second) pair by (first_local, second_local).
                if (range.end - range.begin > 1) {
                    std::sort(
                        buffer.events.begin() + static_cast<ptrdiff_t>(range.begin),
                        buffer.events.begin() + static_cast<ptrdiff_t>(range.end),
                        [](const Event& a, const Event& b) {
                            if (a.first_local != b.first_local)
                                return a.first_local < b.first_local;
                            return a.second_local < b.second_local;
                        });
                }

                Event best{};
                std::tuple<double, double, double, int32_t, int32_t> best_key;
                bool have_best = false;
                uint64_t representatives = 0;

                const Event& first_ev = buffer.events[range.begin];
                const double* first_arc = arclength.get() + compact_offset_data[first_ev.first];
                const double* second_arc = arclength.get() + compact_offset_data[first_ev.second];
                const double first_total = first_arc[
                    offset_data[first_ev.first + 1] - offset_data[first_ev.first] - 1];
                const double second_total = second_arc[
                    offset_data[first_ev.second + 1] - offset_data[first_ev.second] - 1];

                size_t cluster_begin = range.begin;
                while (cluster_begin < range.end) {
                    size_t cluster_end = cluster_begin + 1;
                    while (cluster_end < range.end
                           && std::abs(buffer.events[cluster_end].first_local
                                       - buffer.events[cluster_end - 1].first_local) <= params.clusterIndexRadius
                           && std::abs(buffer.events[cluster_end].second_local
                                       - buffer.events[cluster_end - 1].second_local) <= params.clusterIndexRadius)
                        ++cluster_end;
                    const Event& candidate = buffer.events[
                        cluster_begin + (cluster_end - cluster_begin) / 2];
                    const double first_position = first_arc[candidate.first_local];
                    const double second_position = second_arc[candidate.second_local];
                    const double clearance = std::min({
                        first_position,
                        first_total - first_position,
                        second_position,
                        second_total - second_position,
                    });
                    const auto key = std::make_tuple(
                        clearance, first_position, second_position,
                        candidate.first_local, candidate.second_local);
                    if (!have_best || key > best_key) {
                        have_best = true;
                        best = candidate;
                        best_key = key;
                    }
                    ++representatives;
                    cluster_begin = cluster_end;
                }
                batch_accepted_events += representatives;
                pair_edges[static_cast<size_t>(range_index)] = {
                    best.first, best.second, best.first_local, best.second_local,
                    std::get<1>(best_key), std::get<2>(best_key),
                    std::get<0>(best_key)};
            }
        }
        accepted_events += batch_accepted_events;
        report(progress, "consolidating track pairs", batch_end, ranges.size());
    }

    std::vector<Event>().swap(buffer.events);
    std::vector<PairRange>().swap(ranges);
    std::vector<int32_t>().swap(active_tracks);
    std::vector<int64_t>().swap(compact_offset);
    arclength.reset();

    report(progress, "encoding crossing CSR", 0, pair_edges.size());
    std::vector<int64_t> csr_offsets(track_count + 1, 0);
    for (const PairEdge& edge : pair_edges) {
        ++csr_offsets[static_cast<size_t>(edge.first) + 1];
        ++csr_offsets[static_cast<size_t>(edge.second) + 1];
    }
    for (size_t track = 0; track < track_count; ++track)
        csr_offsets[track + 1] += csr_offsets[track];

    const size_t partner_count = static_cast<size_t>(csr_offsets.back());
    std::vector<int32_t> partners(partner_count);
    std::vector<int32_t> self_local(partner_count);
    std::vector<int32_t> partner_local(partner_count);
    std::vector<double> positions(partner_count);
    std::vector<double> clearances(partner_count);
    std::vector<int64_t> cursor(csr_offsets.begin(), csr_offsets.end() - 1);

    constexpr size_t encode_batch = 2'000'000;
    for (size_t begin = 0; begin < pair_edges.size(); begin += encode_batch) {
        const size_t end = std::min(begin + encode_batch, pair_edges.size());
        for (size_t index = begin; index < end; ++index) {
            const PairEdge& edge = pair_edges[index];
            const size_t first_slot = static_cast<size_t>(cursor[edge.first]++);
            partners[first_slot] = edge.second;
            self_local[first_slot] = edge.first_local;
            partner_local[first_slot] = edge.second_local;
            positions[first_slot] = edge.first_position;
            clearances[first_slot] = edge.clearance;

            const size_t second_slot = static_cast<size_t>(cursor[edge.second]++);
            partners[second_slot] = edge.first;
            self_local[second_slot] = edge.second_local;
            partner_local[second_slot] = edge.first_local;
            positions[second_slot] = edge.second_position;
            clearances[second_slot] = edge.clearance;
        }
        report(progress, "encoding crossing CSR", end, pair_edges.size());
    }

    uint64_t paired_track_count = 0;
    for (size_t track = 0; track < track_count; ++track) {
        if (csr_offsets[track + 1] != csr_offsets[track])
            ++paired_track_count;
    }
    return {std::move(csr_offsets), std::move(partners), std::move(self_local),
            std::move(partner_local), std::move(positions), std::move(clearances),
            accepted_events, paired_track_count};
}

} // namespace vc::track_crossings
