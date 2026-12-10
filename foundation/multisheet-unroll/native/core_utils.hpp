#pragma once

#include <algorithm>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

namespace vesuvius {

// Contiguous range splitter supporting both fn(begin, end) and fn(tid, begin, end).
template <typename Int, typename Fn>
inline void parallel_for(Int n, int nthreads, Fn &&fn, Int min_per_thread = 2) {
    if (n <= 0) return;
    constexpr bool takes_tid = std::is_invocable_v<Fn, int, Int, Int>;
    const int nt = std::max(1, static_cast<int>(std::min<Int>(nthreads, n)));
    if (nt <= 1 || n < static_cast<Int>(nt) * min_per_thread) {
        if constexpr (takes_tid) {
            fn(0, static_cast<Int>(0), n);
        } else {
            fn(static_cast<Int>(0), n);
        }
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt - 1));
    for (int tid = 1; tid < nt; ++tid) {
        const Int a = (n * tid) / nt;
        const Int b = (n * (tid + 1)) / nt;
        if (a < b) {
            if constexpr (takes_tid) {
                pool.emplace_back([&, tid, a, b]() { fn(tid, a, b); });
            } else {
                pool.emplace_back([&, a, b]() { fn(a, b); });
            }
        }
    }
    const Int b0 = n / nt;
    if constexpr (takes_tid) {
        fn(0, static_cast<Int>(0), b0);
    } else {
        fn(static_cast<Int>(0), b0);
    }
    for (auto &th : pool) th.join();
}

}  // namespace vesuvius
