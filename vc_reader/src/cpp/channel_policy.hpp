// Process-local policy shared by every live reader of one array identity.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include "lru.hpp"
#include "platform_io.hpp"
#include "single_flight.hpp"
#include "memory_cache.hpp"
#include "channel_decode.hpp"
#include "shard_index.hpp"

namespace vcr {
inline std::array<std::uint8_t, 32> sha256_bytes(const std::uint8_t* data, std::size_t size) noexcept
{
    static constexpr std::array<std::uint32_t, 64> k = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    const auto rotr = [](std::uint32_t x, unsigned n) noexcept -> std::uint32_t {
        return (x >> n) | (x << (32u - n));
    };
    std::array<std::uint32_t, 8> state = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const auto transform = [&](const std::uint8_t* block) noexcept {
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (std::uint32_t(block[4 * i]) << 24) | (std::uint32_t(block[4 * i + 1]) << 16) |
                   (std::uint32_t(block[4 * i + 2]) << 8) | std::uint32_t(block[4 * i + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const auto s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const auto s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = state;
        for (std::size_t i = 0; i < 64; ++i) {
            const auto s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const auto ch = (e & f) ^ (~e & g);
            const auto t1 = h + s1 + ch + k[i] + w[i];
            const auto s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const auto maj = (a & b) ^ (a & c) ^ (b & c);
            const auto t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    };

    std::size_t offset = 0;
    while (size - offset >= 64) {
        transform(data + offset);
        offset += 64;
    }
    std::array<std::uint8_t, 64> tail{};
    const std::size_t rem = size - offset;
    if (rem) std::memcpy(tail.data(), data + offset, rem);
    tail[rem] = 0x80u;
    if (rem >= 56) {
        transform(tail.data());
        tail.fill(0);
    }
    const std::uint64_t bits = static_cast<std::uint64_t>(size) * 8ull;
    for (std::size_t i = 0; i < 8; ++i)
        tail[63 - i] = static_cast<std::uint8_t>((bits >> (8 * i)) & 0xffu);
    transform(tail.data());

    std::array<std::uint8_t, 32> digest{};
    for (std::size_t i = 0; i < 8; ++i) {
        digest[4 * i] = static_cast<std::uint8_t>((state[i] >> 24) & 0xffu);
        digest[4 * i + 1] = static_cast<std::uint8_t>((state[i] >> 16) & 0xffu);
        digest[4 * i + 2] = static_cast<std::uint8_t>((state[i] >> 8) & 0xffu);
        digest[4 * i + 3] = static_cast<std::uint8_t>(state[i] & 0xffu);
    }
    return digest;
}

struct ChunkLoad {
    bool available=true,complete=false;
    ChunkPtr whole;
    std::vector<DecodedChannel> channels;
    std::shared_ptr<MemoryCache> cache;
    ShardRevision shard_revision;
};

// Bounded, non-owning receipt of a same-process remote sharded chunk fetch.
// Retains zero chunk payload bytes: exact byte identity (SHA-256 / weak_ptr)
// verifies entries read back from the caller's own memory or disk caches.
struct CompletedFill {
    ShardRevision revision;
    bool is_missing = false;
    std::array<std::uint8_t, 32> sha256{};
    std::weak_ptr<const Chunk> chunk;
    std::weak_ptr<const void> pending;
    std::string write_root;
};

struct ChannelPolicy {
    static constexpr std::size_t kCompletedFillBudget = 1ull << 20;
    static constexpr std::size_t kMaxFillsPerKey = 4;

    std::atomic<bool> enabled{false};
    std::mutex mutex;
    std::set<std::int64_t> relevant;
    // Immutable registrations remain alive for this policy's lifetime. A child
    // can copy the published value without taking an inherited mutex.
    using Channels = std::vector<std::int64_t>;
    std::vector<std::unique_ptr<const Channels>> registrations;
    std::atomic<const Channels*> registration{nullptr};
    // Shared by whole/selected readers. Keys include the decoded-cache namespace
    // so different cache quality/encoding views cannot exchange wrong values.
    SingleFlight<std::shared_ptr<const ChunkLoad>> reads;
    mutable std::mutex fills_mutex;
    std::atomic<bool> has_fills{false};
    Lru<std::vector<CompletedFill>> completed_fills{kCompletedFillBudget};

    static bool same_revision(const ShardRevision& a, const ShardRevision& b) noexcept
    {
        return a.valid == b.valid && a.exists == b.exists && a.total == b.total &&
               a.index_hash == b.index_hash && a.path == b.path &&
               a.etag == b.etag && a.modified == b.modified;
    }

    static std::size_t fill_cost(const CompletedFill& f) noexcept
    {
        return sizeof(CompletedFill) + f.revision.path.capacity() + f.revision.etag.capacity() +
               f.revision.modified.capacity() + f.write_root.capacity();
    }

    void record_completed_fill(const std::string& flight_key, CompletedFill fill)
    {
        if (!fill.revision.valid) return;
        std::lock_guard lock(fills_mutex);
        std::vector<CompletedFill> entries;
        if (const auto* existing = completed_fills.get(flight_key)) entries = *existing;
        entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const CompletedFill& e) {
            return e.is_missing == fill.is_missing &&
                   e.write_root == fill.write_root &&
                   e.sha256 == fill.sha256 &&
                   same_revision(e.revision, fill.revision);
        }), entries.end());
        entries.push_back(std::move(fill));
        if (entries.size() > kMaxFillsPerKey)
            entries.erase(entries.begin(), entries.begin() + std::ptrdiff_t(entries.size() - kMaxFillsPerKey));
        std::size_t cost = flight_key.capacity() + sizeof(std::vector<CompletedFill>);
        for (const auto& e : entries) cost += fill_cost(e);
        completed_fills.put(flight_key, std::move(entries), std::max<std::size_t>(1, cost));
        if (completed_fills.size()) has_fills.store(true, std::memory_order_release);
    }

    std::vector<CompletedFill> lookup_completed_fills(const std::string& flight_key, const std::string& shard_path)
    {
        if (!has_fills.load(std::memory_order_acquire)) return {};
        std::lock_guard lock(fills_mutex);
        const auto* existing = completed_fills.get(flight_key);
        if (!existing) return {};
        std::vector<CompletedFill> out;
        out.reserve(existing->size());
        for (const auto& e : *existing)
            if (e.revision.valid && e.revision.path == shard_path) out.push_back(e);
        return out;
    }

    static std::shared_ptr<ChannelPolicy> for_array(const std::string& identity)
    {
        struct Registry {
            long pid = platform::process_id();
            std::mutex mutex;
            std::unordered_map<std::string, std::weak_ptr<ChannelPolicy>> policies;
        };
        // A child must not touch locks inherited from vanished parent threads.
        // The inherited registry is deliberately abandoned, just like inherited
        // reader engines in the Python fork handling.
        static std::atomic<Registry*> registry{new Registry};
        auto* current = registry.load(std::memory_order_acquire);
        if (current->pid != platform::process_id()) {
            auto* fresh = new Registry;
            if (registry.compare_exchange_strong(current,fresh,std::memory_order_acq_rel)) current = fresh;
            else delete fresh;
        }
        std::lock_guard lock(current->mutex);
        auto& policies = current->policies;
        if (auto existing = policies[identity].lock()) return existing;
        if (policies.size() > 256)
            for (auto it = policies.begin(); it != policies.end();)
                if (it->second.expired()) it = policies.erase(it); else ++it;
        auto policy = std::make_shared<ChannelPolicy>();
        policies[identity] = policy;
        return policy;
    }
};
} // namespace vcr
