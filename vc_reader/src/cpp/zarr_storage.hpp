// Zarr v3 objects and indexed shards, over the shared HTTP/local I/O path.
#pragma once
#include "chunk_io.hpp"
#include "http.hpp"
#include "lru.hpp"
#include "thread_pool.hpp"
#include "shard_index.hpp"
#include "channel_decode.hpp"
#include "vc_reader/activity.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <condition_variable>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vcr {

class ZarrStorage {
    struct IndexMemoryTracker {
        std::atomic<std::size_t> current_bytes{0}, peak_bytes{0};
        void acquire(std::size_t n) noexcept
        {
            const auto now = current_bytes.fetch_add(n, std::memory_order_relaxed) + n;
            auto prev = peak_bytes.load(std::memory_order_relaxed);
            while (now > prev && !peak_bytes.compare_exchange_weak(prev, now, std::memory_order_relaxed)) {}
        }
        void release(std::size_t n) noexcept { current_bytes.fetch_sub(n, std::memory_order_relaxed); }
    };
    struct IndexData {
        std::vector<std::uint8_t> bytes;
        std::uint64_t total = 0, start = 0, epoch = 0, id = 0, hash = 0;
        std::string etag, modified;
        bool etag_names_bytes = true;
        std::size_t tracked_bytes = 0;
        std::shared_ptr<IndexMemoryTracker> tracker;
        mutable bool evicted = false;  // guarded by ZarrStorage::index_mutex_
        void track(std::shared_ptr<IndexMemoryTracker> t, std::size_t n) noexcept
        {
            if (tracked_bytes && tracker) tracker->release(tracked_bytes);
            tracker = std::move(t);
            tracked_bytes = n;
            if (tracked_bytes && tracker) tracker->acquire(tracked_bytes);
        }
        ~IndexData() { if (tracked_bytes && tracker) tracker->release(tracked_bytes); }
    };
    struct IndexLookup { std::shared_ptr<const IndexData> index; bool retained = false; };
    struct ActiveFreshVisit { std::string path; std::weak_ptr<const IndexData> index; std::uint64_t epoch = 0; };
    struct InFlightIndex {
        std::uint64_t epoch = 0;
        bool evicted = false, done = false;
        std::mutex mutex;
        std::condition_variable cv;
        std::shared_ptr<const IndexData> index;
        std::exception_ptr error;
    };
    struct RevalFlight {
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
        IndexLookup result;
        std::exception_ptr error;
        std::uint64_t new_reval_gen = 0;
    };
    struct Position { std::size_t inner, slot; };
    struct ContentRange { std::uint64_t first, last, total; };
    struct RetryShardRange : HttpRangeChanged { using HttpRangeChanged::HttpRangeChanged; };
    enum class RefreshAction { Abort, ForceRefresh, ReacquireUpdated };
    enum class RefreshMode { Normal, Revalidate, ForceFresh };
    static constexpr int max_shard_refreshes = 1;

public:
    static constexpr std::size_t max_merged_bytes = 512 << 10;
    static constexpr std::size_t max_batch_chunks = 16;

    // Non-owning per-shard revision pin inside a single read request.
    struct ShardPin {
        bool initialized = false, exists = true, retained = false, committed = false, refreshing = false;
        bool etag_names_bytes = true;
        std::weak_ptr<const IndexData> index;
        std::uint64_t index_id = 0, superseded_index_id = 0, total = 0, index_hash = 0, reval_gen = 0;
        std::string etag, modified;
        int refreshes = 0;
        std::size_t unvalidated_uses = 0;
        std::shared_ptr<RevalFlight> active_reval;
    };

    // One Array::run: every payload this read uses from one shard comes from one shard
    // revision, across its ranges, its range plans, its concurrent lanes and its joined loads.
    struct ReadSession {
        std::mutex mutex;
        std::condition_variable refresh_cv;
        std::unordered_map<std::string, std::vector<std::size_t>> planned_positions;
        std::unordered_map<std::string, ShardPin> shards;

        void plan_position(std::string path, std::size_t inner)
        {
            std::lock_guard lock(mutex);
            planned_positions[std::move(path)].push_back(inner);
        }

        void verify_or_bind_committed(const ShardRevision& rev)
        {
            if (rev.valid) commit_revision(this, rev.path, rev, nullptr);
        }
    };

    struct BatchChunkResult {
        bool found = false;
        std::vector<std::uint8_t> body;
        std::exception_ptr error;
        ShardRevision revision;
    };
    using ChunkCallback = std::function<void(std::size_t, BatchChunkResult)>;

    ZarrStorage(std::string root, std::string prefix, std::string separator, Index shards,
                bool index_end, bool index_crc, std::size_t chunk_bytes, HttpClient* http,
                std::atomic<std::uint64_t>& requests, std::atomic<std::uint64_t>& bytes,
                ActivityMeter* activity = nullptr)
        : root_(std::move(root)), prefix_(std::move(prefix)), separator_(std::move(separator)),
          layout_(std::move(shards), index_end, index_crc, chunk_bytes), http_(http),
          requests_(requests), bytes_(bytes), activity_(activity)
    {}

    bool is_remote_sharded() const { return http_ && !layout_.ratios.empty(); }
    bool can_batch() const { return http_ && !layout_.ratios.empty() && !sftp::isSftpUrl(root_); }
    std::size_t live_index_bytes() const noexcept { return index_tracker_->current_bytes.load(std::memory_order_relaxed); }
    std::size_t peak_index_bytes() const noexcept { return index_tracker_->peak_bytes.load(std::memory_order_relaxed); }
    std::size_t cached_index_bytes() { std::lock_guard lock(index_mutex_); return indexes_.bytes(); }

    std::pair<std::string, std::size_t> locate_chunk(const Index& coordinates) const
    {
        const auto [shard, position] = layout_.locate(coordinates);
        std::string shard_key;
        for (auto coordinate : shard) {
            if (!shard_key.empty()) shard_key += separator_;
            shard_key += std::to_string(coordinate);
        }
        return {joinLocation(root_, prefix_ + shard_key), position};
    }

    bool read(const std::string& key, std::vector<std::uint8_t>& body,
              ShardRevision* out_revision = nullptr, ReadSession* session = nullptr)
    {
        const auto [path, position] = location(key);
        if (layout_.ratios.empty()) {
            if (http_) {
                ++requests_;
                const NetworkActivity net(activity_);
                auto result = http_->get_stream(path, [&] { body.clear(); }, [&](const char* p, std::size_t n) {
                    if (n > layout_.maxPayload - body.size()) throw std::runtime_error("encoded chunk exceeds bounded payload size");
                    body.insert(body.end(), p, p + n);
                });
                bytes_ += result.bytes;
                return result.status == 200;
            }
            return local_read(path, body, std::nullopt, 0, layout_.maxPayload);
        }
        if (!http_) return LocalShard(utf8Path(path), layout_).readEntry(*position, body);
        return with_shard_entry<bool>(path, *position, session, out_revision, false,
            [&](const IndexLookup& lookup, ShardLayout::Entry entry, bool can_retry) {
                read_shard_range(path, lookup, entry.first, entry.second, body, can_retry);
                return true;
            });
    }

    // Plan and read each shard independently on the pool, delivering every slot
    // once so healthy chunks are neither blocked nor failed by sibling errors.
    void read_batch(const std::vector<std::string>& keys, ThreadPool& pool,
                    const ChunkCallback& deliver, ReadSession* session = nullptr)
    {
        if (keys.size() > max_batch_chunks)
            throw std::invalid_argument("shard batch exceeds chunk limit");
        struct ShardGroup { std::string path; std::vector<Position> positions; };
        std::map<std::string, std::vector<Position>> by_shard;
        for (std::size_t slot = 0; slot < keys.size(); ++slot) {
            try {
                auto [path, position] = location(keys[slot]);
                by_shard[std::move(path)].emplace_back(*position, slot);
            } catch (...) { deliver(slot, BatchChunkResult{false, {}, std::current_exception(), {}}); }
        }
        std::vector<ShardGroup> groups;
        groups.reserve(by_shard.size());
        for (auto& [path, positions] : by_shard) groups.push_back({std::move(path), std::move(positions)});
        std::optional<ReadSession> local_session;
        ReadSession* active = session ? session : &local_session.emplace();
        pool.parallel_for(groups.size(), [&](std::size_t s) {
            process_shard(groups[s].path, groups[s].positions, pool, deliver, active);
        });
    }

    // Checks that a shard is still the revision `session` pinned. The read must already have
    // committed a payload of this shard, so the check never moves the read to another
    // revision: an index the session looks up that is not the pinned revision fails it. The
    // session looks the index up as for any request of the read; with a weak or no ETag it
    // can fetch the index again, and a fetch sent during the check already shows the shard
    // unchanged (it compares the whole index, the ETag and Last-Modified). Otherwise the check
    // is one conditional one-byte range under that index: the first payload byte of `inner`
    // when the index stores it, otherwise the first byte of the index region. A changed or
    // vanished shard fails it (HTTP 412, 416 or a changed validator), and the reader keeps
    // the index the read used, as after any failed range of a committed read.
    void check_shard(const std::string& path, std::optional<std::size_t> inner, ReadSession& session)
    {
        std::vector<Position> positions;
        if (inner) positions.push_back({*inner, 0});
        std::uint64_t before;
        {
            std::lock_guard lock(index_mutex_);
            before = visit_epoch_;
        }
        const auto lookup = acquire_session_index(path, positions, false, &session);
        commit_revision(&session, path, make_revision(path, lookup.index), lookup.index);
        if (!lookup.index)
            throw HttpRangeChanged("shard disappeared during read: " + redact_url(path));
        if (lookup.index->epoch > before)
            return;  // fetched during the check
        std::uint64_t offset = lookup.index->start;
        if (inner)
            if (const auto entry = layout_.entry(lookup.index->bytes, *inner, lookup.index->total))
                offset = entry->first;
        std::vector<std::uint8_t> body;
        try {
            read_shard_range(path, lookup, offset, 1, body, false);
        } catch (const HttpRangeRejected& error) {
            // The offset lies inside the pinned shard: the shard no longer covers it.
            keep_failed_index(path, lookup.index);
            throw HttpRangeChanged(std::string("shard changed during read: ") + error.what());
        }
    }

    std::optional<ChannelDecodeResult> read_channels(const std::string& key, const ChunkCodec& codec,
        std::size_t decodedBytes, std::size_t channelBytes, std::span<const std::size_t> requested,
        std::span<const std::size_t> relevant, ReadSession* session = nullptr,
        ShardRevision* out_revision = nullptr)
    {
        const auto [path, position] = location(key);
        if (!http_) {
            if (position) {
                LocalShard shard(utf8Path(path), layout_);
                if (shard.index.empty()) return std::nullopt;
                const auto entry = layout_.entry(shard.index, *position, shard.total);
                if (!entry) return std::nullopt;
                return decode_channels(codec, decodedBytes, channelBytes, requested, relevant, entry->second,
                    [&](auto offset, auto length, auto dst) { shard.readRange(entry->first + offset, length, dst); });
            }
            File file = File::open_read(path);
            if (!file) return std::nullopt;
            platform::FileStat stat;
            if (platform::fstat(file.fd(), stat) != 0)
                throw std::system_error(errno, std::generic_category(), "stat " + path);
            if (stat.size < 0 || std::uint64_t(stat.size) > layout_.maxPayload)
                throw std::runtime_error("oversized channel payload: " + path);
            return decode_channels(codec, decodedBytes, channelBytes, requested, relevant, std::size_t(stat.size),
                [&](auto offset, auto length, auto dst) { pread_exact(file.fd(), dst, length, offset, path); });
        }
        if (position) {
            return with_shard_entry<std::optional<ChannelDecodeResult>>(
                path, *position, session, out_revision, std::nullopt,
                [&](const IndexLookup& lookup, ShardLayout::Entry entry, bool can_retry) {
                    return decode_channels(codec, decodedBytes, channelBytes, requested, relevant, entry.second,
                        [&](std::size_t offset, std::size_t size, std::uint8_t* dst) {
                            if (!size) return;
                            std::vector<std::uint8_t> body;
                            read_shard_range(path, lookup, entry.first + offset, size, body, can_retry);
                            std::memcpy(dst, body.data(), size);
                        });
                });
        }
        std::vector<std::uint8_t> prefix;
        const std::size_t probe = codec == Codec::Blosc ? BLOSC_MIN_HEADER_LENGTH : 1;
        ++requests_;
        const NetworkActivity net(activity_);
        auto response = http_->get_range(path, prefix, "0-" + std::to_string(probe - 1), probe);
        bytes_ += response.bytes;
        if (response.status == 404) return std::nullopt;
        const auto probed = parse_range(response.content_range);
        if (probed.first != 0 || probed.last != probe - 1 || probed.total < probe || probed.total > layout_.maxPayload)
            throw std::runtime_error("invalid channel object Content-Range");
        const std::uint64_t total = probed.total;
        const std::string etag = response.etag, modified = response.modified;
        const bool strong_etag = is_strong_etag(etag) && response.etag_names_bytes;
        return decode_channels(codec, decodedBytes, channelBytes, requested, relevant, total,
            [&](std::size_t offset, std::size_t size, std::uint8_t* dst) {
                if (offset < prefix.size()) {
                    const auto reused = std::min(size, prefix.size() - offset);
                    std::memcpy(dst, prefix.data() + offset, reused);
                    dst += reused; offset += reused; size -= reused;
                }
                if (!size) return;
                std::vector<std::uint8_t> body;
                ++requests_;
                const NetworkActivity net(activity_);
                auto r = http_->get_range(path, body, std::to_string(offset) + "-" + std::to_string(offset + size - 1), size, etag);
                bytes_ += r.bytes;
                if (r.status == 404) throw std::runtime_error("channel object disappeared during ranged read");
                validate_range(parse_range(r.content_range), offset, size, total);
                if (r.etag != etag || (!strong_etag && r.modified != modified))
                    throw std::runtime_error("channel object changed during ranged read");
                std::memcpy(dst, body.data(), size);
            });
    }

private:
    struct RefreshTicket {
        ReadSession* session = nullptr;
        std::string path;
        RefreshAction action = RefreshAction::Abort;
        RefreshTicket() = default;
        RefreshTicket(ReadSession* s, std::string p, RefreshAction a) : session(s), path(std::move(p)), action(a) {}
        RefreshTicket(const RefreshTicket&) = delete;
        RefreshTicket& operator=(const RefreshTicket&) = delete;
        RefreshTicket(RefreshTicket&& o) noexcept
            : session(std::exchange(o.session, nullptr)), path(std::move(o.path)), action(o.action) {}
        RefreshTicket& operator=(RefreshTicket&& o) noexcept
        {
            if (this != &o) { release(); session = std::exchange(o.session, nullptr); path = std::move(o.path); action = o.action; }
            return *this;
        }
        ~RefreshTicket() { release(); }
        void release()
        {
            if (!session || action != RefreshAction::ForceRefresh) return;
            auto* target = std::exchange(session, nullptr);
            {
                std::lock_guard lock(target->mutex);
                if (auto it = target->shards.find(path); it != target->shards.end()) it->second.refreshing = false;
            }
            target->refresh_cv.notify_all();
        }
    };

    template <class T, class Fn>
    T with_shard_entry(const std::string& path, std::size_t position, ReadSession* session,
                       ShardRevision* out_revision, T missing_val, Fn&& fn)
    {
        const Position requested{position, 0};
        bool force_refresh = false;
        RefreshTicket ticket;
        for (int attempt = 0; attempt <= max_shard_refreshes; ++attempt) {
            const auto lookup = acquire_session_index(path, {&requested, 1}, force_refresh, session);
            ticket.release();
            const auto rev = make_revision(path, lookup.index);
            if (!lookup.index) {
                commit_revision(session, path, rev, nullptr);
                if (out_revision) *out_revision = rev;
                return missing_val;
            }
            const auto entry = layout_.entry(lookup.index->bytes, position, lookup.index->total);
            if (!entry) {
                if (lookup.retained) throw std::logic_error("unexpected missing entry in retained shard index");
                commit_revision(session, path, rev, lookup.index);
                if (out_revision) *out_revision = rev;
                return missing_val;
            }
            const bool can_retry = lookup.retained && attempt < max_shard_refreshes &&
                                   can_retry_session(path, lookup.index, session);
            try {
                auto result = fn(lookup, *entry, can_retry);
                commit_revision(session, path, rev, lookup.index);
                if (out_revision) *out_revision = rev;
                return result;
            } catch (const RetryShardRange&) {
                ticket = consume_session_refresh(path, lookup.index, session);
                if (ticket.action == RefreshAction::Abort) {
                    keep_failed_index(path, lookup.index);
                    throw;
                }
                force_refresh = (ticket.action == RefreshAction::ForceRefresh);
            }
        }
        throw std::logic_error("shard refresh attempts exhausted");
    }

    static std::string redact_url(std::string_view url)
    {
        const auto q = url.find('?');
        std::string out(q == std::string_view::npos ? url : url.substr(0, q));
        if (const auto scheme = out.find("://"); scheme != std::string::npos) {
            const auto auth_start = scheme + 3;
            const auto slash = out.find('/', auth_start);
            const auto at = out.find('@', auth_start);
            if (at != std::string::npos && (slash == std::string::npos || at < slash))
                out.erase(auth_start, at + 1 - auth_start);
        }
        return out;
    }

    static std::uint64_t hash_index_bytes(const std::vector<std::uint8_t>& bytes)
    {
        std::uint64_t h = 14695981039346656037ULL;
        for (std::uint8_t b : bytes) { h ^= b; h *= 1099511628211ULL; }
        return h ? h : 1ULL;
    }

    static bool is_strong_etag(std::string_view tag, bool names_bytes = true)
    {
        return names_bytes && tag.size() >= 2 && tag.front() == '"' && tag.back() == '"' &&
            std::all_of(tag.begin() + 1, tag.end() - 1, [](unsigned char c) {
                return c == '!' || (c >= '#' && c <= '~') || c >= 0x80;
            });
    }

    static ShardRevision make_revision(const std::string& path, const std::shared_ptr<const IndexData>& index)
    {
        return index ? ShardRevision{true, true, path, index->etag, index->modified, index->total, index->hash, index->etag_names_bytes}
                     : ShardRevision{true, false, path, {}, {}, 0, 0, true};
    }

    static bool revisions_compatible(const ShardPin& pin, const ShardRevision& rev,
                                     const std::shared_ptr<const IndexData>& cand = nullptr)
    {
        if (pin.exists != rev.exists) return false;
        if (!pin.exists) return true;
        if (pin.total != rev.total || pin.etag != rev.etag) return false;
        if (is_strong_etag(pin.etag, pin.etag_names_bytes && rev.etag_names_bytes)) return true;
        if ((!pin.modified.empty() || !rev.modified.empty()) && pin.modified != rev.modified) return false;
        if (cand)
            if (auto pinned = pin.index.lock(); pinned && cand->bytes != pinned->bytes) return false;
        return !(pin.index_hash != 0 && rev.index_hash != 0 && pin.index_hash != rev.index_hash);
    }

    static bool revisions_compatible(const ShardPin& pin, const std::shared_ptr<const IndexData>& cand)
    {
        return revisions_compatible(pin, make_revision({}, cand), cand);
    }

    static void bind_pin(ShardPin& pin, const ShardRevision& rev, const std::shared_ptr<const IndexData>& idx,
                         bool retained, bool committed, std::size_t uses)
    {
        pin.initialized = true;
        pin.exists = rev.exists;
        pin.index = idx;
        pin.index_id = idx ? idx->id : 0;
        pin.etag = rev.etag;
        pin.etag_names_bytes = rev.etag_names_bytes;
        pin.modified = rev.modified;
        pin.total = rev.total;
        pin.index_hash = rev.index_hash;
        pin.retained = retained;
        pin.unvalidated_uses = uses;
        ++pin.reval_gen;
        if (committed) pin.committed = true;
    }

    static void refresh_pin_metadata(ShardPin& pin, const std::shared_ptr<const IndexData>& idx,
                                     bool force_bind, bool mark_fresh, std::size_t pos_count)
    {
        if (!idx) { if (mark_fresh) ++pin.reval_gen; return; }
        const bool same_obj = pin.index_id == idx->id;
        if (force_bind || pin.index.expired()) { pin.index = idx; pin.index_id = idx->id; }
        if (pin.modified.empty() && !idx->modified.empty()) pin.modified = idx->modified;
        if (pin.index_hash == 0) pin.index_hash = idx->hash;
        if (mark_fresh) {
            pin.retained = false;
            if (!same_obj) ++pin.reval_gen;
            pin.unvalidated_uses = same_obj ? (pin.unvalidated_uses + pos_count) : pos_count;
        } else if (!is_strong_etag(pin.etag, pin.etag_names_bytes)) {
            pin.unvalidated_uses += pos_count;
        }
    }

    static void wait_not_refreshing(std::unique_lock<std::mutex>& lock, ReadSession* session, const std::string& path)
    {
        session->refresh_cv.wait(lock, [&] {
            const auto it = session->shards.find(path);
            return it == session->shards.end() || !it->second.refreshing;
        });
    }

    static void commit_revision(ReadSession* session, const std::string& path, const ShardRevision& rev,
                                const std::shared_ptr<const IndexData>& index)
    {
        if (!session) return;
        std::lock_guard lock(session->mutex);
        auto& pin = session->shards[path];
        if (!pin.initialized) { bind_pin(pin, rev, index, false, true, 0); return; }
        if (!revisions_compatible(pin, rev, index)) {
            if (pin.committed || !pin.retained || pin.refreshes >= max_shard_refreshes)
                throw HttpRangeChanged("shard changed during read: " + redact_url(path));
            ++pin.refreshes;
            pin.superseded_index_id = pin.index_id;
            bind_pin(pin, rev, index, false, true, 0);
            return;
        }
        if (index && pin.index.expired()) { pin.index = index; pin.index_id = index->id; }
        if (pin.modified.empty() && !rev.modified.empty()) pin.modified = rev.modified;
        if (pin.index_hash == 0 && rev.index_hash != 0) pin.index_hash = rev.index_hash;
        pin.committed = true;
    }

    bool is_active_fresh(const std::string& path, const std::shared_ptr<const IndexData>& index)
    {
        std::lock_guard lock(index_mutex_);
        if (!index || active_fresh_.epoch == 0 || active_fresh_.path != path) return false;
        const auto current = active_fresh_.index.lock();
        const auto* cached = indexes_.peek(path);
        return current && current.get() == index.get() && cached && cached->get() == index.get();
    }

    void touch_cached_index(const std::string& path, const std::shared_ptr<const IndexData>& index)
    {
        if (!index) return;
        std::lock_guard lock(index_mutex_);
        if (const auto* cached = indexes_.peek(path); cached && cached->get() == index.get()) indexes_.get(path);
    }

    // True when a range that failed against `failed` cannot be retried because the session has committed the
    // shard. A failure against an index that the session's one refresh already replaced is not such a change:
    // consume_session_refresh reacquires the session's current index for it.
    bool is_session_committed(const std::string& path, const std::shared_ptr<const IndexData>& failed,
                              ReadSession* session) const
    {
        if (!session) return false;
        std::lock_guard lock(session->mutex);
        const auto it = session->shards.find(path);
        if (it == session->shards.end() || !it->second.committed) return false;
        return !(failed && it->second.superseded_index_id != 0 && it->second.superseded_index_id == failed->id);
    }

    bool can_retry_session(const std::string& path, const std::shared_ptr<const IndexData>& failed, ReadSession* session) const
    {
        if (!session) return true;
        std::lock_guard lock(session->mutex);
        const auto it = session->shards.find(path);
        if (it == session->shards.end()) return true;
        const auto& pin = it->second;
        return (!pin.committed && pin.retained && pin.refreshes < max_shard_refreshes) ||
               (failed && pin.superseded_index_id != 0 && pin.superseded_index_id == failed->id);
    }

    RefreshTicket consume_session_refresh(const std::string& path, const std::shared_ptr<const IndexData>& failed,
                                          ReadSession* session) const
    {
        if (!session) return RefreshTicket{nullptr, {}, RefreshAction::ForceRefresh};
        std::unique_lock lock(session->mutex);
        auto& pin = session->shards[path];
        if (!pin.committed && pin.retained && pin.refreshes < max_shard_refreshes && (!failed || pin.index_id == failed->id)) {
            ++pin.refreshes;
            pin.superseded_index_id = failed ? failed->id : pin.index_id;
            pin.refreshing = true;
            pin.initialized = false;
            pin.index.reset();
            pin.index_id = 0;
            pin.retained = false;
            pin.unvalidated_uses = 0;
            return RefreshTicket{session, path, RefreshAction::ForceRefresh};
        }
        if (failed && pin.superseded_index_id != 0 && pin.superseded_index_id == failed->id) {
            wait_not_refreshing(lock, session, path);
            if (const auto it = session->shards.find(path);
                it != session->shards.end() && it->second.initialized && it->second.index_id != failed->id)
                return RefreshTicket{nullptr, {}, RefreshAction::ReacquireUpdated};
        }
        return RefreshTicket{nullptr, {}, RefreshAction::Abort};
    }

    IndexLookup reconcile_revalidation(const std::string& path, const ShardPin& pin_copy, std::uint64_t prior_id,
                                       const IndexLookup& reval, std::size_t pos_count, ReadSession* session,
                                       std::uint64_t* out_gen = nullptr) const
    {
        std::unique_lock lock(session->mutex);
        const bool compat_prior = revisions_compatible(pin_copy, reval.index);
        if (!compat_prior) wait_not_refreshing(lock, session, path);
        auto& pin = session->shards[path];
        if (pin.initialized && revisions_compatible(pin, reval.index)) {
            auto live = pin.index.lock();
            refresh_pin_metadata(pin, reval.index, compat_prior, compat_prior || reval.index != nullptr, pos_count);
            if (!compat_prior && reval.index) pin.unvalidated_uses = pos_count;
            if (out_gen) *out_gen = pin.reval_gen;
            return IndexLookup{(!compat_prior && live) ? std::move(live) : reval.index, false};
        }
        if (!pin.committed &&
            ((pin.initialized && pin.retained && pin.refreshes < max_shard_refreshes) ||
             (!pin.initialized && pin.superseded_index_id != 0 && pin.superseded_index_id == prior_id))) {
            if (pin.initialized) { ++pin.refreshes; pin.superseded_index_id = pin.index_id; }
            bind_pin(pin, make_revision(path, reval.index), reval.index, false, false, pos_count);
            if (out_gen) *out_gen = pin.reval_gen;
            return IndexLookup{reval.index, false};
        }
        throw HttpRangeChanged("shard changed during read: " + redact_url(path));
    }

    std::optional<IndexLookup> run_or_join_reval(const std::string& path, std::span<const Position> positions,
                                                 const ShardPin& pin_copy, std::size_t pos_count, ReadSession* session,
                                                 bool need_404, bool periodic, std::uint64_t min_epoch, std::uint64_t prior_id)
    {
        std::shared_ptr<RevalFlight> my_reval, join_reval;
        {
            std::lock_guard lock(session->mutex);
            auto& pin = session->shards[path];
            if (!pin.initialized || pin.refreshing || pin.reval_gen != pin_copy.reval_gen) return std::nullopt;
            if (periodic && pin.index_id == prior_id && !pin.active_reval && pin.unvalidated_uses < max_batch_chunks) {
                if (auto live = pin.index.lock()) { pin.unvalidated_uses += pos_count; return IndexLookup{std::move(live), false}; }
            }
            if (pin.active_reval) join_reval = pin.active_reval;
            else pin.active_reval = my_reval = std::make_shared<RevalFlight>();
        }
        if (join_reval) {
            std::unique_lock wlock(join_reval->mutex);
            join_reval->cv.wait(wlock, [&] { return join_reval->done; });
            if (join_reval->error) std::rethrow_exception(join_reval->error);
            if (!need_404 && join_reval->result.index) {
                bool admitted = false;
                {
                    std::lock_guard lock(session->mutex);
                    if (auto it = session->shards.find(path);
                        it != session->shards.end() && it->second.initialized &&
                        it->second.reval_gen == join_reval->new_reval_gen &&
                        it->second.index_id == join_reval->result.index->id &&
                        (is_strong_etag(it->second.etag, it->second.etag_names_bytes) || it->second.unvalidated_uses < max_batch_chunks)) {
                        if (!is_strong_etag(it->second.etag, it->second.etag_names_bytes)) it->second.unvalidated_uses += pos_count;
                        admitted = true;
                    }
                }
                if (!admitted) return std::nullopt;
                touch_cached_index(path, join_reval->result.index);
            }
            return join_reval->result;
        }
        IndexLookup reconciled;
        std::exception_ptr err;
        std::uint64_t completed_gen = 0;
        try {
            const auto reval = shard_index(path, positions, RefreshMode::Revalidate, {}, min_epoch);
            if (need_404) {
                if (reval.index) throw HttpRangeChanged("shard changed during read: " + redact_url(path));
                reconciled = IndexLookup{nullptr, false};
            } else {
                reconciled = reconcile_revalidation(path, pin_copy, prior_id, reval, pos_count, session, &completed_gen);
            }
        } catch (...) { err = std::current_exception(); }
        {
            std::lock_guard lock(session->mutex);
            if (auto it = session->shards.find(path); it != session->shards.end() && it->second.active_reval == my_reval) {
                it->second.active_reval.reset();
                if (!err && need_404) completed_gen = ++it->second.reval_gen;
            }
        }
        {
            std::lock_guard rlock(my_reval->mutex);
            my_reval->result = reconciled;
            my_reval->error = err;
            my_reval->new_reval_gen = completed_gen;
            my_reval->done = true;
        }
        my_reval->cv.notify_all();
        if (err) std::rethrow_exception(err);
        return reconciled;
    }

    IndexLookup acquire_session_index(const std::string& path, std::span<const Position> positions,
                                      bool force_refresh, ReadSession* session)
    {
        if (!session)
            return shard_index(path, positions, force_refresh ? RefreshMode::ForceFresh : RefreshMode::Normal);
        const std::size_t pos_count = std::max<std::size_t>(1, positions.size());
        std::vector<std::size_t> extra_positions;

        if (!force_refresh) {
            for (;;) {
                ShardPin pin_copy;
                std::shared_ptr<const IndexData> pinned_index;
                {
                    std::unique_lock lock(session->mutex);
                    wait_not_refreshing(lock, session, path);
                    if (const auto it = session->shards.find(path); it != session->shards.end()) {
                        pin_copy = it->second;
                        pin_copy.active_reval.reset();
                        pinned_index = it->second.index.lock();
                    }
                    if (!pin_copy.initialized)
                        if (const auto pit = session->planned_positions.find(path); pit != session->planned_positions.end())
                            extra_positions = pit->second;
                }
                if (!pin_copy.initialized) break;
                if (!pin_copy.exists) {
                    if (auto res = run_or_join_reval(path, positions, pin_copy, pos_count, session, true, false, 0, 0))
                        return std::move(*res);
                    continue;
                }
                if (pinned_index) {
                    bool has_missing = false, has_invalid = false;
                    for (const auto& p : positions) {
                        const auto st = layout_.probe_entry(pinned_index->bytes, p.inner, pinned_index->total).state;
                        has_missing |= (st == ShardLayout::EntryState::Missing);
                        has_invalid |= (st == ShardLayout::EntryState::Invalid);
                    }
                    if (has_invalid && !pin_copy.committed && pin_copy.retained && pin_copy.refreshes < max_shard_refreshes) {
                        {
                            std::lock_guard lock(index_mutex_);
                            if (const auto* c = indexes_.peek(path); c && c->get() == pinned_index.get()) indexes_.erase(path);
                        }
                        auto ticket = consume_session_refresh(path, pinned_index, session);
                        if (ticket.action == RefreshAction::ForceRefresh) {
                            auto refreshed = acquire_session_index(path, positions, true, session);
                            ticket.release();
                            return refreshed;
                        }
                        if (ticket.action == RefreshAction::ReacquireUpdated)
                            return acquire_session_index(path, positions, false, session);
                    }
                    const bool strong = is_strong_etag(pin_copy.etag, pin_copy.etag_names_bytes);
                    if (!has_missing && strong) {
                        touch_cached_index(path, pinned_index);
                        return IndexLookup{std::move(pinned_index), !pin_copy.committed && pin_copy.retained};
                    }
                    const bool active_fresh = is_active_fresh(path, pinned_index);
                    if (active_fresh && strong) { touch_cached_index(path, pinned_index); return IndexLookup{std::move(pinned_index), false}; }
                    if (active_fresh && !has_invalid) {
                        bool reuse = false, gen_changed = false;
                        {
                            std::lock_guard lock(session->mutex);
                            if (auto it = session->shards.find(path); it != session->shards.end()) {
                                if (!it->second.initialized || it->second.refreshing || it->second.reval_gen != pin_copy.reval_gen)
                                    gen_changed = true;
                                else if (it->second.index_id == pinned_index->id && !it->second.active_reval &&
                                         it->second.unvalidated_uses < max_batch_chunks) {
                                    it->second.unvalidated_uses += pos_count;
                                    reuse = true;
                                }
                            }
                        }
                        if (gen_changed) continue;
                        if (reuse) { touch_cached_index(path, pinned_index); return IndexLookup{std::move(pinned_index), false}; }
                    }
                    if (auto res = run_or_join_reval(path, positions, pin_copy, pos_count, session,
                                                     false, active_fresh && !has_invalid, pinned_index->epoch, pinned_index->id)) {
                        if (res->index) touch_cached_index(path, res->index);
                        return std::move(*res);
                    }
                    continue;
                }
                auto lookup = shard_index(path, positions, RefreshMode::Normal);
                if (!revisions_compatible(pin_copy, lookup.index)) {
                    if (lookup.retained) {
                        if (auto res = run_or_join_reval(path, positions, pin_copy, pos_count, session,
                                                         false, false, lookup.index ? lookup.index->epoch : 0, pin_copy.index_id))
                            return std::move(*res);
                        continue;
                    }
                    return reconcile_revalidation(path, pin_copy, pin_copy.index_id, lookup, pos_count, session);
                }
                {
                    std::lock_guard lock(session->mutex);
                    auto& pin = session->shards[path];
                    if (pin.initialized && revisions_compatible(pin, lookup.index))
                        refresh_pin_metadata(pin, lookup.index, true, !lookup.retained, pos_count);
                }
                return IndexLookup{std::move(lookup.index), !pin_copy.committed && pin_copy.retained && lookup.retained};
            }
        }

        auto lookup = shard_index(path, positions, force_refresh ? RefreshMode::ForceFresh : RefreshMode::Normal, extra_positions);
        bool reconcile_foreign = false;
        ShardPin foreign_pin;
        {
            std::unique_lock lock(session->mutex);
            if (!force_refresh) wait_not_refreshing(lock, session, path);
            auto& pin = session->shards[path];
            auto current = pin.index.lock();
            if (!pin.initialized) {
                bind_pin(pin, make_revision(path, lookup.index), lookup.index, lookup.retained, false, pos_count);
            } else if (!force_refresh && (current || !pin.exists) &&
                       ((pin.superseded_index_id != 0 && lookup.index && pin.superseded_index_id == lookup.index->id) ||
                        (!pin.retained && lookup.retained))) {
                if (!is_strong_etag(pin.etag, pin.etag_names_bytes) && current) pin.unvalidated_uses += pos_count;
                return IndexLookup{std::move(current), false};
            } else if (!revisions_compatible(pin, lookup.index)) {
                if (!force_refresh && !pin.retained && lookup.retained && pin.exists && !current) {
                    foreign_pin = pin;
                    reconcile_foreign = true;
                } else {
                    if (pin.committed || !pin.retained || pin.refreshes >= max_shard_refreshes)
                        throw HttpRangeChanged("shard changed during read: " + redact_url(path));
                    ++pin.refreshes;
                    pin.superseded_index_id = pin.index_id;
                    bind_pin(pin, make_revision(path, lookup.index), lookup.index, lookup.retained, false, pos_count);
                }
            } else {
                refresh_pin_metadata(pin, lookup.index, !current, !lookup.retained, pos_count);
            }
        }
        if (reconcile_foreign) {
            lookup = shard_index(path, positions, RefreshMode::Revalidate, {}, lookup.index ? lookup.index->epoch : 0);
            if (!revisions_compatible(foreign_pin, lookup.index))
                throw HttpRangeChanged("shard changed during read: " + redact_url(path));
            std::lock_guard lock(session->mutex);
            auto& pin = session->shards[path];
            if (pin.initialized && revisions_compatible(pin, lookup.index))
                refresh_pin_metadata(pin, lookup.index, false, true, pos_count);
            return IndexLookup{std::move(lookup.index), false};
        }
        return lookup;
    }

    void process_shard(const std::string& path, const std::vector<Position>& all_positions,
                       ThreadPool& pool, const ChunkCallback& deliver, ReadSession* session)
    {
        std::vector<Position> pending = all_positions;
        bool force_refresh = false;
        int local_refreshes = 0;
        RefreshTicket ticket;

        while (!pending.empty()) {
            IndexLookup lookup;
            try {
                lookup = acquire_session_index(path, pending, force_refresh, session);
                ticket.release();
            } catch (...) {
                ticket.release();
                auto err = std::current_exception();
                for (const auto& p : pending) deliver(p.slot, BatchChunkResult{false, {}, err, {}});
                return;
            }
            const auto rev = make_revision(path, lookup.index);
            if (!lookup.index) {
                try { commit_revision(session, path, rev, nullptr); } catch (...) {
                    auto err = std::current_exception();
                    for (const auto& p : pending) deliver(p.slot, BatchChunkResult{false, {}, err, {}});
                    return;
                }
                for (const auto& p : pending) deliver(p.slot, BatchChunkResult{false, {}, nullptr, rev});
                return;
            }

            struct Member { std::uint64_t start, stop; std::size_t inner, slot; };
            struct Range { std::uint64_t start, stop; std::vector<Member> members; };
            struct RetryItem { std::size_t inner, slot; std::exception_ptr error; };

            std::vector<Member> members;
            members.reserve(pending.size());
            for (const auto& p : pending) {
                try {
                    if (auto entry = layout_.entry(lookup.index->bytes, p.inner, lookup.index->total)) {
                        members.push_back({entry->first, entry->first + entry->second, p.inner, p.slot});
                    } else {
                        if (lookup.retained) throw std::logic_error("unexpected missing entry in retained shard index");
                        commit_revision(session, path, rev, lookup.index);
                        deliver(p.slot, BatchChunkResult{false, {}, nullptr, rev});
                    }
                } catch (...) { deliver(p.slot, BatchChunkResult{false, {}, std::current_exception(), {}}); }
            }
            if (members.empty()) return;

            std::sort(members.begin(), members.end(), [](const Member& a, const Member& b) { return a.start < b.start; });
            std::vector<Range> ranges;
            const bool strong_etag = is_strong_etag(lookup.index->etag, lookup.index->etag_names_bytes);
            for (const auto& m : members) {
                if (strong_etag && !ranges.empty()) {
                    auto& last = ranges.back();
                    const auto stop = std::max(last.stop, m.stop);
                    if (m.start <= last.stop && stop - last.start <= max_merged_bytes) {
                        last.stop = stop;
                        last.members.push_back(m);
                        continue;
                    }
                }
                ranges.push_back({m.start, m.stop, {m}});
            }

            std::mutex retry_mutex;
            std::vector<RetryItem> retry_items;
            const bool can_retry = lookup.retained && local_refreshes < max_shard_refreshes &&
                                   can_retry_session(path, lookup.index, session);

            auto deliver_committed = [&](std::size_t slot, std::vector<std::uint8_t> chunk_body) {
                try { commit_revision(session, path, rev, lookup.index); } catch (...) {
                    deliver(slot, BatchChunkResult{false, {}, std::current_exception(), {}});
                    return;
                }
                deliver(slot, BatchChunkResult{true, std::move(chunk_body), nullptr, rev});
            };
            auto handle_retry = [&](std::size_t inner, std::size_t slot, std::exception_ptr err) {
                if (is_session_committed(path, lookup.index, session)) {
                    keep_failed_index(path, lookup.index);
                    deliver(slot, BatchChunkResult{false, {}, std::move(err), {}});
                    return;
                }
                std::lock_guard lock(retry_mutex);
                retry_items.push_back({inner, slot, std::move(err)});
            };
            auto read_member = [&](const Member& m) {
                std::vector<std::uint8_t> body;
                try {
                    read_shard_range(path, lookup, m.start, m.stop - m.start, body, can_retry);
                    deliver_committed(m.slot, std::move(body));
                } catch (const RetryShardRange&) { handle_retry(m.inner, m.slot, std::current_exception()); }
                catch (...) { deliver(m.slot, BatchChunkResult{false, {}, std::current_exception(), {}}); }
            };

            pool.parallel_for(ranges.size(), [&](std::size_t i) {
                const auto& range = ranges[i];
                if (range.members.size() == 1) { read_member(range.members.front()); return; }
                std::vector<std::uint8_t> body;
                try {
                    read_shard_range(path, lookup, range.start, range.stop - range.start, body, can_retry);
                } catch (const HttpRangeRejected&) {
                    pool.parallel_for(range.members.size(), [&](std::size_t m) { read_member(range.members[m]); });
                    return;
                } catch (const RetryShardRange&) {
                    auto err = std::current_exception();
                    for (const auto& m : range.members) handle_retry(m.inner, m.slot, err);
                    return;
                } catch (...) {
                    auto err = std::current_exception();
                    for (const auto& m : range.members) deliver(m.slot, BatchChunkResult{false, {}, err, {}});
                    return;
                }
                for (const auto& m : range.members) {
                    std::vector<std::uint8_t> slice(body.data() + (m.start - range.start), body.data() + (m.stop - range.start));
                    deliver_committed(m.slot, std::move(slice));
                }
            });

            if (retry_items.empty()) return;
            if (local_refreshes >= max_shard_refreshes ||
                (ticket = consume_session_refresh(path, lookup.index, session)).action == RefreshAction::Abort) {
                keep_failed_index(path, lookup.index);
                for (auto& item : retry_items) deliver(item.slot, BatchChunkResult{false, {}, std::move(item.error), {}});
                return;
            }
            pending.clear();
            pending.reserve(retry_items.size());
            for (const auto& item : retry_items) pending.push_back({item.inner, item.slot});
            force_refresh = (ticket.action == RefreshAction::ForceRefresh);
            ++local_refreshes;
        }
    }

    std::pair<std::string, std::optional<std::size_t>> location(const std::string& key) const
    {
        if (layout_.ratios.empty()) return {joinLocation(root_, prefix_ + key), std::nullopt};
        Index coordinates;
        std::size_t begin = 0;
        for (std::size_t axis = 0; axis < layout_.ratios.size(); ++axis) {
            const auto stop = key.find(separator_, begin);
            coordinates.push_back(std::stoll(key.substr(begin, stop - begin)));
            begin = stop == std::string::npos ? key.size() : stop + separator_.size();
        }
        auto [path, pos] = locate_chunk(coordinates);
        return {std::move(path), pos};
    }

    static ContentRange parse_range(std::string_view header)
    {
        constexpr std::string_view unit = "bytes ";
        if (header.size() < unit.size() || !std::equal(unit.begin(), unit.end(), header.begin(),
                [](char expected, unsigned char received) { return expected == std::tolower(received); }))
            throw std::runtime_error("invalid HTTP Content-Range for shard read");
        const auto* cursor = header.data() + unit.size();
        const auto* end = header.data() + header.size();
        auto number = [&](std::uint64_t& value) {
            auto [next, ec] = std::from_chars(cursor, end, value);
            cursor = next;
            return ec == std::errc{};
        };
        ContentRange range{};
        if (!number(range.first) || cursor == end || *cursor++ != '-' ||
            !number(range.last) || cursor == end || *cursor++ != '/' ||
            !number(range.total) || cursor != end || range.last < range.first || range.last >= range.total)
            throw std::runtime_error("invalid HTTP Content-Range for shard read");
        return range;
    }

    static void validate_range(const ContentRange& range, std::uint64_t offset, std::uint64_t length, std::uint64_t total)
    {
        if (range.first != offset || range.last - range.first + 1 != length || range.total != total)
            throw std::runtime_error("invalid HTTP Content-Range for shard read");
    }

    void evict_shard(const std::string& path, const std::shared_ptr<const IndexData>& failed)
    {
        if (!failed) return;
        std::lock_guard lock(index_mutex_);
        if (failed->evicted) return;
        failed->evicted = true;
        const auto* cached = indexes_.peek(path);
        if (cached && (*cached)->id != failed->id && (*cached)->epoch > failed->epoch &&
            (failed->etag.empty() || (*cached)->etag != failed->etag))
            return;
        ++visit_epoch_;
        if (pending_fetch_path_ == path) pending_fetch_path_.clear();
        if (cached && ((*cached)->id == failed->id || (!failed->etag.empty() && (*cached)->etag == failed->etag)))
            indexes_.erase(path);
        if (active_fresh_.path == path) {
            const auto current = active_fresh_.index.lock();
            if (!current || current->id == failed->id || (!failed->etag.empty() && current->etag == failed->etag))
                active_fresh_ = {};
        }
        if (auto it = active_fetches_.find(path); it != active_fetches_.end())
            for (auto& flight : it->second) flight->evicted = true;
    }

    [[noreturn]] void changed_shard(const std::string& path, const IndexLookup& lookup,
                                    bool can_retry, const HttpRangeChanged& error)
    {
        if (!can_retry) {
            keep_failed_index(path, lookup.index);
            throw error;
        }
        evict_shard(path, lookup.index);
        throw RetryShardRange(error.what());
    }

    static std::size_t index_cost(const std::string& path, const IndexData& index)
    {
        return index.bytes.capacity() + index.etag.capacity() + index.modified.capacity() + 2 * path.capacity() +
               sizeof(IndexData);
    }

    // A shard change that fails a read leaves the index that read used as the reader's current index of the
    // shard: the reader's later reads of the shard request their payloads against it and fail as well, until
    // the reader looks up another shard. Forgetting it would let a later read of this reader fetch the shard's
    // new revision next to the chunks cached from the revision the failed read used.
    void keep_failed_index(const std::string& path, const std::shared_ptr<const IndexData>& failed)
    {
        if (!failed || failed->bytes.capacity() > retained_index_bytes) return;
        std::lock_guard lock(index_mutex_);
        const auto* cached = indexes_.peek(path);
        if (cached && (*cached)->epoch > failed->epoch) return;  // a later lookup already holds a newer index
        if (!cached || cached->get() != failed.get()) {
            const auto cost = index_cost(path, *failed);
            indexes_.erase(path);
            indexes_.set_limit(std::max(retained_index_bytes, cost));
            indexes_.put(path, failed, cost);
        }
        failed->evicted = false;
        active_fresh_ = ActiveFreshVisit{path, failed, failed->epoch};
    }

    void read_shard_range(const std::string& path, const IndexLookup& lookup,
                          std::uint64_t offset, std::size_t length, std::vector<std::uint8_t>& body, bool can_retry)
    {
        const auto& etag = lookup.index->etag;
        const auto& modified = lookup.index->modified;
        const auto total = lookup.index->total;
        ++requests_;
        const NetworkActivity net(activity_);
        body.reserve(length);
        HttpResponse response;
        try {
            response = http_->get_range(path, body, std::to_string(offset) + "-" + std::to_string(offset + length - 1),
                                        length, etag);
        } catch (const HttpRangeChanged& error) { changed_shard(path, lookup, can_retry, error); }
        bytes_ += response.bytes;
        if (response.status == 404)
            changed_shard(path, lookup, can_retry, HttpRangeChanged("shard disappeared after index read"));
        const auto range = parse_range(response.content_range);
        if (range.first != offset || range.last - range.first + 1 != length)
            validate_range(range, offset, length, total);
        if (response.etag != etag || (!is_strong_etag(etag, lookup.index->etag_names_bytes && response.etag_names_bytes) && response.modified != modified))
            changed_shard(path, lookup, can_retry, HttpRangeChanged("shard changed during ranged read"));
        if (range.total != total)
            changed_shard(path, lookup, can_retry, HttpRangeChanged("shard changed during ranged read: invalid HTTP Content-Range total"));
        validate_range(range, offset, length, total);
    }

    static bool local_read(const std::string& path, std::vector<std::uint8_t>& body,
                           std::optional<std::uint64_t> offset, std::size_t length, std::size_t maximum)
    {
        int fd = platform::open_file(utf8Path(path), O_RDONLY);
        if (fd < 0) {
            if (errno == ENOENT) return false;
            throw std::system_error(errno, std::generic_category(), "open " + path);
        }
        try {
            platform::FileStat stat;
            if (platform::fstat(fd, stat) != 0) throw std::system_error(errno, std::generic_category(), "fstat " + path);
            if (!offset) length = static_cast<std::size_t>(stat.size);
            if (length > maximum || offset.value_or(0) > std::uint64_t(stat.size) ||
                length > std::uint64_t(stat.size) - offset.value_or(0))
                throw std::runtime_error("truncated or oversized Zarr object: " + path);
            body.resize(length);
            pread_exact(fd, body.data(), length, static_cast<std::int64_t>(offset.value_or(0)), path);
        } catch (...) { ::close(fd); throw; }
        ::close(fd);
        return true;
    }

    void remove_flight_locked(const std::string& path, const InFlightIndex* target)
    {
        auto it = active_fetches_.find(path);
        if (it == active_fetches_.end()) return;
        auto& list = it->second;
        list.erase(std::remove_if(list.begin(), list.end(),
            [&](const std::shared_ptr<InFlightIndex>& item) { return item.get() == target; }), list.end());
        if (list.empty()) active_fetches_.erase(it);
    }

    IndexLookup shard_index(const std::string& path, std::span<const Position> positions = {},
                            RefreshMode mode = RefreshMode::Normal,
                            std::span<const std::size_t> extra_positions = {},
                            std::uint64_t min_flight_epoch = 0)
    {
        std::shared_ptr<InFlightIndex> my_flight, join_flight;
        {
            std::lock_guard lock(index_mutex_);
            if (mode == RefreshMode::Normal && active_fresh_.epoch != 0 && active_fresh_.path == path) {
                const auto current = active_fresh_.index.lock();
                if (auto* cached = indexes_.get(path); current && cached && cached->get() == current.get())
                    return IndexLookup{current, false};
                active_fresh_ = {};
            }
            if (mode == RefreshMode::Normal) {
                if (const auto* cached = indexes_.peek(path)) {
                    const auto& index = **cached;
                    bool has_invalid = false;
                    bool all_present = can_batch() && !positions.empty() && is_strong_etag(index.etag, index.etag_names_bytes);
                    const auto check_inner = [&](std::size_t inner) {
                        const auto st = layout_.probe_entry(index.bytes, inner, index.total).state;
                        if (st == ShardLayout::EntryState::Invalid) { has_invalid = true; all_present = false; return false; }
                        if (st != ShardLayout::EntryState::Present) all_present = false;
                        return true;
                    };
                    for (const auto& p : positions) if (!check_inner(p.inner)) break;
                    if (!has_invalid) for (const auto inner : extra_positions) if (!check_inner(inner)) break;
                    if (has_invalid) {
                        indexes_.erase(path);
                    } else if (all_present) {
                        auto retained = *indexes_.get(path);
                        ++visit_epoch_;
                        active_fresh_ = {};
                        pending_fetch_path_.clear();
                        return IndexLookup{std::move(retained), true};
                    }
                }
            }
            if (mode != RefreshMode::ForceFresh) {
                // An ordinary lookup joins any live fetch of this shard: the chunk groups of
                // one read run concurrently, so their visits to different shards interleave.
                const bool latest_visit = active_fresh_.epoch == 0 && pending_fetch_path_ == path;
                if (auto it = active_fetches_.find(path); it != active_fetches_.end()) {
                    for (const auto& flight : it->second) {
                        if (!flight->evicted && (mode == RefreshMode::Normal ||
                            (latest_visit && flight->epoch == visit_epoch_ && flight->epoch > min_flight_epoch))) {
                            join_flight = flight;
                            break;
                        }
                    }
                }
            }
            if (!join_flight) {
                ++visit_epoch_;
                active_fresh_ = {};
                pending_fetch_path_ = path;
                my_flight = std::make_shared<InFlightIndex>();
                my_flight->epoch = visit_epoch_;
                active_fetches_[path].push_back(my_flight);
            }
        }
        if (join_flight) {
            std::unique_lock wait_lock(join_flight->mutex);
            join_flight->cv.wait(wait_lock, [&] { return join_flight->done; });
            if (join_flight->error) std::rethrow_exception(join_flight->error);
            return IndexLookup{join_flight->index, false};
        }

        std::shared_ptr<IndexData> fetched;
        std::exception_ptr error;
        try {
            auto index = std::make_shared<IndexData>();
            index->bytes.reserve(layout_.indexBytes);
            ++requests_;
            const NetworkActivity net(activity_);
            auto response = http_->get_range(path, index->bytes,
                layout_.indexEnd ? "-" + std::to_string(layout_.indexBytes) : "0-" + std::to_string(layout_.indexBytes - 1),
                layout_.indexBytes);
            bytes_ += response.bytes;
            if (response.status != 404) {
                const auto range = parse_range(response.content_range);
                if (range.total < layout_.indexBytes) throw std::runtime_error("invalid HTTP shard index Content-Range");
                index->start = layout_.indexEnd ? range.total - layout_.indexBytes : 0;
                index->total = range.total;
                index->epoch = my_flight->epoch;
                index->id = next_index_id_.fetch_add(1, std::memory_order_relaxed);
                index->etag = response.etag;
                index->etag_names_bytes = response.etag_names_bytes;
                index->modified = response.modified;
                validate_range(range, index->start, layout_.indexBytes, range.total);
                layout_.validate(index->bytes, index->total);
                index->hash = hash_index_bytes(index->bytes);
                index->track(index_tracker_, index->bytes.capacity());
                fetched = std::move(index);
            }
        } catch (...) { error = std::current_exception(); }

        {
            std::lock_guard lock(index_mutex_);
            const bool evicted = my_flight->evicted;
            remove_flight_locked(path, my_flight.get());
            const bool still_current = !evicted && visit_epoch_ == my_flight->epoch;
            if (still_current && pending_fetch_path_ == path) pending_fetch_path_.clear();
            if (!error && !evicted) {
                if (!fetched) {
                    if (const auto* existing = indexes_.peek(path); existing && (*existing)->epoch < my_flight->epoch)
                        indexes_.erase(path);
                } else {
                    const auto index_bytes = fetched->bytes.capacity();
                    const auto cost = index_cost(path, *fetched);
                    const auto* existing = indexes_.peek(path);
                    if (index_bytes <= retained_index_bytes && (!existing || (*existing)->epoch < my_flight->epoch)) {
                        indexes_.erase(path);
                        // Indexes and their bookkeeping share the 8 MiB budget, except that one index of
                        // at most 8 MiB is always retained alone, with its own bookkeeping.
                        indexes_.set_limit(std::max(retained_index_bytes, cost));
                        indexes_.put(path, fetched, cost);
                        if (still_current) active_fresh_ = ActiveFreshVisit{path, fetched, my_flight->epoch};
                    }
                }
            }
        }
        {
            std::lock_guard notify_lock(my_flight->mutex);
            my_flight->index = fetched;
            my_flight->error = error;
            my_flight->done = true;
        }
        my_flight->cv.notify_all();
        if (error) std::rethrow_exception(error);
        return IndexLookup{std::move(fetched), false};
    }

    std::string root_, prefix_, separator_;
    ShardLayout layout_;
    HttpClient* http_;
    std::atomic<std::uint64_t>& requests_;
    std::atomic<std::uint64_t>& bytes_;
    ActivityMeter* activity_ = nullptr;  // the owning array's; may be null
    std::mutex index_mutex_;
    std::atomic<std::uint64_t> next_index_id_{1};
    std::shared_ptr<IndexMemoryTracker> index_tracker_ = std::make_shared<IndexMemoryTracker>();
    std::uint64_t visit_epoch_ = 0;
    ActiveFreshVisit active_fresh_;
    std::string pending_fetch_path_;
    std::unordered_map<std::string, std::vector<std::shared_ptr<InFlightIndex>>> active_fetches_;
    static constexpr std::size_t retained_index_bytes = 8 << 20;
    Lru<std::shared_ptr<const IndexData>> indexes_{retained_index_bytes};
};
} // namespace vcr
