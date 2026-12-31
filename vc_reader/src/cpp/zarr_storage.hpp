// Zarr v3 objects and indexed shards, over the shared HTTP/local I/O path.
#pragma once
#include "chunk_io.hpp"
#include "http.hpp"
#include "lru.hpp"
#include "single_flight.hpp"
#include "shard_index.hpp"
#include "channel_decode.hpp"
#include "vc_reader/activity.hpp"
#include <array>
#include <atomic>
#include <limits>
#include <optional>

namespace vcr {

class ZarrStorage {
    struct IndexData {
        std::vector<std::uint8_t> bytes;
        std::uint64_t total = 0, start = 0;
        std::string etag;
        bool names_bytes = false;  // etag identifies this exact revision of the shard
    };
public:
    ZarrStorage(std::string root, std::string prefix, std::string separator, Index shards,
                bool index_end, bool index_crc, std::size_t chunk_bytes, HttpClient* http,
                std::atomic<std::uint64_t>& requests, std::atomic<std::uint64_t>& bytes,
                ActivityMeter* activity = nullptr)
        : root_(std::move(root)), prefix_(std::move(prefix)), separator_(std::move(separator)),
          layout_(std::move(shards), index_end, index_crc, chunk_bytes), http_(http),
          requests_(requests), bytes_(bytes), activity_(activity)
    {}

    bool read(const std::string& key, std::vector<std::uint8_t>& body)
    {
        const auto [path, position] = location(key);
        if (layout_.ratios.empty()) {
            if (http_) {
                ++requests_;
                const NetworkActivity net(activity_);
                auto result = http_->get_stream(path, [&] { body.clear(); }, [&](const char* p, std::size_t n) {
                    if (n > layout_.maxPayload-body.size()) throw std::runtime_error("encoded chunk exceeds bounded payload size");
                    body.insert(body.end(), p, p+n);
                });
                bytes_ += result.bytes;
                return result.status == 200;
            }
            return local_read(path, body, std::nullopt, 0, layout_.maxPayload);
        }
        if (!http_) return LocalShard(utf8Path(path), layout_).readEntry(*position, body);
        return with_shard_entry(path, *position, [&](const IndexData& index, const ShardLayout::Entry& entry, bool retained) {
            const auto [offset, length] = entry;
            ++requests_;
            const NetworkActivity net(activity_);
            auto response = http_->get_range(path, body, std::to_string(offset)+"-"+std::to_string(offset+length-1),
                                             length, index.etag);
            bytes_ += response.bytes;
            if (response.status == 404) throw HttpChanged("shard disappeared after index read");
            validate_range(response, offset, length, index.total);
            if (retained && response.etag != index.etag)
                throw HttpChanged("shard changed after index read");
            return true;
        }).value_or(false);
    }

    std::optional<ChannelDecodeResult> read_channels(const std::string& key, const ChunkCodec& codec,
        std::size_t decodedBytes, std::size_t channelBytes, std::span<const std::size_t> requested,
        std::span<const std::size_t> relevant)
    {
        const auto [path, position] = location(key);
        if (!http_) {
            if (position) {
                LocalShard shard(utf8Path(path), layout_);
                if (shard.index.empty()) return std::nullopt;
                const auto entry = layout_.entry(shard.index, *position, shard.total);
                if (!entry) return std::nullopt;
                return decode_channels(codec, decodedBytes, channelBytes, requested, relevant, entry->second,
                    [&](auto offset, auto length, auto dst) { shard.readRange(entry->first+offset, length, dst); });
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
        if (position)
            return with_shard_entry(path, *position, [&](const IndexData& index, const ShardLayout::Entry& entry, bool retained) {
                return remote_channels(path, codec, decodedBytes, channelBytes, requested, relevant,
                                       entry.first, entry.second, index.total, index.etag, {}, retained);
            });
        std::uint64_t length = 0, total = 0;
        std::string etag;
        std::vector<std::uint8_t> prefix;
        {
            // Discover size and revision without a HEAD request. For Blosc this
            // is also the complete codec header, reused by the range planner.
            const std::size_t probe = codec == Codec::Blosc ? BLOSC_MIN_HEADER_LENGTH : 1;
            ++requests_;
            const NetworkActivity net(activity_);
            auto response = http_->get_range(path, prefix, "0-"+std::to_string(probe-1), probe);
            bytes_ += response.bytes;
            if (response.status == 404) return std::nullopt;
            unsigned long long first = 0, last = 0, size = 0;
            if (std::sscanf(response.content_range.c_str(), "bytes %llu-%llu/%llu", &first, &last, &size) != 3 ||
                first != 0 || last != probe-1 || size < probe || size > layout_.maxPayload)
                throw std::runtime_error("invalid channel object Content-Range");
            length = total = size; etag = response.etag;
        }
        return remote_channels(path, codec, decodedBytes, channelBytes, requested, relevant, 0, length, total, etag, prefix, false);
    }

private:
    ChannelDecodeResult remote_channels(const std::string& path, const ChunkCodec& codec,
        std::size_t decodedBytes, std::size_t channelBytes, std::span<const std::size_t> requested,
        std::span<const std::size_t> relevant, std::uint64_t base, std::uint64_t length, std::uint64_t total,
        const std::string& etag, const std::vector<std::uint8_t>& prefix, bool retained)
    {
        return decode_channels(codec, decodedBytes, channelBytes, requested, relevant, length,
            [&](std::size_t offset, std::size_t size, std::uint8_t* dst) {
                if (offset < prefix.size()) {
                    const auto reused = std::min(size, prefix.size()-offset);
                    std::memcpy(dst, prefix.data()+offset, reused);
                    dst += reused; offset += reused; size -= reused;
                }
                if (!size) return;
                std::vector<std::uint8_t> body;
                ++requests_;
                const NetworkActivity net(activity_);
                auto response = http_->get_range(path, body, std::to_string(base+offset)+"-"+
                    std::to_string(base+offset+size-1), size, etag);
                bytes_ += response.bytes;
                if (response.status == 404) throw HttpChanged("channel object disappeared during ranged read");
                validate_range(response, base+offset, size, total);
                if (retained ? etag != response.etag : !etag.empty() && !response.etag.empty() && etag != response.etag)
                    throw HttpChanged("channel object changed during ranged read");
                std::memcpy(dst, body.data(), size);
            });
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
        const auto [shard, position] = layout_.locate(coordinates);
        std::string shard_key;
        for (auto coordinate : shard) {
            if (!shard_key.empty()) shard_key += separator_;
            shard_key += std::to_string(coordinate);
        }
        return {joinLocation(root_, prefix_ + shard_key), position};
    }
    static void validate_range(const HttpResponse& response, std::uint64_t offset,
                               std::uint64_t length, std::uint64_t total)
    {
        unsigned long long first = 0, last = 0, size = 0;
        if (std::sscanf(response.content_range.c_str(), "bytes %llu-%llu/%llu", &first, &last, &size) != 3 ||
            first != offset || last < first || last-first+1 != length || size != total)
            throw HttpChanged("invalid HTTP Content-Range for shard read");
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
                length > std::uint64_t(stat.size)-offset.value_or(0))
                throw std::runtime_error("truncated or oversized Zarr object: " + path);
            body.resize(length);
            pread_exact(fd, body.data(), length, static_cast<std::int64_t>(offset.value_or(0)), path);
        } catch (...) { ::close(fd); throw; }
        ::close(fd);
        return true;
    }

    // An index fetched since reads last moved to its shard is used as it is. One
    // retained from an earlier visit is used only where the server confirms it: a
    // stored chunk is requested with its ETag. A missing or invalid entry, or a
    // changed shard, reads the index again.
    struct IndexLookup {
        std::shared_ptr<const IndexData> index;
        bool current = true;
    };

    // use(index, entry, retained) for one stored chunk; nullopt when the shard or chunk is absent.
    template<class Use>
    auto with_shard_entry(const std::string& path, std::size_t position, Use&& use)
        -> std::optional<decltype(use(std::declval<const IndexData&>(), std::declval<const ShardLayout::Entry&>(), true))>
    {
        auto found = shard_index(path, true);
        if (found.index && !found.current) {
            std::optional<ShardLayout::Entry> entry;
            try { entry = layout_.entry(found.index->bytes, position, found.index->total); }
            catch (const std::runtime_error&) {}
            if (entry) {
                try { return use(*found.index, *entry, true); }
                catch (const HttpChanged&) {}
            }
            found = shard_index(path, false);
        }
        if (!found.index) return std::nullopt;
        const auto entry = layout_.entry(found.index->bytes, position, found.index->total);
        if (!entry) return std::nullopt;
        return use(*found.index, *entry, false);
    }

    IndexLookup shard_index(const std::string& path, bool allow_retained)
    {
        for (;;) {
            {
                std::lock_guard lock(index_mutex_);
                if (visited_path_ != path) {
                    visited_path_ = path;
                    visited_index_.reset();
                }
                if (visited_index_) return {visited_index_, true};
                if (allow_retained)
                    if (const auto* index = indexes_.get(path)) return {*index, false};
            }
            // One request per shard at a time, without holding the lock.
            auto claim = index_reads_.acquire(path);
            if (claim.owner()) return {claim.resolve([&] { return fetch_index(path); }), true};
            try { return {claim.resolve([&] { return fetch_index(path); }), true}; }
            catch (...) {}  // another read's failure: make this read's own request
        }
    }

    std::shared_ptr<const IndexData> fetch_index(const std::string& path)
    {
        {
            // The read that just finished may have been for this shard.
            std::lock_guard lock(index_mutex_);
            if (visited_path_ == path && visited_index_) return visited_index_;
        }
        auto index = std::make_shared<IndexData>();
        ++requests_;
        const NetworkActivity net(activity_);
        auto response = http_->get_range(path, index->bytes,
            layout_.indexEnd ? "-"+std::to_string(layout_.indexBytes) : "0-"+std::to_string(layout_.indexBytes-1), layout_.indexBytes);
        bytes_ += response.bytes;
        if (response.status == 404) {
            std::lock_guard lock(index_mutex_);
            indexes_.erase(path);
            return nullptr;
        }
        unsigned long long first = 0, last = 0, total = 0;
        if (std::sscanf(response.content_range.c_str(), "bytes %llu-%llu/%llu", &first, &last, &total) != 3 || total < layout_.indexBytes)
            throw std::runtime_error("invalid HTTP shard index Content-Range");
        index->start = layout_.indexEnd ? total-layout_.indexBytes : 0;
        index->total = total;
        index->etag = response.etag;
        index->names_bytes = response.etag_names_bytes && !response.etag.empty() && response.etag.rfind("W/", 0) != 0;
        validate_range(response, index->start, layout_.indexBytes, total);
        layout_.validate(index->bytes, index->total);
        if (layout_.indexBytes <= kRetainedIndexBytes) {
            std::lock_guard lock(index_mutex_);
            if (index->names_bytes) indexes_.put(path, index, layout_.indexBytes);
            visited_path_ = path;
            visited_index_ = index;
        }
        return index;
    }

    std::string root_, prefix_, separator_;
    ShardLayout layout_;
    HttpClient* http_;
    std::atomic<std::uint64_t>& requests_;
    std::atomic<std::uint64_t>& bytes_;
    ActivityMeter* activity_ = nullptr;  // the owning array's; may be null
    std::mutex index_mutex_;
    static constexpr std::size_t kRetainedIndexBytes = 8u << 20;
    std::string visited_path_;
    std::shared_ptr<const IndexData> visited_index_;
    Lru<std::shared_ptr<const IndexData>> indexes_{kRetainedIndexBytes};
    SingleFlight<std::shared_ptr<const IndexData>> index_reads_{1};
};
} // namespace vcr
