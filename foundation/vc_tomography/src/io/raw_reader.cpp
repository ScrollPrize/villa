#include "vc_tomography/raw_reader.hpp"

#include <fcntl.h>
#include <hdf5.h>

#include "io/h5.hpp"
#include "io/source.hpp"
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "vc_tomography/projection_store.hpp"
#include "io/j2k_chunk.hpp"

namespace vc_tomography {

struct RawReader::FileInfo {
    std::vector<std::int64_t> frame_offset;  // byte offset of each frame in the file (plain values)
    // Compressed frames (io/j2k_chunk.hpp): reduce-independent stored layout; reader derives chunk_rows via reduce_.
    int stored_chunk_rows = 0;               // 0: plain values
    int chunks_per_frame = 0;
    std::vector<std::int64_t> chunk_offset;  // (frame, chunk)
    std::vector<std::uint32_t> chunk_bytes;
    // A scan group of a projection store (vc_tomography/projection_store.hpp): chunks of store.chunk_rows rows of its level
    ProjectionStoreLevel store;
    std::size_t frames() const { return store.impl ? static_cast<std::size_t>(store.frames) : stored_chunk_rows ? chunk_offset.size() / static_cast<std::size_t>(chunks_per_frame) : frame_offset.size(); }

    static std::mutex& cache_mutex() {
        static std::mutex m;
        return m;
    }
    static std::unordered_map<std::string, std::shared_ptr<const FileInfo>>& cache_map() {
        static std::unordered_map<std::string, std::shared_ptr<const FileInfo>> c;
        return c;
    }
    static std::shared_ptr<const FileInfo> cache_lookup(const std::string& key) {
        if (key.empty()) return nullptr;
        std::lock_guard<std::mutex> lock(cache_mutex());
        const auto& m = cache_map();
        const auto it = m.find(key);
        return it != m.end() ? it->second : nullptr;
    }
    static void cache_store(const std::string& key, const std::shared_ptr<const FileInfo>& fi) {
        if (key.empty() || !fi || fi->store.impl) return;
        std::lock_guard<std::mutex> lock(cache_mutex());
        cache_map().emplace(key, fi);
    }
};

namespace {
// where plain frame k lies in its file; a frame its file never received (-1) is an error only when it is read
std::int64_t written(const std::vector<std::int64_t>& frame_offset, int k, const std::string& path) {
    const std::int64_t at = frame_offset[static_cast<std::size_t>(k)];
    if (at < 0) throw Error("RawReader: " + path + ": frame " + std::to_string(k) + " not written");
    return at;
}
}  // namespace

struct RawReader::Sync {
    std::atomic<std::uint64_t> bytes_read{0};
    std::mutex infos_mutex;  // RawReader::infos_
    std::mutex modes;        // RawReader::whole_, vfd_blocks
    std::map<int, std::map<std::int64_t, std::vector<std::uint8_t>>> vfd_blocks;  // pre-fetched 64 KiB metadata blocks per file

    // Rows of plain frames of remote files requested ahead (prefetch_rows): of each frame the rows of one window,
    // requested in the background while the caller works on the block before. A read of rows within the window
    // takes them from here, waiting for a request still under way. Unconsumed / in-flight entries are never evicted;
    // consumed entries are freed first when ahead_limit is reached, and prefetch stops announcing once unconsumed
    // bytes fill ahead_limit (preventing eviction thrashing and duplicate downloads).
    struct Rows {
        int row0 = 0, nrows = 0;  // as stored: within the frame
        std::vector<std::uint8_t> data;
        bool done = false, failed = false, used = false;
    };
    static constexpr std::size_t kDefaultAheadBytes = std::size_t{2} << 30;
    std::size_t ahead_limit = [] {
        if (const char* env = std::getenv("VC_TOMOGRAPHY_PREFETCH_BYTES"); env && *env) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(env, &end, 10);
            if (end != env && v > 0) return static_cast<std::size_t>(v);
        }
        return kDefaultAheadBytes;
    }();
    static std::uint64_t ahead_key(int file, int frame) { return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(file)) << 32) | static_cast<std::uint32_t>(frame); }
    bool rows_ahead = true;
    std::mutex ahead;
    std::condition_variable ahead_done;
    // (several windows of a frame can be announced: blocks of a calibration share frames at other rows)
    std::unordered_multimap<std::uint64_t, std::shared_ptr<Rows>> rows;
    std::deque<std::pair<std::uint64_t, std::shared_ptr<Rows>>> rows_order;
    // the announced window of frame `key` that holds rows [a, b), if any (under `ahead`)
    std::shared_ptr<Rows> covering(std::uint64_t key, int a, int b) const {
        const auto range = rows.equal_range(key);
        for (auto it = range.first; it != range.second; ++it)
            if (!it->second->failed && it->second->row0 <= a && b <= it->second->row0 + it->second->nrows) return it->second;
        return nullptr;
    }
    // Free consumed (used && done) or failed entries until rows_bytes + need <= ahead_limit (under `ahead`).
    void evict_used(std::size_t need) {
        if (rows_bytes + need <= ahead_limit) return;
        std::deque<std::pair<std::uint64_t, std::shared_ptr<Rows>>> kept;
        while (!rows_order.empty()) {
            auto entry = std::move(rows_order.front());
            rows_order.pop_front();
            const bool reclaimable = (entry.second->used && entry.second->done) || entry.second->failed;
            if (reclaimable && rows_bytes + need > ahead_limit) {
                const auto range = rows.equal_range(entry.first);
                for (auto it = range.first; it != range.second; ++it)
                    if (it->second == entry.second) {
                        rows_bytes -= entry.second->data.size();
                        rows.erase(it);
                        break;
                    }
            } else {
                kept.push_back(std::move(entry));
            }
        }
        rows_order = std::move(kept);
    }
    std::size_t rows_bytes = 0;
    std::list<std::future<void>> requests;
};

// Decoded chunks of compressed frames, least recently used first out
struct RawReader::Cache {
    struct Buffer {
        std::vector<std::uint16_t> u16;
        std::vector<float> f32;
        Buffer(std::size_t n, int bytes) { if (bytes == 2) u16.resize(n); else f32.resize(n); }
        void* data() { return u16.empty() ? static_cast<void*>(f32.data()) : u16.data(); }
        const void* data() const { return u16.empty() ? static_cast<const void*>(f32.data()) : u16.data(); }
        std::size_t bytes() const { return u16.size() * 2 + f32.size() * 4; }
    };
    using Tile = std::shared_ptr<const Buffer>;
    std::mutex mutex;
    std::size_t limit = 0, bytes = 0;
    std::uint64_t hits = 0, decoded = 0;
    std::list<std::uint64_t> order;  // most recent first
    std::unordered_map<std::uint64_t, std::pair<Tile, std::list<std::uint64_t>::iterator>> held;
    static std::uint64_t key(int file, int frame, int chunk) {
        return (static_cast<std::uint64_t>(file) << 40) | (static_cast<std::uint64_t>(static_cast<std::uint32_t>(frame)) << 8) | static_cast<std::uint64_t>(chunk);
    }
    Tile get(std::uint64_t k) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = held.find(k);
        if (it == held.end()) return nullptr;
        order.splice(order.begin(), order, it->second.second);
        ++hits;
        return it->second.first;
    }
    void put(std::uint64_t k, Tile tile) {
        std::lock_guard<std::mutex> lock(mutex);
        ++decoded;
        const std::size_t size = tile->bytes();
        if (!limit || size > limit || held.count(k)) return;
        order.push_front(k);
        held.emplace(k, std::make_pair(std::move(tile), order.begin()));
        bytes += size;
        while (bytes > limit) {
            const auto last = held.find(order.back());
            bytes -= last->second.first->bytes();
            held.erase(last);
            order.pop_back();
        }
    }
};

// Chunks announced and not yet in the cache, and the workers that decode them
struct RawReader::Ahead {
    struct Job {
        int file, frame, chunk;
    };
    std::mutex mutex;
    std::condition_variable work, done;
    std::deque<Job> queue;
    std::unordered_set<std::uint64_t> pending;  // queued or being decoded
    std::vector<std::thread> workers;
    bool stop = false;
};

namespace {

using H5Handle = h5::Id;

}  // namespace

bool htj2k_float_frames_supported() { return j2k::openjph_available(); }
bool jpeg2000_frames_supported() { return j2k::available(); }
std::vector<std::uint8_t> jpeg2000_chunk(const std::uint16_t* values, int rows, int cols) { return j2k::encode_chunk(values, cols, rows); }

FrameGrid FrameGrid::of(int reduce, int bin) {
    if (reduce < 0 || reduce > 3) throw Error("reduce is 0 (as stored), 1 (a half), 2 (a quarter) or 3 (an eighth)");
    if (bin < 1) throw Error("bin is 1 (none) or more: the stored pixels of a side of a bin");
    if (reduce && bin > 1) throw Error("frames are read either reduced (reduce " + std::to_string(reduce) + ") or binned (bin " + std::to_string(bin) + "), not both");
    FrameGrid g;
    if (bin > 1) g.factor = bin, g.origin = (bin - 1) / 2.0;
    else g.factor = 1 << reduce;
    return g;
}

int FrameGrid::size(int n) const { return origin != 0 ? n / factor : (n + factor - 1) / factor; }

std::string FrameGrid::text() const {
    if (factor == 1) return "as stored";
    if (origin != 0) return "bin " + std::to_string(factor) + " x " + std::to_string(factor);
    return "1/" + std::to_string(factor);
}

RawReader::RawReader(std::vector<std::string> files, std::string dataset, int rows, int cols, int reduce, std::string dtype, bool selective, std::string decoder, int bin)
    : dtype_(std::move(dtype)), sample_bytes_(dtype_ == "float32" ? 4 : 2), selective_(selective), use_openjph_(decoder == "openjph" || (decoder == "auto" && sample_bytes_ == 4)), files_(std::move(files)), dataset_(std::move(dataset)), rows_(rows), cols_(cols), stored_rows_(rows), stored_cols_(cols), reduce_(reduce),
      sync_(std::make_unique<Sync>()), cache_(std::make_unique<Cache>()) {
    if (decoder != "auto" && decoder != "openjph") throw Error("RawReader: decoder must be auto or openjph");
    if (dtype_ != "uint16" && dtype_ != "float32") throw Error("RawReader: dtype must be uint16 or float32");
    if (rows < 1 || cols < 1) throw Error("RawReader: rows and cols must be positive");
    if (reduce < 0 || reduce > 3) throw Error("RawReader: reduce must be 0 (as stored), 1 (a half), 2 (a quarter) or 3 (an eighth)");
    if (sample_bytes_ == 2 && (rows % (1 << reduce) || cols % (1 << reduce)))
        throw Error("RawReader: frames of " + std::to_string(rows) + " x " + std::to_string(cols) + " cannot be read at 1/" + std::to_string(1 << reduce) + " (not multiples of it)");
    rows_ = 1 + ((rows - 1) >> reduce), cols_ = 1 + ((cols - 1) >> reduce);
    FrameGrid::of(reduce, bin);  // (checks the two)
    bin_ = bin, binned_rows_ = rows / bin, binned_cols_ = cols / bin;
    if (bin > 1 && (binned_rows_ < 1 || binned_cols_ < 1))
        throw Error("RawReader: frames of " + std::to_string(rows) + " x " + std::to_string(cols) + " hold no whole bin of " + std::to_string(bin) + " x " + std::to_string(bin));
    infos_.resize(files_.size());
    remote_.resize(files_.size());
    whole_.assign(files_.size(), 0);
    for (std::size_t i = 0; i < files_.size(); ++i) remote_[i] = io::source::remote(files_[i]);
    h5::quiet();
}

RawReader::~RawReader() {
    set_prefetch_threads(0);
    for (std::future<void>& r : sync_->requests) r.wait();
    for (std::size_t i = 0; i < files_.size(); ++i)
        if (remote_[i]) io::source::let_go(files_[i]);
}

void RawReader::keep_whole(const std::vector<int>& files) {
    std::lock_guard<std::mutex> lock(sync_->modes);
    for (const int f : files) {
        if (f < 0 || static_cast<std::size_t>(f) >= files_.size()) throw Error("RawReader: bad file index");
        if (remote_[f]) whole_[f] = 1;
    }
}

void RawReader::release(const std::vector<int>& files) {
    for (const int f : files) {
        if (f < 0 || static_cast<std::size_t>(f) >= files_.size()) throw Error("RawReader: bad file index");
        if (!remote_[f]) continue;
        {
            std::lock_guard<std::mutex> lock(sync_->modes);
            whole_[f] = 0;
        }
        io::source::let_go(files_[f]);
    }
}

std::int64_t RawReader::stored_bytes(int file) const {
    if (file < 0 || static_cast<std::size_t>(file) >= files_.size()) throw Error("RawReader: bad file index");
    return io::source::size(files_[file]);
}

bool RawReader::is_whole(int file) {
    std::lock_guard<std::mutex> lock(sync_->modes);
    return whole_[file] != 0;
}

bool RawReader::ranged(int file) {
    if (!remote_[file] || infos_[file]->stored_chunk_rows || infos_[file]->store.impl) return false;
    std::lock_guard<std::mutex> lock(sync_->modes);
    return !whole_[file];
}

int RawReader::chunk_rows_of(const FileInfo& fi) const {
    if (fi.store.impl) return fi.store.chunk_rows;
    return fi.stored_chunk_rows ? 1 + ((fi.stored_chunk_rows - 1) >> reduce_) : 0;
}

void RawReader::validate_info(const FileInfo& fi, const std::string& path) const {
    if (fi.store.impl) return;
    if (reduce_ && !fi.stored_chunk_rows)
        throw Error("RawReader: " + path + ": a reduced resolution is read from frames stored as JPEG 2000 only; these are plain values");
    if (fi.stored_chunk_rows) {
        if (fi.stored_chunk_rows % (1 << reduce_) && (sample_bytes_ == 2 || fi.stored_chunk_rows != stored_rows_))
            throw Error("RawReader: " + path + ": chunks of " + std::to_string(fi.stored_chunk_rows) + " rows cannot be read at 1/" + std::to_string(1 << reduce_));
        if (use_openjph_ && !j2k::openjph_available())
            throw Error("RawReader: HTJ2K with OpenJPH needs a build with VC_TOMOGRAPHY_OPENJPH=ON");
        if (!use_openjph_ && !j2k::available())
            throw Error("RawReader: " + path + ": the frames are stored as JPEG 2000; build vc_tomography with OpenJPEG (libopenjp2 >= 2.5: apt install libopenjp2-7-dev, brew install openjpeg)");
    }
}

namespace {

int open_source(const std::string& path) { return io::source::remote(path) ? io::source::hold(path) : ::open(path.c_str(), O_RDONLY); }

// Recorded 64 KiB block offsets HDF5 accessed when inspecting a remote file of a given size,
// used to pre-seed subsequent files of the same size in one parallel range-read round trip.
std::mutex g_layouts_mutex;
std::map<std::int64_t, std::vector<std::int64_t>> g_layouts;

std::string file_info_key(const std::string& path, const std::string& dataset, const std::string& dtype, int stored_rows, int stored_cols) {
    return io::source::state(path) + "|" + dataset + "|" + dtype + "|" + std::to_string(stored_rows) + "x" + std::to_string(stored_cols);
}

}  // namespace

void RawReader::locate(const std::vector<int>& files) {
    std::vector<int> far;
    for (const int f : files)
        if (f >= 0 && static_cast<std::size_t>(f) < files_.size() && remote_[f]) far.push_back(f);
    if (far.empty()) return;
    prepare(far);
    for (const int f : far) info(f);
}

void RawReader::prepare(const std::vector<int>& files) {
    std::vector<int> fresh, wholes;
    for (const int f : files) {
        if (f < 0 || static_cast<std::size_t>(f) >= files_.size() || !remote_[f]) continue;
        bool has_info = false;
        {
            std::lock_guard<std::mutex> lock(sync_->infos_mutex);
            has_info = static_cast<bool>(infos_[f]);
        }
        if (!has_info && !is_projection_store_scan(files_[f])) {
            std::shared_ptr<const FileInfo> cached;
            try {
                cached = FileInfo::cache_lookup(file_info_key(files_[f], dataset_, dtype_, stored_rows_, stored_cols_));
            } catch (const std::exception&) {
            }
            if (cached) {
                validate_info(*cached, files_[f]);
                {
                    std::lock_guard<std::mutex> lock(sync_->infos_mutex);
                    if (!infos_[f]) infos_[f] = cached;
                }
                has_info = true;
            }
        }
        std::lock_guard<std::mutex> lock(sync_->modes);
        if (!has_info && !is_projection_store_scan(files_[f]) && !sync_->vfd_blocks.count(f)) fresh.push_back(f);
        if (whole_[f] && !io::source::held(files_[f])) wholes.push_back(f);
    }
    if (!fresh.empty()) {
        // Discover block layout once per unseen file size (via block-cached VFD), then pre-seed all remaining files in 1 parallel RTT.
        std::vector<std::pair<int, std::int64_t>> sizes;
        sizes.reserve(fresh.size());
        for (const int f : fresh) sizes.emplace_back(f, io::source::size(files_[f]));
        std::vector<std::pair<int, std::int64_t>> to_seed;
        for (const auto& [f, sz] : sizes) {
            bool known = false;
            {
                std::lock_guard<std::mutex> lock(g_layouts_mutex);
                known = g_layouts.count(sz) > 0;
            }
            if (!known) {
                info(f);  // populates g_layouts[sz] with the exact 64 KiB block offsets HDF5 reads
            } else {
                to_seed.emplace_back(f, sz);
            }
        }
        if (!to_seed.empty()) {
            struct PendingBlock {
                int file;
                std::int64_t offset;
                std::vector<std::uint8_t> data;
            };
            std::vector<PendingBlock> blocks;
            for (const auto& [f, sz] : to_seed) {
                std::vector<std::int64_t> offsets;
                {
                    std::lock_guard<std::mutex> lock(g_layouts_mutex);
                    const auto it = g_layouts.find(sz);
                    if (it != g_layouts.end()) offsets = it->second;
                }
                if (offsets.empty() && sz > 0) offsets.push_back(0);
                for (const std::int64_t off : offsets) {
                    if (off < 0 || off >= sz) continue;
                    const std::size_t len = static_cast<std::size_t>(std::min<std::int64_t>(h5::kVfdBlockSize, sz - off));
                    blocks.push_back({f, off, std::vector<std::uint8_t>(len)});
                }
            }
            if (!blocks.empty()) {
                std::vector<io::source::Range> ranges;
                ranges.reserve(blocks.size());
                for (auto& b : blocks) ranges.push_back({&files_[b.file], b.offset, b.data.size(), b.data.data()});
                io::source::read(ranges);
                std::lock_guard<std::mutex> lock(sync_->modes);
                for (auto& b : blocks) sync_->vfd_blocks[b.file].emplace(b.offset, std::move(b.data));
            }
        }
    }
    if (!wholes.empty()) {
        std::string error;
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min<int>(8, static_cast<int>(wholes.size())))
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(wholes.size()); ++i) {
            try {
                ::close(io::source::hold(files_[wholes[i]]));
            } catch (const std::exception& e) {
#pragma omp critical(vc_tomography_reader_error)
                if (error.empty()) error = e.what();
            }
        }
        if (!error.empty()) throw Error(error);
    }
}

// Inspect a remote HDF5 file on demand via the 64 KiB block-cached VFD: never creates temp files or downloads whole files.
std::shared_ptr<RawReader::FileInfo> RawReader::inspect_remote(int file) {
    const std::string& url = files_[file];
    const std::int64_t size = io::source::size(url);
    auto state = std::make_shared<h5::RemoteVfdState>();
    state->url = url;
    state->size = size;
    {
        std::lock_guard<std::mutex> lock(sync_->modes);
        const auto it = sync_->vfd_blocks.find(file);
        if (it != sync_->vfd_blocks.end()) {
            state->blocks = std::move(it->second);
            sync_->vfd_blocks.erase(it);
        }
    }
    std::shared_ptr<FileInfo> fi;
    {
        std::lock_guard<std::recursive_mutex> h5_lock(h5::mutex());
        try {
            const h5::Id f = h5::open_remote(state);
            fi = inspect(static_cast<std::int64_t>(f.id), url);
        } catch (const std::exception&) {
            if (!state->error.empty()) throw IoError("RawReader: " + url + ": " + state->error);
            throw;
        }
    }
    if (!state->accessed.empty()) {
        std::vector<std::int64_t> offsets(state->accessed.begin(), state->accessed.end());
        std::lock_guard<std::mutex> lock(g_layouts_mutex);
        g_layouts[size] = std::move(offsets);
    }
    return fi;
}
void RawReader::set_cache_bytes(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(cache_->mutex);
    cache_->limit = bytes;
    while (cache_->bytes > cache_->limit && !cache_->order.empty()) {
        const auto last = cache_->held.find(cache_->order.back());
        cache_->bytes -= last->second.first->bytes();
        cache_->held.erase(last);
        cache_->order.pop_back();
    }
}
void RawReader::set_fetched(int file, const std::vector<std::int64_t>& offsets, const std::vector<std::int64_t>& lengths) {
    if (file < 0 || static_cast<std::size_t>(file) >= files_.size()) throw Error("RawReader: bad file index");
    if (offsets.size() != lengths.size()) throw Error("RawReader: set_fetched needs one length per offset");
    std::vector<std::pair<std::int64_t, std::int64_t>> r;
    r.reserve(offsets.size());
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        if (offsets[i] < 0 || lengths[i] < 0) throw Error("RawReader: negative fetched range");
        if (lengths[i]) r.emplace_back(offsets[i], offsets[i] + lengths[i]);
    }
    std::sort(r.begin(), r.end());
    std::vector<std::pair<std::int64_t, std::int64_t>> merged;
    for (const auto& x : r)
        if (!merged.empty() && x.first <= merged.back().second) merged.back().second = std::max(merged.back().second, x.second);
        else merged.push_back(x);
    if (fetched_.size() != files_.size()) fetched_.resize(files_.size());
    fetched_[file] = std::move(merged);
}

void RawReader::require_fetched(int file, std::int64_t offset, std::size_t n) const {
    if (fetched_.empty() || fetched_[file].empty()) return;
    const auto& r = fetched_[file];
    const std::int64_t end = offset + static_cast<std::int64_t>(n);
    auto it = std::upper_bound(r.begin(), r.end(), std::make_pair(offset, std::numeric_limits<std::int64_t>::max()));
    if (it == r.begin() || std::prev(it)->second < end)
        throw Error("RawReader: bytes [" + std::to_string(offset) + ", " + std::to_string(end) + ") of " + files_[file] +
                    " were not fetched");
}

std::uint64_t RawReader::bytes_read() const { return sync_->bytes_read.load(std::memory_order_relaxed); }
void RawReader::cache_counts(std::uint64_t& hits, std::uint64_t& decoded) const {
    std::lock_guard<std::mutex> lock(cache_->mutex);
    hits = cache_->hits, decoded = cache_->decoded;
}

const RawReader::FileInfo& RawReader::info(int file) {
    if (file < 0 || static_cast<std::size_t>(file) >= files_.size()) throw Error("RawReader: bad file index");
    {
        std::lock_guard<std::mutex> lock(sync_->infos_mutex);
        if (infos_[file]) return *infos_[file];
    }
    const std::string& path = files_[file];
    if (is_projection_store_scan(path)) {
        auto fi = std::make_shared<FileInfo>();
        fi->store = open_projection_store(path, reduce_);
        const ProjectionStoreLevel& s = fi->store;
        if (s.dtype != dtype_) throw Error("RawReader: " + path + ": values are not " + dtype_);
        if (s.stored_rows != stored_rows_ || s.stored_cols != stored_cols_ || s.rows != rows_ || s.cols != cols_)
            throw Error("RawReader: " + path + ": unexpected frame shape");
        fi->stored_chunk_rows = s.source_chunk_rows;
        fi->chunks_per_frame = (rows_ + s.chunk_rows - 1) / s.chunk_rows;
        std::lock_guard<std::mutex> lock(sync_->infos_mutex);
        if (!infos_[file]) infos_[file] = std::move(fi);
        return *infos_[file];
    }
    std::string key;
    try {
        key = file_info_key(path, dataset_, dtype_, stored_rows_, stored_cols_);
    } catch (const std::exception&) {
    }
    std::shared_ptr<const FileInfo> fi = FileInfo::cache_lookup(key);
    if (!fi) {
        std::lock_guard<std::recursive_mutex> h5_lock(h5::mutex());
        fi = FileInfo::cache_lookup(key);
        if (!fi) {
            auto fresh = remote_[file] ? inspect_remote(file) : inspect(path, path);
            FileInfo::cache_store(key, fresh);
            fi = std::move(fresh);
        }
    }
    validate_info(*fi, path);
    std::lock_guard<std::mutex> lock(sync_->infos_mutex);
    if (!infos_[file]) infos_[file] = std::move(fi);
    return *infos_[file];
}

std::shared_ptr<RawReader::FileInfo> RawReader::inspect(const std::string& local, const std::string& path) {
    std::lock_guard<std::recursive_mutex> h5_lock(h5::mutex());
    h5::quiet();
    H5Handle f(H5Fopen(local.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    if (f.id < 0) throw IoError("RawReader: cannot open " + path);
    return inspect(f.id, path);
}

std::shared_ptr<RawReader::FileInfo> RawReader::inspect(std::int64_t file_id, const std::string& path) {
    std::lock_guard<std::recursive_mutex> h5_lock(h5::mutex());
    struct {
        hid_t id;
    } f{static_cast<hid_t>(file_id)};
    H5Handle d(H5Dopen2(f.id, dataset_.c_str(), H5P_DEFAULT), H5Dclose);
    if (d.id < 0) throw Error("RawReader: no dataset " + dataset_ + " in " + path);
    H5Handle type(H5Dget_type(d.id), H5Tclose);
    if (H5Tequal(type.id, sample_bytes_ == 2 ? H5T_STD_U16LE : H5T_IEEE_F32LE) <= 0)
        throw Error("RawReader: " + path + ": dataset is not " + dtype_ + " LE");
    H5Handle space(H5Dget_space(d.id), H5Sclose);
    hsize_t dims[3] = {0, 0, 0};
    if (H5Sget_simple_extent_ndims(space.id) != 3) throw Error("RawReader: " + path + ": dataset is not 3D");
    H5Sget_simple_extent_dims(space.id, dims, nullptr);
    if (static_cast<int>(dims[1]) != stored_rows_ || static_cast<int>(dims[2]) != stored_cols_)
        throw Error("RawReader: " + path + ": unexpected frame shape");
    H5Handle plist(H5Dget_create_plist(d.id), H5Pclose);
    auto fi = std::make_shared<FileInfo>();
    const std::int64_t frame_bytes = static_cast<std::int64_t>(stored_rows_) * stored_cols_ * sample_bytes_;
    const H5D_layout_t layout = H5Pget_layout(plist.id);
    if (layout == H5D_CONTIGUOUS) {
        fi->frame_offset.resize(dims[0], -1);
        const haddr_t base = H5Dget_offset(d.id);
        if (base == HADDR_UNDEF) throw Error("RawReader: " + path + ": contiguous dataset without storage");
        for (hsize_t k = 0; k < dims[0]; ++k) fi->frame_offset[k] = static_cast<std::int64_t>(base) + k * frame_bytes;
    } else if (layout == H5D_CHUNKED && H5Pget_nfilters(plist.id) != 0) {
        // one JPEG 2000 codestream per chunk, through the blosc2 filter; nothing else compressed is read
        unsigned flags = 0;
        std::size_t n_values = 0;
        hsize_t cdims[3];
        H5Pget_chunk(plist.id, 3, cdims);
        if (H5Pget_nfilters(plist.id) != 1 || H5Pget_filter2(plist.id, 0, &flags, &n_values, nullptr, 0, nullptr, nullptr) != static_cast<H5Z_filter_t>(j2k::kBlosc2FilterId))
            throw Error("RawReader: " + path + ": compressed data is not supported, but for JPEG 2000 chunks of the blosc2 filter (32026)");
        if (cdims[0] != 1 || cdims[1] < 1 || static_cast<int>(cdims[2]) != stored_cols_)
            throw Error("RawReader: " + path + ": compressed chunks must be whole rows of one frame");
        fi->stored_chunk_rows = static_cast<int>(cdims[1]);
        fi->chunks_per_frame = (stored_rows_ + fi->stored_chunk_rows - 1) / fi->stored_chunk_rows;
        fi->chunk_offset.resize(dims[0] * fi->chunks_per_frame);
        fi->chunk_bytes.resize(dims[0] * fi->chunks_per_frame);
#if H5_VERSION_GE(1, 14, 0)
        // every chunk in one pass over the dataset's index (asking for them one by one is a search each: 1900 a
        // file of 100 frames, and a slab of a reconstruction opens a hundred files)
        struct Walk {
            FileInfo* fi;
            hsize_t frames;
            std::int64_t unfiltered = -1;
        } walk{fi.get(), dims[0]};
        std::fill(fi->chunk_offset.begin(), fi->chunk_offset.end(), std::int64_t{-1});
        const H5D_chunk_iter_op_t each = [](const hsize_t* off, unsigned mask, haddr_t addr, hsize_t size, void* data) -> int {
            Walk& w = *static_cast<Walk*>(data);
            const hsize_t c = off[1] / static_cast<hsize_t>(w.fi->stored_chunk_rows);
            if (off[0] >= w.frames || c >= static_cast<hsize_t>(w.fi->chunks_per_frame) || addr == HADDR_UNDEF) return 0;
            if (mask != 0 && w.unfiltered < 0) w.unfiltered = static_cast<std::int64_t>(off[0]);
            w.fi->chunk_offset[off[0] * w.fi->chunks_per_frame + c] = static_cast<std::int64_t>(addr);
            w.fi->chunk_bytes[off[0] * w.fi->chunks_per_frame + c] = static_cast<std::uint32_t>(size);
            return 0;
        };
        if (H5Dchunk_iter(d.id, H5P_DEFAULT, each, &walk) < 0) throw Error("RawReader: " + path + ": the chunks cannot be listed");
        if (walk.unfiltered >= 0) throw Error("RawReader: " + path + ": a chunk of frame " + std::to_string(walk.unfiltered) + " was stored without its filter");
        for (std::size_t at = 0; at < fi->chunk_offset.size(); ++at)
            if (fi->chunk_offset[at] < 0) throw Error("RawReader: " + path + ": frame " + std::to_string(at / fi->chunks_per_frame) + " not written");
#else
        for (hsize_t k = 0; k < dims[0]; ++k)
            for (int c = 0; c < fi->chunks_per_frame; ++c) {
                hsize_t off[3] = {k, static_cast<hsize_t>(c) * fi->stored_chunk_rows, 0};
                unsigned mask = 0;
                haddr_t addr = HADDR_UNDEF;
                hsize_t size = 0;
                if (H5Dget_chunk_info_by_coord(d.id, off, &mask, &addr, &size) < 0 || addr == HADDR_UNDEF)
                    throw Error("RawReader: " + path + ": frame " + std::to_string(k) + " not written");
                if (mask != 0) throw Error("RawReader: " + path + ": a chunk of frame " + std::to_string(k) + " was stored without its filter");
                fi->chunk_offset[k * fi->chunks_per_frame + c] = static_cast<std::int64_t>(addr);
                fi->chunk_bytes[k * fi->chunks_per_frame + c] = static_cast<std::uint32_t>(size);
            }
#endif
    } else if (layout == H5D_CHUNKED) {
        hsize_t cdims[3];
        H5Pget_chunk(plist.id, 3, cdims);
        if (cdims[0] != 1 || static_cast<int>(cdims[1]) != stored_rows_ || static_cast<int>(cdims[2]) != stored_cols_)
            throw Error("RawReader: " + path + ": chunks must be one whole frame");
        fi->frame_offset.resize(dims[0], -1);
#if H5_VERSION_GE(1, 14, 0)
        struct Walk {
            FileInfo* fi;
            hsize_t frames;
            std::int64_t frame_bytes;
            bool bad_size = false;
        } walk{fi.get(), dims[0], frame_bytes};
        const H5D_chunk_iter_op_t each = [](const hsize_t* off, unsigned, haddr_t addr, hsize_t size, void* data) -> int {
            Walk& w = *static_cast<Walk*>(data);
            if (off[0] >= w.frames || off[1] != 0 || off[2] != 0 || addr == HADDR_UNDEF) return 0;
            if (static_cast<std::int64_t>(size) != w.frame_bytes) {
                w.bad_size = true;
                return 1;
            }
            w.fi->frame_offset[off[0]] = static_cast<std::int64_t>(addr);
            return 0;
        };
        const herr_t rc = H5Dchunk_iter(d.id, H5P_DEFAULT, each, &walk);
        if (walk.bad_size) throw Error("RawReader: " + path + ": bad chunk size");
        if (rc < 0) throw Error("RawReader: " + path + ": the chunks cannot be listed");
        // a frame not written (an entry stopped before its end: PHerc1482 D_TA, ESRF 2026-12-01, the last 2 slots of
        // its last file) stays at -1, and only a read of it fails (written())
#else
        for (hsize_t k = 0; k < dims[0]; ++k) {
            hsize_t off[3] = {k, 0, 0};
            unsigned mask = 0;
            haddr_t addr = HADDR_UNDEF;
            hsize_t size = 0;
            // a frame not written (an entry stopped before its end: PHerc1482 D_TA, ESRF 2026-12-01, the last 2
            // slots of its last file) stays at -1, and only a read of it fails (written())
            if (H5Dget_chunk_info_by_coord(d.id, off, &mask, &addr, &size) < 0 || addr == HADDR_UNDEF) continue;
            if (static_cast<std::int64_t>(size) != frame_bytes) throw Error("RawReader: " + path + ": bad chunk size");
            fi->frame_offset[k] = static_cast<std::int64_t>(addr);
        }
#endif
    } else {
        throw Error("RawReader: " + path + ": unsupported layout (virtual datasets must be resolved to source files)");
    }
    return fi;
}

namespace {

void pread_all(int fd, void* buf, std::size_t n, std::int64_t off, const std::string& path) {
    char* p = static_cast<char*>(buf);
    while (n > 0) {
        const ssize_t r = ::pread(fd, p, n, off);
        if (r < 0) {
            if (errno == EINTR) continue;
            throw Error("RawReader: read error in " + path + ": " + std::strerror(errno));
        }
        if (r == 0) throw Error("RawReader: unexpected end of file in " + path);
        p += r;
        n -= static_cast<std::size_t>(r);
        off += r;
    }
}

// the reading threads of the compressed paths keep one file open each
struct OpenFile {
    int fd = -1, file = -1;
    ~OpenFile() {
        if (fd >= 0) ::close(fd);
    }
    int get(int f, const std::string& path) {
        if (f == file) return fd;
        if (fd >= 0) ::close(fd);
        file = f;
        fd = open_source(path);
        if (fd < 0) {
            file = -1;
            throw IoError("RawReader: cannot open " + path);
        }
        return fd;
    }
};

// Buffered on-demand byte-range reader over a single remote compressed chunk (zero stream_dir disk writes).
struct RemoteChunkView {
    const std::string* url = nullptr;
    std::int64_t chunk_off = 0;
    std::size_t chunk_len = 0;
    std::size_t min_fetch = 4096;
    std::atomic<std::uint64_t>* bytes_read = nullptr;
    std::vector<std::pair<std::size_t, std::vector<std::uint8_t>>> spans;  // [off, off + data.size())

    void read(void* dst, std::size_t n, std::size_t offset) {
        if (offset > chunk_len || n > chunk_len - offset) throw Error("RawReader: read outside compressed chunk");
        if (n == 0) return;
        for (const auto& [s_off, s_data] : spans) {
            if (offset >= s_off && offset + n <= s_off + s_data.size()) {
                std::memcpy(dst, s_data.data() + (offset - s_off), n);
                return;
            }
        }
        const std::size_t want = std::min(chunk_len - offset, std::max(n, min_fetch));
        std::vector<std::uint8_t> buf(want);
        io::source::read({io::source::Range{url, chunk_off + static_cast<std::int64_t>(offset), want, buf.data()}});
        if (bytes_read) bytes_read->fetch_add(want, std::memory_order_relaxed);
        std::memcpy(dst, buf.data(), n);
        spans.emplace_back(offset, std::move(buf));
    }
};

}  // namespace

void RawReader::decode_chunk(int fd, int file, const FileInfo& fi, std::size_t at,
                             std::vector<std::uint8_t>& raw, void* tile,
                             const std::uint8_t* preloaded, std::size_t preloaded_bytes) {
    const int cr = chunk_rows_of(fi);
    if (fi.store.impl) {
        fi.store.read_chunk(static_cast<std::int64_t>(at / fi.chunks_per_frame), static_cast<int>(at % fi.chunks_per_frame), tile);
        sync_->bytes_read.fetch_add(static_cast<std::size_t>(cr) * cols_ * sample_bytes_, std::memory_order_relaxed);  // decoded bytes
        return;
    }
    const auto bytes = fi.chunk_bytes[at];
    const auto nbytes = static_cast<std::size_t>(fi.stored_chunk_rows) * stored_cols_ * sample_bytes_;
    RemoteChunkView remote_view;
    const bool remote_ranged = fd < 0 && remote_[file];
    if (remote_ranged && !preloaded && (!use_openjph_ || !selective_ || reduce_ == 0)) {
        raw.resize(bytes);
        io::source::read({io::source::Range{&files_[file], fi.chunk_offset[at], bytes, raw.data()}});
        sync_->bytes_read.fetch_add(bytes, std::memory_order_relaxed);
        preloaded = raw.data();
        preloaded_bytes = bytes;
    } else if (remote_ranged && !preloaded) {
        remote_view.url = &files_[file];
        remote_view.chunk_off = fi.chunk_offset[at];
        remote_view.chunk_len = bytes;
        remote_view.min_fetch = std::size_t{64} << 10;
        remote_view.bytes_read = &sync_->bytes_read;
    }
    const j2k::ReadAt read = [&](void* dst, std::size_t n, std::size_t offset) {
        if (offset > bytes || n > bytes - offset) throw Error("RawReader: read outside compressed chunk");
        if (preloaded) {
            if (offset + n > preloaded_bytes) throw Error("RawReader: read outside preloaded chunk");
            std::memcpy(dst, preloaded + offset, n);
            return;
        }
        if (remote_ranged) {
            remote_view.read(dst, n, offset);
            return;
        }
        require_fetched(file, fi.chunk_offset[at] + static_cast<std::int64_t>(offset), n);
        pread_all(fd, dst, n, fi.chunk_offset[at] + offset, files_[file]);
        sync_->bytes_read.fetch_add(n, std::memory_order_relaxed);
    };
    if (use_openjph_) {
        j2k::decode_htj2k(read, bytes, nbytes, sample_bytes_, stored_cols_, fi.stored_chunk_rows, reduce_, tile, selective_);
    } else {
        const std::uint8_t* src = preloaded;
        if (!src) {
            raw.resize(bytes);
            read(raw.data(), bytes, 0);
            src = raw.data();
        }
        j2k::decode(j2k::codestream_of_chunk(src, bytes, nbytes), cols_, cr, static_cast<std::uint16_t*>(tile), reduce_);
    }
}

void RawReader::set_prefetch_threads(int threads) {
    if (ahead_) {
        {
            std::lock_guard<std::mutex> lock(ahead_->mutex);
            ahead_->stop = true;
        }
        ahead_->work.notify_all();
        for (std::thread& t : ahead_->workers) t.join();
        ahead_->done.notify_all();
        ahead_.reset();
    }
    if (threads <= 0) return;
    ahead_ = std::make_unique<Ahead>();
    Ahead* const A = ahead_.get();
    for (int w = 0; w < threads; ++w)
        A->workers.emplace_back([this, A] {
            OpenFile of;
            std::vector<std::uint8_t> raw;
            for (;;) {
                Ahead::Job job;
                {
                    std::unique_lock<std::mutex> lock(A->mutex);
                    A->work.wait(lock, [A] { return A->stop || !A->queue.empty(); });
                    if (A->stop) return;
                    job = A->queue.front();
                    A->queue.pop_front();
                }
                const std::uint64_t key = Cache::key(job.file, job.frame, job.chunk);
                try {
                    const FileInfo& fi = *infos_[job.file];
                    const int cr = chunk_rows_of(fi);
                    const std::size_t at = static_cast<std::size_t>(job.frame) * fi.chunks_per_frame + job.chunk;
                    auto fresh = std::make_shared<Cache::Buffer>(static_cast<std::size_t>(cr) * cols_, sample_bytes_);
                    const int fd = (!remote_[job.file] || is_whole(job.file)) ? of.get(job.file, files_[job.file]) : -1;
                    decode_chunk(fd, job.file, fi, at, raw, fresh->data());
                    cache_->put(key, fresh);
                } catch (const std::exception&) {
                    // the read that needs the chunk decodes it again and reports what is wrong with it
                }
                {
                    std::lock_guard<std::mutex> lock(A->mutex);
                    A->pending.erase(key);
                }
                A->done.notify_all();
            }
        });
}

void RawReader::prefetch_rows(const int32_t* file_index, const int32_t* frame_index, const int32_t* row0_given, std::size_t n, int nrows_given) {
    // with a bin: the stored rows of the bins announced
    std::vector<int32_t> stored_row0;
    const int32_t* row0 = row0_given;
    int nrows = nrows_given;
    if (bin_ > 1) {
        stored_row0.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const int a = std::max(0, row0_given[i]), b = std::min(binned_rows_, row0_given[i] + nrows_given);
            stored_row0[i] = b > a ? row0_given[i] * bin_ : -(nrows_given * bin_);  // (nothing of the frame: outside the rows)
        }
        row0 = stored_row0.data(), nrows = nrows_given * bin_;
    }
    // plain frames of remote files read by byte ranges: the rows are requested now, in the background. A window is
    // held (found by the reads) before its request goes out; if the request never goes out, the windows are failed,
    // so that a read waiting for one reads its rows itself (and reports what is wrong) instead of waiting forever.
    auto items = std::make_shared<std::vector<std::shared_ptr<Sync::Rows>>>();
    bool sent = false;
    try {
        bool on = false;
        {
            std::lock_guard<std::mutex> lock(sync_->ahead);
            on = sync_->rows_ahead;
        }
        const bool any_remote = on && std::any_of(remote_.begin(), remote_.end(), [](std::uint8_t r) { return r != 0; });
        if (any_remote) {
            {
                std::vector<int> all;
                for (std::size_t i = 0; i < n; ++i)
                    if (file_index[i] >= 0 && static_cast<std::size_t>(file_index[i]) < files_.size() && remote_[file_index[i]]) all.push_back(file_index[i]);
                std::sort(all.begin(), all.end());
                all.erase(std::unique(all.begin(), all.end()), all.end());
                prepare(all);
            }
            const std::size_t row_bytes = static_cast<std::size_t>(cols_) * sample_bytes_;
            auto ranges = std::make_shared<std::vector<io::source::Range>>();
            for (std::size_t i = 0; i < n; ++i) {
                const int f = file_index[i];
                if (f < 0 || static_cast<std::size_t>(f) >= files_.size() || !remote_[f]) continue;
                const FileInfo& fi = info(f);
                if (!ranged(f)) continue;
                const int k = frame_index[i];
                if (k < 0 || static_cast<std::size_t>(k) >= fi.frame_offset.size() || fi.frame_offset[k] < 0) continue;
                const int a = std::max(0, row0[i]), b = std::min(rows_, row0[i] + nrows);
                if (b <= a) continue;
                const std::uint64_t key = Sync::ahead_key(f, k);
                const std::size_t need = static_cast<std::size_t>(b - a) * row_bytes;
                std::shared_ptr<Sync::Rows> item;
                {
                    std::lock_guard<std::mutex> lock(sync_->ahead);
                    if (sync_->covering(key, a, b)) continue;  // check BEFORE allocating!
                    sync_->evict_used(need);
                    if (sync_->rows_bytes + need > sync_->ahead_limit) continue;  // never evict unconsumed rows
                    item = std::make_shared<Sync::Rows>();
                    item->row0 = a, item->nrows = b - a;
                    item->data.resize(need);
                    sync_->rows.emplace(key, item);
                    sync_->rows_order.push_back({key, item});
                    sync_->rows_bytes += need;
                }
                items->push_back(item);
                ranges->push_back({&files_[f], fi.frame_offset[k] + static_cast<std::int64_t>(a) * static_cast<std::int64_t>(row_bytes), need, item->data.data()});
            }
            if (!ranges->empty()) {
                Sync* const S = sync_.get();
                std::lock_guard<std::mutex> lock(S->ahead);
                S->requests.remove_if([](std::future<void>& r) { return r.wait_for(std::chrono::seconds(0)) == std::future_status::ready; });
                S->requests.push_back(std::async(std::launch::async, [S, ranges, items] {
                    bool failed = false;
                    try {
                        io::source::read(*ranges);
                    } catch (const std::exception&) {
                        failed = true;  // the read itself asks again and reports
                    }
                    {
                        std::lock_guard<std::mutex> done(S->ahead);
                        for (auto& item : *items) item->done = !failed, item->failed = failed;
                    }
                    S->ahead_done.notify_all();
                }));
                sent = true;
            }
        }
    } catch (const std::exception&) {
        // a file that cannot be inspected: the read reports it
    }
    if (!sent && !items->empty()) {
        {
            std::lock_guard<std::mutex> lock(sync_->ahead);
            for (auto& item : *items) item->failed = true;
        }
        sync_->ahead_done.notify_all();
    }
    if (!ahead_) return;
    {
        std::lock_guard<std::mutex> lock(cache_->mutex);
        if (!cache_->limit) return;
    }
    try {
        std::vector<Ahead::Job> jobs;
        for (std::size_t i = 0; i < n; ++i) {
            const int f = file_index[i];
            const FileInfo& fi = info(f);
            const int cr = chunk_rows_of(fi);
            if (!cr) continue;  // plain frames are read, not decoded
            const int k = frame_index[i];
            if (k < 0 || static_cast<std::size_t>(k) >= fi.frames()) continue;
            const int a = std::max(0, row0[i]), b = std::min(rows_, row0[i] + nrows);
            for (int c = a / cr; b > a && c <= (b - 1) / cr; ++c) jobs.push_back({f, k, c});
        }
        std::size_t added = 0;
        for (const Ahead::Job& j : jobs) {
            const std::uint64_t key = Cache::key(j.file, j.frame, j.chunk);
            {
                std::lock_guard<std::mutex> lock(cache_->mutex);
                if (cache_->held.count(key)) continue;
            }
            std::lock_guard<std::mutex> lock(ahead_->mutex);
            if (ahead_->pending.insert(key).second) {
                ahead_->queue.push_back(j);
                ++added;
            }
        }
        if (added) ahead_->work.notify_all();
    } catch (const std::exception&) {
        // a file that cannot be inspected: the read reports it
    }
}

RawReader::Storage RawReader::storage(int file) {
    if (file >= 0 && static_cast<std::size_t>(file) < files_.size() && is_projection_store_scan(files_[file])) {
        // of the group as a whole: no level is opened, so a reader at a level the store does not hold can ask too
        const ProjectionStoreLevel s = open_projection_store(files_[file], -1);
        Storage st;
        st.codec = "projection store (Zarr)";
        st.chunk_rows = s.source_chunk_rows;
        st.reversible = false;
        st.frames = s.frames;
        st.bytes_per_frame = static_cast<double>(rows_) * cols_ * sample_bytes_;
        return st;
    }
    const FileInfo& fi = info(file);
    Storage st;
    st.frames = static_cast<std::int64_t>(fi.frames());
    st.bytes_per_frame = static_cast<double>(stored_rows_) * stored_cols_ * sample_bytes_;
    st.bit_depth = sample_bytes_ * 8;
    if (!fi.stored_chunk_rows || fi.chunk_offset.empty()) return st;
    st.compressed = true;
    st.chunk_rows = fi.stored_chunk_rows;
    double total = 0;
    for (std::uint32_t b : fi.chunk_bytes) total += b;
    st.bytes_per_frame = total / static_cast<double>(st.frames);
    const std::string& path = files_[file];
    const bool remote_ranged = remote_[file] && !is_whole(file);
    OpenFile of;
    const int fd = remote_ranged ? -1 : of.get(file, path);
    RemoteChunkView remote_view{&path, fi.chunk_offset[0], fi.chunk_bytes[0], 4096, &sync_->bytes_read, {}};
    const j2k::ReadAt read = [&](void* dst, std::size_t n, std::size_t offset) {
        if (remote_ranged) {
            remote_view.read(dst, n, offset);
            return;
        }
        require_fetched(file, fi.chunk_offset[0] + static_cast<std::int64_t>(offset), n);
        pread_all(fd, dst, n, fi.chunk_offset[0] + offset, path);
        sync_->bytes_read.fetch_add(n, std::memory_order_relaxed);
    };
    const auto h = j2k::chunk_header(read, fi.chunk_bytes[0], static_cast<std::size_t>(fi.stored_chunk_rows) * stored_cols_ * sample_bytes_, sample_bytes_);
    if (h.constant) { st.codec = "B2JPF32 (constant)"; return st; }
    const auto ji = j2k::info(read, h);
    st.reversible = ji.reversible;
    st.bit_depth = ji.bit_depth;
    st.codec = ji.high_throughput ? "JPEG 2000 (HTJ2K)" : "JPEG 2000";
    return st;
}

void RawReader::read_rows(const int32_t* files, const int32_t* frames, const int32_t* row0, std::size_t n,
                          int nrows, uint16_t* out, int threads, std::size_t stride) {
    if (sample_bytes_ != 2) throw Error("RawReader: output type does not match reader dtype");
    if (bin_ > 1) read_binned(files, frames, row0, n, nrows, out, threads, stride);
    else read_streamed(files, frames, row0, n, nrows, out, threads, stride);
}

void RawReader::read_rows(const int32_t* files, const int32_t* frames, const int32_t* row0, std::size_t n,
                          int nrows, float* out, int threads, std::size_t stride) {
    if (sample_bytes_ != 4) throw Error("RawReader: output type does not match reader dtype");
    if (bin_ > 1) read_binned(files, frames, row0, n, nrows, out, threads, stride);
    else read_streamed(files, frames, row0, n, nrows, out, threads, stride);
}

namespace {

// rows [0, nrows) of out (stride cols_out) <- the means of bin x bin of `in` (nrows bin rows of cols_in values; the
// columns beyond cols_out bin left out). uint16: rounded to the nearest count, halves up.
void bin_rows(const std::uint16_t* in, int nrows, int cols_in, int bin, std::uint16_t* out, int cols_out) {
    const std::uint32_t n = static_cast<std::uint32_t>(bin) * static_cast<std::uint32_t>(bin), half = n / 2;
    std::vector<std::uint32_t> sum(static_cast<std::size_t>(cols_out));
    for (int r = 0; r < nrows; ++r) {
        std::fill(sum.begin(), sum.end(), 0u);
        for (int y = 0; y < bin; ++y) {
            const std::uint16_t* row = in + (static_cast<std::size_t>(r) * bin + y) * static_cast<std::size_t>(cols_in);
            if (bin == 2)
                for (int c = 0; c < cols_out; ++c) sum[c] += static_cast<std::uint32_t>(row[2 * c]) + row[2 * c + 1];
            else
                for (int c = 0; c < cols_out; ++c)
                    for (int x = 0; x < bin; ++x) sum[c] += row[static_cast<std::size_t>(c) * bin + x];
        }
        std::uint16_t* o = out + static_cast<std::size_t>(r) * cols_out;
        for (int c = 0; c < cols_out; ++c) o[c] = static_cast<std::uint16_t>((sum[c] + half) / n);
    }
}

void bin_rows(const float* in, int nrows, int cols_in, int bin, float* out, int cols_out) {
    const double n = static_cast<double>(bin) * bin;
    std::vector<double> sum(static_cast<std::size_t>(cols_out));
    for (int r = 0; r < nrows; ++r) {
        std::fill(sum.begin(), sum.end(), 0.0);
        for (int y = 0; y < bin; ++y) {
            const float* row = in + (static_cast<std::size_t>(r) * bin + y) * static_cast<std::size_t>(cols_in);
            for (int c = 0; c < cols_out; ++c)
                for (int x = 0; x < bin; ++x) sum[c] += row[static_cast<std::size_t>(c) * bin + x];
        }
        float* o = out + static_cast<std::size_t>(r) * cols_out;
        for (int c = 0; c < cols_out; ++c) o[c] = static_cast<float>(sum[c] / n);
    }
}

long env_long(const char* name, long fallback, long lo, long hi) {
    if (const char* e = std::getenv(name); e && *e) {
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end && *end == '\0') return std::clamp(v, lo, hi);
    }
    return fallback;
}

// Runs stream(take) on `streams` threads (on the calling one alone for 1): each calls take() for the index of its
// next batch of [0, n_batches) and stops when it returns n_batches. The first exception stops the other streams (their
// take() returns n_batches) and is rethrown.
template <class Stream>
void in_streams(std::size_t n_batches, int streams, Stream&& stream) {
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    std::mutex error_mutex;
    const auto take = [&]() -> std::size_t {
        if (failed.load(std::memory_order_relaxed)) return n_batches;
        return std::min(next.fetch_add(1), n_batches);
    };
    const auto run = [&] {
        try {
            stream(take);
        } catch (...) {
            failed = true;
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) error = std::current_exception();
        }
    };
    if (streams <= 1) {
        run();
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(streams));
        for (int i = 0; i < streams; ++i) threads.emplace_back(run);
        for (auto& t : threads) t.join();
    }
    if (error) std::rethrow_exception(error);
}

}  // namespace

template <class T>
void RawReader::read_binned(const int32_t* file_index, const int32_t* frame_index, const int32_t* row0, std::size_t n, int nrows, T* out,
                            int n_threads, std::size_t out_stride) {
    if (nrows < 0) throw Error("RawReader: nrows must be nonnegative");
    if (nrows == 0 || n == 0) return;
    const int B = bin_, C = binned_cols_;
    if (!out_stride) out_stride = static_cast<std::size_t>(nrows) * C;
    if (out_stride < static_cast<std::size_t>(nrows) * C) throw Error("RawReader: output stride is too small");
    const int nt = n_threads > 0 ? n_threads : std::min(32, omp_get_max_threads());
    // The stored rows of every bin of the request, read by several streams at once: each takes the next batch of
    // frames (about 8 MiB of stored rows, one frame at bin 8), reads it and bins it into `out`, then takes the next.
    // One stream with a large batch waited for the slowest request of every batch with the others idle (0.2-0.5 GB/s
    // from S3); independent streams keep the connections busy. PHerc1482 8.139 um, bin 8, one chunk of 128 (44 GB):
    // 1 x 256 MiB 170-193 s, 8 x 32 MiB 118 s, 16 x 16 MiB 102 s, 32 x 8 MiB 57 s, 64 x 8 MiB 37 s (up to 2.2 GB/s),
    // all with identical output. VC_TOMOGRAPHY_BIN_STREAMS (default 64) and VC_TOMOGRAPHY_BIN_BATCH_MB (default 8)
    // set them; 1 and 256 give the former behaviour.
    const std::size_t stored_frame = static_cast<std::size_t>(nrows) * B * static_cast<std::size_t>(cols_);
    const std::size_t batch_bytes = static_cast<std::size_t>(env_long("VC_TOMOGRAPHY_BIN_BATCH_MB", 8, 1, 4096)) << 20;
    const std::size_t batch = std::max<std::size_t>(1, batch_bytes / (stored_frame * sizeof(T)));
    const std::size_t n_batches = (n + batch - 1) / batch;
    const int streams = static_cast<int>(std::min<std::size_t>(n_batches, static_cast<std::size_t>(env_long("VC_TOMOGRAPHY_BIN_STREAMS", 64, 1, 64))));
    const int nt_stream = std::max(1, nt / streams);
    in_streams(n_batches, streams, [&](const auto& take) {
        std::vector<T> stored(std::min(batch, n) * stored_frame);
        std::vector<int32_t> stored_row0(std::min(batch, n));
        for (std::size_t b; (b = take()) < n_batches;) {
            const std::size_t i0 = b * batch, m = std::min(batch, n - i0);
            for (std::size_t j = 0; j < m; ++j) stored_row0[j] = row0[i0 + j] * B;
            read_rows_impl(file_index + i0, frame_index + i0, stored_row0.data(), m, nrows * B, stored.data(), nt_stream, 0);
            for (std::size_t j = 0; j < m; ++j)
                for (int r = 0; r < nrows; ++r) {
                    T* o = out + (i0 + j) * out_stride + static_cast<std::size_t>(r) * C;
                    const int binned_row = row0[i0 + j] + r;
                    if (binned_row < 0 || binned_row >= binned_rows_) {  // (beyond the last whole bin: as beyond the frame)
                        std::fill(o, o + C, T(0));
                        continue;
                    }
                    bin_rows(stored.data() + j * stored_frame + static_cast<std::size_t>(r) * B * cols_, 1, cols_, B, o, C);
                }
        }
    });
}

// read_rows of a reader without a bin: batches of frames (about VC_TOMOGRAPHY_READ_BATCH_MB, default 8 MiB, of
// rows) read through read_rows_impl by VC_TOMOGRAPHY_READ_STREAMS (default 64) streams, as read_binned's. One call
// for all frames made its requests together but then waited for the slowest of them, and calls of a few hundred
// frames (a chunk's block of projections) kept few requests in flight; 1 stream gives the former behaviour.
void RawReader::read_streamed(const int32_t* file_index, const int32_t* frame_index, const int32_t* row0, std::size_t n,
                              int nrows, void* out, int n_threads, std::size_t out_stride) {
    if (nrows <= 0 || n == 0) return read_rows_impl(file_index, frame_index, row0, n, nrows, out, n_threads, out_stride);
    const std::size_t frame_bytes = static_cast<std::size_t>(nrows) * cols_ * sample_bytes_;
    const std::size_t batch_bytes = static_cast<std::size_t>(env_long("VC_TOMOGRAPHY_READ_BATCH_MB", 8, 1, 4096)) << 20;
    const std::size_t batch = std::max<std::size_t>(1, batch_bytes / frame_bytes);
    const std::size_t n_batches = (n + batch - 1) / batch;
    const int streams = static_cast<int>(std::min<std::size_t>(n_batches, static_cast<std::size_t>(env_long("VC_TOMOGRAPHY_READ_STREAMS", 64, 1, 64))));
    // (a call from a parallel region, one of many at once, keeps to itself)
    if (streams <= 1 || omp_in_parallel()) return read_rows_impl(file_index, frame_index, row0, n, nrows, out, n_threads, out_stride);
    const int nt = n_threads > 0 ? n_threads : std::min(32, omp_get_max_threads());
    const int nt_stream = std::max(1, nt / streams);
    const std::size_t stride = (out_stride ? out_stride : static_cast<std::size_t>(nrows) * cols_) * sample_bytes_;
    in_streams(n_batches, streams, [&](const auto& take) {
        for (std::size_t b; (b = take()) < n_batches;) {
            const std::size_t i0 = b * batch, m = std::min(batch, n - i0);
            read_rows_impl(file_index + i0, frame_index + i0, row0 + i0, m, nrows, static_cast<std::uint8_t*>(out) + i0 * stride,
                           nt_stream, out_stride);
        }
    });
}

void RawReader::read_rows_impl(const int32_t* file_index, const int32_t* frame_index, const int32_t* row0, std::size_t n,
                          int nrows, void* output, int n_threads, std::size_t out_stride) {
    if (nrows < 0) throw Error("RawReader: nrows must be nonnegative");
    if (nrows == 0 || n == 0) return;
    if (out_stride && out_stride < static_cast<std::size_t>(nrows) * cols_) throw Error("RawReader: output stride is too small");
    auto* out = static_cast<std::uint8_t*>(output);
    if (!out_stride) out_stride = static_cast<std::size_t>(nrows) * cols_;
    out_stride *= sample_bytes_;
    // group requests by file so each file is opened once
    std::map<int, std::vector<std::size_t>> by_file;
    for (std::size_t i = 0; i < n; ++i) by_file[file_index[i]].push_back(i);
    {
        std::vector<int> all;
        for (const auto& fv : by_file) all.push_back(fv.first);
        prepare(all);
    }
    std::vector<std::pair<int, const std::vector<std::size_t>*>> groups;
    for (auto& [f, v] : by_file) {
        info(f);  // inspect serially (HDF5)
        groups.push_back({f, &v});
    }
    const std::size_t row_bytes = static_cast<std::size_t>(cols_) * sample_bytes_;
    const int nt = n_threads > 0 ? n_threads : std::min(32, omp_get_max_threads());
    std::string error;
    // remote files read by byte ranges: the rows of each frame are one request, all of them made concurrently
    {
        std::vector<io::source::Range> ranges;
        std::size_t asked = 0;
        for (auto it = groups.begin(); it != groups.end();) {
            const int f = it->first;
            if (!ranged(f)) {
                ++it;
                continue;
            }
            const FileInfo& fi = *infos_[f];
            for (std::size_t i : *it->second) {
                const int k = frame_index[i];
                if (k < 0 || static_cast<std::size_t>(k) >= fi.frame_offset.size()) throw Error("RawReader: frame index out of range in " + files_[f]);
                written(fi.frame_offset, k, files_[f]);
                std::uint8_t* dst = out + i * out_stride;
                const int r0 = row0[i];
                const int a = std::max(0, r0), b = std::min(rows_, r0 + nrows);
                if (a > r0 || b < r0 + nrows) std::memset(dst, 0, static_cast<std::size_t>(nrows) * row_bytes);
                if (b > a) {
                    // rows requested ahead (prefetch_rows) are taken from there, once they have arrived
                    std::shared_ptr<Sync::Rows> ahead;
                    {
                        std::unique_lock<std::mutex> lock(sync_->ahead);
                        ahead = sync_->covering(Sync::ahead_key(f, k), a, b);
                        if (ahead) {
                            sync_->ahead_done.wait(lock, [&] { return ahead->done || ahead->failed; });
                            if (ahead->failed) ahead.reset();
                        }
                    }
                    if (ahead) {
                        std::memcpy(dst + static_cast<std::size_t>(a - r0) * row_bytes, ahead->data.data() + static_cast<std::size_t>(a - ahead->row0) * row_bytes,
                                    static_cast<std::size_t>(b - a) * row_bytes);
                        {
                            std::lock_guard<std::mutex> lock(sync_->ahead);
                            ahead->used = true;
                        }
                        continue;
                    }
                    ranges.push_back({&files_[f], fi.frame_offset[k] + static_cast<std::int64_t>(a) * static_cast<std::int64_t>(row_bytes),
                                      static_cast<std::size_t>(b - a) * row_bytes, dst + static_cast<std::size_t>(a - r0) * row_bytes});
                    asked += ranges.back().length;
                }
            }
            it = groups.erase(it);
        }
        if (!ranges.empty()) {
            io::source::read(ranges);
            sync_->bytes_read.fetch_add(asked, std::memory_order_relaxed);
        }
    }
    // compressed files: one task per chunk a request touches, decoded in parallel
    struct Task {
        std::size_t i;
        int chunk;
    };
    std::vector<Task> tasks;
    for (auto& [f, v] : by_file) {
        const FileInfo& fi = *infos_[f];
        const int cr = chunk_rows_of(fi);
        if (!cr) continue;
        for (std::size_t i : v) {
            const int k = frame_index[i];
            if (k < 0 || static_cast<std::size_t>(k) >= fi.frames()) throw Error("RawReader: frame index out of range in " + files_[f]);
            const int a = std::max(0, row0[i]), b = std::min(rows_, row0[i] + nrows);
            if (a > row0[i] || b < row0[i] + nrows) std::memset(out + i * out_stride, 0, static_cast<std::size_t>(nrows) * row_bytes);
            for (int c = a / cr; b > a && c <= (b - 1) / cr; ++c) tasks.push_back({i, c});
        }
    }
    if (!tasks.empty()) {
        // Batch-fetch remote non-whole compressed chunks in one parallel range read when full chunks are needed.
        std::unordered_map<std::uint64_t, std::vector<std::uint8_t>> preloaded_chunks;
        if (!use_openjph_ || !selective_ || reduce_ == 0) {
            std::vector<io::source::Range> chunk_ranges;
            std::size_t chunk_bytes_total = 0;
            for (const Task& tk : tasks) {
                const int f = file_index[tk.i], k = frame_index[tk.i], c = tk.chunk;
                const FileInfo& fi = *infos_[f];
                if (!remote_[f] || fi.store.impl || is_whole(f)) continue;
                const std::uint64_t key = Cache::key(f, k, c);
                if (preloaded_chunks.count(key)) continue;
                {
                    std::lock_guard<std::mutex> lock(cache_->mutex);
                    if (cache_->held.count(key)) continue;
                }
                if (ahead_) {
                    std::lock_guard<std::mutex> lock(ahead_->mutex);
                    if (ahead_->pending.count(key)) continue;
                }
                const std::size_t at = static_cast<std::size_t>(k) * fi.chunks_per_frame + c;
                auto& buf = preloaded_chunks[key];
                buf.resize(fi.chunk_bytes[at]);
                chunk_ranges.push_back({&files_[f], fi.chunk_offset[at], buf.size(), buf.data()});
                chunk_bytes_total += buf.size();
            }
            if (!chunk_ranges.empty()) {
                io::source::read(chunk_ranges);
                sync_->bytes_read.fetch_add(chunk_bytes_total, std::memory_order_relaxed);
            }
        }
#pragma omp parallel num_threads(nt)
        {
            OpenFile of;
            std::vector<std::uint8_t> raw;
#pragma omp for schedule(dynamic, 1)
            for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(tasks.size()); ++t) {
                try {
                    const std::size_t i = tasks[t].i;
                    const int f = file_index[i], c = tasks[t].chunk;
                    const FileInfo& fi = *infos_[f];
                    const int cr = chunk_rows_of(fi);
                    const std::size_t at = static_cast<std::size_t>(frame_index[i]) * fi.chunks_per_frame + c;
                    const std::uint64_t key = Cache::key(f, frame_index[i], c);
                    Cache::Tile tile = cache_->get(key);
                    if (!tile && ahead_) {  // being decoded ahead: wait for it rather than decode it twice
                        std::unique_lock<std::mutex> lock(ahead_->mutex);
                        if (ahead_->pending.count(key)) {
                            ahead_->done.wait(lock, [&] { return !ahead_->pending.count(key); });
                            lock.unlock();
                            tile = cache_->get(key);
                        }
                    }
                    if (!tile) {
                        auto fresh = std::make_shared<Cache::Buffer>(static_cast<std::size_t>(cr) * cols_, sample_bytes_);
                        const auto pre = preloaded_chunks.find(key);
                        if (pre != preloaded_chunks.end()) {
                            decode_chunk(-1, f, fi, at, raw, fresh->data(), pre->second.data(), pre->second.size());
                        } else {
                            const int fd = (!remote_[f] || fi.store.impl || is_whole(f)) ? (fi.store.impl ? -1 : of.get(f, files_[f])) : -1;
                            decode_chunk(fd, f, fi, at, raw, fresh->data());
                        }
                        tile = fresh;
                        cache_->put(key, tile);
                    }
                    const int a = std::max({0, row0[i], c * cr}), b = std::min({rows_, row0[i] + nrows, (c + 1) * cr});
                    if (b > a)
                        std::memcpy(out + i * out_stride + static_cast<std::size_t>(a - row0[i]) * row_bytes,
                                    static_cast<const std::uint8_t*>(tile->data()) + static_cast<std::size_t>(a - c * cr) * row_bytes, static_cast<std::size_t>(b - a) * row_bytes);
                } catch (const std::exception& e) {
#pragma omp critical(vc_tomography_reader_error)
                    if (error.empty()) error = e.what();
                }
            }
        }
        if (!error.empty()) throw Error(error);
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (std::ptrdiff_t g = 0; g < static_cast<std::ptrdiff_t>(groups.size()); ++g) {
        const int f = groups[g].first;
        const std::string& path = files_[f];
        if (chunk_rows_of(*infos_[f])) continue;  // done above
        try {
            const int fd = open_source(path);
            if (fd < 0) throw IoError("RawReader: cannot open " + path);
            const FileInfo& fi = *infos_[f];
            try {
                for (std::size_t i : *groups[g].second) {
                    const int k = frame_index[i];
                    if (k < 0 || static_cast<std::size_t>(k) >= fi.frame_offset.size())
                        throw Error("RawReader: frame index out of range in " + path);
                    written(fi.frame_offset, k, path);
                    std::uint8_t* dst = out + i * out_stride;
                    const int r0 = row0[i];
                    const int a = std::max(0, r0), b = std::min(rows_, r0 + nrows);
                    if (a > r0 || b < r0 + nrows) std::memset(dst, 0, static_cast<std::size_t>(nrows) * row_bytes);
                    if (b > a) {
                        pread_all(fd, dst + static_cast<std::size_t>(a - r0) * row_bytes, static_cast<std::size_t>(b - a) * row_bytes,
                                  fi.frame_offset[k] + static_cast<std::int64_t>(a) * row_bytes, path);
                        sync_->bytes_read.fetch_add(static_cast<std::size_t>(b - a) * row_bytes, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
                ::close(fd);
                throw;
            }
            ::close(fd);
        } catch (const std::exception& e) {
#pragma omp critical(vc_tomography_reader_error)
            if (error.empty()) error = e.what();
        }
    }
    if (!error.empty()) throw Error(error);
}

void RawReader::visit_frames(const int32_t* file_index, const int32_t* frame_index, std::size_t n, int nrows_given,
                             const std::function<void(std::size_t, int, int, const uint16_t*)>& visit_given, int n_threads) {
    if (sample_bytes_ != 2) throw Error("RawReader: uint16 visit_frames cannot read float32 data; use read_rows");
    if (nrows_given < 1) throw Error("RawReader: visit_frames needs nrows >= 1");
    // with a bin: the stored frames visited in pieces of whole bins of rows, each piece binned before it is handed on
    int nrows = nrows_given;
    std::function<void(std::size_t, int, int, const uint16_t*)> binning;
    if (bin_ > 1) {
        nrows = nrows_given * bin_;
        binning = [this, &visit_given](std::size_t i, int r0, int nr, const uint16_t* data) {
            const int b0 = r0 / bin_, nb = std::min(nr / bin_, binned_rows_ - b0);  // (r0: a multiple of the piece, of whole bins)
            if (nb <= 0) return;
            thread_local std::vector<uint16_t> binned;
            binned.resize(static_cast<std::size_t>(nb) * binned_cols_);
            bin_rows(data, nb, cols_, bin_, binned.data(), binned_cols_);
            visit_given(i, b0, nb, binned.data());
        };
    }
    const auto& visit = bin_ > 1 ? binning : visit_given;
    std::map<int, std::vector<std::size_t>> by_file;
    for (std::size_t i = 0; i < n; ++i) by_file[file_index[i]].push_back(i);
    {
        std::vector<int> all;
        for (const auto& fv : by_file) all.push_back(fv.first);
        prepare(all);
    }
    std::vector<std::pair<int, const std::vector<std::size_t>*>> groups, by_ranges;
    for (auto& [f, v] : by_file) {
        info(f);  // inspect serially (HDF5)
        (ranged(f) ? by_ranges : groups).push_back({f, &v});
    }
    const std::size_t row_bytes = static_cast<std::size_t>(cols_) * 2;
    const int nt = n_threads > 0 ? n_threads : std::min(32, omp_get_max_threads());
    std::string error;
    // remote files read by byte ranges: whole frames, a few at a time for each file
    if (!by_ranges.empty()) {
        const std::size_t frame_values = static_cast<std::size_t>(rows_) * cols_;
        constexpr std::size_t kTogether = 8;
#pragma omp parallel num_threads(nt)
        {
            std::vector<uint16_t> buf;
#pragma omp for schedule(dynamic, 1)
            for (std::ptrdiff_t g = 0; g < static_cast<std::ptrdiff_t>(by_ranges.size()); ++g) {
                const int f = by_ranges[g].first;
                const FileInfo& fi = *infos_[f];
                const std::vector<std::size_t>& v = *by_ranges[g].second;
                try {
                    for (std::size_t s = 0; s < v.size(); s += kTogether) {
                        const std::size_t m = std::min(kTogether, v.size() - s);
                        buf.resize(m * frame_values);
                        std::vector<io::source::Range> ranges;
                        for (std::size_t j = 0; j < m; ++j) {
                            const int k = frame_index[v[s + j]];
                            if (k < 0 || static_cast<std::size_t>(k) >= fi.frame_offset.size()) throw Error("RawReader: frame index out of range in " + files_[f]);
                            ranges.push_back({&files_[f], written(fi.frame_offset, k, files_[f]), frame_values * 2, buf.data() + j * frame_values});
                        }
                        io::source::read(ranges);
                        sync_->bytes_read.fetch_add(m * frame_values * 2, std::memory_order_relaxed);
                        for (std::size_t j = 0; j < m; ++j)
                            for (int r0 = 0; r0 < rows_; r0 += nrows)
                                visit(v[s + j], r0, std::min(nrows, rows_ - r0), buf.data() + j * frame_values + static_cast<std::size_t>(r0) * cols_);
                    }
                } catch (const std::exception& e) {
#pragma omp critical(vc_tomography_reader_error)
                    if (error.empty()) error = e.what();
                }
            }
        }
        if (!error.empty()) throw Error(error);
    }
    // compressed files: one task per frame, the whole frame decoded and handed over in pieces
    std::vector<std::size_t> packed;
    for (auto& [f, v] : by_file)
        if (chunk_rows_of(*infos_[f])) {
            for (std::size_t i : v)
                if (frame_index[i] < 0 || static_cast<std::size_t>(frame_index[i]) >= infos_[f]->frames()) throw Error("RawReader: frame index out of range in " + files_[f]);
            packed.insert(packed.end(), v.begin(), v.end());
        }
    if (!packed.empty()) {
#pragma omp parallel num_threads(nt)
        {
            OpenFile of;
            std::vector<std::uint8_t> raw;
            std::vector<uint16_t> frame;
#pragma omp for schedule(dynamic, 1)
            for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(packed.size()); ++t) {
                try {
                    const std::size_t i = packed[t];
                    const int f = file_index[i];
                    const FileInfo& fi = *infos_[f];
                    const int cr = chunk_rows_of(fi);
                    frame.resize(static_cast<std::size_t>(fi.chunks_per_frame) * cr * cols_);
                    for (int c = 0; c < fi.chunks_per_frame; ++c) {
                        const std::size_t at = static_cast<std::size_t>(frame_index[i]) * fi.chunks_per_frame + c;
                        const int fd = (!remote_[f] || fi.store.impl || is_whole(f)) ? (fi.store.impl ? -1 : of.get(f, files_[f])) : -1;
                        decode_chunk(fd, f, fi, at, raw,
                                     frame.data() + static_cast<std::size_t>(c) * cr * cols_);
                    }
                    for (int r0 = 0; r0 < rows_; r0 += nrows) visit(i, r0, std::min(nrows, rows_ - r0), frame.data() + static_cast<std::size_t>(r0) * cols_);
                } catch (const std::exception& e) {
#pragma omp critical(vc_tomography_reader_error)
                    if (error.empty()) error = e.what();
                }
            }
        }
        if (!error.empty()) throw Error(error);
    }
#pragma omp parallel num_threads(nt)
    {
        std::vector<uint16_t> buf(static_cast<std::size_t>(nrows) * cols_);
#pragma omp for schedule(dynamic, 1)
        for (std::ptrdiff_t g = 0; g < static_cast<std::ptrdiff_t>(groups.size()); ++g) {
            const int f = groups[g].first;
            const std::string& path = files_[f];
            if (chunk_rows_of(*infos_[f])) continue;  // done above
            try {
                const int fd = open_source(path);
                if (fd < 0) throw IoError("RawReader: cannot open " + path);
                const FileInfo& fi = *infos_[f];
                try {
                    for (std::size_t i : *groups[g].second) {
                        const int k = frame_index[i];
                        if (k < 0 || static_cast<std::size_t>(k) >= fi.frame_offset.size())
                            throw Error("RawReader: frame index out of range in " + path);
                        written(fi.frame_offset, k, path);
                        for (int r0 = 0; r0 < rows_; r0 += nrows) {
                            const int nr = std::min(nrows, rows_ - r0);
                            pread_all(fd, buf.data(), static_cast<std::size_t>(nr) * row_bytes,
                                      fi.frame_offset[k] + static_cast<std::int64_t>(r0) * row_bytes, path);
                            sync_->bytes_read.fetch_add(static_cast<std::size_t>(nr) * row_bytes, std::memory_order_relaxed);
                            visit(i, r0, nr, buf.data());
                        }
                    }
                } catch (...) {
                    ::close(fd);
                    throw;
                }
                ::close(fd);
            } catch (const std::exception& e) {
#pragma omp critical(vc_tomography_reader_error)
                if (error.empty()) error = e.what();
            }
        }
    }
    if (!error.empty()) throw Error(error);
}

void RawReader::read_frames(const int32_t* file_index, const int32_t* frame_index, std::size_t n, uint16_t* out,
                            int n_threads) {
    std::vector<int32_t> row0(n, 0);
    read_rows(file_index, frame_index, row0.data(), n, rows(), out, n_threads);
}

void RawReader::read_frames(const int32_t* files, const int32_t* frames, std::size_t n, float* out, int threads) {
    std::vector<int32_t> row0(n, 0);
    read_rows(files, frames, row0.data(), n, rows(), out, threads);
}

}  // namespace vc_tomography
