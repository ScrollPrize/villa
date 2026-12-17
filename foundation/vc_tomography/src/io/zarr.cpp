// OmeZarrWriter (vc_tomography/zarr.hpp): the streaming assembly of level 0 from the blocks of slices is ours; the
// arrays, their chunk codecs, the pyramid levels and the OME metadata are vc_reader's (vcr::zarr::Writer,
// createPyramidLevels / writePyramidLevel, omeMultiscales).
#include "vc_tomography/zarr.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <optional>
#include <map>
#include <mutex>
#include <unordered_map>

#include "vc_reader/array.hpp"
#include "vc_reader/native/thread_pool.hpp"
#include "vc_reader/zarr_write.hpp"
#include "io/text_file.hpp"

namespace vc_tomography {

namespace fs = std::filesystem;
namespace vz = vcr::zarr;

struct OmeZarrWriter::Impl {
    std::string path;
    OmeZarrOptions opt;
    ZarrIndex shape, chunks, grid;           // level 0's; grid: chunks along each axis
    std::vector<ZarrIndex> level_shapes;
    std::vector<vz::Writer> arrays;          // per level
    vz::PyramidOptions pyramid;
    std::size_t item = 1, chunk_bytes = 0;
    std::unique_ptr<vcr::ThreadPool> pool;
    std::atomic<std::int64_t> written{0}, skipped{0};

    std::mutex m;   // the producer's side: block / write / close
    bool closed = false;
    // a z-chunk of level 0 being filled: only the chunks its blocks touch are held
    struct Slab {
        std::vector<char> filled;
        std::int64_t left = 0;
        std::unordered_map<std::int64_t, std::uint8_t*> chunks;   // iy * grid x + ix -> chunk_bytes, 0 where nothing landed
    };
    std::map<std::int64_t, Slab> open;
    std::vector<char> stored;   // per z-chunk: its slices are all in and its chunks went to the workers
    bool in_parts = false;      // OmeZarrOptions::part given
    std::string attrs_text;     // the group's attributes (a part's record holds them)
    std::future<void> storing;  // the slab whose chunks are being stored
    // chunk buffers, used in turn (all 0 when free)
    std::mutex bm;
    std::vector<std::uint8_t*> free_buffers;
    // sharded level 0: the shards being built, by (shard z, y, x), and per shard row the z-chunks still to come
    ZarrIndex ratio{1, 1, 1};   // chunks per shard (1: unsharded)
    bool sharded = false;
    std::map<ZarrIndex, vz::ShardBuilder> builders;
    std::vector<std::int64_t> row_left;   // per shard row: z-chunks not stored yet
    std::vector<char> row_done;           // per shard row: committed

    // every shard of shard row sz is complete: published (one with no chunk is not stored)
    void commit_row(std::int64_t sz) {
        if (row_done[static_cast<std::size_t>(sz)]) return;
        row_done[static_cast<std::size_t>(sz)] = 1;
        const std::int64_t sy_n = (grid[1] + ratio[1] - 1) / ratio[1], sx_n = (grid[2] + ratio[2] - 1) / ratio[2];
        for (std::int64_t sy = 0; sy < sy_n; ++sy)
            for (std::int64_t sx = 0; sx < sx_n; ++sx) {
                auto it = builders.find(ZarrIndex{sz, sy, sx});
                if (it != builders.end()) {
                    it->second.commit();
                    builders.erase(it);
                } else {
                    arrays[0].buildShard({sz, sy, sx}).commit();   // (removes one a former run left)
                }
            }
    }

    ~Impl() {
        if (storing.valid()) storing.wait();   // (its tasks hold buffers)
        for (auto& [iz, s] : open)
            for (auto& [k, b] : s.chunks) delete[] b;
        for (auto* b : free_buffers) delete[] b;
    }
    std::uint8_t* take() {
        {
            std::lock_guard<std::mutex> lock(bm);
            if (!free_buffers.empty()) {
                auto* b = free_buffers.back();
                free_buffers.pop_back();
                return b;
            }
        }
        return new std::uint8_t[chunk_bytes]();
    }
    void give(std::uint8_t* b, bool dirty) {
        if (dirty) std::memset(b, 0, chunk_bytes);
        std::lock_guard<std::mutex> lock(bm);
        free_buffers.push_back(b);
    }

    Slab& slab(std::int64_t iz) {
        auto it = open.find(iz);
        if (it == open.end()) {
            if (stored[static_cast<std::size_t>(iz)]) throw Error("OmeZarrWriter: slices of z-chunk " + std::to_string(iz) + " written twice");
            it = open.emplace(iz, Slab{}).first;
            const std::int64_t nz = std::min(chunks[0], shape[0] - iz * chunks[0]);
            it->second.filled.assign(static_cast<std::size_t>(nz), 0);
            it->second.left = nz;
        }
        return it->second;
    }
    void finish_storing() {
        if (storing.valid()) storing.get();   // (rethrows a worker's error)
    }
    // every slice of z-chunk iz is in (or the writer closes): its chunks go to the workers, while the next slab fills
    // (no more memory than two slabs' chunks)
    void store(std::int64_t iz) {
        finish_storing();
        Slab s = std::move(open.at(iz));
        open.erase(iz);
        stored[static_cast<std::size_t>(iz)] = 1;
        if (!opt.skip_empty)   // every chunk is stored, the ones nothing landed in as zeros
            for (std::int64_t k = 0; k < grid[1] * grid[2]; ++k)
                if (!s.chunks.count(k)) s.chunks[k] = take();
        skipped.fetch_add(grid[1] * grid[2] - static_cast<std::int64_t>(s.chunks.size()), std::memory_order_relaxed);
        auto list = std::make_shared<std::vector<std::pair<std::int64_t, std::uint8_t*>>>(s.chunks.begin(), s.chunks.end());
        if (sharded) {
            storing = std::async(std::launch::async, [this, iz, list] { store_sharded(iz, *list); });
            return;
        }
        storing = std::async(std::launch::async, [this, iz, list] {
            std::exception_ptr error;
            std::mutex em;
            pool->parallel_for(list->size(), [&](std::size_t i) {
                const auto [k, b] = (*list)[i];
                bool kept = true;
                try {
                    const vcr::Index c{iz, k / grid[2], k % grid[2]};
                    if (opt.skip_empty) kept = arrays[0].writeChunkSkipEmpty(c, b, chunk_bytes);
                    else arrays[0].writeChunk(c, b, chunk_bytes);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(em);
                    if (!error) error = std::current_exception();
                }
                (kept ? written : skipped).fetch_add(1, std::memory_order_relaxed);
                give(b, kept);
            });
            if (error) std::rethrow_exception(error);
        });
    }
    // the chunks of z-chunk iz into their shards: encoded on the workers, put in C order (so a shard whose z-chunks
    // come in order is its spool file, published without a copy); a shard row whose z-chunks are all in is published
    void store_sharded(std::int64_t iz, std::vector<std::pair<std::int64_t, std::uint8_t*>>& list) {
        std::sort(list.begin(), list.end());
        std::vector<std::optional<std::vector<std::uint8_t>>> payloads(list.size());
        std::exception_ptr error;
        std::mutex em;
        pool->parallel_for(list.size(), [&](std::size_t i) {
            try {
                payloads[i] = arrays[0].encodeChunk(list[i].second, chunk_bytes);
            } catch (...) {
                std::lock_guard<std::mutex> lock(em);
                if (!error) error = std::current_exception();
            }
            give(list[i].second, true);
        });
        if (error) std::rethrow_exception(error);
        const std::int64_t sz = iz / ratio[0];
        for (std::size_t i = 0; i < list.size(); ++i) {
            if (!payloads[i]) {
                skipped.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const std::int64_t k = list[i].first, iy = k / grid[2], ix = k % grid[2];
            const ZarrIndex key{sz, iy / ratio[1], ix / ratio[2]};
            auto it = builders.find(key);
            if (it == builders.end()) it = builders.emplace(key, arrays[0].buildShard({key[0], key[1], key[2]})).first;
            it->second.putEncoded({iz, iy, ix}, *payloads[i]);
            payloads[i].reset();
            written.fetch_add(1, std::memory_order_relaxed);
        }
        if (--row_left[static_cast<std::size_t>(sz)] == 0) commit_row(sz);
    }
};

namespace {

constexpr const char* kParts = "vc_tomography_parts";

// a level's z-chunks [b, e) whose slices of level 0 lie wholly inside [z0, z1) of a volume of Z slices, in whole units
// of `unit` z-chunks (a shard's; 1 unsharded): a unit is written whole, by one writer
std::array<std::int64_t, 2> chunks_inside(std::int64_t z0, std::int64_t z1, std::int64_t Z, int level, std::int64_t cz, std::int64_t gz, std::int64_t unit = 1) {
    const std::int64_t span = (cz * unit) << level;  // level 0's slices under one unit of the level
    const std::int64_t units = (gz + unit - 1) / unit;
    std::int64_t b = (z0 + span - 1) / span, e = z1 >= Z ? units : z1 / span;
    if (e < b) e = b;
    b = std::min(b, units), e = std::min(e, units);
    return {std::min(b * unit, gz), std::min(e * unit, gz)};
}

// z-chunks per shard of a stored level (1: unsharded)
std::int64_t shard_unit(const vcr::zarr::ArrayMeta& meta) {
    return meta.v3 && !meta.v3->shards.empty() ? meta.v3->shards[0] : 1;
}

// the "multiscales" entry of a group's attributes (NGFF 0.4 or 0.5)
vz::Json& multiscales_of(vz::Json& attrs) {
    return attrs.contains("ome") ? attrs["ome"]["multiscales"][0] : attrs["multiscales"][0];
}

std::string compressor_id(const std::string& compression) {
    if (compression == "none" || compression == "zlib" || compression == "vc-delta3d") return compression;
    throw Error("OmeZarrWriter: compression must be none, zlib or vc-delta3d, not '" + compression + "'");
}

}  // namespace

OmeZarrWriter::OmeZarrWriter(const std::string& path, const OmeZarrOptions& options) : impl_(std::make_unique<Impl>()) {
    auto& I = *impl_;
    I.path = path;
    I.opt = options;
    I.shape = options.shape;
    if (options.zarr_version != 2 && options.zarr_version != 3) throw Error("OmeZarrWriter: zarr_version must be 2 or 3");
    if (options.ngff != (options.zarr_version == 3 ? "0.5" : "0.4"))
        throw Error("OmeZarrWriter: OME-NGFF " + options.ngff + " does not go with Zarr v" + std::to_string(options.zarr_version) + " (0.4: v2, 0.5: v3)");
    I.sharded = !options.shards.empty();
    if (I.sharded && options.zarr_version != 3) throw Error("OmeZarrWriter: shards need Zarr v3");
    if (I.sharded && !options.skip_empty) throw Error("OmeZarrWriter: sharded arrays leave empty chunks out");
    for (int a = 0; a < 3; ++a) {
        if (options.shape[a] < 1) throw Error("OmeZarrWriter: empty shape");
        if (options.chunks[a] < 1) throw Error("OmeZarrWriter: chunks must be >= 1");
        I.chunks[a] = I.sharded ? options.chunks[a] : std::min(options.chunks[a], options.shape[a]);
        I.grid[a] = (I.shape[a] + I.chunks[a] - 1) / I.chunks[a];
    }
    for (const ZarrIndex& sh : options.shards)
        for (int a = 0; a < 3; ++a)
            if (sh[a] < 1 || sh[a] % I.chunks[a])
                throw Error("OmeZarrWriter: a shard holds whole chunks: " + std::to_string(sh[a]) + " is not a multiple of " + std::to_string(I.chunks[a]));
    if (I.sharded)
        for (int a = 0; a < 3; ++a) I.ratio[a] = options.shards[0][a] / I.chunks[a];
    if (options.dtype != "|u1" && options.dtype != "<f4") throw Error("OmeZarrWriter: dtype must be |u1 or <f4, not " + options.dtype);
    if (options.compression == "vc-delta3d" && options.dtype != "|u1") throw Error("OmeZarrWriter: vc-delta3d is for uint8 volumes");
    vz::CreateOptions level0;
    level0.shape = {I.shape[0], I.shape[1], I.shape[2]};
    level0.chunks = {I.chunks[0], I.chunks[1], I.chunks[2]};
    level0.dtype = options.dtype;
    level0.compressor = compressor_id(options.compression);
    level0.level = options.compression == "zlib" ? options.zlib_level : -1;
    level0.separator = "/";
    level0.delta3dPredictor = options.compression == "vc-delta3d" ? options.delta3d_preset : std::string();
    level0.version = options.zarr_version;
    const int levels = std::max(1, options.levels);
    I.pyramid.levels = levels - 1;
    I.pyramid.threads = static_cast<std::size_t>(std::max(1, options.threads));
    I.pyramid.delta3dPredictor = level0.delta3dPredictor;
    if (I.sharded) {
        const auto shard = [&](int l) { const ZarrIndex& sh = options.shards[std::min<std::size_t>(l, options.shards.size() - 1)]; return vcr::Index{sh[0], sh[1], sh[2]}; };
        level0.shardShape = shard(0);
        for (int l = 1; l < levels; ++l) I.pyramid.shardShapes.push_back(shard(l));
    }
    const auto [p0, p1] = options.part;
    I.in_parts = p0 != 0 || p1 != 0;
    if (I.in_parts) {
        const std::int64_t unit = I.chunks[0] * I.ratio[0];  // level 0's z-chunk, or shard
        if (!(0 <= p0 && p0 < p1 && p1 <= I.shape[0])) throw Error("OmeZarrWriter: the part's slices [" + std::to_string(p0) + ", " + std::to_string(p1) + ") are not in the volume");
        if (p0 % unit || (p1 % unit && p1 != I.shape[0]))
            throw Error(std::string("OmeZarrWriter: a part starts and ends on a z-") + (I.sharded ? "shard" : "chunk") + " of " + std::to_string(unit) +
                        " slices (or the volume's end), not [" + std::to_string(p0) + ", " + std::to_string(p1) + ")");
    }
    if (I.in_parts && fs::exists(fs::path(path) / "0")) {
        // another part's store: its arrays must be these (the parts are of one volume)
        const auto meta = vz::Writer::open(fs::path(path) / "0").meta();
        const vcr::Index ratio = meta.v3 && !meta.v3->shards.empty() ? meta.v3->shards : vcr::Index{1, 1, 1};
        if (meta.shape != vcr::Index{I.shape[0], I.shape[1], I.shape[2]} || meta.chunks != vcr::Index{I.chunks[0], I.chunks[1], I.chunks[2]} || meta.dtype != options.dtype ||
            ratio != vcr::Index{I.ratio[0], I.ratio[1], I.ratio[2]} || (meta.v3 ? 3 : 2) != options.zarr_version)
            throw Error("OmeZarrWriter: " + path + " holds another volume's arrays than this part's");
        if (fs::exists(fs::path(path) / kParts / (std::to_string(p0) + "-" + std::to_string(p1) + ".json")) && !options.overwrite)
            throw Error("OmeZarrWriter: " + path + " already holds part [" + std::to_string(p0) + ", " + std::to_string(p1) + ")");
    } else {
        if (fs::exists(path)) {
            if (!options.overwrite) throw Error(path + " exists");
            fs::remove_all(path);
        }
        // (the attributes are written last: a reader finds the group only once its levels exist)
        vz::Writer::create(fs::path(path) / "0", level0);
        if (levels > 1) vz::createPyramidLevels(path, level0, I.pyramid);
    }
    I.arrays.push_back(vz::Writer::open(fs::path(path) / "0"));
    for (int l = 0; l < levels; ++l) {
        if (l) I.arrays.push_back(vz::Writer::open(fs::path(path) / std::to_string(l)));
        const vcr::Index& s = I.arrays.back().meta().shape;
        I.level_shapes.push_back({s[0], s[1], s[2]});
    }
    // OME-NGFF multiscales (voxels in micrometers, placed at the origin or not), then the caller's attributes
    std::string name = options.name;
    if (name.empty()) {
        std::string p = path;
        while (p.size() > 1 && p.back() == '/') p.pop_back();
        name = fs::path(p).filename().string();
    }
    vz::MultiscalesOptions ms;
    ms.name = name;
    ms.levels = levels - 1;
    ms.scale = {options.voxel_size_um, options.voxel_size_um, options.voxel_size_um};
    ms.unit = "micrometer";
    ms.ngff = options.ngff;
    vz::Json attrs = vz::omeZarrAttributes(ms);
    if (options.origin_in_translation)
        for (vz::Json& d : multiscales_of(attrs)["datasets"])
            for (vz::Json& t : d["coordinateTransformations"])
                if (t.value("type", "") == "translation")
                    for (int a = 0; a < 3; ++a) t["translation"][a] = t["translation"][a].get<double>() + static_cast<double>(options.origin[a]) * options.voxel_size_um;
    if (options.attrs_json.find_first_not_of(" \t\r\n") != std::string::npos) {
        vz::Json extra;
        try {
            extra = vz::Json::parse(options.attrs_json);
        } catch (const std::exception& e) {
            throw Error(std::string("OmeZarrWriter: attrs_json: ") + e.what());
        }
        if (!extra.is_object()) throw Error("OmeZarrWriter: attrs_json must be a JSON object");
        for (const auto& [k, v] : extra.items()) attrs[k] = v;
    }
    I.attrs_text = attrs.dump();
    if (!I.in_parts) vz::createGroup(path, attrs, options.zarr_version);  // (a part's group is written by assemble_parts)
    I.item = I.arrays[0].meta().itemsize();
    I.chunk_bytes = I.arrays[0].meta().chunkBytes();
    I.stored.assign(static_cast<std::size_t>(I.grid[0]), 0);
    if (I.sharded) {
        const std::int64_t rows = (I.grid[0] + I.ratio[0] - 1) / I.ratio[0];
        I.row_done.assign(static_cast<std::size_t>(rows), 0);
        for (std::int64_t r = 0; r < rows; ++r) {
            // (a part's rows outside it are none of its business: never committed)
            const std::int64_t b = r * I.ratio[0], e = std::min(I.grid[0], b + I.ratio[0]);
            I.row_left.push_back(e - b);
            if (I.in_parts && (b * I.chunks[0] < p0 || b * I.chunks[0] >= p1)) I.row_done[static_cast<std::size_t>(r)] = 1;
        }
    }
    I.pool = std::make_unique<vcr::ThreadPool>(static_cast<std::size_t>(std::max(1, options.threads) - 1));   // (+ the caller)
}

OmeZarrWriter::~OmeZarrWriter() = default;

const std::string& OmeZarrWriter::path() const { return impl_->path; }
const std::string& OmeZarrWriter::dtype() const { return impl_->opt.dtype; }
const ZarrIndex& OmeZarrWriter::shape() const { return impl_->shape; }
const ZarrIndex& OmeZarrWriter::chunks() const { return impl_->chunks; }
int OmeZarrWriter::levels() const { return static_cast<int>(impl_->level_shapes.size()); }
const std::vector<ZarrIndex>& OmeZarrWriter::level_shapes() const { return impl_->level_shapes; }
std::int64_t OmeZarrWriter::n_written() const { return impl_->written.load(); }
std::int64_t OmeZarrWriter::n_skipped() const { return impl_->skipped.load(); }

void OmeZarrWriter::block(std::int64_t z, int x0, int y0, int w, int h, const void* rows) {
    auto& I = *impl_;
    std::lock_guard<std::mutex> lock(I.m);
    if (I.closed) throw Error("OmeZarrWriter: closed");
    const std::int64_t cz = I.chunks[0], cy = I.chunks[1], cx = I.chunks[2];
    if (z < 0 || z >= I.shape[0]) throw Error("OmeZarrWriter: slice " + std::to_string(z) + " outside the volume");
    if (I.in_parts && (z < I.opt.part[0] || z >= I.opt.part[1])) throw Error("OmeZarrWriter: slice " + std::to_string(z) + " outside the part this writer writes");
    const bool empty = w <= 0 || h <= 0;
    if (!empty && (x0 < 0 || y0 < 0 || x0 + static_cast<std::int64_t>(w) > I.shape[2] || y0 + static_cast<std::int64_t>(h) > I.shape[1]))
        throw Error("OmeZarrWriter: block outside the slice");
    const std::int64_t iz = z / cz, oz = z % cz;
    Impl::Slab& s = I.slab(iz);
    if (s.filled[oz]) throw Error("OmeZarrWriter: slice " + std::to_string(z) + " written twice");
    if (!empty) {
        const std::int64_t gx = I.grid[2];
        const std::int64_t iy0 = y0 / cy, iy1 = (y0 + h - 1) / cy, ix0 = x0 / cx, ix1 = (x0 + w - 1) / cx;
        for (std::int64_t iy = iy0; iy <= iy1; ++iy)
            for (std::int64_t ix = ix0; ix <= ix1; ++ix) {
                auto& b = s.chunks[iy * gx + ix];
                if (!b) b = I.take();
            }
        const auto* src = static_cast<const std::uint8_t*>(rows);
        const std::size_t item = I.item;
        // (one row of the slice at a time across its chunks; rows of different chunk rows on several threads)
#pragma omp parallel for schedule(static) if (static_cast<std::int64_t>(w) * h > (1 << 20))
        for (std::int64_t y = y0; y < y0 + h; ++y) {
            const std::int64_t iy = y / cy;
            for (std::int64_t ix = ix0; ix <= ix1; ++ix) {
                const std::int64_t xa = std::max<std::int64_t>(x0, ix * cx), xb = std::min<std::int64_t>(x0 + w, (ix + 1) * cx);
                std::memcpy(s.chunks.find(iy * gx + ix)->second + ((oz * cy + (y - iy * cy)) * cx + (xa - ix * cx)) * item,
                            src + ((y - y0) * w + (xa - x0)) * item, static_cast<std::size_t>(xb - xa) * item);
            }
        }
    }
    s.filled[oz] = 1;
    if (--s.left == 0) I.store(iz);
}

void OmeZarrWriter::write(std::int64_t z0, std::int64_t n, const void* data) {
    const auto& I = *impl_;
    if (z0 < 0 || n < 0 || z0 + n > I.shape[0]) throw Error("OmeZarrWriter: slices outside the volume");
    const std::size_t plane = static_cast<std::size_t>(I.shape[1]) * I.shape[2] * I.item;
    for (std::int64_t k = 0; k < n; ++k)
        block(z0 + k, 0, 0, static_cast<int>(I.shape[2]), static_cast<int>(I.shape[1]), static_cast<const std::uint8_t*>(data) + k * plane);
}

// Level l from level l - 1 (vcr::zarr::writePyramidLevel): each voxel the mean of the voxels of its 2 x 2 x 2 block
// that lie in the level below, integers rounded half to even; chunks that come out all 0 are not stored.
void OmeZarrWriter::close(const std::function<std::function<void()>(int, std::int64_t)>& progress) {
    auto& I = *impl_;
    std::lock_guard<std::mutex> lock(I.m);
    if (I.closed) return;
    while (!I.open.empty()) I.store(I.open.begin()->first);   // (slices never written are 0)
    I.finish_storing();
    if (I.sharded)   // (shard rows with z-chunks nothing was written to)
        for (std::size_t r = 0; r < I.row_done.size(); ++r) I.commit_row(static_cast<std::int64_t>(r));
    I.closed = true;
    {
        std::lock_guard<std::mutex> buffers(I.bm);
        for (auto* b : I.free_buffers) delete[] b;
        I.free_buffers.clear();
    }
    for (int l = 1; l < levels(); ++l) {
        const vcr::Index& c = I.arrays[l].meta().chunks;
        const ZarrIndex& s = I.level_shapes[l];
        std::int64_t gz = (s[0] + c[0] - 1) / c[0];
        const std::int64_t per_slab = ((s[1] + c[1] - 1) / c[1]) * ((s[2] + c[2] - 1) / c[2]);
        // a part: the level's z-chunks wholly inside its slices (the others are assemble_parts')
        std::optional<vz::ChunkRange> range;
        if (I.in_parts) {
            const auto [b, e] = chunks_inside(I.opt.part[0], I.opt.part[1], I.shape[0], l, c[0], gz, shard_unit(I.arrays[l].meta()));
            if (b == e) continue;
            range = vz::ChunkRange{{b, 0, 0}, {e, std::numeric_limits<std::int64_t>::max(), std::numeric_limits<std::int64_t>::max()}};
            gz = e - b;
        }
        const std::function<void()> step = progress ? progress(l, gz) : std::function<void()>();
        std::mutex pm;
        std::int64_t slabs = 0;
        std::atomic<std::int64_t> chunks_done{0};
        // (a meter: one step per z-chunk's worth of chunks done, in whatever order the workers finish them)
        vz::writePyramidLevel(I.path, l, I.pyramid, range, [&](std::size_t done, std::size_t) {
            chunks_done = static_cast<std::int64_t>(done);
            if (!step) return;
            std::lock_guard<std::mutex> p(pm);
            while (slabs < gz && static_cast<std::int64_t>(done) >= (slabs + 1) * per_slab) ++slabs, step();
        });
        if (I.in_parts || I.sharded) {
            // (written or left out as empty: the store may hold other parts' chunks; a shard's are not listed one by one)
            I.written += chunks_done;
        } else {
            const std::int64_t kept = static_cast<std::int64_t>(I.arrays[l].storedChunks().size());
            I.written += kept;
            I.skipped += gz * per_slab - kept;
        }
    }
    // the codec's version, which the stores' identity names (empty: not vc-delta3d)
    const std::string delta3d_version = I.opt.compression == "vc-delta3d" ? vz::delta3dVersion() : std::string();
    if (I.in_parts) {
        // the record of a part that is in: assemble_parts takes the parts from these
        const vz::Json record{{"part", {I.opt.part[0], I.opt.part[1]}},
                              {"shape", {I.shape[0], I.shape[1], I.shape[2]}},
                              {"delta3d_preset", I.pyramid.delta3dPredictor},
                              {"zarr_version", I.opt.zarr_version},
                              {"voxel_size_um", I.opt.voxel_size_um},
                              {"origin", {I.opt.origin[0], I.opt.origin[1], I.opt.origin[2]}},
                              {"metadata_json", I.opt.metadata_json},
                              {"vc_delta3d_version", delta3d_version},
                              {"attrs", vz::Json::parse(I.attrs_text)}};
        const fs::path dir = fs::path(I.path) / kParts;
        fs::create_directories(dir);
        const fs::path file = dir / (std::to_string(I.opt.part[0]) + "-" + std::to_string(I.opt.part[1]) + ".json");
        io::write_text_atomic(file.string(), record.dump(1));
    } else if (I.opt.metadata_json) {
        io::write_text_atomic((fs::path(I.path) / "metadata.json").string(),
                              vc_tomography_record(I.attrs_text, I.opt.voxel_size_um, I.opt.origin, I.shape, delta3d_version));
    }
}

std::string vc_tomography_record(const std::string& group_attrs_json, double voxel_size_um, const ZarrIndex& origin, const ZarrIndex& shape,
                                 const std::string& delta3d_version) {
    vz::Json record = vz::Json::parse(group_attrs_json);
    record.erase("ome");
    record.erase("multiscales");
    record["voxel_size_um"] = voxel_size_um;
    record["origin_zyx"] = {origin[0], origin[1], origin[2]};
    record["shape_zyx"] = {shape[0], shape[1], shape[2]};
    if (!delta3d_version.empty()) record["vc_delta3d_version"] = delta3d_version;
    // voxel_size_um also at the top: readers take a store's voxel size from there (vc_reader's storeMetadata)
    return vz::Json{{"voxel_size_um", voxel_size_um}, {"vc_tomography_record", std::move(record)}}.dump(1) + "\n";
}

AssembledVolume assemble_parts(const std::string& path, bool allow_gaps, bool plan_only, int threads, const std::function<void(const std::string&)>& log) {
    const auto say = [&](const std::string& line) {
        if (log) log(line);
    };
    // the parts' records
    struct Part {
        std::array<std::int64_t, 2> z;
        vz::Json attrs;
        std::string preset;
        int zarr_version = 2;
        double voxel_size_um = 0;
        ZarrIndex origin{0, 0, 0};
        bool metadata_json = false;
        std::string delta3d_version;
    };
    std::vector<Part> parts;
    vcr::Index shape;
    std::error_code ec;
    for (fs::directory_iterator it(fs::path(path) / kParts, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().extension() != ".json") continue;
        vz::Json r;
        try {
            r = vz::Json::parse(io::read_text(it->path().string()));
            Part p{{r.at("part").at(0).get<std::int64_t>(), r.at("part").at(1).get<std::int64_t>()}, r.at("attrs"), r.value("delta3d_preset", std::string())};
            p.zarr_version = r.value("zarr_version", 2);
            p.voxel_size_um = r.value("voxel_size_um", 0.0);
            if (r.contains("origin")) p.origin = r.at("origin").get<ZarrIndex>();
            p.metadata_json = r.value("metadata_json", false);
            p.delta3d_version = r.value("vc_delta3d_version", std::string());
            const vcr::Index s = r.at("shape").get<vcr::Index>();
            if (!parts.empty() && s != shape) throw Error("its volume's shape is not the other parts'");
            shape = s;
            parts.push_back(std::move(p));
        } catch (const Error& e) {
            throw Error("assemble_parts: " + it->path().string() + ": " + e.what());
        } catch (const std::exception& e) {
            throw Error("assemble_parts: " + it->path().string() + " is not a part's record: " + e.what());
        }
    }
    if (parts.empty()) throw Error("assemble_parts: " + path + " holds no parts (" + kParts + "/ of closed writers)");
    std::sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.z < b.z; });
    const auto common = [](vz::Json attrs) {
        attrs.erase("vc_tomography");
        return attrs;
    };
    AssembledVolume out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        out.parts.push_back(parts[i].z);
        if (common(parts[i].attrs) != common(parts[0].attrs))
            throw Error("assemble_parts: parts [" + std::to_string(parts[0].z[0]) + ", " + std::to_string(parts[0].z[1]) + ") and [" + std::to_string(parts[i].z[0]) + ", " +
                        std::to_string(parts[i].z[1]) + ") are not of one volume: their attributes differ (calibration, window, placement, ...)");
        if (i && parts[i].z[0] < parts[i - 1].z[1])
            throw Error("assemble_parts: parts [" + std::to_string(parts[i - 1].z[0]) + ", " + std::to_string(parts[i - 1].z[1]) + ") and [" + std::to_string(parts[i].z[0]) + ", " +
                        std::to_string(parts[i].z[1]) + ") overlap");
    }
    std::int64_t at = 0;
    for (const Part& p : parts) {
        if (p.z[0] > at) out.gaps.push_back({at, p.z[0]});
        at = p.z[1];
    }
    if (at < shape[0]) out.gaps.push_back({at, shape[0]});
    std::string listed;
    for (const auto& g : out.gaps) listed += " [" + std::to_string(g[0]) + ", " + std::to_string(g[1]) + ")";
    say(std::to_string(parts.size()) + " parts of " + std::to_string(shape[0]) + " slices" + (out.gaps.empty() ? "" : "; no part holds slices" + listed));
    if (!out.gaps.empty() && !allow_gaps) throw Error("assemble_parts: no part holds slices" + listed + " of " + path + " (allow_gaps: leave them 0)");

    // the chunks of further levels no single part wrote, level by level
    vz::Json first_attrs = parts[0].attrs;
    const vz::Json& multiscales = multiscales_of(first_attrs);
    const int levels = static_cast<int>(multiscales.at("datasets").size());
    vz::PyramidOptions pyramid;
    pyramid.levels = levels - 1;
    pyramid.threads = static_cast<std::size_t>(std::max(1, threads));
    pyramid.delta3dPredictor = parts[0].preset;  // (vc-delta3d: the encoder's predictor, as the parts' levels)
    for (int l = 1; l < levels; ++l) {
        const auto meta = vz::Writer::open(fs::path(path) / std::to_string(l)).meta();
        const std::int64_t gz = (meta.shape[0] + meta.chunks[0] - 1) / meta.chunks[0];
        std::vector<char> inside(static_cast<std::size_t>(gz), 0);
        for (const Part& p : parts) {
            // (sharded: whole shards, so the runs left are of whole shards too)
            const auto [b, e] = chunks_inside(p.z[0], p.z[1], shape[0], l, meta.chunks[0], gz, shard_unit(meta));
            for (std::int64_t iz = b; iz < e; ++iz) inside[static_cast<std::size_t>(iz)] = 1;
        }
        std::vector<std::array<std::int64_t, 2>> runs;  // z-chunks [b, e) to write
        for (std::int64_t iz = 0; iz < gz; ++iz)
            if (!inside[static_cast<std::size_t>(iz)]) {
                if (!runs.empty() && runs.back()[1] == iz) ++runs.back()[1];
                else runs.push_back({iz, iz + 1});
            }
        if (runs.empty()) continue;
        if (!out.first_shared_level) out.first_shared_level = l;
        if (plan_only) break;
        std::int64_t n = 0;
        for (const auto& r : runs) n += r[1] - r[0];
        say("level " + std::to_string(l) + ": " + std::to_string(n) + " of " + std::to_string(gz) + " z-chunks lie across parts: written from level " + std::to_string(l - 1));
        for (const auto& r : runs) {
            std::atomic<std::int64_t> done{0};
            vz::writePyramidLevel(path, l, pyramid,
                                  vz::ChunkRange{{r[0], 0, 0}, {r[1], std::numeric_limits<std::int64_t>::max(), std::numeric_limits<std::int64_t>::max()}},
                                  [&](std::size_t d, std::size_t) { done = static_cast<std::int64_t>(d); });
            out.chunks_written += done;
        }
    }
    if (plan_only) return out;

    // the group: the first part's attributes, with every part's slices and run
    vz::Json attrs = parts[0].attrs;
    vz::Json listed_parts = vz::Json::array();
    for (const Part& p : parts) {
        vz::Json entry{{"z", {p.z[0], p.z[1]}}};
        if (p.attrs.contains("vc_tomography")) entry["vc_tomography"] = p.attrs.at("vc_tomography");
        listed_parts.push_back(std::move(entry));
    }
    attrs["vc_tomography_parts"] = std::move(listed_parts);
    vz::createGroup(path, attrs, parts[0].zarr_version);
    say("the group's attributes written");
    if (parts[0].metadata_json) {
        // last: the record (the parts' records are in it, and in the group's attributes: their files go)
        io::write_text_atomic((fs::path(path) / "metadata.json").string(),
                              vc_tomography_record(attrs.dump(), parts[0].voxel_size_um, parts[0].origin, {shape[0], shape[1], shape[2]},
                                                   parts[0].delta3d_version));
        fs::remove_all(fs::path(path) / kParts);
        say("metadata.json written");
    }
    say(path + " is whole");
    return out;
}

void OmeZarrWriter::read(int level, std::int64_t z0, std::int64_t z1, void* out) const {
    auto& I = *impl_;
    if (level < 0 || level >= levels()) throw Error("OmeZarrWriter: no level " + std::to_string(level));
    const auto& s = I.level_shapes[level];
    if (z0 < 0 || z1 < z0 || z1 > s[0]) throw Error("OmeZarrWriter: slices outside the level");
    if (z1 == z0) return;
    I.arrays[static_cast<std::size_t>(level)].reader().read_many({vcr::Index{z0, 0, 0}}, {vcr::Index{z1 - z0, s[1], s[2]}},
                                                                 {static_cast<std::uint8_t*>(out)});
}

}  // namespace vc_tomography
