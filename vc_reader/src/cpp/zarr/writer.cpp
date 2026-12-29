// Writing Zarr arrays, local or on S3: metadata, encoded chunks and regions.
#include "vc_reader/zarr.hpp"
#include "vc_reader/zarr_write.hpp"
#include "vc_reader/array.hpp"
#include "vc_reader/native/codecs.hpp"
#include "vc_reader/native/thread_pool.hpp"
#include "vc_reader/native/utf8_path.hpp"
#include "format.hpp"
#include "files.hpp"
#include "../atomic_file.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string_view>
#include <unistd.h>

namespace fs = std::filesystem;

namespace vcr::zarr {
namespace {
// Advances a C-order index over the box [lo, hi]; false once past its end.
bool nextIndex(Index& idx, const Index& lo, const Index& hi)
{
    for (std::size_t i = idx.size(); i-- > 0;) {
        if (++idx[i] <= hi[i])
            return true;
        idx[i] = lo[i];
    }
    return false;
}

std::vector<Index> chunkKeyIndices(const Store& store, const std::string& prefix,
                                   const std::string& separator, std::size_t rank, bool strict)
{
    std::vector<Index> result;
    for (const auto& object : store.list(strict ? "" : prefix)) {
        if (object.key == ".zarray" || object.key == "zarr.json" || object.key == ".zattrs") continue;
        if (!object.key.starts_with(prefix))
            throw std::invalid_argument("unexpected chunk key: " + object.key);
        Index index;
        std::string_view rest(object.key);
        rest.remove_prefix(prefix.size());
        for (;;) {
            const auto end = rest.find(separator);
            const auto part = rest.substr(0, end);
            std::int64_t value = 0;
            const auto parsed = std::from_chars(part.data(), part.data() + part.size(), value);
            if (part.empty() || parsed.ec != std::errc{} || parsed.ptr != part.data() + part.size()) {
                index.clear();
                break;
            }
            index.push_back(value);
            if (end == std::string_view::npos)
                break;
            rest.remove_prefix(end + separator.size());
        }
        if (index.size() != rank || std::any_of(index.begin(),index.end(),[](auto i){return i<0;})) {
            if (strict && object.key != ".zarray" && object.key != "zarr.json" && object.key != ".zattrs")
                throw std::invalid_argument("unexpected chunk key: " + object.key);
            continue;
        }
        if(strict && !store.remote()) {
            const auto root=fs::weakly_canonical(utf8Path(store.location()));
            const auto relative=fs::weakly_canonical(root/utf8Path(object.key)).lexically_relative(root);
            if(relative.empty() || *relative.begin()=="..")throw std::invalid_argument("chunk path escapes its array root");
        }
        result.push_back(std::move(index));
    }
    std::sort(result.begin(),result.end());
    return result;
}

EncodeOptions encodeOptions(const Json& compressor)
{
    EncodeOptions o;
    if (compressor.is_null())
        return o;
    o.cname = compressor.value("cname", o.cname);
    o.level = compressor.value("clevel", compressor.value("level", compressor.value("acceleration", o.level)));
    o.shuffle = compressor.value("shuffle", o.shuffle);
    o.blocksize = compressor.value("blocksize", o.blocksize);
    o.q = compressor.value("q", o.q);
    o.checksum = compressor.value("checksum", false);
    o.predictor = compressor.value("predictor", o.predictor);
    if (compressor.value("id", "") == "vc-delta3d")
        delta3d_predictor(o.predictor);  // an unknown name fails here, not at the first chunk
    o.channel_axis = compressor.value("channel_axis", std::string());
    return o;
}

Json compressorConfig(const CreateOptions& options)
{
    const auto& id = options.compressor;
    if (id.empty() || id == "none")
        return nullptr;
    const int level = options.level;
    if (id == "blosc")
        return {{"id", "blosc"}, {"cname", options.cname}, {"clevel", level > 0 ? level : 3}, {"shuffle", options.shuffle}, {"blocksize", 0}};
    if (id == "zstd" || id == "zlib" || id == "gzip")
        return {{"id", id}, {"level", level > 0 ? level : (id == "zstd" ? 3 : 6)}};
    if (id == "lz4")
        return {{"id", "lz4"}, {"acceleration", level > 0 ? level : 1}};
    if (id == "vc-delta3d")
    {
        Json config{{"id", "vc-delta3d"}, {"quant", 1}};
        // The codec needs to be told which axis of a 4-D chunk holds the channels.
        if (options.chunks.size() == 4)
            config["channel_axis"] = options.channelAxis.empty() ? "first" : options.channelAxis;
        return config;
    }
    if (id == "volcomp")
        return {{"id", "volcomp"}, {"q", level >= 0 ? double(level) : 8.0}};
    throw std::invalid_argument("cannot write Zarr chunks compressed with '" + id + "'");
}

Json v2Document(const CreateOptions& options, const Json& filters)
{
    Json document{{"zarr_format", 2},
                {"shape", options.shape},
                {"chunks", options.chunks},
                {"dtype", options.dtype},
                {"compressor", compressorConfig(options)},
                {"fill_value", options.fillValue},
                {"filters", filters},
                {"order", "C"},
                {"dimension_separator", options.separator}};
    if (options.separator.empty()) document.erase("dimension_separator");
    return document;
}

Json v3Metadata(const ArrayMeta& meta, const CreateOptions& options)
{
    std::string dtype;
    for (const auto& [name, typestr] : detail::v3Types)
        if (typestr.substr(1) == meta.dtype.substr(1))
            dtype = name;
    if (dtype.empty())
        throw std::invalid_argument("unsupported Zarr v3 dtype " + meta.dtype);
    Json codecs = Json::array({{{"name", "bytes"},
                               {"configuration", {{"endian", meta.dtype[0] == '>' ? "big" : "little"}}}}});
    if (options.packbits)
        codecs.insert(codecs.begin(), Json{{"name", "numcodecs.packbits"}, {"configuration", Json::object()}});
    if (!meta.compressor.is_null()) {
        const auto id = meta.compressor.at("id").get<std::string>();
        auto config = meta.compressor;
        config.erase("id");
        if (id == "blosc") {
            config["typesize"] = meta.itemsize();
            config["shuffle"] = std::array{"noshuffle", "shuffle", "bitshuffle"}.at(config.at("shuffle").get<int>());
        }
        if (id == "zstd")
            config["checksum"] = false;
        if (id == "vc-delta3d" && !options.delta3dPredictor.empty())
            config["predictor"] = options.delta3dPredictor;
        std::string name;
        for (const auto& [candidate, v2] : detail::v3Compressors)
            if (id == v2)
                name = candidate;
        if (name.empty())
            throw std::invalid_argument("unsupported Zarr v3 compressor " + id);
        codecs.push_back({{"name", name}, {"configuration", config}});
    }
    if (!options.shardShape.empty()) {
        Json indexCodecs = Json::array({{{"name", "bytes"}, {"configuration", {{"endian", "little"}}}}});
        if (options.shardIndexCrc) indexCodecs.push_back({{"name", "crc32c"}});
        codecs = Json::array({{{"name", "sharding_indexed"},
                              {"configuration", {{"chunk_shape", meta.chunks}, {"codecs", codecs},
                                                  {"index_codecs", indexCodecs},
                                                  {"index_location", options.shardIndexEnd ? "end" : "start"}}}}});
    }
    return {{"zarr_format", 3}, {"node_type", "array"}, {"shape", meta.shape}, {"data_type", dtype},
            {"chunk_grid", {{"name", "regular"}, {"configuration", {{"chunk_shape", options.shardShape.empty() ? meta.chunks : options.shardShape}}}}},
            {"chunk_key_encoding", {{"name", "default"}, {"configuration", {{"separator", meta.separator}}}}},
            {"fill_value", meta.raw.at("fill_value")}, {"codecs", codecs}, {"attributes", Json::object()}};
}

Json storedMetadata(const ArrayMeta& meta)
{
    return meta.v3 ? meta.v3->metadata : meta.raw;
}

// The array in `store` as `document` describes it, read from the store with
// no cache in between, in slab mode so it sees atomic replacements by this or
// another writer.
OpenedArray openStored(const Store& store, Json document)
{
    OpenOptions options;
    options.access = store.access();
    options.threads = 4;
    options.readMode = "slab";
    return detail::openArrayAs(store.location(), options, std::optional<Json>(std::move(document)));
}

const char* metadataName(const ArrayMeta& meta)
{
    return meta.v3 ? "zarr.json" : ".zarray";
}

const char* groupMarker(int version)
{
    return version == 3 ? "{\"zarr_format\": 3, \"node_type\": \"group\", \"attributes\": {}}\n"
                        : "{\"zarr_format\": 2}\n";
}

// A file named for this process and call, removed afterwards.
struct TemporaryFile {
    fs::path path;
    TemporaryFile()
    {
        static std::atomic<std::uint64_t> sequence{0};
        path = fs::temp_directory_path() / ("vc_reader-shard-" + std::to_string(::getpid()) + "-" + std::to_string(++sequence));
    }
    ~TemporaryFile()
    {
        std::error_code ec;
        fs::remove(path, ec);
    }
};

// The location's parent, when it has one to hold a group marker.
std::optional<fs::path> parentLocation(const Store& store)
{
    const fs::path path = utf8Path(store.location());
    if (store.remote() && store.location().find('/', store.location().find("://") + 3) == std::string::npos)
        return std::nullopt;  // a bucket has no parent
    return path.has_parent_path() ? std::optional<fs::path>(path.parent_path()) : std::nullopt;
}

// Bounded lock table shared by all Writer instances. Canonical array paths make
// relative paths and symlinks to the same shard use the same lock.
std::mutex& shardMutex(const fs::path& path)
{
    static std::array<std::mutex, 256> locks;
    return locks[std::hash<std::string>{}(utf8String(path)) % locks.size()];
}

void putLittle(std::uint8_t* out, std::uint64_t value, int bytes)
{
    for (int i = 0; i < bytes; ++i) out[i] = std::uint8_t(value >> (8 * i));
}
}  // namespace

struct Writer::Impl {
    fs::path path;
    std::optional<Store> store;
    ArrayMeta meta;
    ChunkCodec codec;
    EncodeOptions encode;
    std::unique_ptr<Array> reader;
    std::unique_ptr<ShardLayout> shards;
    fs::path canonicalPath;

    // The object name of a chunk, or of the shard containing it.
    std::string chunkKey(const Index& chunk) const
    {
        if (chunk.size() != meta.shape.size())
            throw std::invalid_argument("chunk index rank does not match the array");
        Index stored = chunk;
        for (std::size_t i = 0; i < chunk.size(); ++i) {
            const auto grid = meta.shape[i] / meta.chunks[i] + (meta.shape[i] % meta.chunks[i] != 0);
            if (chunk[i] < 0 || chunk[i] >= std::max<std::int64_t>(grid, 1))
                throw std::out_of_range("chunk index outside the array");
            if (shards) stored[i] /= shards->ratios[i];
        }
        return (meta.v3 ? meta.v3->prefix : "") + vcr::chunkKey(stored, meta.separator);
    }

    // One stored position of a shard and its new encoded payload; null removes it.
    using ShardEdit = std::pair<std::size_t, const std::vector<std::uint8_t>*>;

    // Applies every edit in one rewrite of the shard. A remote shard is edited as a local
    // file: downloaded, patched and uploaded whole. Whether any edited position was stored.
    bool updateShard(const std::string& key, std::span<const ShardEdit> edits)
    {
        if (!store->remote()) {
            std::lock_guard lock(shardMutex(canonicalPath / key));
            return patchShard(path / key, edits);
        }
        std::lock_guard lock(shardMutex(utf8Path(store->location() + "/" + key)));
        TemporaryFile local;
        if (const auto stored = store->read(key))
            atomicWrite(local.path, *stored);
        const bool result = patchShard(local.path, edits);
        if (const auto text = detail::readTextFile(local.path)) {
            store->write(key, *text);
        } else {
            store->discard(key);
        }
        return result;
    }

    // Keep encoded neighbors intact and bound scratch memory to one payload
    // and the index. A failed copy never replaces the existing shard.
    bool patchShard(const fs::path& file, std::span<const ShardEdit> edits)
    {
        const auto& layout = *shards;
        const std::size_t count = layout.indexBytes / 16;
        LocalShard previous(file, layout);
        std::vector<const std::vector<std::uint8_t>*> replacement(count, nullptr);
        std::vector<char> edited(count, 0);
        for (const auto& [position, payload] : edits) {
            if (position >= count) throw std::out_of_range("shard index position outside grid");
            edited[position] = 1;
            replacement[position] = payload;
        }
        bool existed = false, stores = false;
        std::size_t remaining = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const bool present = !previous.index.empty() && layout.entry(previous.index, i, previous.total).has_value();
            if (edited[i]) {
                existed |= present;
                stores |= replacement[i] != nullptr;
                remaining += replacement[i] != nullptr;
            } else {
                remaining += present;
            }
        }
        if (!stores && !existed) return false;
        if (!remaining) {
            fs::remove(file);
            return true;
        }
        detail::atomicWriteFile(file, [&](std::ostream& out) {
            std::vector<std::uint8_t> index(layout.indexBytes, 255), buffer;
            if (!layout.indexEnd)
                out.write(reinterpret_cast<const char*>(index.data()), std::streamsize(index.size()));
            for (std::size_t i = 0; i < count; ++i) {
                const std::vector<std::uint8_t>* payload = replacement[i];
                if (edited[i]) {
                    if (!payload) continue;
                } else {
                    if (!previous.readEntry(i, buffer)) continue;
                    payload = &buffer;
                }
                const auto offset = out.tellp();
                if (offset < 0) throw std::runtime_error("cannot seek shard output");
                putLittle(index.data() + 16 * i, std::uint64_t(offset), 8);
                putLittle(index.data() + 16 * i + 8, payload->size(), 8);
                out.write(reinterpret_cast<const char*>(payload->data()), std::streamsize(payload->size()));
                if (!out) throw std::runtime_error("cannot write shard payload");
            }
            if (layout.indexCrc)
                putLittle(index.data() + index.size() - 4, crc32c(index.data(), index.size() - 4), 4);
            if (!layout.indexEnd) out.seekp(0);
            out.write(reinterpret_cast<const char*>(index.data()), std::streamsize(index.size()));
        });
        return existed;
    }

    bool isFill(const std::uint8_t* data, std::size_t size) const
    {
        bool allFill = size % meta.fill.size() == 0;
        for (std::size_t i = 0; allFill && i < size; i += meta.fill.size())
            allFill = std::memcmp(data + i, meta.fill.data(), meta.fill.size()) == 0;
        return allFill;
    }
};

std::vector<std::uint8_t> compressBytes(const Json& compressor, std::span<const std::uint8_t> data, std::size_t itemsize, const Index& shape)
{
    const auto codec = parse_codec(compressor.is_null() ? std::string() : compressor.at("id").get<std::string>());
    return encode(codec, encodeOptions(compressor), data.data(), data.size(), itemsize,
                  shape.empty() ? Index{std::int64_t(data.size() / itemsize)} : shape);
}

void decompressBytes(const Json& compressor, std::span<const std::uint8_t> data, std::span<std::uint8_t> out)
{
    const auto codec = parse_codec(compressor.is_null() ? std::string() : compressor.at("id").get<std::string>());
    decode(codec, data.data(), data.size(), out.data(), out.size());
}

std::vector<std::uint8_t> decompressZstdFrame(std::span<const std::uint8_t> data, std::size_t maxBytes)
{
    const auto size = ZSTD_getFrameContentSize(data.data(), data.size());
    if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN)
        throw std::runtime_error("not a zstd frame stating its decoded size");
    if (size > maxBytes)
        throw std::runtime_error("zstd frame decodes to " + std::to_string(size) + " bytes, over the limit of " + std::to_string(maxBytes));
    if (ZSTD_findFrameCompressedSize(data.data(), data.size()) != data.size())
        throw std::runtime_error("zstd frame does not span its input");
    std::vector<std::uint8_t> out(static_cast<std::size_t>(size));
    const auto decoded = ZSTD_decompress(out.data(), out.size(), data.data(), data.size());
    if (ZSTD_isError(decoded))
        throw std::runtime_error(std::string("zstd decode failed: ") + ZSTD_getErrorName(decoded));
    if (decoded != out.size())
        throw std::runtime_error("zstd frame decoded to another size than it states");
    return out;
}

CreateOptions createOptionsLike(const ArrayMeta& meta)
{
    CreateOptions options;
    options.shape = meta.shape;
    options.chunks = meta.chunks;
    options.dtype = meta.dtype;
    options.separator = meta.separator;
    options.fillValue = meta.raw.value("fill_value", Json(0));
    options.compressor = meta.compressor.is_null() ? "none" : meta.compressor.at("id").get<std::string>();
    options.packbits = !meta.filters.is_null() && !meta.filters.empty();
    if (!meta.compressor.is_null()) {
        const auto encode = encodeOptions(meta.compressor);
        options.level = options.compressor == "volcomp" ? int(encode.q) : encode.level;
        options.cname = encode.cname;
        options.shuffle = encode.shuffle;
        options.channelAxis = encode.channel_axis;
        if (meta.v3 && meta.compressor.contains("predictor"))
            options.delta3dPredictor = encode.predictor;
    }
    if (meta.v3) {
        options.version = 3;
        options.shardIndexEnd = meta.v3->indexEnd;
        options.shardIndexCrc = meta.v3->indexCrc;
        for (std::size_t axis = 0; axis < meta.v3->shards.size(); ++axis)
            options.shardShape.push_back(meta.v3->shards[axis] * meta.chunks[axis]);
    }
    return options;
}

Json objectArrayDocument(const Index& shape,const Index& chunks,const Json& filters,const std::string& separator)
{
    if(shape.empty()||shape.size()!=chunks.size() || !filters.is_array() || filters.empty() ||
       (!separator.empty() && separator!="." && separator!="/"))
        throw std::invalid_argument("invalid object-array layout");
    detail::validateShape(shape, chunks);
    CreateOptions options;
    options.shape = shape; options.chunks = chunks; options.dtype = "|O";
    options.compressor = "none"; options.fillValue = nullptr; options.separator = separator;
    return v2Document(options, filters);
}
void createObjectArray(const fs::path& path,const Index& shape,const Index& chunks,const Json& filters,
                       const std::string& separator,const Access& access,Durability durability)
{
    const auto document=objectArrayDocument(shape,chunks,filters,separator);
    const Store store(path,access);
    if(store.isNode())throw std::invalid_argument("Zarr node already exists at " + utf8String(path));
    store.write(".zarray",document.dump(2)+"\n",durability);
}
ArrayInventory inventory(const fs::path& path,const Access& access,bool strict)
{
    const auto metadata = Store(path, access).arrayDocument();
    if (!metadata) throw NotFound("no Zarr array at " + utf8String(path));
    ArrayInventory out; out.metadata = *metadata;
    if(out.metadata.value("zarr_format",0)==3) {
        auto writer=Writer::open(path,access);out.chunks=writer.storedChunks(strict);
        return out;
    }
    const auto& j=out.metadata;
    if(j.value("zarr_format",0)!=2 || !j.contains("shape") || !j.contains("chunks") ||
       !j["shape"].is_array() || !j["chunks"].is_array() || j["shape"].empty() || j["shape"].size()!=j["chunks"].size())
        throw std::invalid_argument("invalid Zarr shape/chunks");
    for(const char* key:{"shape","chunks"})for(const auto& n:j[key])
        if(!n.is_number_integer())throw std::invalid_argument("invalid Zarr shape/chunks");
    const auto shape=j["shape"].get<Index>(),chunks=j["chunks"].get<Index>();
    detail::validateShape(shape, chunks);
    const auto separator=j.value("dimension_separator",std::string("."));
    if(separator!="."&&separator!="/")throw std::invalid_argument("invalid Zarr dimension separator");
    out.chunks=chunkKeyIndices(Store(path,access),"",separator,shape.size(),strict);
    for(const auto& index:out.chunks)for(size_t a=0;a<shape.size();++a)
        if(shape[a] == 0 || index[a]>(shape[a]-1)/chunks[a])throw std::invalid_argument("stored chunk outside array shape");
    return out;
}

Writer::Writer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Writer::Writer(Writer&&) noexcept = default;
Writer& Writer::operator=(Writer&&) noexcept = default;
Writer::~Writer() = default;

Writer Writer::create(const fs::path& path, const CreateOptions& options, const Access& access)
{
    if (options.version != 2 && options.version != 3)
        throw std::invalid_argument("Zarr version must be 2 or 3");
    if (options.version != 3 && !options.shardShape.empty())
        throw std::invalid_argument("indexed shards require Zarr v3");
    const Store store(path, access);
    if (options.overwrite)
        store.removeAll();
    if (store.exists(".zgroup") ||
        (options.version == 3 && store.exists(".zarray")) ||
        (options.version == 2 && store.exists("zarr.json")))
        throw std::invalid_argument("cannot replace a group or change the Zarr format at " + utf8String(path));
    if (options.version == 3) {
        const auto existing = store.read("zarr.json");
        if (existing && Json::parse(*existing).value("node_type", "") != "array")
            throw std::invalid_argument("cannot replace a group with an array at " + utf8String(path));
    }
    Json zarray = v2Document(options, options.packbits ? Json::array({{{"id", "packbits"}}}) : Json(nullptr));
    auto meta = parseArrayMeta(zarray);  // validates before anything is written
    const auto codec = parse_chunk_codec(meta.codec());
    if (codec == Codec::Volcomp && (meta.itemsize() != 1 || meta.chunks != Index{128, 128, 128}))
        throw std::invalid_argument("volcomp requires uint8 data and 128^3 chunks");
    if (codec == Codec::Delta3d &&
        (!delta3d_layout_supported(meta.chunks.size(), encodeOptions(meta.compressor).channel_axis) ||
         meta.type.kind != 'u' || meta.itemsize() > 2))
        throw std::invalid_argument("vc-delta3d requires 3-D, or 4-D with channel axis first or last, uint8 or uint16 chunks");
    if (options.version == 3) {
        zarray = v3Metadata(meta, options);
        meta = parseArrayMeta(zarray);
    }
    if (!store.remote())
        fs::create_directories(path);
    if (!options.delta3dPredictor.empty())
        delta3d_predictor(options.delta3dPredictor);  // checked before anything is written
    store.write(metadataName(meta), zarray.dump(2) + "\n");
    if (const auto parent = parentLocation(store)) {
        const Store above(*parent, access, 1);
        if (!above.exists(".zgroup") && !above.exists("zarr.json"))
            above.write(meta.v3 ? "zarr.json" : ".zgroup", groupMarker(meta.v3 ? 3 : 2));
    }
    auto writer = open(path, access);
    if (!options.delta3dPredictor.empty())
        writer.setDelta3dPredictor(options.delta3dPredictor);
    return writer;
}

Writer Writer::open(const fs::path& path, const Access& access)
{
    Store store(path, access);
    // A writer works on the array as the store holds it; it never reads through a cache.
    const auto stored = store.arrayDocument();
    if (!stored) throw NotFound("no Zarr array to write at " + utf8String(path));
    auto impl = std::make_unique<Impl>();
    impl->path = path;
    impl->store = std::move(store);
    impl->meta = parseArrayMeta(*stored);
    if (impl->meta.v3 && !impl->meta.v3->shards.empty()) {
        const auto& v3 = *impl->meta.v3;
        impl->shards = std::make_unique<ShardLayout>(v3.shards, v3.indexEnd, v3.indexCrc, impl->meta.chunkBytes());
        if (!impl->store->remote())
            impl->canonicalPath = fs::canonical(path);
    }
    impl->codec = parse_chunk_codec(impl->meta.codec());
    impl->encode = encodeOptions(impl->meta.compressor);
    impl->reader = std::move(openStored(*impl->store, *stored).array);
    return Writer(std::move(impl));
}

const ArrayMeta& Writer::meta() const { return impl_->meta; }
void Writer::setDelta3dPredictor(const std::string& name)
{
    delta3d_predictor(name);
    impl_->encode.predictor = name;
}
const fs::path& Writer::path() const { return impl_->path; }
Array& Writer::reader() { return *impl_->reader; }
OpenedArray Writer::openReader() const { return openStored(*impl_->store, storedMetadata(impl_->meta)); }

void Writer::setFillValue(const Json& value)
{
    // Fetch the current v3 attributes as another writer may have updated them.
    auto raw = storedMetadata(impl_->meta);
    if (impl_->meta.v3)
        raw = Json::parse(impl_->store->read(metadataName(impl_->meta)).value());
    raw["fill_value"] = value;
    auto meta = parseArrayMeta(raw);
    // As the changed document describes it, before the store holds it.
    auto opened = openStored(*impl_->store, raw);
    impl_->store->write(metadataName(meta), raw.dump(2) + "\n");
    impl_->meta = std::move(meta);
    impl_->reader = std::move(opened.array);
}

fs::path Writer::chunkPath(const Index& chunk) const
{
    return impl_->path / impl_->chunkKey(chunk);
}

bool Writer::chunkExists(const Index& chunk) const
{
    return chunksExist(chunk, chunk);
}

bool Writer::chunksExist(const Index& first, const Index& last) const
{
    impl_->chunkKey(last);  // validate rank and bounds before inspecting any files
    if (first.size() != last.size())
        throw std::invalid_argument("chunk box rank mismatch");
    for (std::size_t i = 0; i < first.size(); ++i)
        if (first[i] > last[i]) throw std::invalid_argument("empty chunk box");

    std::string previous;
    std::optional<ShardIndex> shard;
    Index chunk = first;
    do {
        const auto key = impl_->chunkKey(chunk);
        if (!impl_->shards) {
            if (!impl_->store->exists(key)) return false;
            continue;
        }
        if (!shard || previous != key) {
            shard = impl_->store->shardIndex(key, *impl_->shards);
            if (!shard) return false;
            previous = key;
        }
        const auto position = impl_->shards->locate(chunk).second;
        if (!impl_->shards->entry(shard->bytes, position, shard->total)) return false;
    } while (nextIndex(chunk, first, last));
    return true;
}

std::vector<Index> Writer::storedChunks(bool strict) const
{
    const auto& meta = impl_->meta;
    const std::string prefix = meta.v3 ? meta.v3->prefix : "";
    const auto rank = meta.shape.size();
    Index grid(rank);
    for (std::size_t i = 0; i < rank; ++i)
        grid[i] = std::max<std::int64_t>(meta.shape[i] / meta.chunks[i] + (meta.shape[i] % meta.chunks[i] != 0), 1);
    std::vector<Index> stored, shards;
    for (auto index : chunkKeyIndices(*impl_->store, prefix, meta.separator, rank, strict)) {
        if (strict) {
            for (std::size_t axis = 0; axis < rank; ++axis) {
                const auto ratio = impl_->shards ? impl_->shards->ratios[axis] : 1;
                if (meta.shape[axis] == 0 || index[axis] > (grid[axis] - 1) / ratio)
                    throw std::invalid_argument("stored chunk outside array shape");
            }
        }
        if (!impl_->shards) {
            bool inside = true;
            for (std::size_t i = 0; i < rank; ++i)
                inside &= index[i] >= 0 && index[i] < grid[i];
            if (inside)
                stored.push_back(std::move(index));
            continue;
        }
        bool inside = true;
        for (std::size_t i = 0; i < rank; ++i)
            inside &= index[i] >= 0 && index[i] <= (grid[i] - 1) / impl_->shards->ratios[i];
        if (inside)
            shards.push_back(std::move(index));
    }
    std::vector<std::vector<Index>> held(shards.size());
    ThreadPool pool(std::min<std::size_t>(shards.size(), 16));
    pool.parallel_for(shards.size(), [&](std::size_t s) {
        const auto& ratios = impl_->shards->ratios;
        const auto key = prefix + vcr::chunkKey(shards[s], meta.separator);
        const auto shard = impl_->store->shardIndex(key, *impl_->shards);
        if (!shard) {
            if (impl_->store->remote()) throw std::runtime_error("shard " + key + " is listed but cannot be found");
            return;  // removed since it was listed
        }
        for (std::size_t n = 0; n < impl_->shards->indexBytes / 16; ++n) {
            if (!impl_->shards->entry(shard->bytes, n, shard->total)) continue;
            Index chunk(rank);
            auto rem = n;
            bool inside = true;
            for (std::size_t i = rank; i-- > 0;) {
                chunk[i] = shards[s][i] * ratios[i] + std::int64_t(rem % std::size_t(ratios[i]));
                rem /= std::size_t(ratios[i]);
                inside &= chunk[i] < grid[i];
            }
            if (inside)
                held[s].push_back(std::move(chunk));
        }
    });
    for (auto& chunks : held)
        std::move(chunks.begin(), chunks.end(), std::back_inserter(stored));
    std::sort(stored.begin(), stored.end());
    return stored;
}

void Writer::writeChunk(const Index& chunk, const std::uint8_t* data, std::size_t size)
{
    const auto& meta = impl_->meta;
    if (size != meta.chunkBytes())
        throw std::invalid_argument("chunk data has " + std::to_string(size) + " bytes, expected " +
                                    std::to_string(meta.chunkBytes()));
    const auto key = impl_->chunkKey(chunk);
    const auto bytes = encode(impl_->codec, impl_->encode, data, size, meta.itemsize(), meta.chunks);
    if (impl_->shards) {
        const Impl::ShardEdit edit{impl_->shards->locate(chunk).second, &bytes};
        impl_->updateShard(key, {&edit, 1});
        return;
    }
    impl_->store->write(key, std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
}

bool Writer::writeChunkSkipEmpty(const Index& chunk, const std::uint8_t* data, std::size_t size)
{
    if (size != impl_->meta.chunkBytes())
        throw std::invalid_argument("wrong chunk data size");
    if (impl_->isFill(data, size)) {
        if (impl_->shards)
            removeChunk(chunk);
        else
            impl_->store->discard(impl_->chunkKey(chunk));
        return false;
    }
    writeChunk(chunk, data, size);
    return true;
}

bool Writer::removeChunk(const Index& chunk)
{
    const auto key = impl_->chunkKey(chunk);
    if (impl_->shards) {
        const Impl::ShardEdit edit{impl_->shards->locate(chunk).second, nullptr};
        return impl_->updateShard(key, {&edit, 1});
    }
    return impl_->store->remove(key);
}

void Writer::writeRegion(const Index& start, const Index& shape, const std::uint8_t* data, bool skipEmpty)
{
    const auto& meta = impl_->meta;
    const std::size_t nd = meta.shape.size();
    if (start.size() != nd || shape.size() != nd)
        throw std::invalid_argument("region rank does not match the array");
    for (std::size_t i = 0; i < nd; ++i) {
        if (shape[i] == 0)
            return;
        if (start[i] < 0 || shape[i] < 0 || start[i] + shape[i] > meta.shape[i])
            throw std::invalid_argument("region outside the array");
    }
    const auto itemsize = meta.itemsize();
    const Index regionStrides = c_strides(shape, itemsize), chunkStrides = c_strides(meta.chunks, itemsize);
    Index c0(nd), c1(nd);
    for (std::size_t i = 0; i < nd; ++i) {
        c0[i] = start[i] / meta.chunks[i];
        c1[i] = (start[i] + shape[i] - 1) / meta.chunks[i];
    }
    std::vector<std::uint8_t> buffer(meta.chunkBytes());
    // A shard is rewritten once for all of the region's chunks in it, not once per chunk.
    std::map<std::string, std::vector<std::pair<std::size_t, std::optional<std::vector<std::uint8_t>>>>> shardEdits;
    Index idx = c0;
    do {
        Index base(nd), lo(nd), extent(nd);
        bool covered = true;
        for (std::size_t i = 0; i < nd; ++i) {
            base[i] = idx[i] * meta.chunks[i];
            const auto a = std::max(start[i], base[i]);
            const auto b = std::min(start[i] + shape[i], base[i] + meta.chunks[i]);
            lo[i] = a;
            extent[i] = b - a;
            // A chunk is covered when the region spans it inside the array (edge chunks
            // extend past the array; their outside part keeps the fill value).
            covered &= a == base[i] && b == std::min(base[i] + meta.chunks[i], meta.shape[i]);
        }
        if (covered) {
            for (std::size_t i = 0; i < buffer.size(); i += meta.fill.size())
                std::memcpy(buffer.data() + i, meta.fill.data(), meta.fill.size());
        } else {
            impl_->reader->read_many({base}, {meta.chunks}, {buffer.data()});
        }
        Index src(nd), dst(nd);
        for (std::size_t i = 0; i < nd; ++i) {
            src[i] = lo[i] - start[i];
            dst[i] = lo[i] - base[i];
        }
        copy_box(data + offset_of(src, regionStrides), regionStrides, buffer.data() + offset_of(dst, chunkStrides),
                 chunkStrides, extent, itemsize);
        if (impl_->shards) {
            auto& edits = shardEdits[impl_->chunkKey(idx)];
            edits.emplace_back(impl_->shards->locate(idx).second, std::nullopt);
            if (!skipEmpty || !impl_->isFill(buffer.data(), buffer.size()))
                edits.back().second = encode(impl_->codec, impl_->encode, buffer.data(), buffer.size(), itemsize, meta.chunks);
        } else if (skipEmpty) {
            writeChunkSkipEmpty(idx, buffer.data(), buffer.size());
        } else {
            writeChunk(idx, buffer.data(), buffer.size());
        }
    } while (nextIndex(idx, c0, c1));
    for (const auto& [key, chunks] : shardEdits) {
        std::vector<Impl::ShardEdit> edits;
        for (const auto& [position, payload] : chunks)
            edits.emplace_back(position, payload ? &*payload : nullptr);
        impl_->updateShard(key, edits);
    }
}

#ifndef VC_READER_DELTA3D_VERSION
#define VC_READER_DELTA3D_VERSION ""
#endif
std::string delta3dVersion() { return VC_READER_DELTA3D_VERSION; }

std::optional<std::vector<std::uint8_t>> Writer::encodeChunk(const std::uint8_t* data, std::size_t size) const
{
    const auto& meta = impl_->meta;
    if (size != meta.chunkBytes())
        throw std::invalid_argument("chunk data has " + std::to_string(size) + " bytes, expected " +
                                    std::to_string(meta.chunkBytes()));
    if (impl_->isFill(data, size)) return std::nullopt;
    return encode(impl_->codec, impl_->encode, data, size, meta.itemsize(), meta.chunks);
}

namespace {
// A file written by appending, read back by offset, renamed into place or removed when dropped.
class SpoolFile {
public:
    explicit SpoolFile(fs::path path) : path_(std::move(path))
    {
        if (path_.has_parent_path()) fs::create_directories(path_.parent_path());
        fd_ = platform::open_file(path_, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "create " + utf8String(path_));
    }
    SpoolFile(const SpoolFile&) = delete;
    SpoolFile& operator=(const SpoolFile&) = delete;
    ~SpoolFile()
    {
        if (fd_ >= 0) ::close(fd_);
        if (!path_.empty()) {
            std::error_code ignored;
            fs::remove(path_, ignored);
        }
    }
    const fs::path& path() const { return path_; }
    std::uint64_t size() const { return size_; }
    void append(const std::uint8_t* data, std::size_t n)
    {
        for (std::size_t done = 0; done < n;) {
            const auto k = ::write(fd_, data + done, std::min<std::size_t>(n - done, std::size_t(1) << 30));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw std::system_error(k < 0 ? errno : EIO, std::generic_category(), "write " + utf8String(path_));
            done += std::size_t(k);
        }
        size_ += n;
    }
    void read(std::uint64_t offset, std::uint8_t* out, std::size_t n) const
    {
        for (std::size_t done = 0; done < n;) {
            const auto k = platform::pread(fd_, out + done, n - done, std::int64_t(offset + done));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw std::system_error(k < 0 ? errno : EIO, std::generic_category(), "read " + utf8String(path_));
            done += std::size_t(k);
        }
    }
    void close()
    {
        const int fd = fd_;
        fd_ = -1;
        if (fd >= 0 && ::close(fd)) throw std::system_error(errno, std::generic_category(), "close " + utf8String(path_));
    }
    // Renames the closed file to `target`; it is no longer this spool's.
    void publishAs(const fs::path& target)
    {
        close();
        platform::replace_file(path_, target, false);
        path_.clear();
    }

private:
    fs::path path_;
    int fd_ = -1;
    std::uint64_t size_ = 0;
};

fs::path remoteSpoolPath()
{
    static std::atomic<std::uint64_t> sequence{0};
    return utf8Path(vcr::temporary_path(utf8String(fs::temp_directory_path() / "vc_reader-shard")) + "." +
                    std::to_string(++sequence));
}
}  // namespace

struct ShardBuilder::Impl {
    const Writer::Impl* writer;
    Index shard, first, end;
    std::string key;
    std::unique_ptr<SpoolFile> spool;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> entries;  // spool offset, length; length 0: absent
    std::mutex mutex;
    std::size_t count = 0, last = 0;
    bool ordered = true, committed = false;

    std::size_t position(const Index& chunk) const
    {
        if (chunk.size() != shard.size()) throw std::invalid_argument("chunk index rank does not match the array");
        for (std::size_t i = 0; i < chunk.size(); ++i)
            if (chunk[i] < first[i] || chunk[i] >= end[i])
                throw std::out_of_range("chunk outside the shard being built");
        return writer->shards->locate(chunk).second;
    }

    void add(std::size_t at, std::span<const std::uint8_t> payload)
    {
        if (payload.empty()) throw std::invalid_argument("empty chunk payload");
        std::lock_guard lock(mutex);
        if (committed) throw std::logic_error("shard already committed");
        if (entries[at].second) throw std::invalid_argument("chunk put twice into a shard");
        if (count && at < last) ordered = false;
        last = at;
        entries[at] = {spool->size(), payload.size()};
        spool->append(payload.data(), payload.size());
        ++count;
    }
};

ShardBuilder::ShardBuilder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ShardBuilder::ShardBuilder(ShardBuilder&&) noexcept = default;
ShardBuilder& ShardBuilder::operator=(ShardBuilder&&) noexcept = default;
ShardBuilder::~ShardBuilder() = default;

ShardBuilder Writer::buildShard(const Index& shard) const
{
    const auto& meta = impl_->meta;
    if (!impl_->shards) throw std::invalid_argument("buildShard needs a sharded array");
    if (shard.size() != meta.shape.size()) throw std::invalid_argument("shard index rank does not match the array");
    auto b = std::make_unique<ShardBuilder::Impl>();
    b->writer = impl_.get();
    b->shard = shard;
    b->first.resize(shard.size());
    b->end.resize(shard.size());
    for (std::size_t i = 0; i < shard.size(); ++i) {
        const auto ratio = impl_->shards->ratios[i];
        const auto grid = std::max<std::int64_t>(meta.shape[i] / meta.chunks[i] + (meta.shape[i] % meta.chunks[i] != 0), 1);
        if (shard[i] < 0 || shard[i] * ratio >= grid) throw std::out_of_range("shard index outside the array");
        b->first[i] = shard[i] * ratio;
        b->end[i] = std::min(grid, b->first[i] + ratio);
    }
    b->key = impl_->chunkKey(b->first);
    b->entries.assign(impl_->shards->indexBytes / 16, {0, 0});
    b->spool = std::make_unique<SpoolFile>(
        impl_->store->remote() ? remoteSpoolPath() : utf8Path(vcr::temporary_path(utf8String(impl_->path / b->key) + ".spool")));
    return ShardBuilder(std::move(b));
}

const Index& ShardBuilder::shard() const { return impl_->shard; }
Index ShardBuilder::firstChunk() const { return impl_->first; }
Index ShardBuilder::endChunk() const { return impl_->end; }

std::size_t ShardBuilder::stored() const
{
    std::lock_guard lock(impl_->mutex);
    return impl_->count;
}

bool ShardBuilder::put(const Index& chunk, const std::uint8_t* data, std::size_t size)
{
    const auto at = impl_->position(chunk);
    const auto& w = *impl_->writer;
    if (size != w.meta.chunkBytes())
        throw std::invalid_argument("chunk data has " + std::to_string(size) + " bytes, expected " +
                                    std::to_string(w.meta.chunkBytes()));
    if (w.isFill(data, size)) return false;
    const auto bytes = encode(w.codec, w.encode, data, size, w.meta.itemsize(), w.meta.chunks);
    impl_->add(at, bytes);
    return true;
}

void ShardBuilder::putEncoded(const Index& chunk, std::span<const std::uint8_t> payload)
{
    impl_->add(impl_->position(chunk), payload);
}

std::size_t ShardBuilder::commit()
{
    auto& b = *impl_;
    std::lock_guard lock(b.mutex);
    if (b.committed) throw std::logic_error("shard already committed");
    b.committed = true;
    const auto& w = *b.writer;
    const auto& layout = *w.shards;
    const bool remote = w.store->remote();
    if (!b.count) {
        b.spool.reset();
        w.store->discard(b.key);
        return 0;
    }
    std::vector<std::uint8_t> index(layout.indexBytes, 255);
    const auto entry = [&](std::size_t i, std::uint64_t offset, std::uint64_t length) {
        putLittle(index.data() + 16 * i, offset, 8);
        putLittle(index.data() + 16 * i + 8, length, 8);
    };
    const auto seal = [&] {
        if (layout.indexCrc) putLittle(index.data() + index.size() - 4, crc32c(index.data(), index.size() - 4), 4);
    };
    if (b.ordered && layout.indexEnd) {
        // The spool holds the payloads in C order already: it becomes the shard.
        for (std::size_t i = 0; i < b.entries.size(); ++i)
            if (b.entries[i].second) entry(i, b.entries[i].first, b.entries[i].second);
        seal();
        b.spool->append(index.data(), index.size());
        if (remote) {
            b.spool->close();
            w.store->writeFile(b.key, b.spool->path());
            b.spool.reset();
        } else {
            b.spool->publishAs(w.path / b.key);
            b.spool.reset();
        }
        return b.count;
    }
    // Copy the payloads in C order, beside the spool.
    SpoolFile out(remote ? remoteSpoolPath() : utf8Path(vcr::temporary_path(utf8String(w.path / b.key))));
    if (!layout.indexEnd) out.append(index.data(), index.size());  // (a placeholder, rewritten below)
    std::vector<std::uint8_t> buffer;
    for (std::size_t i = 0; i < b.entries.size(); ++i) {
        const auto [offset, length] = b.entries[i];
        if (!length) continue;
        buffer.resize(length);
        b.spool->read(offset, buffer.data(), length);
        entry(i, out.size(), length);
        out.append(buffer.data(), length);
    }
    seal();
    b.spool.reset();
    if (layout.indexEnd) {
        out.append(index.data(), index.size());
    } else {
        // over the placeholder at the start
        out.close();
        std::fstream file(out.path(), std::ios::in | std::ios::out | std::ios::binary);
        file.write(reinterpret_cast<const char*>(index.data()), std::streamsize(index.size()));
        if (!file) throw std::runtime_error("cannot write the index of " + utf8String(out.path()));
    }
    if (remote) {
        out.close();
        w.store->writeFile(b.key, out.path());
    } else {
        out.publishAs(w.path / b.key);
    }
    return b.count;
}

bool removeNode(const fs::path& path, const Access& access)
{
    return Store(path, access).removeAll();
}

std::vector<std::string> nodeChildren(const fs::path& path, const Access& access)
{
    std::vector<std::string> out;
    for (const auto& name : Store(path, access, 1).children())
        if (Store(path / utf8Path(name), access, 1).isNode())
            out.push_back(name);
    return out;
}

void createGroup(const fs::path& path, const std::optional<Json>& attributes, int version, const Access& access,
                 Durability durability)
{
    if (version != 2 && version != 3)
        throw std::invalid_argument("Zarr version must be 2 or 3");
    const Store store(path, access, 1);
    if (!store.remote())
        fs::create_directories(path);
    if (store.exists(".zarray"))
        throw std::invalid_argument("an array is at " + utf8String(path));
    if (!store.exists(".zgroup") && !store.exists("zarr.json"))
        store.write(version == 3 ? "zarr.json" : ".zgroup", groupMarker(version), durability);
    if (attributes)
        writeAttributes(path, *attributes, access, durability);
}

Json readAttributes(const fs::path& node, const Access& access)
{
    const Store store(node, access, 1);
    if (const auto v3 = store.read("zarr.json"))
        return Json::parse(*v3).value("attributes", Json::object());
    const auto attributes = store.read(".zattrs");
    return attributes ? Json::parse(*attributes) : Json::object();
}

void writeAttributes(const fs::path& node, const Json& attributes, const Access& access, Durability durability)
{
    if (!attributes.is_object())
        throw std::invalid_argument("Zarr attributes must be an object");
    const Store store(node, access, 1);
    if (const auto v3 = store.read("zarr.json")) {
        auto metadata = Json::parse(*v3);
        metadata["attributes"] = attributes;
        store.write("zarr.json", metadata.dump(2) + "\n", durability);
        return;
    }
    store.write(".zattrs", attributes.dump(2) + "\n", durability);
}

}  // namespace vcr::zarr
