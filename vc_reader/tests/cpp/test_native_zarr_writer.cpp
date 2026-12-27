// Native Zarr writes: every codec round-trips through the reader, empty chunks are
// skipped, regions are read-modified-written, and attributes and metadata are kept.
#include "vc_reader/zarr.hpp"
#include "vc_reader/array.hpp"
#include "vc_reader/zarr_write.hpp"
#include "vc_reader/native/chunk_io.hpp"
#include "vc_reader/native/rounding.hpp"
#include "vc_reader/native/sigv4.hpp"
#include "vc_reader/native/reader_types.hpp"
#ifndef _WIN32
#include "../support/LoopbackHttpServer.hpp"
#endif

#include <algorithm>
#include <barrier>
#include <future>
#include <chrono>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using vcr::zarr::Json;

namespace {
void require(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class F>
void must_fail(F&& f, const std::string& message)
{
    try {
        f();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

std::vector<uint8_t> read(vcr::Array& array, const vcr::Index& start, const vcr::Index& shape, std::size_t itemsize)
{
    std::size_t n = itemsize;
    for (const auto s : shape)
        n *= std::size_t(s);
    std::vector<uint8_t> out(n);
    array.read_many({start}, {shape}, {out.data()});
    return out;
}

void codecs(const fs::path& root, int version, bool sharded = false)
{
    struct Case {
        std::string compressor, dtype;
        vcr::Index chunks;
    };
    const std::vector<Case> cases{
        {"none", "<u2", {8, 8, 8}},  {"blosc", "<u2", {8, 8, 8}},  {"zstd", "|u1", {8, 8, 8}},
        {"zlib", "<f4", {8, 8, 8}},  {"gzip", "|u1", {8, 8, 8}},   {"lz4", "<u2", {8, 8, 8}},
        {"vc-delta3d", "<u2", {8, 8, 8}}, {"volcomp", "|u1", {128, 128, 128}},
    };
    for (const auto& c : cases) {
        vcr::zarr::CreateOptions options;
        options.version = version;
        options.chunks = c.chunks;
        options.shape = {c.chunks[0], c.chunks[1], 2 * c.chunks[2]};
        if (sharded) options.shardShape = options.shape;
        options.dtype = c.dtype;
        options.compressor = c.compressor;
        options.level = c.compressor == "volcomp" ? 0 : -1;  // volcomp q 0: lossless
        options.fillValue = 3;
        auto writer = vcr::zarr::Writer::create(root / c.compressor, options);
        const auto& meta = writer.meta();
        std::vector<uint8_t> chunk(meta.chunkBytes());
        for (std::size_t i = 0; i < chunk.size(); ++i)
            chunk[i] = uint8_t((i * 7 + i / 977) % 251);
        if (c.dtype == "<f4")  // finite floats
            for (std::size_t i = 0; i < chunk.size(); i += 4) {
                const float v = float(i) * 0.25f;
                std::memcpy(chunk.data() + i, &v, 4);
            }
        writer.writeChunk({0, 0, 0}, chunk.data(), chunk.size());
        const double zyx[]{0, 0, 0};
        std::vector<std::uint8_t> sampled(meta.itemsize());
        writer.reader().sample_nearest(zyx, 1, sampled.data());
        require(std::equal(sampled.begin(), sampled.end(), chunk.begin()), "the written array samples its chunk");
        // The second chunk is never written: it reads as fill.
        auto reopened = vcr::zarr::openArray((root / c.compressor).string(), {});
        const auto all = read(*reopened.array, {0, 0, 0}, meta.shape, meta.itemsize());
        const auto row = std::size_t(c.chunks[2]) * meta.itemsize();
        for (int64_t zy = 0; zy < c.chunks[0] * c.chunks[1]; ++zy) {
            require(std::equal(chunk.begin() + zy * row, chunk.begin() + (zy + 1) * row, all.begin() + 2 * zy * row),
                    c.compressor + ": stored chunk round trip");
            const auto fill = all.begin() + (2 * zy + 1) * row;
            require(meta.itemsize() != 1 || std::all_of(fill, fill + row, [](uint8_t b) { return b == 3; }),
                    c.compressor + ": absent chunk reads as fill");
        }
    }
}

// vc-delta3d's predictor is an encoding choice: each one round-trips, writes other payloads than the default,
// stores the same metadata, and an unknown name is refused before anything is written.
void delta3dPredictors(const fs::path& root)
{
    std::vector<uint8_t> chunk(32 * 32 * 32);
    for (std::size_t i = 0; i < chunk.size(); ++i)
        chunk[i] = uint8_t((i % 32) * 3 + (i / 1024) * 5 + (i * 2654435761u >> 28));
    std::string fastBytes, fastMeta;
    for (const std::string predictor : {"", "medium", "slow", "slower", "delta"}) {
        vcr::zarr::CreateOptions options;
        options.shape = options.chunks = {32, 32, 32};
        options.compressor = "vc-delta3d";
        options.delta3dPredictor = predictor;
        const auto path = root / ("delta3d-" + (predictor.empty() ? std::string("fast") : predictor));
        auto writer = vcr::zarr::Writer::create(path, options);
        writer.writeChunk({0, 0, 0}, chunk.data(), chunk.size());
        auto reopened = vcr::zarr::openArray(path.string(), {});
        require(read(*reopened.array, {0, 0, 0}, {32, 32, 32}, 1) == chunk, "delta3d " + predictor + ": round trip");
        std::ifstream f(writer.chunkPath({0, 0, 0}), std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::ifstream m(path / ".zarray");
        const std::string meta((std::istreambuf_iterator<char>(m)), std::istreambuf_iterator<char>());
        if (predictor.empty()) fastBytes = bytes, fastMeta = meta;
        else {
            require(meta == fastMeta, "delta3d " + predictor + ": the metadata does not name the predictor");
            if (predictor == "delta") require(bytes != fastBytes, "delta3d delta: another payload than fast's");
        }
        const Json config{{"id", "vc-delta3d"}, {"quant", 1}, {"predictor", predictor.empty() ? "fast" : predictor}};
        const auto encoded = vcr::zarr::compressBytes(config, chunk, 1, {32, 32, 32});
        std::vector<uint8_t> back(chunk.size());
        vcr::zarr::decompressBytes(config, encoded, back);
        require(back == chunk, "delta3d " + predictor + ": compressBytes round trip");
    }
    vcr::zarr::CreateOptions bad;
    bad.shape = bad.chunks = {32, 32, 32};
    bad.compressor = "vc-delta3d";
    bad.delta3dPredictor = "fastest";
    bool refused = false;
    try {
        vcr::zarr::Writer::create(root / "delta3d-bad", bad);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused && !fs::exists(root / "delta3d-bad" / ".zarray"), "delta3d: an unknown predictor is refused first");
}

void editing(const fs::path& root, int version)
{
    vcr::zarr::CreateOptions options;
    options.version = version;
    options.shape = {5, 6, 7};  // edge chunks are partial
    options.chunks = {2, 4, 4};
    options.dtype = "<u2";
    options.compressor = "zstd";
    options.fillValue = 9;
    options.separator = "/";
    auto w = vcr::zarr::Writer::create(root / "group" / "edit", options);
    require(fs::exists(root / "group" / (version == 3 ? "zarr.json" : ".zgroup")), "parent group marker");
    require(vcr::zarr::Group::open((root / "group").string(), {}).version() == version, "parent group version");

    // A region straddling chunks; partially covered chunks keep their other values.
    std::vector<uint16_t> full(5 * 6 * 7);
    for (std::size_t i = 0; i < full.size(); ++i)
        full[i] = uint16_t(100 + i);
    w.writeRegion({0, 0, 0}, {5, 6, 7}, reinterpret_cast<const uint8_t*>(full.data()));
    std::vector<uint16_t> patch(2 * 3 * 3, 7777);
    w.writeRegion({1, 2, 3}, {2, 3, 3}, reinterpret_cast<const uint8_t*>(patch.data()));
    for (int z = 0; z < 5; ++z)
        for (int y = 0; y < 6; ++y)
            for (int x = 0; x < 7; ++x)
                if (z >= 1 && z < 3 && y >= 2 && y < 5 && x >= 3 && x < 6)
                    full[(z * 6 + y) * 7 + x] = 7777;
    auto got = read(w.reader(), {0, 0, 0}, {5, 6, 7}, 2);
    require(std::memcmp(got.data(), full.data(), got.size()) == 0, "region read-modify-write");
    require(fs::exists(w.chunkPath({0, 0, 0})) && w.chunkPath({0, 0, 0}).filename() == "0" &&
            w.chunkPath({1, 1, 1}).parent_path().filename() == "1", "nested chunk keys");

    // An all-fill chunk is not stored, and removes what was there.
    std::vector<uint16_t> fills(2 * 4 * 4, 9);
    require(!w.writeChunkSkipEmpty({0, 0, 0}, reinterpret_cast<const uint8_t*>(fills.data()), fills.size() * 2) &&
            !w.chunkExists({0, 0, 0}), "empty chunk skipped and removed");
    got = read(w.reader(), {0, 0, 0}, {1, 1, 1}, 2);
    require(got[0] == 9 && got[1] == 0, "removed chunk reads as fill");
    require(!w.removeChunk({0, 0, 0}), "removing an absent chunk");

    must_fail([&] { w.writeRegion({4, 0, 0}, {2, 1, 1}, nullptr); }, "region outside the array refused");
    must_fail([&] { w.writeChunk({0, 0, 0}, nullptr, 3); }, "wrong chunk size refused");
    must_fail([&] { w.chunkPath({3, 0, 0}); }, "chunk index outside the grid refused");

    vcr::zarr::writeAttributes(root / "group", {{"multiscales", Json::array()}});
    require(vcr::zarr::readAttributes(root / "group").contains("multiscales"), "attributes round trip");
    require(vcr::zarr::readAttributes(root / "missing").empty(), "absent attributes");

    auto reopened = vcr::zarr::Writer::open(root / "group" / "edit");
    require(reopened.meta().separator == "/" && reopened.meta().codec() == "zstd", "reopened metadata");
    must_fail([&] { reopened.writeChunkSkipEmpty({1, 1, 1}, nullptr, 0); }, "empty buffer is not a fill chunk");
    require(reopened.chunkExists({1, 1, 1}), "invalid skip-empty leaves stored data intact");
    auto differentFormat = options;
    differentFormat.version = version == 2 ? 3 : 2;
    must_fail([&] { vcr::zarr::Writer::create(reopened.path(), differentFormat); }, "format replacement refused");

    vcr::zarr::CreateOptions bad = options;
    bad.compressor = "volcomp";
    must_fail([&] { vcr::zarr::Writer::create(root / "bad", bad); }, "volcomp needs 128^3 uint8");
    bad.compressor = "c3d";
    must_fail([&] { vcr::zarr::Writer::create(root / "bad", bad); }, "unknown compressor refused");
    require(!fs::exists(root / "bad" / ".zarray"), "refused arrays write no metadata");
    require(!fs::exists(root / "bad" / "zarr.json"), "refused v3 arrays write no metadata");
}

void v3Metadata(const fs::path& root)
{
    vcr::zarr::CreateOptions options;
    options.version = 3;
    options.shape = {3, 4};
    options.chunks = {2, 2};
    options.dtype = ">u2";
    options.fillValue = 513;
    options.compressor = "none";
    auto w = vcr::zarr::Writer::create(root / "v3-metadata" / "0", options);
    require(w.meta().v3->prefix == "c." && w.chunkPath({1, 1}).filename() == "c.1.1", "default dot keys");
    std::vector<uint8_t> chunk{0, 3, 1, 4, 2, 5, 3, 6};
    w.writeChunk({0, 0}, chunk.data(), chunk.size());
    require(read(w.reader(), {0, 0}, {2, 2}, 2) == chunk, "big endian bytes round trip");
    require(read(w.reader(), {2, 2}, {1, 1}, 2) == std::vector<uint8_t>{2, 1}, "big endian fill");
    vcr::zarr::writeAttributes(w.path(), {{"units", "labels"}});
    const auto before = w.meta().v3->metadata;
    const auto disk = Json::parse(std::ifstream(w.path() / "zarr.json"));
    require(disk.at("data_type") == "uint16" && disk.at("codecs")[0]["configuration"]["endian"] == "big",
            "v3 datatype and bytes endian");
    auto expected = before;
    expected["attributes"] = {{"units", "labels"}};
    require(disk == expected && !fs::exists(w.path() / ".zattrs"), "attributes preserve v3 metadata");
    must_fail([&] { vcr::zarr::writeAttributes(w.path(), Json::array()); }, "nonobject attributes refused");

    // Edit an existing array using v2 chunk key encoding within a v3 node.
    expected["chunk_key_encoding"]["name"] = "v2";
    vcr::zarr::atomicWrite(w.path() / "zarr.json", expected.dump());
    auto v2keys = vcr::zarr::Writer::open(w.path());
    require(v2keys.chunkPath({0, 0}).filename() == "0.0", "v3 node with v2 keys");
    v2keys.writeChunk({0, 0}, chunk.data(), chunk.size());
    require(read(v2keys.reader(), {0, 0}, {2, 2}, 2) == chunk, "v2-key v3 readback");

    expected["codecs"].push_back({{"name", "zstd"}, {"configuration", {{"level", 5}, {"checksum", true}}}});
    vcr::zarr::atomicWrite(w.path() / "zarr.json", expected.dump());
    auto checksum = vcr::zarr::Writer::open(w.path());
    checksum.writeChunk({0, 0}, chunk.data(), chunk.size());
    std::ifstream encoded(checksum.chunkPath({0, 0}), std::ios::binary);
    std::array<uint8_t, 5> header{};
    encoded.read(reinterpret_cast<char*>(header.data()), header.size());
    require((header[4] & 4) != 0, "zstd writer honors frame checksum metadata");
    require(read(checksum.reader(), {0, 0}, {2, 2}, 2) == chunk, "checksummed zstd readback");
}

void mutableChunks(const fs::path& root, int version, bool sharded = false)
{
    for (const auto* codec : {"none", "gzip"}) {
        vcr::zarr::CreateOptions options;
        options.version = version;
        options.shape = {3, 3, 3};
        if (sharded) options.shardShape = {4, 4, 4};
        options.chunks = {2, 2, 2};
        options.dtype = "<u2";
        options.compressor = codec;
        options.fillValue = 513;
        const auto path = root / (std::string("mutable-") + codec);
        auto writer = vcr::zarr::Writer::create(path, options);
        std::vector<uint16_t> chunk(8, 42), got(8, 0);
        auto* bytes = reinterpret_cast<uint8_t*>(got.data());
        writer.writeChunk({1, 1, 1}, reinterpret_cast<uint8_t*>(chunk.data()), 16);
        require(writer.reader().read_chunk({1, 1, 1}, bytes, 16) && got == chunk,
                "full edge chunk retains stored padding");
        require(!writer.reader().read_chunk({0, 0, 0}, bytes, 16) && got == std::vector<uint16_t>(8, 513),
                "missing chunk materializes a multi-byte fill");
        must_fail([&] { writer.reader().read_chunk({0, 0, 0}, bytes, 15); }, "wrong destination size refused");
        must_fail([&] { writer.reader().read_chunk({2, 0, 0}, bytes, 16); }, "invalid chunk index refused");
        const auto untouched = got;
        must_fail([&] {
            writer.reader().read_many({{0, 0, 0}, {2, 2, 2}}, {{1, 1, 1}, {2, 1, 1}},
                                     {bytes, bytes + 2}, vcr::Array::Bounds::Strict);
        }, "strict batch refuses an out-of-bounds region");
        require(got == untouched, "strict refusal leaves all outputs untouched");
        must_fail([&] {
            writer.reader().read_many({{0, 0, 0}}, {{INT64_MAX, 1, 1}}, {bytes}, vcr::Array::Bounds::Strict);
        }, "strict bounds check avoids overflow");
        must_fail([&] {
            writer.reader().read_many({{0, 0, 0}}, {}, {bytes});
        }, "mismatched batch counts refused");
        writer.reader().read_many({{-1}}, {{0}}, {nullptr}, vcr::Array::Bounds::Strict);
        writer.reader().read_many({{0, 0, 0}}, {{2, 2, 2}}, {bytes}, vcr::Array::Bounds::Strict);
        require(got == std::vector<uint16_t>(8, 513), "strict reads still fill missing chunks");

        // Read, replace through another writer, then patch twice. A retained
        // mmap of the first file loses edits or hides the replacement/removal.
        auto other = vcr::zarr::Writer::open(path);
        read(writer.reader(), {2, 2, 2}, {1, 1, 1}, 2);
        std::fill(chunk.begin(), chunk.end(), 77);
        other.writeChunk({1, 1, 1}, reinterpret_cast<uint8_t*>(chunk.data()), 16);
        auto region = read(writer.reader(), {2, 2, 2}, {1, 1, 1}, 2);
        require(region[0] == 77 && region[1] == 0, "reader sees another writer's atomic replacement");
        uint16_t a = 1234, b = 5678;
        writer.writeRegion({0, 0, 0}, {1, 1, 1}, reinterpret_cast<uint8_t*>(&a));
        writer.writeRegion({0, 0, 1}, {1, 1, 1}, reinterpret_cast<uint8_t*>(&b));
        writer.reader().read_chunk({0, 0, 0}, bytes, 16);
        require(got[0] == a && got[1] == b && got[2] == 513, "repeated partial writes keep previous edits");
        other.removeChunk({1, 1, 1});
        region = read(writer.reader(), {2, 2, 2}, {1, 1, 1}, 2);
        require(region[0] == 1 && region[1] == 2, "reader sees removal after a read");

        const auto before = writer.meta().raw;
        vcr::zarr::writeAttributes(path, {{"purpose", "labels"}});
        writer.setFillValue(1027);
        auto expected = before;
        expected["fill_value"] = 1027;
        if (version == 3) {
            expected["_vc_reader_v3"]["metadata"]["fill_value"] = 1027;
            expected["_vc_reader_v3"]["metadata"]["attributes"] = {{"purpose", "labels"}};
        }
        auto reopened = vcr::zarr::openArray(path.string(), {});
        require(writer.meta().raw == expected && reopened.meta.raw == expected,
                "fill update preserves all other array metadata");
        require(vcr::zarr::readAttributes(path)["purpose"] == "labels", "fill update preserves attributes");
        require(!writer.reader().read_chunk({1, 1, 1}, bytes, 16) && got == std::vector<uint16_t>(8, 1027),
                "fill update reaches the writer reader");
        writer.reader().read_chunk({0, 0, 0}, bytes, 16);
        require(got[0] == a && got[1] == b && got[2] == 513, "fill update leaves stored chunks unchanged");
        must_fail([&] { writer.setFillValue(Json::object()); }, "invalid fill refused before writing");
        require(vcr::zarr::openArray(path.string(), {}).meta.raw == expected,
                "failed fill update leaves metadata unchanged");
    }
}

std::string fileBytes(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void shardEditing(const fs::path& root)
{
    for (bool end : {false, true}) for (bool crc : {false, true}) for (auto sep : {".", "/"}) {
        vcr::zarr::CreateOptions o;
        o.version = 3;
        o.shape = {5, 7, 9}; o.chunks = {2, 3, 4}; o.shardShape = {4, 6, 8};
        o.shardIndexEnd = end; o.shardIndexCrc = crc; o.separator = sep;
        o.compressor = "gzip"; o.fillValue = 3;
        const auto path = root / (std::string("edit-") + (end ? "end" : "start") +
                                 (crc ? "-crc" : "") + (sep[0] == '.' ? "-dot" : "-slash"));
        auto w = vcr::zarr::Writer::create(path, o);
        require(w.meta().chunks == o.chunks && w.meta().v3->shards == vcr::Index{2, 2, 2}, "logical and shard geometry");
        std::vector<uint8_t> expected(5 * 7 * 9);
        for (size_t i = 0; i < expected.size(); ++i) expected[i] = uint8_t(i % 251);
        w.writeRegion({0, 0, 0}, o.shape, expected.data());
        std::vector<uint8_t> patch(3 * 3 * 4, 253);
        w.writeRegion({1, 2, 3}, {3, 3, 4}, patch.data());
        for (int z = 1; z < 4; ++z) for (int y = 2; y < 5; ++y) for (int x = 3; x < 7; ++x)
            expected[(z * 7 + y) * 9 + x] = 253;
        require(read(w.reader(), {0, 0, 0}, o.shape, 1) == expected, "region patch crosses chunks and shards");
        require(w.chunksExist({0, 0, 0}, {2, 2, 2}), "complete chunk box spans shards");
        require(w.chunkPath({0, 0, 0}) == w.chunkPath({1, 1, 1}), "chunks share physical shard path");
        const auto& v3 = *w.meta().v3;
        const vcr::ShardLayout layout(v3.shards, v3.indexEnd, v3.indexCrc, w.meta().chunkBytes());
        std::vector<uint8_t> before, after;
        require(vcr::LocalShard(w.chunkPath({0, 0, 1}), layout).readEntry(1, before), "encoded neighbor exists");
        std::vector<uint8_t> fill(w.meta().chunkBytes(), 3);
        require(!w.writeChunkSkipEmpty({0, 0, 0}, fill.data(), fill.size()), "fill chunk omitted within shard");
        require(!w.chunksExist({0, 0, 0}, {2, 2, 2}), "partially populated shard makes box incomplete");
        require(!w.chunkExists({0, 0, 0}) && w.chunkExists({0, 0, 1}), "chunk existence uses index");
        require(vcr::LocalShard(w.chunkPath({0, 0, 1}), layout).readEntry(1, after) && after == before,
                "neighbor's encoded bytes survive editing unchanged");
        require(read(w.reader(), {0, 0, 0}, o.chunks, 1) == fill, "removed entry reads fill");
        require(!w.removeChunk({0, 0, 0}), "absent entry removal is a no-op");
        // A region is one rewrite per shard: stored chunks, omitted fill chunks and neighbors together.
        std::vector<uint8_t> block(4 * 3 * 4, 3);
        for (size_t i = 0; i < 2 * 3 * 4; ++i) block[i] = uint8_t(7 + i);
        w.writeRegion({0, 0, 0}, {4, 3, 4}, block.data(), true);
        require(w.chunkExists({0, 0, 0}) && !w.chunkExists({1, 0, 0}) && w.chunkExists({1, 1, 1}),
                "region stores, omits and keeps chunks of one shard");
        require(read(w.reader(), {0, 0, 0}, {4, 3, 4}, 1) == block, "region within a shard reads back");
        require(vcr::LocalShard(w.chunkPath({0, 0, 1}), layout).readEntry(1, after) && after == before,
                "region write keeps the neighbor's encoded bytes");
        require(w.writeChunkSkipEmpty({0, 0, 0}, fill.data(), fill.size()) == false && !w.chunkExists({0, 0, 0}),
                "chunk removed again");

        // Corrupt input cannot be silently overwritten or damage other chunks.
        const auto file = w.chunkPath({0, 0, 1});
        const auto valid = fileBytes(file);
        auto broken = valid;
        if (crc) broken[end ? broken.size() - 1 : layout.indexBytes - 1] ^= 1;
        else {
            const size_t indexStart = end ? broken.size() - layout.indexBytes : 0;
            // A present entry with an impossible offset.
            std::fill_n(broken.begin() + indexStart + 16, 8, char(255));
        }
        vcr::zarr::atomicWrite(file, broken);
        must_fail([&] { w.writeChunk({0, 0, 0}, fill.data(), fill.size()); }, "corrupt shard update refused");
        require(fileBytes(file) == broken, "failed update preserves original shard");
        must_fail([&] { w.removeChunk({0, 0, 1}); }, "corrupt shard deletion refused");
        vcr::zarr::atomicWrite(file, valid);
        for (int z = 0; z < 3; ++z) for (int y = 0; y < 3; ++y) for (int x = 0; x < 3; ++x)
            w.removeChunk({z, y, x});
        require(!fs::exists(file), "last chunk removal deletes shard");
        require(read(w.reader(), {0, 0, 0}, o.shape, 1) == std::vector<uint8_t>(expected.size(), 3), "all removed shards read fill");
        for (const auto& entry : fs::recursive_directory_iterator(path))
            require(entry.path().filename().string().find(".tmp.") == std::string::npos, "no temporary shard files left");
    }
    vcr::zarr::CreateOptions bad;
    bad.version = 3; bad.shape = {5, 5, 5}; bad.chunks = {2, 2, 2};
    for (const auto& shards : {vcr::Index{4, 4}, vcr::Index{4, 4, 5}, vcr::Index{0, 4, 4},
                              vcr::Index{INT64_MAX - 1, 4, 4}}) {
        bad.shardShape = shards;
        must_fail([&] { vcr::zarr::Writer::create(root / "bad-shards", bad); }, "invalid shard geometry refused");
        require(!fs::exists(root / "bad-shards"), "invalid geometry writes no files");
    }
    bad.version = 2; bad.shardShape = {4, 4, 4};
    must_fail([&] { vcr::zarr::Writer::create(root / "bad-shards", bad); }, "v2 shards refused");
}

void concurrentShards(const fs::path& root)
{
    vcr::zarr::CreateOptions o;
    o.version = 3; o.shape = {4, 4, 4}; o.chunks = {2, 2, 2}; o.shardShape = o.shape;
    o.compressor = "gzip";
    auto w = vcr::zarr::Writer::create(root / "concurrent", o);
    std::barrier ready(8);
    std::vector<std::future<void>> workers;
    for (int t = 0; t < 8; ++t) workers.push_back(std::async(std::launch::async, [&, t] {
        auto writer = vcr::zarr::Writer::open(t % 2 ? fs::relative(w.path()) : w.path());
        const vcr::Index key{t / 4, (t / 2) % 2, t % 2};
        std::vector<uint8_t> chunk(8);
        ready.arrive_and_wait();
        for (int repeat = 0; repeat < 20; ++repeat) {
            std::fill(chunk.begin(), chunk.end(), uint8_t(1 + t + 8 * repeat));
            writer.writeChunk(key, chunk.data(), chunk.size());
        }
    }));
    for (auto& worker : workers) worker.get();
    for (int t = 0; t < 8; ++t) {
        std::vector<uint8_t> chunk(8);
        require(w.reader().read_chunk({t / 4, (t / 2) % 2, t % 2}, chunk.data(), chunk.size()) &&
                chunk == std::vector<uint8_t>(8, uint8_t(1 + t + 8 * 19)), "concurrent distinct chunks retain every update");
    }
}
void pyramids(const fs::path& root)
{
    // A 2x2x1-style pyramid (Z kept) of an odd-shaped volume spanning output chunks.
    const auto dir = root / "pyramid";
    vcr::zarr::CreateOptions create;
    create.shape = {2, 7, 9};
    create.chunks = {2, 4, 4};
    create.compressor = "zstd";
    auto level0 = vcr::zarr::Writer::create(dir / "0", create);
    std::vector<std::uint8_t> voxels(2 * 7 * 9);
    for (std::size_t i = 0; i < voxels.size(); ++i)
        voxels[i] = std::uint8_t(i * 3);
    level0.writeRegion({0, 0, 0}, {2, 7, 9}, voxels.data());
    vcr::zarr::PyramidOptions options;
    options.levels = 2;
    options.factors = {1, 2, 2};
    vcr::zarr::createPyramidLevels(dir, create, options);
    require(vcr::zarr::Writer::open(dir / "1").meta().shape == vcr::Index({2, 4, 5}), "level 1 shape rounds up");
    require(vcr::zarr::Writer::open(dir / "2").meta().chunks == vcr::Index({2, 2, 3}), "chunks capped to the level");
    require(vcr::zarr::Writer::open(dir / "1").meta().codec() == level0.meta().codec(), "levels keep the codec");

    // Two disjoint chunk ranges write what one call would.
    vcr::zarr::writePyramidLevel(dir, 1, options, vcr::zarr::ChunkRange{{0, 0, 0}, {1, 1, 99}});
    vcr::zarr::writePyramidLevel(dir, 1, options, vcr::zarr::ChunkRange{{0, 1, 0}, {1, 99, 99}});
    vcr::zarr::writePyramidLevel(dir, 2, options);
    const auto at = [&](int z, int y, int x) { return int(voxels[std::size_t((z * 7 + y) * 9 + x)]); };
    const auto mean = [](int sum, int count) { return int(vcr::divide_round_half_even(std::uint64_t(sum), std::uint64_t(count))); };
    auto level1 = vcr::zarr::Writer::open(dir / "1");
    const auto one = read(level1.reader(), {0, 0, 0}, {2, 4, 5}, 1);
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 5; ++x) {
                int sum = 0, count = 0;
                for (int j = 2 * y; j < std::min(2 * y + 2, 7); ++j)
                    for (int i = 2 * x; i < std::min(2 * x + 2, 9); ++i) {
                        sum += at(z, j, i);
                        ++count;
                    }
                require(one[std::size_t((z * 4 + y) * 5 + x)] == mean(sum, count), "block mean, clipped at the edge");
            }
    require(vcr::divide_round_half_even(5, 2) == 2 && vcr::divide_round_half_even(7, 2) == 4 &&
                vcr::divide_round_half_even(11, 4) == 3,
            "integer means round to nearest, ties to even");
    require([&] { auto l2 = vcr::zarr::Writer::open(dir / "2"); return read(l2.reader(), {0, 0, 0}, {1, 1, 1}, 1).size() == 1; }(), "level 2 written");

    // Other dtypes, and chunks of pure fill are not stored.
    for (const std::string dtype : {"<u2", "<f4"}) {
        const auto other = root / ("pyramid" + dtype.substr(1));
        vcr::zarr::CreateOptions c;
        c.shape = {8, 8, 8};
        c.chunks = {2, 2, 4};
        c.dtype = dtype;
        c.compressor = "";
        auto base = vcr::zarr::Writer::create(other / "0", c);
        vcr::zarr::PyramidOptions cubes;
        cubes.levels = 1;
        vcr::zarr::createPyramidLevels(other, c, cubes);
        if (dtype == "<u2") {
            const std::vector<std::uint16_t> values(16, 1000);
            base.writeRegion({0, 0, 0}, {2, 2, 4}, reinterpret_cast<const std::uint8_t*>(values.data()));
        } else {
            const std::vector<float> values(16, 0.5f);
            base.writeRegion({0, 0, 0}, {2, 2, 4}, reinterpret_cast<const std::uint8_t*>(values.data()));
        }
        vcr::zarr::writePyramidLevel(other, 1, cubes);
        auto reduced = vcr::zarr::Writer::open(other / "1");
        require(reduced.chunkExists({0, 0, 0}), "a chunk with data is stored");
        const auto bytes = read(reduced.reader(), {0, 0, 0}, {1, 1, 1}, dtype == "<u2" ? 2 : 4);
        if (dtype == "<u2") {
            std::uint16_t value;
            std::memcpy(&value, bytes.data(), 2);
            require(value == 1000, "uint16 means");
        } else {
            float value;
            std::memcpy(&value, bytes.data(), 4);
            require(value == 0.5f, "float32 means");
        }
    }
    {
        auto reduced = vcr::zarr::Writer::open(root / "pyramidu2" / "1");
        require(!reduced.chunkExists({1, 1, 0}) && !reduced.chunkExists({0, 1, 0}), "chunks of fill stay absent");
    }

    // Multiscales attributes: the reader places the levels where the means sit.
    vcr::zarr::MultiscalesOptions ome;
    ome.levels = 2;
    ome.factors = {1, 2, 2};
    ome.scale = {3.0, 0.5, 0.5};
    ome.unit = "micrometer";
    vcr::zarr::writeAttributes(dir, {{"multiscales", Json::array({vcr::zarr::omeMultiscales(ome)})}});
    auto group = vcr::zarr::Group::open(dir.string(), {});
    require(group.levels() == std::vector<std::string>({"0", "1", "2"}), "multiscales list the levels");
    const auto placement = group.placement("2");
    require(placement.scale[0] == 1 && placement.scale[1] == 4 && placement.offset[0] == 0 && placement.offset[1] == 1.5,
            "a level 2 voxel covers 4 voxels in Y/X, centred on them, and keeps Z");
    require(group.multiscales().at(0).at("axes").at(1).at("unit") == "micrometer", "axes carry the unit");
}

}  // namespace

static void pyramidReductions(const fs::path& root)
{
    using namespace vcr::zarr;
    const auto dir = root / "reductions";
    CreateOptions create;
    create.shape = {2, 2, 3};
    create.chunks = {2, 2, 2};
    create.dtype = "<u4";
    create.cname = "zstd";
    create.shuffle = 2;
    create.separator = "/";
    auto level0 = Writer::create(dir / "0", create);
    const std::vector<std::uint32_t> voxels{7, 7, 9,  0, 5, 9,  5, 5, 0,  0, 0, 0};
    level0.writeRegion({0, 0, 0}, {2, 2, 3}, reinterpret_cast<const std::uint8_t*>(voxels.data()));

    const auto like = createOptionsLike(level0.meta());
    if (like.cname != "zstd" || like.shuffle != 2 || like.separator != "/" || like.dtype != "<u4" || like.shape != create.shape)
        throw std::runtime_error("createOptionsLike keeps the array's layout and codec");

    PyramidOptions options;
    options.levels = 1;
    const auto level1 = [&](Reduction reduction) {
        options.reduction = reduction;
        writePyramid(dir, options, true);
        auto written = Writer::open(dir / "1");
        if (written.meta().shape != vcr::Index({1, 1, 2}) || written.meta().compressor.value("cname", "") != "zstd")
            throw std::runtime_error("levels follow level 0");
        return read(written.reader(), {0, 0, 0}, {1, 1, 2}, 4);
    };
    const auto values = [](const std::vector<std::uint8_t>& bytes) {
        std::vector<std::uint32_t> out(bytes.size() / 4);
        std::memcpy(out.data(), bytes.data(), bytes.size());
        return out;
    };
    // First block {7,7,0,5, 5,5,0,0}: 5 three times beats 7 twice, zeros do not count.
    if (values(level1(Reduction::Mode)) != std::vector<std::uint32_t>{5, 9})
        throw std::runtime_error("mode is the most common nonzero value");
    if (values(level1(Reduction::Nearest)) != std::vector<std::uint32_t>{7, 9})
        throw std::runtime_error("nearest is the block's first voxel");
    bool refused = false;
    try {
        level1(Reduction::Mean);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    if (!refused)
        throw std::runtime_error("mean refuses uint32");

    // float16: stored as is; its elements read as numbers, its fill encodes.
    CreateOptions half;
    half.shape = {1};
    half.chunks = {1};
    half.dtype = "<f2";
    half.fillValue = 1.5;
    auto halves = Writer::create(root / "float16", half);
    if (halves.meta().fill != std::vector<std::uint8_t>{0x00, 0x3e})
        throw std::runtime_error("float16 fill is binary16");
    const vcr::ElementType type{'f', 2, false};
    const std::uint8_t subnormal[]{0x01, 0x00}, negative[]{0x00, 0xc0}, infinite[]{0x00, 0x7c};
    if (type.load(halves.meta().fill.data()) != 1.5 || type.load(subnormal) != std::ldexp(1.0, -24) || type.load(negative) != -2.0 ||
        !std::isinf(type.load(infinite)))
        throw std::runtime_error("float16 elements read as numbers");

    MultiscalesOptions ome;
    ome.levels = 1;
    ome.reduction = Reduction::Nearest;
    ome.axes = {"x", "z", "y"};
    const auto entry = omeMultiscales(ome);
    if (entry.at("axes").at(0).at("name") != "x" ||
        entry.at("datasets").at(1).at("coordinateTransformations").at(1).at("translation").at(0) != 0.0 ||
        entry.at("metadata").at("downsampling_method") != "nearest")
        throw std::runtime_error("nearest multiscales declare no translation");
}

// Bool arrays stored as bits: numcodecs' layout, unsharded and sharded, and in front of a compressor.
static void packbitsFilter(const fs::path& root)
{
    std::vector<uint8_t> data(2 * 5 * 3);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = i % 3 == 0 || i % 7 == 2;
    for (const std::string compressor : {"none", "blosc"}) {
        for (const int version : {2, 3}) {
            for (const bool sharded : {false, true}) {
                if (sharded && version == 2)
                    continue;
                vcr::zarr::CreateOptions options;
                options.shape = {2, 5, 3};
                options.chunks = {1, 5, 3};
                options.dtype = "|b1";
                options.fillValue = false;
                options.compressor = compressor;
                options.cname = "zstd";
                options.version = version;
                options.separator = "/";
                options.packbits = true;
                if (sharded)
                    options.shardShape = {2, 5, 3};
                const auto path = root / "packbits" / (compressor + std::to_string(version) + (sharded ? "s" : ""));
                auto writer = vcr::zarr::Writer::create(path, options);
                writer.writeRegion({0, 0, 0}, {2, 5, 3}, data.data());
                require(read(writer.reader(), {0, 0, 0}, {2, 5, 3}, 1) == data, "packbits round trip");
                vcr::zarr::OpenOptions open;
                auto opened = vcr::zarr::openArray(path, open);
                require(read(*opened.array, {0, 0, 0}, {2, 5, 3}, 1) == data, "packbits read through a new array");
                auto like = vcr::zarr::createOptionsLike(writer.meta());
                require(like.packbits, "createOptionsLike keeps packbits");
                if (compressor == "none" && !sharded) {
                    // 15 bits: one byte of padding count (1), then two bytes, first element in the high bit.
                    std::ifstream in(path / (version == 3 ? "c/0/0/0" : "0/0/0"), std::ios::binary);
                    std::vector<char> stored{std::istreambuf_iterator<char>(in), {}};
                    require(stored.size() == 3 && stored[0] == 1, "packbits layout");
                    require(uint8_t(stored[1]) >> 7 == data[0] && (uint8_t(stored[1]) >> 6 & 1) == data[1], "packbits bit order");
                }
            }
        }
    }
    vcr::zarr::CreateOptions wrong;
    wrong.shape = wrong.chunks = {4};
    wrong.dtype = "|u1";
    wrong.packbits = true;
    must_fail([&] { vcr::zarr::Writer::create(root / "packbits" / "u8", wrong); }, "packbits on uint8");
}

static void bytesCodecs()
{
    std::vector<uint8_t> data(4096);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = uint8_t(i / 16);
    for (const Json& compressor : {Json(nullptr), Json{{"id", "blosc"}, {"cname", "zstd"}, {"clevel", 1}, {"shuffle", 1}},
                                   Json{{"id", "zstd"}, {"level", 3}}, Json{{"id", "gzip"}, {"level", 1}}, Json{{"id", "lz4"}}}) {
        const auto encoded = vcr::zarr::compressBytes(compressor, data, 8);
        std::vector<uint8_t> decoded(data.size());
        vcr::zarr::decompressBytes(compressor, encoded, decoded);
        require(decoded == data, "bytes round trip " + compressor.dump());
        std::vector<uint8_t> small(data.size() - 1);
        must_fail([&] { vcr::zarr::decompressBytes(compressor, encoded, small); }, "wrong decoded size " + compressor.dump());
    }
    must_fail([&] { vcr::zarr::compressBytes(Json{{"id", "nonsense"}}, data); }, "unknown compressor");
}

static void generalOptions(const fs::path& root)
{
    using namespace vcr::zarr;
    CreateOptions options;
    options.shape = {4, 4};
    options.chunks = {2, 2};
    options.cname = "zstd";
    options.shuffle = 2;
    auto writer = Writer::create(root / "general" / "a", options);
    if (writer.meta().compressor.value("cname", "") != "zstd" || writer.meta().compressor.value("shuffle", 0) != 2)
        throw std::runtime_error("blosc options are kept");
    const std::vector<std::uint8_t> zeros(4, 0), ones(4, 1);
    writer.writeRegion({0, 0}, {2, 2}, ones.data());
    writer.writeRegion({2, 2}, {2, 2}, zeros.data(), true);
    if (!writer.chunkExists({0, 0}) || writer.chunkExists({1, 1}))
        throw std::runtime_error("skipEmpty does not store an all-fill chunk");
    options.overwrite = true;
    auto replaced = Writer::create(root / "general" / "a", options);
    if (replaced.chunkExists({0, 0}))
        throw std::runtime_error("overwrite removes stored chunks");
    createGroup(root / "general" / "g", Json{{"k", 1}});
    createGroup(root / "general" / "g");
    if (readAttributes(root / "general" / "g").value("k", 0) != 1)
        throw std::runtime_error("an existing group keeps its attributes");
    if (nodeChildren(root / "general") != std::vector<std::string>{"a", "g"})
        throw std::runtime_error("node children");
    if (!removeNode(root / "general" / "g") || removeNode(root / "general" / "g"))
        throw std::runtime_error("remove a node once");
}

// AWS's published example of signing a PUT ("Example: PUT Object", S3 API reference).
static void joinsLocations()
{
    require(vcr::joinLocation("https://example.test/source.zarr/?token=a%2Fb&order=1+2", "/2/.zarray") ==
                "https://example.test/source.zarr/2/.zarray?token=a%2Fb&order=1+2", "a query stays last, untouched");
    require(vcr::joinLocation("https://example.test/source.zarr", "metadata.json") ==
                "https://example.test/source.zarr/metadata.json", "plain join");
    require(vcr::joinLocation("/data/a?b#c", "0") == "/data/a?b#c/0", "a path keeps its ? and #");
    require(vcr::parentLocation("https://example.test/a/b.zarr/?token=x") == "https://example.test/a?token=x", "parent keeps the query");
    require(vcr::parentLocation("https://example.test") == "https://example.test", "nothing above a host");
    require(vcr::parentLocation("s3://bucket/k") == "s3://bucket", "bucket root");
    require(vcr::parentLocation("/data/a/b") == "/data/a" && vcr::parentLocation("/data/a?b#c") == "/data", "paths: ? and # are plain");
    require(vcr::zarr::s3Location("s3://b/k") == "s3://b/k", "s3 stays");
    require(vcr::zarr::s3Location("s3+eu-west-2://b/k") == "s3://b/k", "regional spelling");
    require(vcr::zarr::s3Location("https://b.s3.us-west-2.amazonaws.com/k/x") == "s3://b/k/x", "virtual host");
    require(vcr::zarr::s3Location("https://b.s3.amazonaws.com") == "s3://b", "bucket only");
    require(!vcr::zarr::s3Location("https://example.com/k") && !vcr::zarr::s3Location("/a/b"), "not S3");
    require(vcr::zarr::levelGroupLocation("s3://b/a/x.zarr/4?sig=y") == "s3://b/a/x.zarr?sig=y", "a numbered level of a .zarr");
    require(!vcr::zarr::levelGroupLocation("s3://b/a/x.zarr/4a") && !vcr::zarr::levelGroupLocation("s3://b/a/x.zarr") &&
                !vcr::zarr::levelGroupLocation("s3://b/a/x/4") && !vcr::zarr::levelGroupLocation("/no/such.dir/0"),
            "not a level: letters, no key, parent not a group");
}

static void storedChunks(const fs::path& root)
{
    using namespace vcr::zarr;
    const std::vector<std::uint8_t> one(16, 7);
    for (const int version : {2, 3}) {
        CreateOptions options;
        options.shape = {8, 8};
        options.chunks = {4, 4};
        options.dtype = "|u1";
        options.version = version;
        auto writer = Writer::create(root / ("stored" + std::to_string(version)), options);
        require(writer.storedChunks().empty(), "a new array stores nothing");
        writer.writeChunk({1, 0}, one.data(), one.size());
        writer.writeChunk({0, 1}, one.data(), one.size());
        require(writer.storedChunks() == std::vector<vcr::Index>{{0, 1}, {1, 0}}, "stored chunks in index order");
    }
    CreateOptions sharded;
    sharded.shape = {8, 8};
    sharded.chunks = {2, 2};
    sharded.dtype = "|u1";
    sharded.version = 3;
    sharded.shardShape = {4, 4};
    auto writer = Writer::create(root / "stored-sharded", sharded);
    const std::vector<std::uint8_t> small(4, 7);
    writer.writeChunk({1, 2}, small.data(), small.size());
    require(writer.storedChunks() == std::vector<vcr::Index>{{1, 2}}, "a shard lists the chunks it holds");
}

// Durable group, attribute and document writes: published whole, synced when asked, a
// failed write leaves no temporary, and temporaries are named .tmp.<process>.<thread>.
void durableWrites(const fs::path& root)
{
    using vcr::zarr::Durability;
    const auto dir = root / "durable";
    vcr::zarr::createGroup(dir, Json{{"k", 1}}, 2, {}, Durability::Fsync);
    require(vcr::zarr::readAttributes(dir) == Json{{"k", 1}}, "durable group attributes");
    require(fs::is_regular_file(dir / ".zgroup"), "durable group marker");
    vcr::zarr::writeAttributes(dir, Json{{"k", 2}}, {}, Durability::Fsync);
    require(vcr::zarr::readAttributes(dir) == Json{{"k", 2}}, "durable attributes replaced");
    vcr::zarr::atomicWrite(dir / "blob", std::string("abc"), Durability::Fsync);
    const char bytes[] = {'x', 'y'};
    vcr::zarr::atomicWrite(dir / "nested" / "bytes", bytes, 2, Durability::Fsync);
    std::ifstream in(dir / "nested" / "bytes", std::ios::binary);
    std::string read((std::istreambuf_iterator<char>(in)), {});
    require(read == "xy", "durable bytes");
    // A parent that is a file: the error propagates and no temporary stays behind.
    must_fail([&] { vcr::zarr::atomicWrite(dir / "blob" / "below", std::string("y"), Durability::Fsync); },
              "writing below a file fails");
    must_fail([&] { vcr::zarr::createGroup(dir / "blob" / "g", std::nullopt, 2, {}, Durability::Fsync); },
              "a group below a file fails");
    for (const auto& entry : fs::recursive_directory_iterator(dir))
        require(entry.path().filename().string().find(".tmp.") == std::string::npos,
                "no temporary left: " + entry.path().string());
    const auto temporary = vcr::temporary_path((dir / "t").string());
    const auto marker = temporary.rfind(".tmp.");
    require(marker != std::string::npos, "temporary marker");
    const auto suffix = temporary.substr(marker + 5);
    const auto dot = suffix.find('.');
    require(dot != std::string::npos && dot > 0 && dot + 1 < suffix.size() &&
                std::all_of(suffix.begin(), suffix.begin() + std::ptrdiff_t(dot), ::isdigit) &&
                std::all_of(suffix.begin() + std::ptrdiff_t(dot + 1), suffix.end(), ::isdigit),
            "temporary names are .tmp.<process>.<thread>: " + temporary);
}

void signsAwsPutExample()
{
    const vcr::S3Key key{"AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "", "us-east-1"};
    const auto headers = vcr::sigv4_headers(
        "PUT", "https://examplebucket.s3.amazonaws.com/test%24file.text", key, "20130524T000000Z",
        {{"date", "Fri, 24 May 2013 00:00:00 GMT"}, {"x-amz-storage-class", "REDUCED_REDUNDANCY"}},
        vcr::to_hex(vcr::Sha256::of("Welcome to Amazon S3.")));
    require(headers.back().first == "authorization" &&
                headers.back().second.ends_with("Signature=98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd"),
            "AWS PUT signature: " + headers.back().second);
}

void signsAwsGetExampleWithARange()
{
    // AWS's GET Object example; the Range header given as clients name it ("Range"): signed by its lowercase name
    const vcr::S3Key key{"AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "", "us-east-1"};
    const auto headers =
        vcr::sigv4_headers("GET", "https://examplebucket.s3.amazonaws.com/test.txt", key, "20130524T000000Z", {{"Range", "bytes=0-9"}});
    require(headers.back().first == "authorization" &&
                headers.back().second.find("SignedHeaders=host;range;x-amz-content-sha256;x-amz-date,") != std::string::npos &&
                headers.back().second.ends_with("Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"),
            "AWS GET signature: " + headers.back().second);
}

// Whole shards built by appending: the same reads as chunk-by-chunk writes, the same bytes whatever
// order the chunks come in, fill chunks left out, nothing published before commit.
void shardBuilder(const fs::path& root)
{
    for (bool end : {false, true}) for (bool crc : {false, true}) {
        vcr::zarr::CreateOptions o;
        o.version = 3;
        o.shape = {5, 7, 9}; o.chunks = {2, 3, 4}; o.shardShape = {4, 6, 8};
        o.shardIndexEnd = end; o.shardIndexCrc = crc; o.separator = "/";
        o.compressor = "gzip"; o.fillValue = 3;
        const std::string tag = std::string(end ? "end" : "start") + (crc ? "-crc" : "");
        auto reference = vcr::zarr::Writer::create(root / ("built-reference-" + tag), o);
        auto forward = vcr::zarr::Writer::create(root / ("built-forward-" + tag), o);
        auto backward = vcr::zarr::Writer::create(root / ("built-backward-" + tag), o);
        std::vector<uint8_t> volume(5 * 7 * 9);
        for (size_t i = 0; i < volume.size(); ++i) volume[i] = uint8_t((i * 7) % 251);
        // chunk {0, 1, 0} is all fill: no shard stores it
        for (int z = 0; z < 2; ++z) for (int y = 3; y < 6; ++y) for (int x = 0; x < 4; ++x)
            volume[(z * 7 + y) * 9 + x] = 3;
        reference.writeRegion({0, 0, 0}, o.shape, volume.data(), true);
        const auto chunkData = [&](const vcr::Index& c) {
            std::vector<uint8_t> out(reference.meta().chunkBytes(), 3);
            for (int z = 0; z < 2; ++z) for (int y = 0; y < 3; ++y) for (int x = 0; x < 4; ++x) {
                const auto gz = c[0] * 2 + z, gy = c[1] * 3 + y, gx = c[2] * 4 + x;
                if (gz < 5 && gy < 7 && gx < 9) out[(z * 3 + y) * 4 + x] = volume[(gz * 7 + gy) * 9 + gx];
            }
            return out;
        };
        for (const vcr::Index shard : {vcr::Index{0, 0, 0}, vcr::Index{0, 0, 1}, vcr::Index{0, 1, 0}, vcr::Index{0, 1, 1},
                                       vcr::Index{1, 0, 0}, vcr::Index{1, 0, 1}, vcr::Index{1, 1, 0}, vcr::Index{1, 1, 1}}) {
            auto f = forward.buildShard(shard);
            auto b = backward.buildShard(shard);
            std::vector<vcr::Index> chunks;
            const auto lo = f.firstChunk(), hi = f.endChunk();
            for (auto z = lo[0]; z < hi[0]; ++z) for (auto y = lo[1]; y < hi[1]; ++y) for (auto x = lo[2]; x < hi[2]; ++x)
                chunks.push_back({z, y, x});
            for (const auto& c : chunks) {
                const auto d = chunkData(c);
                f.put(c, d.data(), d.size());
            }
            for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) {
                const auto d = chunkData(*it);
                if (const auto payload = backward.encodeChunk(d.data(), d.size())) b.putEncoded(*it, *payload);
            }
            require(f.stored() == b.stored(), "both orders store the same chunks");
            require(!fs::exists(forward.chunkPath(lo)), "nothing published before commit");
            const auto n = f.commit();
            b.commit();
            require(n == b.stored(), "commit counts the stored chunks");
            require(fs::exists(forward.chunkPath(lo)) == (n > 0), "a shard without chunks is not stored");
            if (n) require(fileBytes(forward.chunkPath(lo)) == fileBytes(backward.chunkPath(lo)),
                           "a built shard's bytes do not depend on the order of its chunks");
        }
        require(read(forward.reader(), {0, 0, 0}, o.shape, 1) == volume, "built shards read back");
        require(read(backward.reader(), {0, 0, 0}, o.shape, 1) == volume, "built shards read back in any order");
        require(!forward.chunkExists({0, 1, 0}) && forward.chunkExists({0, 0, 0}), "fill chunk left out of a built shard");
        // A shard built with no chunk removes the stored one; an uncommitted one changes nothing.
        {
            auto keep = forward.buildShard({0, 0, 0});
            const auto d = chunkData({0, 0, 0});
            keep.put({0, 0, 0}, d.data(), d.size());
            must_fail([&] { keep.put({0, 0, 0}, d.data(), d.size()); }, "a chunk stored twice is refused");
            must_fail([&] { keep.put({2, 0, 0}, d.data(), d.size()); }, "a chunk outside the shard is refused");
        }
        require(read(forward.reader(), {0, 0, 0}, o.shape, 1) == volume, "an abandoned builder publishes nothing");
        forward.buildShard({0, 0, 0}).commit();
        require(!fs::exists(forward.chunkPath({0, 0, 0})), "an empty build removes the stored shard");
        for (const auto& dir : {forward.path(), backward.path()})
            for (const auto& entry : fs::recursive_directory_iterator(dir))
                require(entry.path().filename().string().find(".tmp.") == std::string::npos, "no spool files left");
    }
    vcr::zarr::CreateOptions plain;
    plain.version = 3; plain.shape = {4, 4, 4}; plain.chunks = {2, 2, 2}; plain.compressor = "gzip";
    auto unsharded = vcr::zarr::Writer::create(root / "built-unsharded", plain);
    must_fail([&] { unsharded.buildShard({0, 0, 0}); }, "an unsharded array has no shards to build");
}

// A sharded pyramid: every level keeps level 0's chunks, takes its own shard shape, is written a whole shard at a
// time with the same values as an unsharded one, and stores the vc-delta3d predictor in its codec metadata.
void shardedPyramids(const fs::path& root)
{
    vcr::zarr::CreateOptions plain;
    plain.shape = {13, 11, 9};
    plain.chunks = {2, 2, 2};
    plain.compressor = "vc-delta3d";
    plain.version = 3;
    plain.separator = "/";
    auto sharded = plain;
    sharded.shardShape = {4, 4, 4};
    sharded.delta3dPredictor = "fast";
    std::vector<std::uint8_t> voxels(13 * 11 * 9);
    for (std::size_t i = 0; i < voxels.size(); ++i)
        voxels[i] = (i % 17 == 3) ? 0 : std::uint8_t((i * 37) % 251);
    std::fill_n(voxels.begin(), 9 * 11 * 8, std::uint8_t(0));  // the first 8 slices are empty: level 1 has an empty shard
    vcr::zarr::PyramidOptions options;
    options.levels = 3;
    options.threads = 3;
    options.shardShapes = {{4, 4, 4}, {2, 2, 2}};  // level 3 takes level 0's
    for (const auto& [name, create] : {std::pair{"pyramid-plain", plain}, std::pair{"pyramid-sharded", sharded}}) {
        auto level0 = vcr::zarr::Writer::create(root / name / "0", create);
        level0.writeRegion({0, 0, 0}, create.shape, voxels.data(), true);
        auto o = options;
        if (create.shardShape.empty()) o.shardShapes.clear();
        vcr::zarr::createPyramidLevels(root / name, create, o);
        if (create.shardShape.empty()) {
            for (int l = 1; l <= 3; ++l) vcr::zarr::writePyramidLevel(root / name, l, o);
        } else {
            // level 1 in two ranges of whole shards (its chunk grid is 4 x 3 x 3, shards of 2 x 2 x 2 chunks)
            must_fail([&] { vcr::zarr::writePyramidLevel(root / name, 1, o, vcr::zarr::ChunkRange{{0, 0, 0}, {1, 99, 99}}); },
                      "a range splitting shards is refused");
            vcr::zarr::writePyramidLevel(root / name, 1, o, vcr::zarr::ChunkRange{{0, 0, 0}, {2, 99, 99}});
            vcr::zarr::writePyramidLevel(root / name, 1, o, vcr::zarr::ChunkRange{{2, 0, 0}, {99, 99, 99}});
            for (int l = 2; l <= 3; ++l) vcr::zarr::writePyramidLevel(root / name, l, o);
        }
    }
    const vcr::Index shards[] = {{2, 2, 2}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2}};
    for (int l = 0; l <= 3; ++l) {
        auto a = vcr::zarr::Writer::open(root / "pyramid-plain" / std::to_string(l));
        auto b = vcr::zarr::Writer::open(root / "pyramid-sharded" / std::to_string(l));
        require(b.meta().chunks == plain.chunks, "sharded levels keep level 0's chunks");
        require(b.meta().v3->shards == shards[l], "each level has its own shard shape");
        require(b.meta().compressor.value("predictor", "") == "fast", "the predictor is in the v3 codec metadata");
        require(a.meta().shape == b.meta().shape, "the same level shapes");
        require(read(a.reader(), {0, 0, 0}, a.meta().shape, 1) == read(b.reader(), {0, 0, 0}, b.meta().shape, 1),
                "a sharded pyramid holds the values of an unsharded one");
        if (l == 1) require(!b.chunkExists({0, 0, 0}) && !fs::exists(b.chunkPath({0, 0, 0})), "an all-fill shard is not stored");
    }
    // the 0.5 attributes
    vcr::zarr::MultiscalesOptions m;
    m.name = "/";
    m.levels = 2;
    m.scale = {2.4, 2.4, 2.4};
    m.unit = "micrometer";
    m.ngff = "0.5";
    const auto attrs = vcr::zarr::omeZarrAttributes(m);
    require(attrs.at("ome").at("version") == "0.5" && !attrs.at("ome").at("multiscales")[0].contains("version"),
            "0.5: the version beside the multiscales");
    const auto& level2 = attrs["ome"]["multiscales"][0]["datasets"][2]["coordinateTransformations"];
    require(std::abs(level2[0]["scale"][0].get<double>() - 9.6) < 1e-12 &&
                std::abs(level2[1]["translation"][0].get<double>() - 3.6) < 1e-12,
            "scale voxel * 2^l, translation the pooling offset (2^l - 1) / 2 voxels");
    m.ngff = "0.4";
    require(vcr::zarr::omeZarrAttributes(m).at("multiscales")[0].at("version") == "0.4", "0.4 as before");
}

#ifndef _WIN32
// Store::exists and Store::isNode on unsigned HTTP stores must use HEAD (0 GETs,
// 0 body bytes), follow redirects, and preserve 200/204/404/403/405/500 semantics.
void storeExistsUsesHead(const fs::path& root)
{
    const auto served = root / "head-served";
    const auto seg = served / "seg";
    fs::create_directories(seg);
    fs::create_directories(served / "node");
    fs::create_directories(served / "empty");
    {
        std::ofstream(seg / "meta.json") << R"({"type":"seg","format":"tifxyz","uuid":"head-test"})";
        const std::vector<char> bigTif(64 * 1024, 'X');
        for (const char* name : {"x.tif", "y.tif", "z.tif"}) {
            std::ofstream out(seg / name, std::ios::binary);
            out.write(bigTif.data(), std::streamsize(bigTif.size()));
        }
        std::ofstream(served / "node/.zarray")
            << R"({"zarr_format":2,"shape":[4,4,4],"chunks":[2,2,2],"dtype":"<u2","compressor":null,"filters":null,"fill_value":0,"order":"C"})";
    }

    vcr::test::LoopbackHttpServer server;
    server.setHandler([&](const vcr::test::LoopbackHttpServer::Request& req)
                          -> std::optional<vcr::test::LoopbackHttpServer::Response> {
        if (req.path == "/seg/no_content.tif")
            return vcr::test::LoopbackHttpServer::Response{204, "", {}, false};
        if (req.path == "/seg/forbidden.tif")
            return vcr::test::LoopbackHttpServer::Response{403, "denied", {}, false};
        if (req.path == "/seg/method_not_allowed.tif")
            return vcr::test::LoopbackHttpServer::Response{405, "no head", {}, false};
        if (req.path == "/seg/error.tif")
            return vcr::test::LoopbackHttpServer::Response{500, "boom", {}, false};
        if (req.path == "/seg/redirect.tif")
            return vcr::test::LoopbackHttpServer::Response{302, "", {{"Location", "/seg/x.tif"}}, false};
        return std::nullopt;
    });
    server.serveDirectory(served);

    const auto countMethods = [&] {
        std::size_t gets = 0, heads = 0;
        for (const auto& r : server.requests()) {
            if (r.method == "GET") ++gets;
            else if (r.method == "HEAD") ++heads;
        }
        return std::pair{gets, heads};
    };

    // 1. Store::exists on unsigned HTTP store: present files (200, 204), missing (404), redirect (302->200).
    server.clearRequests();
    const vcr::zarr::Store segStore(fs::path(server.url() + "/seg"), vcr::zarr::Access{});
    require(segStore.exists("meta.json"), "HEAD exists: meta.json");
    require(segStore.exists("x.tif"), "HEAD exists: x.tif");
    require(segStore.exists("y.tif"), "HEAD exists: y.tif");
    require(segStore.exists("z.tif"), "HEAD exists: z.tif");
    require(segStore.exists("no_content.tif"), "HEAD exists: 204 returns true");
    require(!segStore.exists("missing.tif"), "HEAD exists: 404 returns false");
    require(segStore.exists("redirect.tif"), "HEAD exists: 302 redirect followed");
    {
        const auto [gets, heads] = countMethods();
        require(gets == 0, "Store::exists must send 0 GET requests on HTTP store, got " + std::to_string(gets));
        require(heads == 8, "Store::exists expected 8 HEAD requests (6 direct + 2 via redirect), got " + std::to_string(heads));
    }

    // 2. Store::isNode uses HEAD and 0 GETs.
    server.clearRequests();
    const vcr::zarr::Store nodeStore(fs::path(server.url() + "/node"), vcr::zarr::Access{});
    const vcr::zarr::Store emptyStore(fs::path(server.url() + "/empty"), vcr::zarr::Access{});
    require(nodeStore.isNode(), "Store::isNode returns true when .zarray exists");
    require(!emptyStore.isNode(), "Store::isNode returns false when no Zarr metadata exists");
    {
        const auto [gets, heads] = countMethods();
        require(gets == 0, "Store::isNode must send 0 GET requests on HTTP store, got " + std::to_string(gets));
        require(heads == 5, "Store::isNode expected 5 HEAD requests (1 hit + 4 misses), got " + std::to_string(heads));
    }

    // 3. 403 throws HttpDenied (with anonymous hint); 405 and 500 throw std::runtime_error.
    server.clearRequests();
    bool denied = false;
    try {
        (void)segStore.exists("forbidden.tif");
    } catch (const vcr::HttpDenied& e) {
        denied = std::string(e.what()).find("requested anonymously") != std::string::npos;
    }
    require(denied, "Store::exists on 403 must throw HttpDenied with anonymous hint");
    {
        const auto [gets, heads] = countMethods();
        require(gets == 0 && heads == 1, "403 check sent 1 HEAD and 0 GETs");
    }

    server.clearRequests();
    bool notAllowed = false;
    try {
        (void)segStore.exists("method_not_allowed.tif");
    } catch (const vcr::HttpDenied&) {
        require(false, "405 must not throw HttpDenied");
    } catch (const std::runtime_error& e) {
        notAllowed = std::string(e.what()).find("HTTP 405") != std::string::npos;
    }
    require(notAllowed, "Store::exists on 405 must throw std::runtime_error");
    {
        const auto [gets, heads] = countMethods();
        require(gets == 0 && heads == 1, "405 check sent 1 HEAD and 0 GETs");
    }

    server.clearRequests();
    bool serverError = false;
    try {
        (void)segStore.exists("error.tif");
    } catch (const vcr::HttpDenied&) {
        require(false, "500 must not throw HttpDenied");
    } catch (const std::runtime_error&) {
        serverError = true;
    }
    require(serverError, "Store::exists on 500 must throw std::runtime_error");
    {
        const auto [gets, heads] = countMethods();
        require(gets == 0 && heads >= 1, "500 check sent only HEAD requests");
    }
}
#endif

int main()
{
    const auto root = fs::temp_directory_path() /
                      ("vc-reader-writer-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{root};
    try {
        fs::create_directories(root);
        generalOptions(root);
        joinsLocations();
        storedChunks(root);
        pyramidReductions(root);
        packbitsFilter(root);
        bytesCodecs();
        delta3dPredictors(root);
        for (int version : {2, 3}) {
            const auto dir = root / std::to_string(version);
            codecs(dir, version);
            editing(dir, version);
            mutableChunks(dir, version);
        }
        signsAwsPutExample();
        signsAwsGetExampleWithARange();
        durableWrites(root);
        v3Metadata(root);
        codecs(root / "sharded-codecs", 3, true);
        mutableChunks(root / "sharded-mutable", 3, true);
        shardEditing(root);
        shardBuilder(root);
        concurrentShards(root);
        pyramids(root);
        shardedPyramids(root);
#ifndef _WIN32
        storeExistsUsesHead(root);
#endif
        std::cout << "every codec round-trips; skip-empty, regions, attributes and validation passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
