// The native opener: metadata parsing, local arrays and OME-Zarr groups, and
// remote (sftp://) arrays with decoded and VC3D disk caches, online and offline.
#include "vc_reader/zarr.hpp"
#include "../../src/cpp/zarr/files.hpp"
#include "vc_reader/array.hpp"
#include "vc_reader/zarr_write.hpp"
#include "sftp_fixture.hpp"
#include "../support/LoopbackHttpServer.hpp"

#include <vc_delta3d/codec.hpp>

#include <algorithm>
#include <iterator>
#include <limits>
#include <span>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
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

void write_file(const fs::path& path, const std::vector<uint8_t>& bytes)
{
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
}

void write_text(const fs::path& path, const std::string& text)
{
    fs::create_directories(path.parent_path());
    std::ofstream(path) << text;
}

// 4^3 uint16 little-endian volume in 2^3 chunks; chunk (1,1,1) is absent (fill 7).
std::vector<uint16_t> volume()
{
    std::vector<uint16_t> v(64);
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = uint16_t(1000 + i);
    return v;
}

std::vector<uint8_t> chunk_bytes(const std::vector<uint16_t>& v, int cz, int cy, int cx, uint16_t add = 0)
{
    std::vector<uint8_t> out;
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x) {
                const uint16_t value = v[((cz * 2 + z) * 4 + cy * 2 + y) * 4 + cx * 2 + x] + add;
                out.push_back(uint8_t(value & 255));
                out.push_back(uint8_t(value >> 8));
            }
    return out;
}

const std::string kZarray = R"({"zarr_format":2,"shape":[4,4,4],"chunks":[2,2,2],"dtype":"<u2",)"
                            R"("compressor":null,"filters":null,"fill_value":7,"order":"C"})";

// An OME-Zarr group with levels "0" (the volume) and "1" (2^3, every value 9).
void write_group(const fs::path& group, const std::vector<uint16_t>& v)
{
    write_text(group / ".zgroup", R"({"zarr_format":2})");
    write_text(group / ".zattrs", R"({"multiscales":[{"datasets":[{"path":"0"},{"path":"1"}]}]})");
    write_text(group / "0/.zarray", kZarray);
    for (int cz = 0; cz < 2; ++cz)
        for (int cy = 0; cy < 2; ++cy)
            for (int cx = 0; cx < 2; ++cx)
                if (cz + cy + cx < 3)
                    write_file(group / "0" / (std::to_string(cz) + "." + std::to_string(cy) + "." + std::to_string(cx)),
                               chunk_bytes(v, cz, cy, cx));
    write_text(group / "1/.zarray", R"({"zarr_format":2,"shape":[2,2,2],"chunks":[2,2,2],"dtype":"<u2",)"
                                    R"("compressor":null,"filters":null,"fill_value":7,"order":"C"})");
    write_file(group / "1/0.0.0", std::vector<uint8_t>(16, 0));
    std::vector<uint8_t> nines;
    for (int i = 0; i < 8; ++i) {
        nines.push_back(9);
        nines.push_back(0);
    }
    write_file(group / "1/0.0.0", nines);
}

std::vector<uint16_t> read_all(vcr::Array& array)
{
    std::vector<uint16_t> out(64);
    array.read_many({{0, 0, 0}}, {{4, 4, 4}}, {reinterpret_cast<uint8_t*>(out.data())});
    return out;
}

void expect_volume(const std::vector<uint16_t>& got, const std::vector<uint16_t>& v, const std::string& what,
                   uint16_t add = 0)
{
    for (int z = 0; z < 4; ++z)
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x) {
                const size_t i = (z * 4 + y) * 4 + x;
                const uint16_t want = z >= 2 && y >= 2 && x >= 2 ? 7 : uint16_t(v[i] + add);
                require(got[i] == want, what + ": voxel " + std::to_string(i) + " is " + std::to_string(got[i]) +
                                            ", expected " + std::to_string(want));
            }
}

void metadata()
{
    auto m = vcr::zarr::parseArrayMeta(Json::parse(kZarray));
    require(m.dtype == "<u2" && m.itemsize() == 2 && !m.type.swap && m.chunkBytes() == 16, "v2 dtype");
    require(m.fill == std::vector<uint8_t>{7, 0} && m.codec().empty() && !m.v3, "v2 fill and codec");
    const auto delta3dAxis = [](const std::string& shape, const std::string& axis) {
        return vcr::zarr::parseArrayMeta(Json::parse(
                   R"({"zarr_format":2,"shape":)" + shape + R"(,"chunks":)" + shape +
                   R"(,"dtype":"|u1","compressor":{"id":"vc-delta3d","quant":1,"channel_axis":)" + axis +
                   R"(},"filters":null,"fill_value":0,"order":"C"})"))
            .delta3dChannelAxis();
    };
    require(delta3dAxis("[2,4,4,4]", "\"first\"") == "first" && delta3dAxis("[4,4,4,2]", "\"last\"") == "last",
            "a 4-D vc-delta3d channel axis");
    require(delta3dAxis("[4,4,4]", "\"first\"").empty() && delta3dAxis("[2,4,4,4]", "null").empty(),
            "no channel axis for 3-D chunks or a null axis");
    require(m.decodedZarray()["compressor"].is_null(), "decoded layout");
    require(m.delta3dZarray()["compressor"]["id"] == "vc-delta3d", "delta3d layout");

    auto big = vcr::zarr::parseArrayMeta(Json::parse(
        R"({"zarr_format":2,"shape":[2],"chunks":[2],"dtype":">f4","compressor":{"id":"zlib"},"filters":null,"fill_value":"NaN","order":"C"})"));
    require(big.type.swap && big.type.kind == 'f' && std::isnan(big.type.load(big.fill.data())), "big-endian NaN fill");
    require(big.codec() == "zlib", "zlib codec id");

    auto v3 = vcr::zarr::parseArrayMeta(Json::parse(
        R"({"zarr_format":3,"node_type":"array","shape":[4,4],"data_type":"float32",)"
        R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4]}},)"
        R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":"0x3f800000",)"
        R"("codecs":[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2],)"
        R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"gzip","configuration":{"level":1}}],)"
        R"("index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}]}}],)"
        R"("attributes":{"note":"x"},"dimension_names":["y","x"]})"));
    require(v3.v3 && v3.v3->shards == vcr::Index{2, 2} && v3.v3->indexCrc && v3.v3->prefix == "c/", "v3 shards");
    require(v3.type.load(v3.fill.data()) == 1.0 && v3.codec() == "gzip", "v3 hex fill and codec");

    auto unsupported = vcr::zarr::parseArrayMeta(Json::parse(
        R"({"zarr_format":2,"shape":[2],"chunks":[2],"dtype":"|u1","compressor":{"id":"bz2"},"filters":null,"fill_value":0,"order":"C"})"));
    must_fail([&] { (void)unsupported.codec(); }, "unsupported compressor must be refused when decoding");
    must_fail([] { vcr::zarr::parseArrayMeta(Json::parse(R"({"zarr_format":2,"shape":[2],"chunks":[2],"dtype":"|O","fill_value":0})")); },
              "object dtype");
}

void localShards(const fs::path& root, bool remote = false)
{
    for (bool end : {false, true}) for (bool crc : {false, true}) {
        const auto path = root / (std::string("shard-") + (end ? "end" : "start") + (crc ? "-crc" : ""));
        const vcr::ShardLayout layout({1, 1, 2}, end, crc, 2);
        auto fixture = [&](bool firstPresent) {
            std::vector<uint8_t> index(layout.indexBytes, 255), body;
            auto put = [&](size_t at, uint64_t value, int count) {
                for (int i = 0; i < count; ++i) index[at + i] = uint8_t(value >> (8 * i));
            };
            if (firstPresent) {
                put(0, end ? 0 : layout.indexBytes, 8);
                put(8, 2, 8);
                body = {1, 2};
            }
            put(16, body.size() + (end ? 0 : layout.indexBytes), 8);
            put(24, 2, 8);
            body.insert(body.end(), firstPresent ? std::initializer_list<uint8_t>{9, 10}
                                                : std::initializer_list<uint8_t>{7, 8});
            if (crc) put(index.size() - 4, vcr::crc32c(index.data(), index.size() - 4), 4);
            if (end) body.insert(body.end(), index.begin(), index.end());
            else body.insert(body.begin(), index.begin(), index.end());
            return std::string(reinterpret_cast<const char*>(body.data()), body.size());
        };
        vcr::zarr::atomicWrite(path, fixture(false));
        vcr::LocalShard snapshot(path, layout);
        vcr::zarr::atomicWrite(path, fixture(true));
        std::vector<uint8_t> got;
        require(!snapshot.readEntry(0, got), "snapshot retains missing entry");
        require(snapshot.readEntry(1, got) && got == std::vector<uint8_t>{7, 8},
                "index and payload use one file snapshot across replacement");
        require(vcr::LocalShard(path, layout).readEntry(1, got) && got == std::vector<uint8_t>{9, 10},
                "new shard reader sees replacement");
        std::atomic<uint64_t> requests{0}, bytes{0};
        std::unique_ptr<vcr::HttpClient> client;
        if (remote) client = std::make_unique<vcr::HttpClient>(vcr::HttpOptions{});
        vcr::ZarrStorage storage(remote ? sftp_fixture::url(root) : root.string(), "", ".", {1, 1, 2},
                                 end, crc, 2, client.get(), requests, bytes);
        vcr::zarr::atomicWrite(root / "0.0.0", fixture(true));
        require(storage.read("0.0.1", got) && got == std::vector<uint8_t>{9, 10}, "storage shard read");
        require(storage.read("0.0.0", got) && got == std::vector<uint8_t>{1, 2}, "second shard entry read");
        if (remote) require(requests == 3, "remote shard reuses its validated index");
        auto broken = fixture(true);
        broken.resize(3);
        vcr::zarr::atomicWrite(path, broken);
        must_fail([&] { vcr::LocalShard(path, layout); }, "truncated index refused");
        if (crc) {
            broken = fixture(true);
            broken[end ? broken.size() - 1 : layout.indexBytes - 1] ^= 1;
            vcr::zarr::atomicWrite(path, broken);
            must_fail([&] { vcr::LocalShard(path, layout); }, "corrupt index CRC refused");
        }
    }
}

void local(const fs::path& root, const std::vector<uint16_t>& v)
{
    const auto group = root / "local.zarr";
    write_group(group, v);
    auto g = vcr::zarr::Group::open(group.string(), {});
    require(g.levels() == std::vector<std::string>{"0", "1"}, "multiscales levels");
    auto level0 = g.array("0");
    expect_volume(read_all(*level0.array), v, "local level 0");
    require(level0.meta.shape == vcr::Index{2 * 2, 4, 4}, "level shape");
    auto level1 = vcr::zarr::openArray((group / "1").string(), {});
    uint16_t one[8];
    level1.array->read_many({{0, 0, 0}}, {{2, 2, 2}}, {reinterpret_cast<uint8_t*>(one)});
    require(one[0] == 9 && one[7] == 9, "direct level open");
    require(!g.node("2") && g.node("1")->first == vcr::zarr::Group::NodeKind::Array, "child lookup");
    require(g.arrayMeta("1")->shape == vcr::Index{2, 2, 2} && g.arrayMeta("1")->dtype == level1.meta.dtype,
            "a level's metadata without opening it");
    require(!g.arrayMeta("2"), "no metadata for an absent child");
    must_fail([&] { g.node("../x"); }, "path traversal refused");

    // Without multiscales, levels are the consecutive arrays "0", "1", ...
    write_text(group / ".zattrs", "{}");
    require(vcr::zarr::Group::open(group.string(), {}).levels().size() == 2, "plain numbered levels");
}

void sparseLevels(const fs::path& root)
{
    const auto path = root / "sparse.zarr";
    write_text(path / "3/.zarray", kZarray);
    write_text(path / "10/.zarray", kZarray);
    auto group = vcr::zarr::Group::open(path.string(), {});
    require(group.levels() == std::vector<std::string>{"3", "10"}, "implicit sparse group numeric order");
    auto selected = vcr::zarr::openPyramidLevel(path.string(), 10, {});
    require(selected.location == (path / "10").string(), "sparse physical selection");
    must_fail([&] { vcr::zarr::openPyramidLevel(path.string(), 0, {}); }, "sparse levels must not rebase");
    {
        const auto levels = vcr::zarr::pyramidLevels(path.string(), {});
        require(levels.size() == 2 && levels[0].level == 3 && levels[1].level == 10 && levels[1].path == "10",
                "pyramid levels keep their physical numbers");
        require(levels[0].meta.shape == vcr::Index{4,4,4}, "pyramid level metadata");
        const auto root = vcr::zarr::pyramidLevels((path / "3").string(), {});
        require(root.size() == 1 && root[0].level == 0 && root[0].path.empty(), "root array is level zero");
    }
    must_fail([&] { vcr::zarr::openPyramidLevel(path.string(), -1, {}); }, "negative level refused");
    require(vcr::zarr::openPyramidLevel((path / "3").string(), 0, {}).meta.shape == vcr::Index{4,4,4},
            "root array selection");
    must_fail([&] { vcr::zarr::openPyramidLevel((path / "3").string(), 1, {}); }, "root has only level zero");

    write_text(path / ".zattrs", R"({"multiscales":[{"datasets":[{"path":"10"},{"path":"3"}]}]})");
    require(vcr::zarr::openPyramidLevel(path.string(), 3, {}).location == (path / "3").string(),
            "numeric OME paths retain physical level");
    write_text(path / ".zattrs", R"({"multiscales":[{"datasets":[{"path":"3"},{"path":"03"}]}]})");
    must_fail([&] { vcr::zarr::openPyramidLevel(path.string(), 3, {}); }, "duplicate numeric levels refused");
    write_text(path / "coarse/.zarray", kZarray);
    write_text(path / ".zattrs", R"({"multiscales":[{"datasets":[{"path":"3"},{"path":"coarse"}]}]})");
    require(vcr::zarr::openPyramidLevel(path.string(), 1, {}).location == (path / "coarse").string(),
            "named OME levels use advertised order");

    // A remote store shows the same sparse topology without a directory
    // listing. Only the selected level is opened, never its siblings.
    const auto served = root / "sparse-remote";
    write_text(served / "sparse/.zgroup", R"({"zarr_format":2})");
    write_text(served / "sparse/3/.zarray", kZarray);
    write_text(served / "indexed/.zgroup", R"({"zarr_format":2})");
    write_text(served / "indexed/.zmetadata", Json{{"metadata", {{"3/.zarray", Json::parse(kZarray)},
                                                              {"10/.zarray", Json::parse(kZarray)},
                                                              {"10/.zattrs", Json::object()}}}}.dump());
    vcr::test::LoopbackHttpServer server;
    server.serveDirectory(served);
    const auto requested = [&](const std::string& path) {
        for (const auto& request : server.requests())
            if (request.path == path)
                return true;
        return false;
    };
    vcr::zarr::OpenOptions options;
    auto remote = vcr::zarr::openPyramidLevel(server.url() + "/sparse", 3, options, 5);
    require(remote.meta.shape == vcr::Index{4,4,4}, "remote bounded sparse probing");
    require(requested("/sparse/3/.zarray") && !requested("/sparse/5/.zarray"), "remote probing respects limit");
    // Consolidated metadata answers for the children: none of them is asked for.
    auto indexed = vcr::zarr::Group::open(server.url() + "/indexed", options);
    require(indexed.levels() == std::vector<std::string>{"3", "10"}, "consolidated sparse discovery");
    for (const auto& request : server.requests())
        require(!request.path.starts_with("/indexed/3") && !request.path.starts_with("/indexed/10"),
                "no child metadata is fetched under consolidated metadata");

    const auto v3path = root / "sparse-v3.zarr";
    vcr::zarr::CreateOptions create;
    create.version = 3; create.shape = {4,4,4}; create.chunks = {2,2,2};
    auto writer = vcr::zarr::Writer::create(v3path / "4", create);
    require(vcr::zarr::openPyramidLevel(v3path.string(), 4, {}).meta.v3.has_value(), "v3 sparse level");
    require(vcr::zarr::openPyramidLevel(writer.path().string(), 0, {}).meta.v3.has_value(), "v3 root array");
}

void expect_placement(const vcr::zarr::LevelPlacement& p, std::array<double, 3> scale, std::array<double, 3> offset,
                      const std::string& what)
{
    for (int a = 0; a < 3; ++a)
        if (std::abs(p.scale[a] - scale[a]) > 1e-12 || std::abs(p.offset[a] - offset[a]) > 1e-12)
            throw std::runtime_error(what + ": axis " + std::to_string(a) + " is scale " + std::to_string(p.scale[a]) +
                                     " offset " + std::to_string(p.offset[a]));
}

// Pyramid levels are placed in level-0 voxels. Scale-only levels are block-reduced
// (centred at (s - 1) / 2, as every Open Data 2x2x2-mean pyramid is); a declared
// translation wins.
void levelPlacement(const fs::path& root)
{
    const auto path = root / "placement.zarr";
    write_text(path / ".zgroup", R"({"zarr_format":2})");
    for (const char* level : {"0", "1", "3"})
        write_text(path / level / ".zarray", kZarray);
    auto placed = [&](const std::string& attrs, const std::string& level) {
        write_text(path / ".zattrs", attrs);
        return vcr::zarr::Group::open(path.string(), {}).placement(level);
    };

    // Numbered levels without OME metadata.
    write_text(path / ".zattrs", "{}");
    expect_placement(vcr::zarr::openPyramidLevel(path.string(), 1, {}).placement, {2, 2, 2}, {.5, .5, .5}, "numbered L1");
    expect_placement(vcr::zarr::openPyramidLevel(path.string(), 3, {}).placement, {8, 8, 8}, {3.5, 3.5, 3.5}, "numbered L3");
    expect_placement(vcr::zarr::openPyramidLevel(path.string(), 0, {}).placement, {1, 1, 1}, {0, 0, 0}, "numbered L0");
    expect_placement(vcr::zarr::openArray((path / "1").string(), {}).placement, {1, 1, 1}, {0, 0, 0},
                     "a directly opened array is not a pyramid level");

    // Scale only, in micrometres, as the Scroll 1 metadata declares.
    const std::string scaleOnly = R"({"multiscales":[{"axes":[{"name":"z","type":"space"},{"name":"y","type":"space"},)"
        R"({"name":"x","type":"space"}],"datasets":[)"
        R"({"path":"0","coordinateTransformations":[{"type":"scale","scale":[2.4,2.4,2.4]}]},)"
        R"({"path":"1","coordinateTransformations":[{"type":"scale","scale":[4.8,4.8,4.8]}]},)"
        R"({"path":"3","coordinateTransformations":[{"type":"scale","scale":[19.2,19.2,9.6]}]}]}]})";
    expect_placement(placed(scaleOnly, "1"), {2, 2, 2}, {.5, .5, .5}, "scale-only L1");
    expect_placement(placed(scaleOnly, "3"), {8, 8, 4}, {3.5, 3.5, 1.5}, "anisotropic scale-only L3");
    expect_placement(vcr::zarr::Group::open(path.string(), {}).array("3").placement, {8, 8, 4}, {3.5, 3.5, 1.5},
                     "Group::array places its level");
    expect_placement(placed(scaleOnly, "0"), {1, 1, 1}, {0, 0, 0}, "scale-only L0");
    {
        const auto levels = vcr::zarr::pyramidLevels(path.string(), {});
        require(levels.size() == 3 && levels[2].level == 3, "pyramidLevels numbers the levels");
        expect_placement(levels[2].placement, {8, 8, 4}, {3.5, 3.5, 1.5}, "pyramidLevels places each level");
        expect_placement(levels[0].placement, {1, 1, 1}, {0, 0, 0}, "pyramidLevels places level 0");
    }

    // A declared translation is honoured, relative to level 0's.
    const std::string translated = R"({"multiscales":[{"axes":["z","y","x"],"datasets":[)"
        R"({"path":"0","coordinateTransformations":[{"type":"scale","scale":[2,2,2]},{"type":"translation","translation":[10,20,30]}]},)"
        R"({"path":"1","coordinateTransformations":[{"type":"scale","scale":[4,4,4]},{"type":"translation","translation":[10,20,30]}]},)"
        R"({"path":"3","coordinateTransformations":[{"type":"scale","scale":[16,16,16]}]}]}]})";
    expect_placement(placed(translated, "1"), {2, 2, 2}, {0, 0, 0}, "explicit zero relative translation");
    expect_placement(placed(translated, "3"), {8, 8, 8}, {3.5, 3.5, 3.5}, "missing translation follows level 0's");

    // Non-spatial leading axes, and OME before 0.4 without transformations.
    const std::string channels = R"({"multiscales":[{"axes":[{"name":"c","type":"channel"},"z","y","x"],"datasets":[)"
        R"({"path":"0","coordinateTransformations":[{"type":"scale","scale":[1,1,1,1]}]},)"
        R"({"path":"1","coordinateTransformations":[{"type":"scale","scale":[1,2,2,2]}]}]}]})";
    expect_placement(placed(channels, "1"), {2, 2, 2}, {.5, .5, .5}, "channel axis skipped");
    const std::string legacy = R"({"multiscales":[{"datasets":[{"path":"0"},{"path":"1"},{"path":"3"}]}]})";
    expect_placement(placed(legacy, "3"), {4, 4, 4}, {1.5, 1.5, 1.5}, "untransformed datasets halve in order");
    expect_placement(placed(legacy, "missing"), {1, 1, 1}, {0, 0, 0}, "not a level");

    must_fail([&] { placed(R"({"multiscales":[{"datasets":[{"path":"0","coordinateTransformations":[{"type":"path","path":"t"}]},)"
                           R"({"path":"1"}]}]})", "1"); }, "unsupported transformation refused");
    must_fail([&] { placed(R"({"multiscales":[{"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1,0,1]}]},)"
                           R"({"path":"1"}]}]})", "1"); }, "nonpositive scale refused");

    const auto p = placed(scaleOnly, "1");
    require(p.toLevel0(0, 3) == 6.5 && p.fromLevel0(0, 6.5) == 3, "placement maps both ways");
}

void remote(const fs::path& root, const std::vector<uint16_t>& v)
{
    const auto group = root / "remote.zarr";
    write_group(group, v);
    const auto groupUrl = sftp_fixture::url(group);
    const auto cache = root / "cache";

    // Online with a decoded cache: chunks are fetched and appended.
    vcr::zarr::OpenOptions options;
    options.cacheDirs = {cache.string()};
    {
        auto g = vcr::zarr::Group::open(groupUrl, options);
        auto a = g.array("0");
        require(a.layers.size() == 1 && a.layers[0].kind == "decoded" && a.writer == 0, "new decoded cache");
        expect_volume(read_all(*a.array), v, "remote online");
        a.array->flush();
        require(a.array->stats().remote_fetches.load() > 0, "chunks were fetched");
    }
    const auto decoded = vcr::zarr::decodedCachePath(cache, sftp_fixture::url(group / "0"));
    require(fs::exists(decoded / ".zarray") && fs::exists(decoded / "0.0.0") && fs::exists(decoded / "1.1.1.missing"),
            "decoded cache files and missing markers written");
    // The store's own documents are kept in the node's folder, apart from the cache array's.
    require(fs::exists(vcr::zarr::decodedCachePath(cache, groupUrl) / ".vc_reader_source" / ".zattrs"),
            "group metadata cached");
    require(fs::exists(decoded / ".vc_reader_source" / ".zarray"), "array metadata cached");

    // Offline: metadata and chunks only from the caches, even with the source gone.
    {
        const vcr::zarr::Store sftpStore(groupUrl, {});
        require(sftpStore.exists(".zgroup"), "sftp Store::exists returns true for present object");
        require(!sftpStore.exists("does_not_exist"), "sftp Store::exists returns false for absent object");
    }
    fs::rename(group, root / "moved.zarr");
    options.offline = true;
    {
        auto g = vcr::zarr::Group::open(groupUrl, options);
        require(g.levels() == std::vector<std::string>{"0", "1"}, "offline group levels");
        auto a = g.array("0");
        expect_volume(read_all(*a.array), v, "remote offline");
        require(a.array->stats().remote_fetches.load() == 0, "offline never fetches");
        must_fail([&] { vcr::zarr::openArray(sftp_fixture::url(group / "1"), options); },
                  "offline array without a cache is a cache miss");
    }
    fs::rename(root / "moved.zarr", group);

    // Under a free-space floor nothing is cached and nothing cached is removed.
    {
        // A cache that holds one chunk of the array and the marker of its missing
        // one, so the rest has to be fetched.
        vcr::zarr::OpenOptions partOptions;
        partOptions.cacheDirs = {(root / "floor-cache").string()};
        {
            auto a = vcr::zarr::Group::open(groupUrl, partOptions).array("0");
            std::vector<uint16_t> first(8), missing(8);
            a.array->read_many({{0, 0, 0}, {2, 2, 2}}, {{2, 2, 2}, {2, 2, 2}},
                               {reinterpret_cast<uint8_t*>(first.data()), reinterpret_cast<uint8_t*>(missing.data())});
            a.array->flush();
        }
        const auto part = vcr::zarr::decodedCachePath(root / "floor-cache", sftp_fixture::url(group / "0"));
        const auto files=[&] {
            std::vector<std::string> names;
            for(const auto& file:fs::directory_iterator(part))
                names.push_back(file.path().filename().string());
            std::sort(names.begin(),names.end());
            return names;
        };
        const auto before=files();
        auto floorOptions=partOptions;
        floorOptions.cacheMaxBytes=std::numeric_limits<std::int64_t>::max();
        floorOptions.cacheMinFreeBytes=std::numeric_limits<std::int64_t>::max()/2;
        auto a=vcr::zarr::Group::open(groupUrl,floorOptions).array("0");
        const auto budget=vcr::zarr::diskBudget(a.layers[0].budgetRoot,std::nullopt);
        const auto accounted=budget->total_bytes();
        expect_volume(read_all(*a.array),v,"read under a free-space floor");
        a.array->flush();
        require(a.array->last_write_error().empty(),"skipped cache writes are not errors");
        require(budget->low_space(),"the budget reports low space");
        require(files()==before && budget->total_bytes()==accounted,"low space neither writes nor deletes");
        budget->set_min_free_bytes(0);
    }

    // Cached chunks that do not fit the array (a corrupt or foreign cache folder) are refused:
    // here the cache folder of another array of the same name, read by a later process.
    write_text(group / "0/.zarray", R"({"zarr_format":2,"shape":[4,4,6],"chunks":[2,2,2],"dtype":"<u2",)"
                                    R"("compressor":null,"filters":null,"fill_value":7,"order":"C"})");
    options.offline = false;
    vcr::zarr::detail::dropRememberedSourceDocuments();
    std::vector<fs::path> kept;
    for (const auto& entry : fs::recursive_directory_iterator(cache))
        if (entry.path().filename() == ".vc_reader_source")
            kept.push_back(entry.path());
    for (const auto& folder : kept)
        fs::remove_all(folder);
    must_fail([&] { vcr::zarr::Group::open(groupUrl, options).array("0"); }, "a foreign decoded cache refused");
}

// Runs `f`, which must throw std::invalid_argument saying `expected`.
template <class F>
void must_refuse(F&& f, const std::string& expected, const std::string& message)
{
    try {
        f();
    } catch (const std::invalid_argument& e) {
        require(std::string(e.what()).find(expected) != std::string::npos,
                message + ": refused for another reason: " + e.what());
        return;
    }
    throw std::runtime_error(message);
}

// A vc-delta3d source served over HTTP, behind decoded caches that store vc-delta3d.
struct Delta3dCase {
    std::string name;
    vcr::Index shape, chunks;
    std::string dtype, channelAxis;  // channelAxis: "first", "last", or "" for 3-D chunks
};

std::vector<uint8_t> case_bytes(const Delta3dCase& c)
{
    std::size_t n = std::stoul(c.dtype.substr(2));
    for (const auto extent : c.shape)
        n *= std::size_t(extent);
    std::vector<uint8_t> data(n);
    for (size_t i = 0; i < n; ++i)
        data[i] = uint8_t((i * 37 + i / 97 * 11) % 251);
    return data;
}

// The bytes of `data` (C order over `shape`, `itemsize`-byte elements) in the box [start, start + extent).
std::vector<uint8_t> box_bytes(const std::vector<uint8_t>& data, const vcr::Index& shape, std::size_t itemsize,
                               const vcr::Index& start, const vcr::Index& extent)
{
    std::vector<uint8_t> out;
    for (std::int64_t a = 0; a < extent[0]; ++a)
        for (std::int64_t b = 0; b < extent[1]; ++b)
            for (std::int64_t c = 0; c < extent[2]; ++c)
                for (std::int64_t d = 0; d < extent[3]; ++d) {
                    const auto i = (((start[0] + a) * shape[1] + start[1] + b) * shape[2] + start[2] + c) * shape[3] +
                                   start[3] + d;
                    out.insert(out.end(), data.begin() + i * itemsize, data.begin() + (i + 1) * itemsize);
                }
    return out;
}

// A raw copy of a 4-D source's .zarray and one of its chunks (a download into the cache folder):
// the reader keeps the cache's vc-delta3d with its channel axis, appends what it fetches in that
// format, and reads it back offline. Then compressCache on an empty folder makes such a cache.
void channelDelta3dCase(const fs::path& root, vcr::test::LoopbackHttpServer& server, const Delta3dCase& c)
{
    const auto source = root / "channel-served" / (c.name + ".zarr");
    vcr::zarr::CreateOptions create;
    create.shape = c.shape;
    create.chunks = c.chunks;
    create.dtype = c.dtype;
    create.compressor = "vc-delta3d";
    create.channelAxis = c.channelAxis;
    create.separator = "/";
    const auto itemsize = std::size_t(std::stoul(c.dtype.substr(2)));
    const auto data = case_bytes(c);
    vcr::zarr::Writer::create(source, create).writeRegion({0, 0, 0, 0}, c.shape, data.data());
    const auto url = server.url() + "/" + c.name + ".zarr";
    std::int64_t chunks = 1;
    for (size_t i = 0; i < 4; ++i)
        chunks *= (c.shape[i] + c.chunks[i] - 1) / c.chunks[i];
    // One channel, the second, of the whole array.
    const size_t channelDim = c.channelAxis == "last" ? 3 : 0;
    vcr::Index oneStart(4, 0), oneExtent = c.shape;
    oneStart[channelDim] = 1;
    oneExtent[channelDim] = 1;
    const auto oneChannel = box_bytes(data, c.shape, itemsize, oneStart, oneExtent);
    const auto check = [&](vcr::Array& array, const std::string& what) {
        std::vector<uint8_t> all(data.size()), one(oneChannel.size());
        array.read_many({vcr::Index(4, 0), oneStart}, {c.shape, oneExtent}, {all.data(), one.data()});
        require(all == data, c.name + ": " + what + " reads the source");
        require(one == oneChannel, c.name + ": " + what + " reads one channel");
    };

    const auto seeded = root / ("channel-seeded-" + c.name);
    const auto seededArray = vcr::zarr::decodedCachePath(seeded, url);
    fs::create_directories(seededArray / "0/0/0");
    fs::copy_file(source / ".zarray", seededArray / ".zarray");
    fs::copy_file(source / "0/0/0/0", seededArray / "0/0/0/0");
    vcr::zarr::OpenOptions options;
    options.cacheDirs = {seeded.string()};
    {
        auto a = vcr::zarr::openArray(url, options);
        require(a.writer == 0 && a.layers.size() == 1, c.name + ": the seeded cache is the writer");
        require(a.layers[0].stored.delta3dChannelAxis() == c.channelAxis, c.name + ": the seeded cache keeps its axis");
        check(*a.array, "a seeded cache");
        a.array->flush();
        require(a.array->last_write_error().empty(), c.name + ": chunks are written to the seeded cache");
        require(a.array->stats().remote_fetches.load() == std::uint64_t(chunks - 1),
                c.name + ": every chunk but the seeded one is fetched once");
    }
    // The last chunk was fetched and written: a frame of the array's channels, in its layout.
    {
        std::string key;
        for (size_t i = 0; i < 4; ++i)
            key += (i ? "/" : "") + std::to_string((c.shape[i] + c.chunks[i] - 1) / c.chunks[i] - 1);
        std::ifstream in(seededArray / key, std::ios::binary);
        const std::vector<uint8_t> frame{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        require(vc_delta3d::channelCount(std::as_bytes(std::span(frame))) == std::size_t(c.chunks[channelDim]),
                c.name + ": a written chunk holds the array's channels");
    }
    auto offline = options;
    offline.offline = true;
    {
        auto a = vcr::zarr::openArray(url, offline);
        check(*a.array, "the seeded cache offline");
    }

    vcr::zarr::OpenOptions compressed;
    compressed.cacheDirs = {(root / ("channel-compressed-" + c.name)).string()};
    compressed.compressCache = true;
    {
        auto a = vcr::zarr::openArray(url, compressed);
        require(a.writer == 0, c.name + ": a compressed cache is created");
        const auto& stored = a.layers[0].stored;
        require(stored.codec() == "vc-delta3d" && stored.delta3dChannelAxis() == c.channelAxis &&
                    stored.dtype == a.meta.dtype,
                c.name + ": the compressed cache stores the source's axis and dtype");
        check(*a.array, "a compressed cache");
        a.array->flush();
        require(a.array->last_write_error().empty(), c.name + ": chunks are written to the compressed cache");
    }
    offline = compressed;
    offline.offline = true;
    {
        auto a = vcr::zarr::openArray(url, offline);
        check(*a.array, "the compressed cache offline");
    }
}

// Compact Lasagna stores [C,Z,Y,X] uint8 chunks with channel_axis "first".
void channelDelta3dCaches(const fs::path& root)
{
    vcr::test::LoopbackHttpServer server;
    server.serveDirectory(root / "channel-served");
    channelDelta3dCase(root, server, {"first-u1", {2, 5, 6, 7}, {2, 4, 4, 4}, "|u1", "first"});
    channelDelta3dCase(root, server, {"last-u2", {5, 6, 7, 3}, {4, 4, 4, 3}, "<u2", "last"});
    channelDelta3dCase(root, server, {"first-be-u2", {3, 5, 4, 6}, {3, 4, 4, 4}, ">u2", "first"});

    // A 4-D vc-delta3d cache stating another byte order than the source is another array.
    const auto flipped = root / "channel-flipped";
    const auto beUrl = server.url() + "/first-be-u2.zarr";
    auto beZarray = Json::parse(std::ifstream(root / "channel-served" / "first-be-u2.zarr" / ".zarray"));
    beZarray["dtype"] = "<u2";
    write_text(vcr::zarr::decodedCachePath(flipped, beUrl) / ".zarray", beZarray.dump());
    vcr::zarr::OpenOptions flippedOptions;
    flippedOptions.cacheDirs = {flipped.string()};
    must_refuse([&] { vcr::zarr::openArray(beUrl, flippedOptions); }, "holds a different array",
                "a 4-D vc-delta3d cache in another byte order is refused");

    // A 3-D vc-delta3d cache whose .zarray states "channel_axis": null still serves as one.
    const auto source3 = root / "channel-served" / "plain3.zarr";
    vcr::zarr::CreateOptions create3;
    create3.shape = {4, 4, 4};
    create3.chunks = {2, 2, 2};
    create3.compressor = "vc-delta3d";
    std::vector<uint8_t> data3(64);
    for (size_t i = 0; i < data3.size(); ++i)
        data3[i] = uint8_t(i * 7);
    vcr::zarr::Writer::create(source3, create3).writeRegion({0, 0, 0}, create3.shape, data3.data());
    const auto url3 = server.url() + "/plain3.zarr";
    const auto nullAxis = root / "channel-null-axis";
    auto zarray = Json::parse(std::ifstream(source3 / ".zarray"));
    zarray["compressor"]["channel_axis"] = nullptr;
    write_text(vcr::zarr::decodedCachePath(nullAxis, url3) / ".zarray", zarray.dump());
    vcr::zarr::OpenOptions nullOptions;
    nullOptions.cacheDirs = {nullAxis.string()};
    {
        auto a = vcr::zarr::openArray(url3, nullOptions);
        require(a.writer == 0, "a 3-D cache with a null channel_axis is the writer");
        std::vector<uint8_t> out(64);
        a.array->read_many({{0, 0, 0}}, {create3.shape}, {out.data()});
        require(out == data3, "a 3-D cache with a null channel_axis reads the source");
        a.array->flush();
        require(a.array->last_write_error().empty(), "3-D chunks are written beside a null channel_axis");
    }

    // A 4-D source without a vc-delta3d channel axis has none to keep: compressCache refuses it.
    vcr::zarr::CreateOptions plain;
    plain.shape = {2, 4, 4, 4};
    plain.chunks = {2, 2, 2, 2};
    plain.compressor = "";
    vcr::zarr::Writer::create(root / "channel-served" / "plain4.zarr", plain);
    vcr::zarr::OpenOptions plainOptions;
    plainOptions.cacheDirs = {(root / "channel-plain").string()};
    plainOptions.compressCache = true;
    must_refuse([&] { vcr::zarr::openArray(server.url() + "/plain4.zarr", plainOptions); }, "compress_cache needs",
                "compressCache refuses 4-D chunks without a channel axis");
}
}  // namespace

// vc3dCacheRoot resolves as VC3D does: cache.json first, then the INI, then what exists.
void vc3dRoot(const fs::path& root)
{
    const auto config = root / "vc3d-config";
    fs::create_directories(config);
    setenv("VC3D_CONFIG_DIR", config.c_str(), 1);
    struct Unset { ~Unset() { unsetenv("VC3D_CONFIG_DIR"); } } unset;
    const auto iniRoot = root / "ini-cache";
    fs::create_directories(iniRoot);
    write_text(config / "VC3D.ini", "[viewer]\nremote_cache_dir=" + iniRoot.string() + "\n");
    require(vcr::zarr::vc3dCacheRoot() == iniRoot, "the INI's remote_cache_dir");
    const auto configured = root / "configured-cache" / "not-created";
    write_text(config / "cache.json", "{\"version\":1,\"root\":\"" + configured.string() + "\"}");
    require(vcr::zarr::vc3dCacheRoot() == configured.lexically_normal(), "cache.json beats the INI, created or not");
    write_text(config / "cache.json", "{\"version\":2,\"root\":\"" + configured.string() + "\"}");
    must_fail([] { vcr::zarr::vc3dCacheRoot(); }, "an unsupported cache.json version");
    write_text(config / "cache.json", "{\"version\":1,\"root\":\"relative\"}");
    must_fail([] { vcr::zarr::vc3dCacheRoot(); }, "a relative cache.json root");
    fs::remove(config / "cache.json");
    write_text(config / "cache.json", "{\"version\":1}");
    must_fail([] { vcr::zarr::vc3dCacheRoot(); }, "a cache.json without a root");
    must_fail([] { vcr::zarr::selectedVc3dCacheRoot(); }, "a writer sees a malformed cache.json too");
    write_text(config / "cache.json", "{\"version\":1,");
    must_fail([] { vcr::zarr::vc3dCacheRoot(); }, "a cache.json that is not JSON is an error, not skipped");
    fs::remove(config / "cache.json");
    require(vcr::zarr::vc3dCacheRoot() == iniRoot, "without cache.json the INI again");
    require(vcr::zarr::vc3dConfigDirectory() == config, "VC3D_CONFIG_DIR names the configuration directory");

    // A writer gets the first choice even before it exists; nothing is created.
    write_text(config / "cache.json", "{\"version\":1,\"root\":\"" + configured.string() + "\"}");
    require(vcr::zarr::selectedVc3dCacheRoot() == configured.lexically_normal(), "a writer takes cache.json's root");
    require(!fs::exists(configured), "selecting creates nothing");
    fs::remove(config / "cache.json");
    const auto uncreated = root / "ini cache \"quoted\"";
    write_text(config / "VC3D.ini", "; settings\n[other]\nremote_cache_dir=/wrong\n[viewer]\nremote_cache_dir=\"" +
                                        root.string() + "/ini cache \\\"quoted\\\"\"\n");
    require(vcr::zarr::selectedVc3dCacheRoot() == uncreated, "a writer takes the INI's quoted, escaped directory");
    require(!fs::exists(uncreated), "selecting creates nothing");
    require(vcr::zarr::vc3dCacheRoot() != uncreated, "finding a cache skips what does not exist");
}

// declaredPlacement reports a level's own OME transform, which levelPlacement makes relative.
void declaredOmePlacement()
{
    const auto attributes = vcr::zarr::Json::parse(R"({"multiscales":[{"axes":["z","y","x"],"datasets":[
        {"path":"0","coordinateTransformations":[{"type":"scale","scale":[2,3,4]},{"type":"translation","translation":[5,6,7]}]},
        {"path":"1","coordinateTransformations":[{"type":"scale","scale":[4,6,8]}]},
        {"path":"2"}]}]})");
    const auto level0 = vcr::zarr::declaredPlacement(attributes, "0");
    require(level0.scale == std::array<double, 3>{2, 3, 4}, "level 0's declared scale");
    require(level0.offset == std::array<double, 3>{5, 6, 7}, "level 0's declared translation");
    require(vcr::zarr::declaredPlacement(attributes, "1").scale == std::array<double, 3>{4, 6, 8}, "a level's declared scale, not relative");
    const vcr::zarr::LevelPlacement identity;
    for (const auto& [document, path] : {std::pair(attributes, "2"), std::pair(attributes, "9"), std::pair(vcr::zarr::Json::object(), "0")}) {
        const auto placement = vcr::zarr::declaredPlacement(document, path);
        require(placement.scale == identity.scale && placement.offset == identity.offset, "the identity when nothing is declared");
    }
}

int main(int argc, char** argv)
{
    if (const int status = sftp_fixture::run_as_ssh(argc, argv); status >= 0)
        return status;
    const auto root = fs::temp_directory_path() /
                      ("vc-reader-zarr-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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
        const auto v = volume();
        metadata();
        localShards(root);
        local(root, v);
        vc3dRoot(root);
        declaredOmePlacement();
        sparseLevels(root);
        levelPlacement(root);
        channelDelta3dCaches(root);
        if (!sftp_fixture::install(root)) {
            std::cout << "metadata and local groups passed; no OpenSSH sftp-server for remote cases\n";
            return 0;
        }
        remote(root, v);
        localShards(root, true);
        std::cout << "metadata, local groups, remote decoded/VC3D caches online and offline passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
