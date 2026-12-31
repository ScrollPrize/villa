// The files of a remote store are kept like its chunks: read once from the
// store, then from this process and the disk caches. Checked against a real
// HTTP server, by the requests it received.
#include "vc_reader/catalog.hpp"
#include "vc_reader/zarr.hpp"
#include "vc_reader/zarr_metadata.hpp"
#include "vc_reader/zarr_write.hpp"

#include "../../src/cpp/zarr/files.hpp"
#include "../support/Checks.hpp"
#include "../support/LoopbackHttpServer.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using namespace vcr::zarr;
using vcr::test::LoopbackHttpServer;
using vcr::test::array;
using vcr::test::raises;
using vcr::test::require;
using vcr::test::write;

namespace {
// GET requests the server received for a path.
int asked(const LoopbackHttpServer& server, const std::string& path)
{
    int count = 0;
    for (const auto& request : server.requests())
        if (request.method == "GET" && request.path == path)
            ++count;
    return count;
}

int askedAll(const LoopbackHttpServer& server)
{
    return int(server.requests().size());
}

// A pyramid a.zarr with levels 0 and 1, and a v3 array beside it.
void makeStore(const fs::path& store)
{
    write(store / "a.zarr" / ".zgroup", R"({"zarr_format": 2})");
    write(store / "a.zarr" / ".zattrs", R"({"multiscales": [{"axes": ["z", "y", "x"], "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
        {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [2, 2, 2]}]}]}]})");
    array(store / "a.zarr" / "0");
    array(store / "a.zarr" / "1");
    write(store / "a.zarr" / "0" / ".zattrs", R"({"note": "zero"})");
    array(store / "a.zarr-backup" / "0");
    write(store / "v3" / "zarr.json", R"({"zarr_format": 3, "node_type": "array", "shape": [2, 2, 2],
        "data_type": "uint8", "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}, "fill_value": 0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "attributes": {}})");
}

void arrays(const fs::path& root)
{
    const auto store = root / "store";
    makeStore(store);
    LoopbackHttpServer server;
    server.serveDirectory(store);
    const std::string url = server.url() + "/a.zarr/0";
    OpenOptions options;
    options.cacheDirs = {(root / "cache").string()};

    require(readArrayDocument(url, options).has_value(), "a remote array is read");
    require(asked(server, "/a.zarr/0/.zarray") == 1, "the first open asks once");
    require(readArrayDocument(url, options).has_value() && openArray(url, options).meta.shape == vcr::Index{2, 2, 2} &&
            asked(server, "/a.zarr/0/.zarray") == 1, "later opens ask nothing");
    require(fs::is_regular_file(decodedCachePath(root / "cache", url) / ".vc_reader_source" / ".zarray"),
            "kept in the array's own cache folder");

    // A later process finds it on disk.
    detail::dropRememberedSourceDocuments();
    require(readArrayDocument(url, options).has_value() && asked(server, "/a.zarr/0/.zarray") == 1,
            "a later process reads the disk copy");

    // Attributes are a file of the store like any other.
    {
        auto opened = openArray(url, options);
        require(arrayAttributes(opened, options).value("note", "") == "zero", "attributes");
        auto again = openArray(url, options);
        require(arrayAttributes(again, options).value("note", "") == "zero" && asked(server, "/a.zarr/0/.zattrs") == 1,
                "attributes are asked for once");
    }

    // Offline is the same without the store.
    detail::dropRememberedSourceDocuments();
    auto offline = options;
    offline.offline = true;
    const auto before = askedAll(server);
    require(readArrayDocument(url, offline).has_value() && askedAll(server) == before, "offline reads what is kept");
    auto cold = offline;
    cold.cacheDirs = {(root / "empty-cache").string()};
    fs::create_directories(root / "empty-cache");
    detail::dropRememberedSourceDocuments();
    require(!readArrayDocument(url, cold) && raises<vcr::CacheMiss>([&] { openArray(url, cold); }) && askedAll(server) == before,
            "offline without a kept copy is a cache miss, and asks nothing");

    // What the store does not have is kept too, like a missing chunk.
    const std::string missing = server.url() + "/a.zarr/9";
    require(!readArrayDocument(missing, options), "a missing array");
    require(asked(server, "/a.zarr/9/.zarray") == 1 && asked(server, "/a.zarr/9/zarr.json") == 1, "both documents were asked for");
    require(!readArrayDocument(missing, options) && asked(server, "/a.zarr/9/.zarray") == 1 &&
            asked(server, "/a.zarr/9/zarr.json") == 1, "a missing array is not asked for again");
    require(fs::exists(decodedCachePath(root / "cache", missing) / ".vc_reader_source" / ".zarray.missing"),
            "marked missing on disk");
    detail::dropRememberedSourceDocuments();
    require(!readArrayDocument(missing, options) && asked(server, "/a.zarr/9/.zarray") == 1,
            "nor by a later process");

    // A v3 array is asked for its v2 document once, ever.
    const std::string v3 = server.url() + "/v3";
    require(readArrayDocument(v3, options).has_value(), "a v3 array");
    require(asked(server, "/v3/.zarray") == 1 && asked(server, "/v3/zarr.json") == 1, "v2 first, then v3");
    detail::dropRememberedSourceDocuments();
    require(readArrayDocument(v3, options).has_value() && asked(server, "/v3/.zarray") == 1 &&
            asked(server, "/v3/zarr.json") == 1, "both come from disk afterwards");

    // Without cache directories only this process keeps what it read.
    OpenOptions memory;
    detail::dropRememberedSourceDocuments();
    require(readArrayDocument(url, memory).has_value() && readArrayDocument(url, memory).has_value() &&
            asked(server, "/a.zarr/0/.zarray") == 2, "no cache directory: this process remembers");
    detail::dropRememberedSourceDocuments();
    require(readArrayDocument(url, memory).has_value() && asked(server, "/a.zarr/0/.zarray") == 3,
            "and a later process asks again");
}

// A failed request is never taken for an answer.
void failures(const fs::path& root)
{
    const auto store = root / "failing-store";
    array(store / "f.zarr" / "0");
    LoopbackHttpServer server;
    server.serveDirectory(store);
    bool denied = true;
    server.setHandler([&](const LoopbackHttpServer::Request&) -> std::optional<LoopbackHttpServer::Response> {
        if (!denied)
            return std::nullopt;
        LoopbackHttpServer::Response response;
        response.status = 403;
        return response;
    });
    const std::string url = server.url() + "/f.zarr/0";
    OpenOptions options;
    options.cacheDirs = {(root / "failing-cache").string()};
    require(raises<std::exception>([&] { readArrayDocument(url, options); }), "a refused request is an error");
    require(!fs::exists(decodedCachePath(root / "failing-cache", url) / ".vc_reader_source"), "and nothing is kept");
    denied = false;
    require(readArrayDocument(url, options).has_value(), "the next read asks again and succeeds");
}

// A pyramid opened once is not asked for anything again, missing levels included.
void pyramids(const fs::path& root)
{
    const auto store = root / "pyramid-store";
    makeStore(store);
    LoopbackHttpServer server;
    server.serveDirectory(store);
    const std::string url = server.url() + "/a.zarr";
    OpenOptions options;
    options.cacheDirs = {(root / "pyramid-cache").string()};
    require(pyramidLevels(url, options).size() == 2, "first read of the pyramid");
    const auto first = askedAll(server);
    require(first > 0, "the first read asks");
    require(pyramidLevels(url, options).size() == 2 && askedAll(server) == first, "the pyramid is not asked for again");
    require(openPyramidLevel(url, 1, options).meta.shape == vcr::Index{2, 2, 2} && askedAll(server) == first,
            "its levels open without a request");
    detail::dropRememberedSourceDocuments();
    require(pyramidLevels(url, options).size() == 2 && askedAll(server) == first, "nor by a later process");
    auto offline = options;
    offline.offline = true;
    detail::dropRememberedSourceDocuments();
    require(Group::open(url, offline).levels() == std::vector<std::string>{"0", "1"} && askedAll(server) == first,
            "offline lists the levels from what is kept");
}

// A group with consolidated metadata (.zmetadata). An array's own documents
// decide; one the store publishes only in a group's consolidated metadata is
// looked up there, also offline once the group's metadata is kept.
void consolidated(const fs::path& root)
{
    const auto store = root / "consolidated-store";
    makeStore(store);
    // nested/0 is published only in the root's consolidated metadata.
    array(store / "a.zarr" / "nested" / "0");
    write(store / "a.zarr" / "nested" / "0" / ".zattrs", R"({"note": "nested"})");
    write(store / "a.zarr" / "nested" / ".zgroup", R"({"zarr_format": 2})");
    Json metadata = Json::object();
    for (const char* name : {".zgroup", ".zattrs", "0/.zarray", "0/.zattrs", "1/.zarray", "nested/.zgroup",
                             "nested/0/.zarray", "nested/0/.zattrs"})
        metadata[name] = *detail::readJsonFile(store / "a.zarr" / name);
    write(store / "a.zarr" / ".zmetadata", Json({{"metadata", metadata}, {"zarr_consolidated_format", 1}}).dump());
    fs::remove(store / "a.zarr" / "nested" / "0" / ".zarray");
    fs::remove(store / "a.zarr" / "nested" / "0" / ".zattrs");
    LoopbackHttpServer server;
    server.serveDirectory(store);
    bool denyConsolidated = false;
    server.setHandler([&](const LoopbackHttpServer::Request& request) -> std::optional<LoopbackHttpServer::Response> {
        if (!denyConsolidated || !request.path.ends_with("/.zmetadata"))
            return std::nullopt;
        LoopbackHttpServer::Response response;
        response.status = 403;  // as S3 answers for a missing object without s3:ListBucket
        return response;
    });
    const std::string url = server.url() + "/a.zarr";
    OpenOptions options;
    options.cacheDirs = {(root / "consolidated-cache").string()};

    denyConsolidated = true;
    require(openArray(url + "/1", options).meta.shape == vcr::Index{2, 2, 2} && asked(server, "/a.zarr/.zmetadata") == 0,
            "an array with its own documents opens from them, without asking for its group's consolidated metadata");
    denyConsolidated = false;

    // Asked for directly before the group was read: its own documents are kept as missing.
    auto nested = openArray(url + "/nested/0", options);
    require(nested.meta.shape == vcr::Index{2, 2, 2} && arrayAttributes(nested, options).value("note", "") == "nested",
            "an array published only in consolidated metadata opens by its own location, with its attributes");
    require(asked(server, "/a.zarr/nested/.zmetadata") == 1 && asked(server, "/a.zarr/.zmetadata") == 1,
            "found in the nearest group above it that has consolidated metadata");

    auto group = Group::open(url, options);
    require(group.array("0").meta.shape == vcr::Index{2, 2, 2} && group.array("nested/0").meta.shape == vcr::Index{2, 2, 2},
            "the group opens its arrays from its consolidated metadata");
    require(asked(server, "/a.zarr/0/.zarray") == 0, "and asks for no array's own document");
    const auto read = askedAll(server);
    auto offline = options;
    offline.offline = true;
    detail::dropRememberedSourceDocuments();
    auto level = openArray(url + "/0", offline);
    require(level.meta.shape == vcr::Index{2, 2, 2} && arrayAttributes(level, offline).value("note", "") == "zero",
            "offline, a level the group read opens by its own location, with its attributes");
    auto again = openArray(url + "/nested/0", offline);
    require(again.meta.shape == vcr::Index{2, 2, 2} && arrayAttributes(again, offline).value("note", "") == "nested",
            "so does the array published only in consolidated metadata");
    require(askedAll(server) == read, "from what was kept");

    // A local store's own documents are read at every open: a writer's change is seen at once, whatever its
    // consolidated metadata still states.
    const auto local = (store / "a.zarr").string();
    auto writer = Writer::open(store / "a.zarr" / "0");
    writer.setFillValue(7);
    require(readArrayDocument(local + "/0")->at("fill_value") == 7, "a local reopen sees the writer's new fill value");
}

// A store's sidecar files are kept the same way; the volume's metadata is
// computed from them at every call and stored nowhere of its own.
void sidecars(const fs::path& root)
{
    const auto store = root / "sidecar-store";
    makeStore(store);
    write(store / "a.zarr" / "meta.json", R"({"voxelsize": 2.5})");
    LoopbackHttpServer server;
    server.serveDirectory(store);
    const std::string url = server.url() + "/a.zarr";
    OpenOptions options;
    options.cacheDirs = {(root / "sidecar-cache").string()};

    require(volumeMetadata(url, options).voxelSizeUm == 2.5, "the store's sidecar");
    require(asked(server, "/a.zarr/meta.json") == 1, "asked for once");
    require(volumeMetadata(url + "/1", options).voxelSizeUm == 2.5 && asked(server, "/a.zarr/meta.json") == 1,
            "a level reads its store's sidecar, from what is kept");
    require(storeVoxelSizeUm(url, options) == 2.5 && asked(server, "/a.zarr/meta.json") == 1, "the sidecar reader shares it");
    const auto folder = decodedCachePath(root / "sidecar-cache", url);
    require(fs::is_regular_file(folder / ".vc_reader_source" / "meta.json"), "kept as the file it is");
    require(!fs::exists(folder / ".vc_reader_metadata.json"), "no summary is stored");

    // The store is immutable: it is not read again.
    write(store / "a.zarr" / "meta.json", R"({"voxelsize": 3})");
    detail::dropRememberedSourceDocuments();
    require(volumeMetadata(url, options).voxelSizeUm == 2.5, "what was read stays");
    auto offline = options;
    offline.offline = true;
    require(volumeMetadata(url, offline).voxelSizeUm == 2.5, "offline reads what is kept");

    // Local stores are read at each call and leave nothing behind.
    const auto local = root / "local.zarr";
    write(local / "meta.json", R"({"voxelsize": 1})");
    OpenOptions plain;
    require(volumeMetadata(local.string(), plain).voxelSizeUm == 1, "local store");
    write(local / "meta.json", R"({"voxelsize": 2})");
    require(volumeMetadata(local.string(), plain).voxelSizeUm == 2, "local stores are read at each call");
    require(!fs::exists(local / ".vc_reader_source"), "local stores keep nothing");
}

const char* kManifest = R"({"samples": {"S": {"sample": {"id": "S", "properties": {}},
  "volumes": {"vol": {"id": "vol", "scan_id": "scan", "suffix": "masked", "properties": {"pixel_size_um": 7.91, "energy_keV": 88.0,
    "data_format": "uint8"},
    "data": [{"type": "zarr", "origins": [{"path": "S/volumes/vol.zarr", "access_roots": [
      {"type": "s3", "url": "s3://vesuvius-challenge-open-data/", "usage": "public-read"}]}]}]}}}}})";

// A volume in a public channel also takes what its catalog entry says, from
// the catalog's own cache: nothing of the catalog is copied to the volume.
void catalog(const fs::path& root)
{
    setenv("VC_READER_CACHE_DIR", (root / "catalog-cache").c_str(), 1);
    struct Unset { ~Unset() { unsetenv("VC_READER_CACHE_DIR"); } } unset;
    const std::string source(vcr::catalog::kDefaultManifestUrl);
    const auto manifestFile = vcr::catalog::catalogCacheFile(source);
    require(manifestFile.parent_path() == root / "catalog-cache", "catalog cache directory");
    write(manifestFile, kManifest);
    const auto now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    write(manifestFile.string() + ".info.json", Json{{"source", source}, {"checked_at", now}}.dump());

    // The public bucket, served here: the store's own files come from this server.
    const auto bucket = root / "bucket";
    write(bucket / "S/volumes/vol.zarr/.zgroup", R"({"zarr_format": 2})");
    write(bucket / "S/volumes/vol.zarr/.zattrs", R"({"a": 1})");
    write(bucket / "S/volumes/vol.zarr/meta.json", R"({"voxelsize": 2.5})");
    LoopbackHttpServer server;
    server.serveBucket("vesuvius-challenge-open-data", bucket);
    const std::string url = "s3://vesuvius-challenge-open-data/S/volumes/vol.zarr";
    OpenOptions options;
    options.cacheDirs = {(root / "catalog-volume-cache").string()};
    options.access = s3Access(url, vcr::Auth{"s3", "key", "secret", "", "us-east-1"}, server.url());

    const auto first = volumeMetadata(url, options);
    require(first.voxelSizeUm == 2.5, "the store's documents win");
    require(first.energyKeV == 88.0 && first.volumeId == "vol" && first.sampleId == "S" && first.name == "masked",
            "the catalog fills the rest");
    require(first.documents.contains("catalog") && first.documents.at(".zattrs").value("a", 0) == 1, "both sources are stated");
    const auto asked = askedAll(server);
    require(asked > 0, "the store was asked");
    const auto again = volumeMetadata(url, options);
    require(again.voxelSizeUm == 2.5 && again.energyKeV == 88.0 && askedAll(server) == asked, "nothing is asked for again");
    for (const auto& entry : fs::recursive_directory_iterator(root / "catalog-volume-cache"))
        require(entry.path().filename() != ".vc_reader_metadata.json", "no summary of the volume is stored");

    // A later open sees a refreshed catalog, including in offline mode.
    std::string replacement = kManifest;
    replacement.replace(replacement.find("88.0"), 4, "101.25");
    auto refreshed = manifestFile;
    refreshed += ".replacement";
    write(refreshed, replacement);
    fs::rename(refreshed, manifestFile);
    require(volumeMetadata(url, options).energyKeV == 101.25 && askedAll(server) == asked,
            "later online open reads the refreshed catalog");
    auto withoutNetwork = options;
    withoutNetwork.offline = true;
    require(volumeMetadata(url, withoutNetwork).energyKeV == 101.25 && askedAll(server) == asked,
            "offline open reads the refreshed catalog");

    // Without the catalog the store's own files still answer.
    fs::remove(manifestFile);
    detail::dropRememberedSourceDocuments();
    auto offline = options;
    offline.offline = true;
    require(volumeMetadata(url, offline).voxelSizeUm == 2.5, "offline, the kept files answer");
}

// A group's children are listed once and kept: online and offline say the same.
void children(const fs::path& root)
{
    const auto bucket = root / "listed-bucket";
    write(bucket / "S/g.zarr/.zgroup", R"({"zarr_format": 2})");
    array(bucket / "S/g.zarr/a");
    array(bucket / "S/g.zarr/b");
    write(bucket / "S/g.zarr/notes/readme.txt", "not a node");
    LoopbackHttpServer server;
    server.serveBucket("listed", bucket);
    const std::string url = "s3://listed/S/g.zarr";
    OpenOptions options;
    options.cacheDirs = {(root / "listed-cache").string()};
    options.access = s3Access(url, vcr::Auth{"s3", "key", "secret", "", "us-east-1"}, server.url());
    const auto listings = [&] {
        int count = 0;
        for (const auto& request : server.requests())
            count += int(request.query.count("list-type"));
        return count;
    };
    const std::vector<std::string> expected{"a", "b"};

    require(Group::open(url, options).keys() == expected, "the nodes among the listed children");
    require(listings() == 1, "one listing");
    const auto asked = askedAll(server);
    require(Group::open(url, options).keys() == expected && askedAll(server) == asked, "a reopened group asks nothing");
    // A later process reads the kept listing.
    detail::dropRememberedSourceDocuments();
    require(Group::open(url, options).keys() == expected && askedAll(server) == asked, "nor does a later process");
    // Offline is the same lookup without the store.
    detail::dropRememberedSourceDocuments();
    auto offline = options;
    offline.offline = true;
    require(Group::open(url, offline).keys() == expected && askedAll(server) == asked, "offline, the same children");
    // A group that was never listed is not guessed at.
    auto elsewhere = offline;
    elsewhere.cacheDirs = {(root / "listed-empty-cache").string()};
    require(raises<vcr::CacheMiss>([&] { Group::open(url, elsewhere).keys(); }),
            "a group no cache knows is a cache miss offline");
}

// One place per store, however its location is spelled or reached: where its chunks are.
void places()
{
    const Access access;
    const auto place = [&](const std::string& location) { return detail::sourceDocumentNode(location, access); };
    const auto array = place("s3://vesuvius-challenge-open-data/S/known.zarr/0");
    require(array.has_value(), "a remote location has a place");
    require(place("s3://vesuvius-challenge-open-data/S/known.zarr/0/") == array, "a trailing slash");
    require(place("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/S/known.zarr/0") == array, "the HTTPS alias");
    require(place("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/S/known.zarr/0/?x=1") == array,
            "a slash before a query");
    require(place("s3+us-east-1://vesuvius-challenge-open-data/S/known.zarr/0") == array, "the regional spelling");
    require(place("s3://vesuvius-challenge-open-data/S/known.zarr/00") != array, "a sibling is another place");
    Access elsewhere;
    elsewhere.endpoint = "http://localhost:9000";
    require(detail::sourceDocumentNode("s3://vesuvius-challenge-open-data/S/known.zarr/0", elsewhere) == array,
            "an endpoint does not change the place: a store's files lie with its chunks");
    require(!place("/local/path").has_value(), "a local path has no place in the caches");
}
}  // namespace

int main()
{
    const auto root = fs::temp_directory_path() / ("vcr-source-documents-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    struct Cleanup {
        fs::path path;
        ~Cleanup()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{root};
    try {
        arrays(root);
        failures(root);
        pyramids(root);
        consolidated(root);
        sidecars(root);
        catalog(root);
        children(root);
        places();
        std::cout << "Source documents: kept once read, in memory and on disk\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
