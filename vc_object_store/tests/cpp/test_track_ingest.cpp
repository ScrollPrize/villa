// Track ingestion from a packed store: z-range selection, batched commits and
// parallel preparation give the same objects and reports as one-by-one ingest.
#include "TestSupport.hpp"
#include "vc_object_store/objects/GeometryCoordinates.hpp"
#include "vc_object_store/objects/GeometryIngest.hpp"
#include "vc_object_store/objects/StoreReader.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace vc::objects;

namespace {
template <class T> void writeArray(const fs::path& path, const std::vector<T>& values)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(T)));
    require(static_cast<bool>(out), "write packed array");
}

// Track i (source ID 100 + i) runs in z from zBegin[i] to zEnd[i] (inclusive) at y = x = i.
fs::path writePackedStore(const fs::path& root, const std::vector<std::pair<int32_t, int32_t>>& spans)
{
    const auto dir = root / "tracks.vctracks";
    fs::create_directory(dir);
    std::vector<int32_t> coordinates;
    std::vector<int64_t> offsets{0};
    std::vector<uint64_t> ids;
    std::vector<int8_t> families;
    for (size_t i = 0; i < spans.size(); ++i) {
        for (int32_t z = spans[i].first; z <= spans[i].second; ++z) {
            coordinates.push_back(z); coordinates.push_back(int32_t(i)); coordinates.push_back(int32_t(i));
        }
        offsets.push_back(int64_t(coordinates.size() / 3));
        ids.push_back(100 + i);
        families.push_back(int8_t(i % 2));
    }
    std::array<char, 64> header{};
    std::memcpy(header.data(), "VCTRK01\0", 8);
    const uint32_t version = 1, size = 64;
    const uint64_t tracks = spans.size(), points = coordinates.size() / 3;
    std::memcpy(header.data() + 8, &version, 4);
    std::memcpy(header.data() + 12, &size, 4);
    std::memcpy(header.data() + 16, &tracks, 8);
    std::memcpy(header.data() + 24, &points, 8);
    std::ofstream(dir / "header.bin", std::ios::binary).write(header.data(), header.size());
    writeArray(dir / "coordinates.i32", coordinates);
    writeArray(dir / "offsets.i64", offsets);
    writeArray(dir / "source_ids.u64", ids);
    writeArray(dir / "family_codes.i8", families);
    return dir;
}

std::set<std::string> trackNames(ObjectStore& db)
{
    auto txn = db.read();
    LocalStoreReader reader(db, txn);
    ObjectSelection tracks; tracks.kind = "track";
    std::set<std::string> names;
    for (const auto& object : reader.selectObjects(tracks)) {
        require(object.track && object.track->pointCount > 0, "stored track has points");
        names.insert(object.name);
    }
    return names;
}

const std::string frame = geometryCoordinates({{"volume_uuid", "v"}, {"scale_factor", 1.0}}).dump();

GeometryIngestReport ingest(ObjectStore& db, const fs::path& packed, const SourceIngestOptions& options)
{
    return ingestGeometrySource(db, "track", packed, {}, frame, {}, options);
}
} // namespace

int main()
try {
    TemporaryDirectory directory;
    // Spans: inside [10, 20), crossing its lower edge, crossing its upper edge,
    // below, above, touching END exactly (outside: half-open), enclosing it.
    const std::vector<std::pair<int32_t, int32_t>> spans{
        {12, 15}, {5, 10}, {19, 25}, {0, 9}, {20, 30}, {20, 20}, {0, 40}, {11, 11}, {14, 18}, {9, 9}};
    const auto packed = writePackedStore(directory.path, spans);
    OpenOptions open; open.author = "track-ingest-test";

    // Reference: every track, one commit each (the library default).
    auto reference = ObjectStore::create(directory.path / "reference.vcobj", open);
    const auto all = ingest(reference, packed, {});
    require(all.ingested == int64_t(spans.size()) && all.problems.empty(), "one-by-one ingests every track");
    const auto allNames = trackNames(reference);

    // Batched and parallel: the same tracks.
    SourceIngestOptions fast; fast.trackBatchSize = 4; fast.trackThreads = 3;
    auto batched = ObjectStore::create(directory.path / "batched.vcobj", open);
    const auto many = ingest(batched, packed, fast);
    require(many.ingested == int64_t(spans.size()) && many.problems.empty(), "batched ingests every track");
    require(trackNames(batched) == allNames, "batched stores the same tracks");

    // Ingesting again: every track already exists, reported one by one as before.
    const auto again = ingest(batched, packed, fast);
    const auto againOne = ingest(reference, packed, {});
    require(again.ingested == 0 && again.problems.size() == spans.size(), "repeat batch reports every track");
    require(again.existing.size() == againOne.existing.size(), "repeat batch lists the same existing identities");

    // z range [10, 20): tracks whose z span intersects it.
    SourceIngestOptions band = fast; band.trackZRange = std::pair<int64_t, int64_t>{10, 20};
    auto filtered = ObjectStore::create(directory.path / "filtered.vcobj", open);
    const auto some = ingest(filtered, packed, band);
    const std::set<std::string> expected{"100", "101", "102", "106", "107", "108"};
    require(some.problems.empty(), "z range has no problems");
    require(some.ingested == int64_t(expected.size()), "z range ingests the intersecting tracks");
    require(trackNames(filtered) == expected, "z range keeps exactly the intersecting tracks");

    SourceIngestOptions empty = band; empty.trackZRange = std::pair<int64_t, int64_t>{20, 10};
    auto none = ObjectStore::create(directory.path / "none.vcobj", open);
    require(!ingest(none, packed, empty).problems.empty(), "an empty z range is rejected");

    std::cout << "track ingest: ok\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "test_track_ingest: " << error.what() << '\n';
    return 1;
}
