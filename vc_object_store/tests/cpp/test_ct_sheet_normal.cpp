// CT sheet normals from one sampler shared by several threads equal a serial
// sampler's, and the fiber strips marched from them are the same on every run.
#include "TestSupport.hpp"
#include "vc_object_store/CtSheetNormal.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "vc_object_store/geometry/Geometry.hpp"
#include "vc_object_store/object_links/ObjectLinks.hpp"
#include "vc_object_store/objects/ObjectStore.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <thread>
#include <vector>

using namespace vc::objects;
namespace {
constexpr int kNz = 176, kNy = 176, kNx = 256;

// Wavy sheets 12 voxels apart with some noise, as one uncompressed chunk.
std::filesystem::path writeCt(const std::filesystem::path& root)
{
    const auto path = root / "ct.zarr";
    std::filesystem::create_directory(path);
    std::ofstream(path / ".zarray") << R"({"zarr_format":2,"shape":[176,176,256],"chunks":[176,176,256],)"
        R"("dtype":"|u1","compressor":null,"fill_value":0,"order":"C","filters":null})";
    std::vector<uint8_t> voxels;
    uint32_t noise = 1;
    for (int z = 0; z < kNz; ++z)
        for (int y = 0; y < kNy; ++y)
            for (int x = 0; x < kNx; ++x) {
                noise = noise * 1664525u + 1013904223u;
                const double phase = (z + 0.2 * y + 6 * std::sin(x / 40.0)) / 12.0;
                voxels.push_back(uint8_t(110 + 80 * std::cos(2 * CV_PI * phase) + int(noise >> 27)));
            }
    std::ofstream(path / "0.0.0", std::ios::binary).write(reinterpret_cast<const char*>(voxels.data()), voxels.size());
    return path;
}

bool same(const vc::CtSheetNormal& a, const vc::CtSheetNormal& b)
{
    return std::memcmp(a.normal.val, b.normal.val, sizeof(a.normal.val)) == 0 && a.valid == b.valid &&
           std::memcmp(&a.gap, &b.gap, sizeof(a.gap)) == 0 && a.reason == b.reason;
}

void sharedSampler(const std::filesystem::path& ct)
{
    std::vector<cv::Vec3d> points;
    for (int i = 0; i < 24; ++i) points.push_back({60 + 5.3 * i, 80 + 0.7 * i, 90 - 0.9 * i});
    // More points than the cache holds; outside the volume they cost little.
    for (int i = 0; i < 300; ++i) points.push_back({-1.0 - i, 80, 80});
    std::vector<vc::CtSheetNormal> expected;
    const vc::CtSheetNormalSampler serial(ct);
    for (const auto& point : points) expected.push_back(serial.sampleNormal(point));
    require(std::count_if(expected.begin(), expected.end(), [](const auto& s) { return s.valid; }) == 24,
            "sheet points have normals and outside points do not");

    const vc::CtSheetNormalSampler shared(ct);
    std::atomic<size_t> different{0};
    parallelFor(8, 8, [&](size_t thread) {
        for (size_t i = 0; i < points.size(); ++i) {
            const size_t at = (i + thread / 2 * 3) % points.size();  // threads in pairs, on the same points
            different += !same(shared.sampleNormal(points[at]), expected[at]);
        }
    });
    require(different == 0, "a shared sampler returned a different normal");

    const std::atomic_bool cancel{true};
    mustFail([&] { shared.sampleNormal(points[0], &cancel); });
    mustFail([&] { shared.sampleNormal({NAN, 0, 0}); });
    require(same(shared.sampleNormal(points[0]), expected[0]), "a failed query changed the sampler");
}

std::string readFile(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

void repeatedStrips(const TemporaryDirectory& directory, const std::filesystem::path& ct)
{
    // A fiber along one sheet and a patch of that sheet.
    const auto sheet = [](double x, double y) { return 96 - 0.2 * y - 6 * std::sin(x / 40.0); };
    vc::geometry::Fiber line;
    for (int x = 60; x <= 190; ++x) line.linePoints.push_back({double(x), 80, sheet(x, 80)});
    line.controlPoints = {line.linePoints.front(), line.linePoints.back()};
    std::vector<float> points;
    for (int y = 60; y <= 100; ++y)
        for (int x = 55; x <= 195; ++x) points.insert(points.end(), {float(x), float(y), float(sheet(x, y))});

    auto db = ObjectStore::create(directory.path / "objects.vcobj", {.author = "test"});
    GeometryArray grid{"points", "<f4", {41, 141, 3}, std::vector<uint8_t>(points.size() * sizeof(float))};
    std::memcpy(grid.bytes.data(), points.data(), grid.bytes.size());
    auto txn = db.write();
    ObjectRecord surface; surface.kind = "surface"; surface.storageRef = "/missing/source";
    db.putGeometry(txn, db.upsertObject(txn, surface), {"surface", 1, "source_xyz", R"({"scale":[1,1]})", {grid}});
    ObjectRecord fiber; fiber.kind = "fiber"; fiber.storageRef = "/missing/source";
    const auto fiberUuid = db.upsertObject(txn, fiber);
    db.putGeometry(txn, fiberUuid, vc::geometry::encode(line));
    txn.commit();

    vc::object_links::FiberSurfaceParams params;
    params.stripSpacing = 4;
    params.stripMarchStep = 2;
    params.cacheDirectory = directory.path / "strips";
    params.rebuildStrips = true;
    const auto caller = std::this_thread::get_id();
    bool elsewhere = false;
    params.progress = [&](const auto&) { elsewhere |= std::this_thread::get_id() != caller; };
    std::string first;
    for (int run = 0; run < 2; ++run) {
        const auto report = vc::object_links::linkFibersToSurfaces(db, ct, params);
        require(report.problems.empty(), "the fiber strip was built");
        const auto strip = readFile(params.cacheDirectory / (fiberUuid + ".cbor"));
        require(!strip.empty() && (run == 0 || strip == first), "a strip differs between runs");
        first = strip;
    }
    require(!elsewhere, "progress was reported from a worker thread");
}
} // namespace

int main()
try {
    TemporaryDirectory directory;
    const auto ct = writeCt(directory.path);
    sharedSampler(ct);
    repeatedStrips(directory, ct);
    std::cout << "PASS shared CT sheet normals\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
