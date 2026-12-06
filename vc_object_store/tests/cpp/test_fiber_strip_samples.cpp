#include "TestSupport.hpp"
#include "vc_object_store/objects/FiberStripSamples.hpp"
#include "vc_object_store/objects/ObjectCollection.hpp"
#include "vc_object_store/objects/FiberConstraintGraph.hpp"
#include <cmath>
#include <random>

using namespace vc::objects;
namespace {
const std::string runUuid = "40000000-0000-4000-8000-000000000001";

double angle(const std::array<double, 3>& a, const std::array<double, 3>& b)
{
    const double d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return std::acos(std::clamp(d, -1., 1.));
}

void directions()
{
    std::mt19937 rng(7);
    std::normal_distribution<double> g;
    double worst = 0.;
    for (int i = 0; i < 200000; ++i) {
        std::array<double, 3> v{g(rng), g(rng), g(rng)};
        const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (auto& x : v) x /= n;
        worst = std::max(worst, angle(v, decodeStripDirection(encodeStripDirection(v))));
    }
    for (const auto& axis : {std::array<double, 3>{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {0, -1, 0}})
        worst = std::max(worst, angle(axis, decodeStripDirection(encodeStripDirection(axis))));
    require(worst < 1e-4, "octahedral int16 directions round trip within 1e-4 rad");
    const auto none = decodeStripDirection(encodeStripDirection({0, 0, 0}));
    require(none[0] == 0 && none[1] == 0 && none[2] == 0, "the zero direction is reserved and round trips");
}

std::vector<StripFiberSamples> fibers()
{
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(0., 3000.), d(-1., 1.);
    std::vector<StripFiberSamples> out;
    for (int f = 0; f < 40; ++f) {
        StripFiberSamples fiber;
        fiber.fiber = fiberGraphUuid(util::newUuid());
        fiber.spacing = 16.;
        std::array<double, 3> p{u(rng), u(rng), u(rng)}, t{d(rng), d(rng), d(rng)};
        const double n = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
        for (auto& x : t) x /= n;
        for (int i = 0; i < 100; ++i) {
            StripSample s;
            s.arc = 16. * i;
            for (int k = 0; k < 3; ++k) s.point[k] = p[k] + t[k] * s.arc;
            s.normal = {t[1], -t[0], 0.};
            const double m = std::hypot(t[0], t[1]);
            for (auto& x : s.normal) x /= m;
            if (i % 3) s.prediction = {0, 0, 1};
            fiber.samples.push_back(s);
        }
        if (f % 2) fiber.weights.assign(fiber.samples.size(), 0.5f);
        out.push_back(std::move(fiber));
    }
    return out;
}

void tables()
{
    TemporaryDirectory dir;
    const auto source = fibers();
    {
        auto store = ObjectStore::create(dir.path / "strips.vcobj", OpenOptions{.author = "strip-test"});
        auto txn = store.write();
        for (auto kind : {FiberGraphTable::Strips, FiberGraphTable::StripFibers, FiberGraphTable::StripCells})
            store.createExtensionTable(txn, fiberGraphSolveTable(kind));
        std::vector<ExtensionRow> strips;
        for (const auto& fiber : source) strips.push_back(stripSampleRow(runUuid, fiber));
        store.appendExtensionRows(txn, fiberGraphSolveTable(FiberGraphTable::Strips).name, strips);
        const auto index = stripIndexRows(runUuid, 384., source);
        store.appendExtensionRows(txn, fiberGraphSolveTable(FiberGraphTable::StripFibers).name, index.fibers);
        store.appendExtensionRows(txn, fiberGraphSolveTable(FiberGraphTable::StripCells).name, index.cells);
        txn.commit();
    }
    OpenOptions readOnly;
    readOnly.readOnly = true;
    auto collection = ObjectCollection::open(dir.path / "strips.vcobj", readOnly);
    auto txn = collection.read();
    StripSampleReader reader(collection, txn, runUuid);
    require(reader.fibers().size() == source.size() && reader.cellSize() == 384., "reader lists every fiber and the cell size");
    require(std::is_sorted(reader.fibers().begin(), reader.fibers().end()), "ordinals are in UUID order");
    for (const auto& fiber : source) {
        const auto read = reader.samples(fiber.fiber);
        require(read && read->samples.size() == fiber.samples.size() && read->spacing == 16., "a fiber's samples round trip");
        require(read->weights.size() == fiber.weights.size(), "weights round trip, absent stays absent");
        for (size_t i = 0; i < fiber.samples.size(); ++i) {
            const auto &a = fiber.samples[i], &b = read->samples[i];
            require(std::abs(a.arc - b.arc) < 1e-3, "arcs within float32");
            for (int k = 0; k < 3; ++k) require(std::abs(a.point[k] - b.point[k]) < 1e-3, "points within float32");
            require(angle(a.normal, b.normal) < 1e-4, "normals within the encoding error");
            const bool none = a.prediction == std::array<double, 3>{0, 0, 0};
            require(none ? b.prediction == std::array<double, 3>{0, 0, 0} : angle(a.prediction, b.prediction) < 1e-4,
                    "a missing prediction axis stays missing");
        }
    }
    require(!reader.samples(fiberGraphUuid(util::newUuid())), "an unknown fiber has no samples");
    StripSampleReader preloaded(collection, txn, runUuid);
    preloaded.preload();
    for (const auto& fiber : source) {
        const auto a = reader.samples(fiber.fiber), b = preloaded.samples(*preloaded.ordinal(fiber.fiber));
        require(a && b && a->samples.size() == b->samples.size() && a->weights == b->weights, "preloaded rows decode the same");
        for (size_t i = 0; i < a->samples.size(); ++i)
            require(a->samples[i].normal == b->samples[i].normal && a->samples[i].point == b->samples[i].point,
                    "preloaded samples are the same values");
    }
    // Region query: a cell-level superset of the brute-force answer.
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(0., 3000.);
    for (int q = 0; q < 50; ++q) {
        const std::array<double, 3> p{u(rng), u(rng), u(rng)};
        const double radius = 200.;
        const auto near = reader.fibersNear(std::span(&p, 1), radius);
        for (const auto& fiber : source) {
            bool inside = false;
            for (const auto& s : fiber.samples)
                inside |= std::hypot(s.point[0] - p[0], s.point[1] - p[1], s.point[2] - p[2]) <= radius;
            if (inside)
                require(std::binary_search(near.begin(), near.end(), *reader.ordinal(fiber.fiber)),
                        "every fiber with a sample within the radius is found");
        }
    }
}
}  // namespace

int main()
{
    directions();
    tables();
    return 0;
}
