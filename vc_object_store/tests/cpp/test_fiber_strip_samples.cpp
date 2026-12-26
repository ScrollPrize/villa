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
    const double cellSize = 128.;
    {
        auto store = ObjectStore::create(dir.path / "strips.vcobj", OpenOptions{.author = "strip-test"});
        auto txn = store.write();
        for (auto kind : {FiberGraphTable::Strips, FiberGraphTable::StripFibers})
            store.createExtensionTable(txn, fiberGraphSolveTable(kind));
        const auto rows = stripRows(runUuid, cellSize, source);
        store.appendExtensionRows(txn, fiberGraphSolveTable(FiberGraphTable::Strips).name, rows.strips);
        store.appendExtensionRows(txn, fiberGraphSolveTable(FiberGraphTable::StripFibers).name, rows.fibers);
        txn.commit();
    }
    OpenOptions readOnly;
    readOnly.readOnly = true;
    auto collection = ObjectCollection::open(dir.path / "strips.vcobj", readOnly);
    auto txn = collection.read();
    StripSampleReader reader(collection, txn, runUuid);
    require(reader.fibers().size() == source.size() && reader.cellSize() == cellSize, "reader lists every fiber and the cell size");
    require(std::is_sorted(reader.fibers().begin(), reader.fibers().end()), "ordinals are in UUID order");
    const auto same = [](const StripFiberSamples& a, const StripFiberSamples& b) {
        require(a.samples.size() == b.samples.size() && a.weights.size() == b.weights.size(), "same sample and weight counts");
        for (size_t i = 0; i < a.samples.size(); ++i) {
            require(std::abs(a.samples[i].arc - b.samples[i].arc) < 1e-3, "arcs within float32");
            for (int k = 0; k < 3; ++k) require(std::abs(a.samples[i].point[k] - b.samples[i].point[k]) < 1e-3, "points within float32");
            require(angle(a.samples[i].normal, b.samples[i].normal) < 1e-4, "normals within the encoding error");
            const bool none = a.samples[i].prediction == std::array<double, 3>{0, 0, 0};
            require(none ? b.samples[i].prediction == std::array<double, 3>{0, 0, 0}
                         : angle(a.samples[i].prediction, b.samples[i].prediction) < 1e-4,
                    "a missing prediction axis stays missing");
        }
    };
    // Whole fibers: by key, batched, and from a preloaded run.
    StripSampleReader preloaded(collection, txn, runUuid);
    preloaded.preload();
    std::vector<StripFiberUuid> asked;
    for (const auto& fiber : source) asked.push_back(fiber.fiber);
    asked.push_back(fiberGraphUuid(util::newUuid()));
    const auto batch = StripSampleReader(collection, txn, runUuid).samples(asked);
    require(batch.size() == asked.size() && !batch.back(), "a batch answers every fiber in order, unknown ones empty");
    for (size_t f = 0; f < source.size(); ++f) {
        const auto one = reader.samples(source[f].fiber);
        require(one && one->spacing == 16., "a fiber's samples round trip");
        same(source[f], *one);
        same(source[f], *batch[f]);
        same(source[f], *preloaded.samples(*preloaded.ordinal(source[f].fiber)));
    }
    require(!reader.samples(fiberGraphUuid(util::newUuid())), "an unknown fiber has no samples");
    std::vector<uint32_t> ordinals{0, 5, 17};
    const auto uuids = StripSampleReader(collection, txn, runUuid).fiberUuids(ordinals);
    for (size_t i = 0; i < ordinals.size(); ++i) require(uuids[i] == reader.fibers()[ordinals[i]], "ordinals map to UUIDs by key");
    // Regions: every sample within the radius is in a piece; pieces are consecutive
    // samples of their fiber; fibersNear agrees, read sparsely and from memory.
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(0., 3000.);
    for (int q = 0; q < 50; ++q) {
        const std::array<double, 3> p{u(rng), u(rng), u(rng)};
        const double radius = 200.;
        StripSampleReader lazy(collection, txn, runUuid);
        const auto pieces = lazy.region(std::span(&p, 1), radius);
        const auto near = lazy.fibersNear(std::span(&p, 1), radius);
        // The same region read on several connections gives the same pieces.
        const std::array<std::array<double, 3>, 3> several{p, {p[0] + 150., p[1], p[2]}, {p[0], p[1] + 400., p[2]}};
        const auto serial = lazy.region(several, radius), parallel = lazy.region(several, radius, 4);
        require(serial.size() == parallel.size(), "a parallel region read finds the same pieces");
        for (size_t k = 0; k < serial.size(); ++k)
            require(serial[k].ordinal == parallel[k].ordinal && serial[k].first == parallel[k].first &&
                        serial[k].samples.samples.size() == parallel[k].samples.samples.size(),
                    "a parallel region read finds the same pieces");
        require(near == preloaded.fibersNear(std::span(&p, 1), radius), "a sparse and a preloaded reader find the same fibers");
        for (const auto& fiber : source) {
            const auto o = *reader.ordinal(fiber.fiber);
            for (size_t i = 0; i < fiber.samples.size(); ++i) {
                const auto& s = fiber.samples[i];
                if (std::hypot(s.point[0] - p[0], s.point[1] - p[1], s.point[2] - p[2]) > radius) continue;
                require(std::binary_search(near.begin(), near.end(), o), "every fiber with a sample within the radius is found");
                bool found = false;
                for (const auto& piece : pieces)
                    if (piece.ordinal == o && i >= piece.first && i < piece.first + piece.samples.samples.size()) {
                        require(piece.samples.fiber == fiber.fiber, "a piece names its fiber");
                        require(std::abs(piece.samples.samples[i - piece.first].arc - s.arc) < 1e-3, "a piece holds the fiber's samples in order");
                        found = true;
                    }
                require(found, "every sample within the radius is in a piece");
            }
        }
    }
    // The whole run, serial and parallel: each fiber as one piece, in ordinal order.
    for (const size_t workers : {size_t(1), size_t(4)}) {
        const auto pieces = StripSampleReader(collection, txn, runUuid).all(workers);
        require(pieces.size() == source.size(), "all() returns one piece per fiber");
        for (size_t k = 0; k < pieces.size(); ++k) {
            require(pieces[k].ordinal == k && pieces[k].first == 0, "all() pieces are whole fibers in ordinal order");
            const auto& fiber = *std::find_if(source.begin(), source.end(),
                [&](const auto& f) { return f.fiber == pieces[k].samples.fiber; });
            require(*reader.ordinal(fiber.fiber) == k, "a piece names its fiber");
            same(fiber, pieces[k].samples);
        }
    }
    // Morton keys round trip.
    for (const auto& c : {std::array<int64_t, 3>{0, 0, 0}, {-5, 7, 1000}, {1048575, -1048576, 3}}) {
        const std::array<double, 3> point{(double(c[0]) + .5) * cellSize, (double(c[1]) + .5) * cellSize, (double(c[2]) + .5) * cellSize};
        require(stripCellIndices(stripCellKey(point, cellSize)) == c, "cell keys round trip");
    }
}
}  // namespace

int main()
{
    directions();
    tables();
    return 0;
}
