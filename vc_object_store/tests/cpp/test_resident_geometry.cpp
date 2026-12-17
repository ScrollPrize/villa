#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include <vc_object_store/geometry/TriangleDistance.hpp>
#include <vc_object_store/geometry/VertexIndex.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while(false)

namespace {

uint32_t floatBits(float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

bool sameResult(const vc::object_links::SurfaceIndex::LookupResult& a,
                const vc::object_links::SurfaceIndex::LookupResult& b)
{
    return a.surface == b.surface &&
           floatBits(a.grid[0]) == floatBits(b.grid[0]) &&
           floatBits(a.grid[1]) == floatBits(b.grid[1]) &&
           floatBits(a.distance) == floatBits(b.distance) &&
           a.cell == b.cell;
}

bool filterMatches(vc::object_links::SurfaceGrid* raw,
                   const vc::object_links::SurfaceIndex::SurfaceFilter& filter)
{
    if (filter.only && filter.only != raw) return false;
    if (filter.excludeRaw && filter.excludeRaw->contains(raw)) return false;
    if (filter.includeRaw && !filter.includeRaw->contains(raw)) return false;
    return true;
}

std::vector<vc::object_links::SurfaceIndex::LookupResult> oracleLocateAll(
    const std::vector<vc::object_links::SurfaceIndex::SurfacePtr>& surfaces,
    const vc::object_links::SurfaceIndex::PointQuery& query)
{
    using Result = vc::object_links::SurfaceIndex::LookupResult;
    std::vector<Result> out;
    if (!(query.tolerance >= 0.f) || !std::isfinite(query.tolerance)) return out;
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(query.worldPoint[axis])) return out;
    }
    const float tolSq = query.tolerance * query.tolerance;
    for (const auto& surface : surfaces) {
        if (!surface || !filterMatches(surface.get(), query.surfaces)) continue;
        const auto& points = surface->rawPoints();
        bool found = false;
        float bestDistSq = std::numeric_limits<float>::infinity();
        Result bestHit{};
        // Reference scan order: 8x8 tiles row-major, then quads row-major within a tile.
        for (int r0 = 0; r0 + 1 < points.rows; r0 += 8)
        for (int c0 = 0; c0 + 1 < points.cols; c0 += 8)
        for (int r = r0; r < std::min(r0 + 8, points.rows - 1); ++r) {
            for (int c = c0; c < std::min(c0 + 8, points.cols - 1); ++c) {
                if (!surface->valid(r, c) || !surface->valid(r, c + 1) ||
                    !surface->valid(r + 1, c) || !surface->valid(r + 1, c + 1))
                    continue;
                const auto a = points(r, c), b = points(r, c + 1);
                const auto d = points(r + 1, c), e = points(r + 1, c + 1);
                for (int t = 0; t < 2; ++t) {
                    const auto hit = t ? vc::objects::detail::closestPointOnTriangle(query.worldPoint, b, e, d)
                                       : vc::objects::detail::closestPointOnTriangle(query.worldPoint, a, b, d);
                    if (!std::isfinite(hit.distSq) || hit.distSq > tolSq) continue;
                    if (found && hit.distSq >= bestDistSq) continue;
                    found = true;
                    bestDistSq = hit.distSq;
                    const float u = std::clamp(t ? hit.bary[0] + hit.bary[1] : hit.bary[1], 0.f, 1.f);
                    const float v = std::clamp(t ? hit.bary[1] + hit.bary[2] : hit.bary[2], 0.f, 1.f);
                    bestHit = Result{surface, {c + u, r + v}, std::sqrt(hit.distSq), {c, r}};
                }
            }
        }
        if (found) out.push_back(bestHit);
    }
    return out;
}

std::optional<vc::object_links::SurfaceIndex::LookupResult> oracleLocate(
    const std::vector<vc::object_links::SurfaceIndex::SurfacePtr>& surfaces,
    const vc::object_links::SurfaceIndex::PointQuery& query)
{
    auto hits = oracleLocateAll(surfaces, query);
    if (hits.empty()) return {};
    return *std::min_element(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
        return a.distance < b.distance;
    });
}

void checkQueryAgainstOracle(const vc::object_links::SurfaceIndex& index,
                             const std::vector<vc::object_links::SurfaceIndex::SurfacePtr>& surfaces,
                             const vc::object_links::SurfaceIndex::PointQuery& query)
{
    const auto gotAll = index.locateAll(query);
    const auto expAll = oracleLocateAll(surfaces, query);
    CHECK(gotAll.size() == expAll.size());
    for (size_t i = 0; i < expAll.size(); ++i) CHECK(sameResult(gotAll[i], expAll[i]));

    const auto gotOne = index.locate(query);
    const auto expOne = oracleLocate(surfaces, query);
    CHECK(gotOne.has_value() == expOne.has_value());
    if (expOne) CHECK(sameResult(*gotOne, *expOne));
}

void testRandomizedOracleAndBatch()
{
    using vc::object_links::SurfaceGrid;
    using vc::object_links::SurfaceIndex;
    std::mt19937 rng(20261203);
    std::uniform_real_distribution<float> jitter(-0.35f, 0.35f);
    std::uniform_real_distribution<float> qDist(-6.f, 26.f);

    const std::vector<std::pair<int, int>> shapes = {
        {1, 1}, {1, 8}, {8, 1}, {2, 2}, {5, 7}, {9, 10}, {13, 17}, {16, 16}, {21, 19}, {6, 14}
    };
    std::vector<SurfaceIndex::SurfacePtr> surfaces;
    surfaces.push_back(nullptr);
    for (size_t s = 0; s < shapes.size(); ++s) {
        const int rows = shapes[s].first;
        const int cols = shapes[s].second;
        cv::Mat_<cv::Vec3f> pts(rows, cols);
        const bool useExplicitMask = (s % 2 == 1);
        std::vector<uint8_t> mask(size_t(rows) * size_t(cols), 1);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint32_t roll = rng() % 10;
                if (roll == 0) {
                    pts(r, c) = {-1.f, -1.f, -1.f};
                    mask[size_t(r) * size_t(cols) + size_t(c)] = 0;
                } else if (roll == 1 && !useExplicitMask) {
                    pts(r, c) = {float(c), float(r), -0.5f};
                } else if (roll == 2) {
                    pts(r, c) = {std::numeric_limits<float>::quiet_NaN(), float(r), 2.f};
                } else {
                    pts(r, c) = {
                        float(c) + jitter(rng) + float(s % 3) * 0.4f,
                        float(r) + jitter(rng) + float(s / 3) * 0.3f,
                        1.0f + float(s) * 1.1f + jitter(rng)
                    };
                    if (useExplicitMask && (rng() % 7 == 0))
                        mask[size_t(r) * size_t(cols) + size_t(c)] = 0;
                }
            }
        }
        if (useExplicitMask)
            surfaces.push_back(std::make_shared<SurfaceGrid>(pts, cv::Vec2f(1.f, 1.f), mask));
        else
            surfaces.push_back(std::make_shared<SurfaceGrid>(pts, cv::Vec2f(1.f, 1.f)));
    }

    // Surface with valid vertices arranged in a checkerboard (0 valid quads).
    {
        cv::Mat_<cv::Vec3f> checker(6, 6);
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c)
                checker(r, c) = ((r + c) % 2 == 0) ? cv::Vec3f(float(c), float(r), 3.f)
                                                   : cv::Vec3f(-1.f, -1.f, -1.f);
        surfaces.push_back(std::make_shared<SurfaceGrid>(checker, cv::Vec2f(1.f, 1.f)));
    }

    SurfaceIndex index;
    index.rebuild(surfaces);
    CHECK(!index.empty());

    std::unordered_set<SurfaceGrid*> incSet;
    std::unordered_set<SurfaceGrid*> excSet;
    for (size_t i = 0; i < surfaces.size(); ++i) {
        if (!surfaces[i]) continue;
        if (i % 2 == 0) incSet.insert(surfaces[i].get());
        if (i % 3 == 0) excSet.insert(surfaces[i].get());
    }

    std::vector<cv::Vec3f> batchPts;
    for (int trial = 0; trial < 200; ++trial) {
        const cv::Vec3f p{qDist(rng), qDist(rng), qDist(rng)};
        batchPts.push_back(p);
        for (float tol : {0.f, 0.75f, 4.0f, 1e6f}) {
            checkQueryAgainstOracle(index, surfaces, {p, tol, {}});
            SurfaceIndex::SurfaceFilter fInc;
            fInc.includeRaw = &incSet;
            checkQueryAgainstOracle(index, surfaces, {p, tol, fInc});
            SurfaceIndex::SurfaceFilter fExc;
            fExc.excludeRaw = &excSet;
            checkQueryAgainstOracle(index, surfaces, {p, tol, fExc});
            SurfaceIndex::SurfaceFilter fBoth;
            fBoth.includeRaw = &incSet;
            fBoth.excludeRaw = &excSet;
            checkQueryAgainstOracle(index, surfaces, {p, tol, fBoth});
            SurfaceIndex::SurfaceFilter fOnly;
            fOnly.only = surfaces[1 + (trial % (surfaces.size() - 1))].get();
            checkQueryAgainstOracle(index, surfaces, {p, tol, fOnly});
        }
    }

    // Verify locateAllBatch against locateAll (empty and populated).
    size_t emptyCalls = 0;
    index.locateAllBatch(std::span<const cv::Vec3f>{}, 4.0f, {}, [&](size_t, const auto&) { ++emptyCalls; });
    CHECK(emptyCalls == 0);

    SurfaceIndex::SurfaceFilter batchFilter;
    batchFilter.includeRaw = &incSet;
    batchFilter.excludeRaw = &excSet;
    size_t visited = 0;
    index.locateAllBatch(batchPts, 4.0f, batchFilter,
        [&](size_t i, const std::vector<SurfaceIndex::LookupResult>& hits) {
            CHECK(i == visited++);
            const auto expected = oracleLocateAll(surfaces, {batchPts[i], 4.0f, batchFilter});
            CHECK(hits.size() == expected.size());
            for (size_t k = 0; k < expected.size(); ++k) CHECK(sameResult(hits[k], expected[k]));
        });
    CHECK(visited == batchPts.size());

    // Verify concurrent read safety across worker threads.
    std::vector<std::thread> threads;
    std::atomic<bool> ok{true};
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (size_t i = size_t(t); i < batchPts.size(); i += 4) {
                const auto allHits = index.locateAll({batchPts[i], 4.0f, batchFilter});
                const auto expHits = oracleLocateAll(surfaces, {batchPts[i], 4.0f, batchFilter});
                if (allHits.size() != expHits.size()) { ok = false; return; }
                for (size_t k = 0; k < expHits.size(); ++k)
                    if (!sameResult(allHits[k], expHits[k])) { ok = false; return; }
                const auto oneHit = index.locate({batchPts[i], 1e6f, {}});
                const auto expOne = oracleLocate(surfaces, {batchPts[i], 1e6f, {}});
                if (oneHit.has_value() != expOne.has_value() || (expOne && !sameResult(*oneHit, *expOne))) {
                    ok = false;
                    return;
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(ok.load());
}

void testTieBreakingAndSqrtUlpEdgeCase()
{
    using vc::object_links::SurfaceGrid;
    using vc::object_links::SurfaceIndex;

    // Folded 10x10 grid where quads in different 4x4 and 8x8 tiles overlap identically.
    cv::Mat_<cv::Vec3f> folded(10, 10, cv::Vec3f(-1.f, -1.f, -1.f));
    auto placeQuad = [&](int r, int c, float z) {
        folded(r, c) = {0.f, 0.f, z};
        folded(r, c + 1) = {1.f, 0.f, z};
        folded(r + 1, c) = {0.f, 1.f, z};
        folded(r + 1, c + 1) = {1.f, 1.f, z};
    };
    // Place identical quads across 4x4 and 8x8 boundaries; (r=4, c=0) comes first in 8x8 tile order.
    placeQuad(4, 0, 5.f);
    placeQuad(3, 8, 5.f);
    placeQuad(4, 7, 5.f);
    placeQuad(0, 8, 5.f);
    auto gFolded = std::make_shared<SurfaceGrid>(folded, cv::Vec2f(1.f, 1.f));
    SurfaceIndex idx;
    idx.rebuild({gFolded});
    for (cv::Vec3f q : {cv::Vec3f(0.5f, 0.5f, 5.f), cv::Vec3f(0.5f, 0.5f, 6.5f)}) {
        checkQueryAgainstOracle(idx, {gFolded}, {q, 10.f, {}});
        const auto hit = idx.locate({q, 10.f, {}});
        CHECK(hit && hit->cell == cv::Vec2i(0, 4));
    }

    // Cross-surface 1-ULP sqrt(float) tie: surface 0 has distSq slightly larger than surface 1
    // yet std::sqrt(distSq) rounds to the exact same float (1.0f), so surface 0 must still win.
    auto makePlane = [](float x0, float y0, float z) {
        cv::Mat_<cv::Vec3f> m(2, 2);
        m(0, 0) = {x0, y0, z};
        m(0, 1) = {x0 + 1.f, y0, z};
        m(1, 0) = {x0, y0 + 1.f, z};
        m(1, 1) = {x0 + 1.f, y0 + 1.f, z};
        std::vector<uint8_t> v(4, 1);
        return std::make_shared<SurfaceGrid>(m, cv::Vec2f(1.f, 1.f), v);
    };
    const float eps = std::numeric_limits<float>::epsilon();
    const float dz0 = std::sqrt(1.0f + eps);
    const float dz1 = 1.0f;
    CHECK(std::sqrt(dz0 * dz0) == std::sqrt(dz1 * dz1));
    auto s0 = makePlane(0.f, 0.f, 10.f + dz0);
    auto s1 = makePlane(0.f, 0.f, 10.f - dz1);
    SurfaceIndex tieIdx;
    tieIdx.rebuild({s0, s1});
    checkQueryAgainstOracle(tieIdx, {s0, s1}, {{0.5f, 0.5f, 10.f}, 5.f, {}});
    checkQueryAgainstOracle(tieIdx, {s0, s1}, {{0.5f, 0.5f, 10.f}, 1e6f, {}});
}

void testManySurfacesDuplicatePointersAndExtremes()
{
    using vc::object_links::SurfaceGrid;
    using vc::object_links::SurfaceIndex;

    // >128 surfaces (260 total) exercises the non-exact 128-bit bloom-filter path.
    std::vector<SurfaceIndex::SurfacePtr> many;
    many.reserve(260);
    for (int i = 0; i < 260; ++i) {
        cv::Mat_<cv::Vec3f> m(3, 3);
        const float z = 1.0f + float(i) * 0.25f;
        const float ox = float(i % 7) * 0.3f;
        const float oy = float((i / 7) % 5) * 0.3f;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                m(r, c) = {ox + float(c), oy + float(r), z};
        many.push_back(std::make_shared<SurfaceGrid>(m, cv::Vec2f(1.f, 1.f)));
    }
    SurfaceIndex manyIdx;
    manyIdx.rebuild(many);

    // Pick indices colliding modulo 128 (5, 133, 259).
    std::unordered_set<SurfaceGrid*> inc{many[5].get(), many[133].get(), many[259].get()};
    std::unordered_set<SurfaceGrid*> exc{many[133].get(), many[0].get(), many[128].get()};
    for (cv::Vec3f q : {cv::Vec3f(1.0f, 1.0f, 2.5f), cv::Vec3f(1.5f, 1.2f, 34.0f), cv::Vec3f(0.5f, 0.5f, 65.5f)}) {
        checkQueryAgainstOracle(manyIdx, many, {q, 3.0f, {}});
        SurfaceIndex::SurfaceFilter fOnly;
        fOnly.only = many[5].get();
        checkQueryAgainstOracle(manyIdx, many, {q, 1e6f, fOnly});
        SurfaceIndex::SurfaceFilter fInc;
        fInc.includeRaw = &inc;
        checkQueryAgainstOracle(manyIdx, many, {q, 1e6f, fInc});
        SurfaceIndex::SurfaceFilter fBoth;
        fBoth.includeRaw = &inc;
        fBoth.excludeRaw = &exc;
        checkQueryAgainstOracle(manyIdx, many, {q, 1e6f, fBoth});
    }

    // Duplicate SurfacePtr entries preserve per-slot behavior.
    SurfaceIndex dupIdx;
    std::vector<SurfaceIndex::SurfacePtr> dups{many[0], many[0]};
    dupIdx.rebuild(dups);
    checkQueryAgainstOracle(dupIdx, dups, {{1.f, 1.f, 1.f}, 1.f, {}});
    SurfaceIndex::SurfaceFilter dupOnly;
    dupOnly.only = many[0].get();
    checkQueryAgainstOracle(dupIdx, dups, {{1.f, 1.f, 1.f}, 1.f, dupOnly});
    CHECK(dupIdx.locateAll({{1.f, 1.f, 1.f}, 1.f, dupOnly}).size() == 2);

    // Empty index, invalid tolerances, non-finite queries, and large world coordinates.
    SurfaceIndex emptyIdx;
    emptyIdx.rebuild({});
    CHECK(emptyIdx.empty() && emptyIdx.tileCount() == 0);
    CHECK(!emptyIdx.locate({{0, 0, 0}, 10.f, {}}));
    CHECK(emptyIdx.locateAll({{0, 0, 0}, 10.f, {}}).empty());
    size_t emptyBatchVisits = 0;
    cv::Vec3f onePt{0, 0, 0};
    emptyIdx.locateAllBatch(std::span<const cv::Vec3f>(&onePt, 1), 10.f, {},
        [&](size_t, const auto& hits) { CHECK(hits.empty()); ++emptyBatchVisits; });
    CHECK(emptyBatchVisits == 1);

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(!manyIdx.locate({{0, 0, 0}, -1.f, {}}));
    CHECK(!manyIdx.locate({{0, 0, 0}, nan, {}}));
    CHECK(!manyIdx.locate({{0, 0, 0}, inf, {}}));
    CHECK(!manyIdx.locate({{nan, 0, 0}, 10.f, {}}));
    CHECK(!manyIdx.locate({{inf, 0, 0}, 10.f, {}}));
    CHECK(manyIdx.locateAll({{0, 0, 0}, -1.f, {}}).empty());
    CHECK(manyIdx.locateAll({{0, 0, 0}, inf, {}}).empty());
    CHECK(manyIdx.locateAll({{nan, 0, 0}, 10.f, {}}).empty());

    // Large world coordinates with huge tolerance must not overflow or falsely prune.
    cv::Mat_<cv::Vec3f> farGrid(2, 2);
    farGrid(0, 0) = {1e7f, 2e7f, 100.f};
    farGrid(0, 1) = {1e7f + 10.f, 2e7f, 100.f};
    farGrid(1, 0) = {1e7f, 2e7f + 10.f, 100.f};
    farGrid(1, 1) = {1e7f + 10.f, 2e7f + 10.f, 100.f};
    auto farSurf = std::make_shared<SurfaceGrid>(farGrid, cv::Vec2f(1.f, 1.f));
    SurfaceIndex farIdx;
    farIdx.rebuild({farSurf});
    checkQueryAgainstOracle(farIdx, {farSurf}, {{1e7f + 5.f, 2e7f + 5.f, 100.f}, 0.f, {}});
    checkQueryAgainstOracle(farIdx, {farSurf}, {{1e7f + 5.f, 2e7f + 5.f, 105.f}, 1e20f, {}});
}

} // namespace

int main() {
    std::mt19937 rng(17);
    cv::Mat_<cv::Vec3f> points(17,19);
    std::vector<uint8_t> valid(points.total(),1);
    for (std::size_t i=0;i<points.total();++i) {
        points(int(i))={float(int(rng()%30)-15),float(int(rng()%30)-15),float(int(rng()%30)-15)};
        valid[i]=rng()%4!=0;
    }
    vc::geometry::VertexIndex index;index.rebuild(points,valid);
    for(int trial=0;trial<200;++trial) {
        const cv::Vec3f query{float(int(rng()%40)-20),float(int(rng()%40)-20),float(int(rng()%40)-20)};
        float best=INFINITY;std::size_t chosen=0;
        for(std::size_t i=0;i<points.total();++i) if(valid[i]) {
            const auto d=points(int(i))-query;const float squared=d.dot(d);
            if(squared<best) {best=squared;chosen=i;}
        }
        const auto hit=index.nearest(query);CHECK(hit && hit->index==chosen && hit->distanceSq==best);
    }
    // Large finite coordinates must not overflow float distance comparisons.
    cv::Mat_<cv::Vec3f> huge(1,2);
    huge(0,0)={2e20f,0,1}; huge(0,1)={1e20f,0,1};
    index.rebuild(huge);
    CHECK(index.nearest({0,0,1})->index==1);
    cv::Mat_<cv::Vec3f> grid(2,2);
    grid(0,0)={0,0,0};grid(0,1)={1,0,0};grid(1,0)={0,1,0};grid(1,1)={1,1,2};
    valid.assign(4,1);
    auto a=std::make_shared<vc::object_links::SurfaceGrid>(grid,cv::Vec2f(1,1),valid);
    auto b=std::make_shared<vc::object_links::SurfaceGrid>(grid,cv::Vec2f(1,1),valid);
    vc::object_links::SurfaceIndex surfaces;surfaces.rebuild({a,b});
    vc::object_links::SurfaceIndex::PointQuery query{{0.5f,0.5f,0},0,{}};
    CHECK(surfaces.locateAll(query).size()==2);
    CHECK(surfaces.locate(query)->grid==cv::Vec2f(0.5f,0.5f));
    std::unordered_set<vc::object_links::SurfaceGrid*> excluded{a.get()};
    query.surfaces.excludeRaw=&excluded;
    CHECK(surfaces.locate(query)->surface==b);
    query.surfaces.only=a.get();CHECK(!surfaces.locate(query));

    testRandomizedOracleAndBatch();
    testTieBreakingAndSqrtUlpEdgeCase();
    testManySurfacesDuplicatePointersAndExtremes();
}
