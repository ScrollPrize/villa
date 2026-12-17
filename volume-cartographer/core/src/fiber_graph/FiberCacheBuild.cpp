#include "vc/fiber_graph/FiberCacheBuild.hpp"

#include "vc/fiber_tracer/FiberRibbonCrossings.hpp"
#include "vc/fiber_tracer/FiberStripStore.hpp"

#include <vc_object_store/ParallelFor.hpp>
#include <vc_object_store/objects/UmbilicusFile.hpp>
#include <vc_object_store/objects/VolumeUmbilicus.hpp>
#include <vc_reader/catalog.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <stdexcept>

namespace vc::fiber_graph {
namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using fiber_tracer::FiberStripSample;
using geometry::FiberCacheSide;
using geometry::kFiberCacheBlockSize;
using geometry::kFiberCachePositionScale;

double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

// One line per finished stage on stderr, with the time since the process started (a stage's line is the next
// stage's start).
void progress(const char* stage, double stageSeconds)
{
    static const auto start = Clock::now();
    std::cerr << "fiber cache: " << stage << " done in " << stageSeconds << " s (at " << seconds(start) << " s)" << std::endl;
}

geometry::Point pointOf(const cv::Vec3d& p) { return {p[0], p[1], p[2]}; }

// A fiber's integer winding at each of its samples (counted from its first sample across seam crossings), and which
// samples the cache keeps: targets every `spacing` voxels of arc, centred on the fiber's middle, each taking the sample
// nearest it (none when that is more than half `max_gap` away: the target lies in a gap). A fiber shorter than
// `spacing` keeps the one sample nearest its middle.
struct Placed {
    std::vector<int64_t> winding;
    std::vector<uint8_t> kept;
};

Placed place(const FiberCacheFiber& fiber, const geometry::WindingSeam& seam, const FiberCacheBuildOptions& options)
{
    Placed out;
    const auto& in = fiber.samples;
    out.winding.resize(in.size());
    out.kept.assign(in.size(), 0);
    if (in.empty()) return out;
    int64_t turn = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        if (i) turn += seam.transport(pointOf(in[i - 1].point), pointOf(in[i].point));
        out.winding[i] = fiber.winding + turn;
    }
    const double middle = .5 * (in.front().arc + in.back().arc);
    const double reach = std::floor((middle - in.front().arc) / options.spacing);
    std::size_t j = 0;
    for (double k = -reach; k <= reach; ++k) {
        const double target = middle + k * options.spacing;
        while (j + 1 < in.size() && in[j + 1].arc <= target) ++j;
        std::size_t nearest = j;
        if (j + 1 < in.size() && in[j + 1].arc - target < target - in[j].arc) nearest = j + 1;
        if (std::abs(in[nearest].arc - target) <= .5 * options.maxGap) out.kept[nearest] = 1;
    }
    return out;
}

// Blocks are keyed by (iz, iy, ix), 21 bits each, so that key order is z-major.
constexpr int kAxisBits = 21;
constexpr int64_t kAxisLimit = int64_t(1) << kAxisBits;
uint64_t blockKey(int64_t ix, int64_t iy, int64_t iz)
{
    return (uint64_t(iz) << (2 * kAxisBits)) | (uint64_t(iy) << kAxisBits) | uint64_t(ix);
}
std::array<int64_t, 3> blockIndices(uint64_t key)
{
    const uint64_t mask = uint64_t(kAxisLimit - 1);
    return {int64_t(key & mask), int64_t((key >> kAxisBits) & mask), int64_t(key >> (2 * kAxisBits))};
}
uint64_t blockKeyOf(const cv::Vec3d& p)
{
    int64_t i[3];
    for (int a = 0; a < 3; ++a) {
        i[a] = int64_t(std::floor(p[a] / kFiberCacheBlockSize));
        if (i[a] < 0 || i[a] >= kAxisLimit) throw std::runtime_error("fiber cache: a point lies outside the volume's block range");
    }
    return blockKey(i[0], i[1], i[2]);
}

enum class BlockClass : uint8_t { Whole, Seam, Umbilicus };

// Whether the umbilicus passes through the block, else whether the seam (the half plane from the axis along its
// ray) does. The axis is looked at every few voxels of the block's height and at its own knots there.
BlockClass classify(uint64_t key, const geometry::WindingSeam& seam)
{
    const auto i = blockIndices(key);
    const double size = kFiberCacheBlockSize;
    const double x0 = double(i[0]) * size, y0 = double(i[1]) * size, z0 = double(i[2]) * size;
    std::vector<double> heights;
    for (double z = z0; z <= z0 + size; z += 8.) heights.push_back(z);
    for (const auto& knot : seam.axis()) if (knot[2] > z0 && knot[2] < z0 + size) heights.push_back(knot[2]);
    const auto ray = seam.ray();
    // Margin of a voxel: a point on the seam's line itself belongs to either side.
    const double margin = 1.;
    bool crossed = false;
    for (const double z : heights) {
        const auto relative = seam.relative({0., 0., z});
        const double ax = -relative[0], ay = -relative[1];
        if (ax >= x0 && ax < x0 + size && ay >= y0 && ay < y0 + size) return BlockClass::Umbilicus;
        // Ray against the rectangle (slab test), t >= 0.
        double low = 0., high = std::numeric_limits<double>::infinity();
        const double lo[2] = {x0 - margin, y0 - margin}, hi[2] = {x0 + size + margin, y0 + size + margin}, a[2] = {ax, ay};
        bool hit = true;
        for (int d = 0; d < 2 && hit; ++d) {
            if (ray[d] == 0.) { hit = a[d] >= lo[d] && a[d] <= hi[d]; continue; }
            double t0 = (lo[d] - a[d]) / ray[d], t1 = (hi[d] - a[d]) / ray[d];
            if (t0 > t1) std::swap(t0, t1);
            low = std::max(low, t0); high = std::min(high, t1);
            hit = low <= high;
        }
        crossed = crossed || hit;
    }
    return crossed ? BlockClass::Seam : BlockClass::Whole;
}

int16_t encodeChecked(int64_t value, const char* what)
{
    if (value < -32767 || value > 32767) throw std::runtime_error(std::string("fiber cache: ") + what + " out of int16 range");
    return int16_t(value);
}

}  // namespace

geometry::FiberCacheArrays buildFiberCacheArrays(std::span<const FiberCacheFiber> fibers, const geometry::WindingSeam& seam,
                                                 const FiberCacheBuildOptions& options, Json* report)
{
    if (!(options.spacing > 0.) || !(options.maxGap > 0.) || !(options.liftReach > 0.) || !(options.liftUnit > 0.))
        throw std::invalid_argument("fiber cache: spacing > 0, max_gap > 0, lift_reach > 0 and lift_unit > 0 required");
    for (const auto& f : fibers) if (f.family != 0 && f.family != 1) throw std::invalid_argument("fiber cache: family must be 0 (H) or 1 (V)");
    const std::size_t n = fibers.size(), workers = std::max<std::size_t>(1, options.workers);
    Json timings = Json::object();

    // Windings of every sample, and the samples kept.
    auto started = Clock::now();
    std::vector<Placed> placed(n);
    objects::parallelFor(n, workers, [&](std::size_t f) { placed[f] = place(fibers[f], seam, options); });
    timings["windings"] = seconds(started);
    progress("windings", timings["windings"].get<double>());
    const auto inRange = [&](const FiberStripSample& s, double reach) {
        return !options.zRange || (s.point[2] >= (*options.zRange)[0] - reach && s.point[2] < (*options.zRange)[1] + reach);
    };

    // Lift of each V sample (all of them, before any are left out): where H fibers of its winding cross its ribbon (the surface along its normals), the
    // distance along the normal; interpolated along the fiber between crossings, held beyond the last; NaN without.
    started = Clock::now();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::vector<double>> lift(n);
    std::size_t crossingCount = 0, sameWinding = 0, vFibersWithLift = 0, vFibersWithoutLift = 0;
    {
        // The crossing input: the points near the range; H fibers without normals carry no ribbon of their own.
        std::vector<std::vector<FiberStripSample>> strips(n);
        std::vector<std::vector<uint32_t>> index(n);
        objects::parallelFor(n, workers, [&](std::size_t f) {
            for (std::size_t i = 0; i < fibers[f].samples.size(); ++i) {
                if (!inRange(fibers[f].samples[i], options.liftReach + options.maxGap)) continue;
                auto s = fibers[f].samples[i];
                if (fibers[f].family == 0) s.normal = {0., 0., 0.};
                strips[f].push_back(s);
                index[f].push_back(uint32_t(i));
            }
        });
        fiber_tracer::FiberRibbonOptions ribbon;
        ribbon.halfHeight = options.liftReach;
        ribbon.maxSegmentLength = options.maxGap;
        ribbon.threads = unsigned(workers);
        const auto crossings = fiber_tracer::fiberRibbonCrossings(strips, ribbon);
        crossingCount = crossings.size();
        timings["lift_crossings"] = seconds(started);
        progress("lift_crossings", timings["lift_crossings"].get<double>());
        const auto nearest = [&](int64_t f, double arc) {
            const auto& strip = strips[std::size_t(f)];
            auto at = std::size_t(std::lower_bound(strip.begin(), strip.end(), arc, [](const auto& s, double v) { return s.arc < v; }) - strip.begin());
            if (at == strip.size() || (at > 0 && arc - strip[at - 1].arc < strip[at].arc - arc)) --at;
            return std::size_t(index[std::size_t(f)][at]);
        };
        const auto coil = [&](int64_t f, std::size_t i) {
            return double(placed[std::size_t(f)].winding[i]) + seam.windingPhase(pointOf(fibers[std::size_t(f)].samples[i].point));
        };
        std::vector<std::vector<std::pair<double, double>>> knots(n);
        for (const auto& c : crossings) {
            if (fibers[std::size_t(c.ribbon)].family != 1 || fibers[std::size_t(c.fiber)].family != 0) continue;
            const double own = coil(c.ribbon, nearest(c.ribbon, c.ribbonArc)), other = coil(c.fiber, nearest(c.fiber, c.fiberArc));
            if (!(std::abs(other - own) < .5)) continue;
            knots[std::size_t(c.ribbon)].push_back({c.ribbonArc, c.height});
            ++sameWinding;
        }
        objects::parallelFor(n, workers, [&](std::size_t f) {
            if (fibers[f].family != 1) return;
            auto& knot = knots[f];
            std::sort(knot.begin(), knot.end());
            auto& out = lift[f];
            out.assign(fibers[f].samples.size(), nan);
            if (knot.empty()) return;
            for (std::size_t i = 0; i < out.size(); ++i) {
                const double arc = fibers[f].samples[i].arc;
                const auto after = std::lower_bound(knot.begin(), knot.end(), arc, [](const auto& k, double v) { return k.first < v; });
                if (after == knot.begin()) out[i] = knot.front().second;
                else if (after == knot.end()) out[i] = knot.back().second;
                else {
                    const auto before = after - 1;
                    out[i] = before->second + (after->second - before->second) * (arc - before->first) / (after->first - before->first);
                }
            }
        });
        for (std::size_t f = 0; f < n; ++f)
            if (fibers[f].family == 1) ++(knots[f].empty() ? vFibersWithoutLift : vFibersWithLift);
    }
    timings["lift"] = seconds(started);
    progress("lift", timings["lift"].get<double>());

    // Blocks: every block a kept point lies in, classified once. A kept sample in the range.
    const auto keeps = [&](std::size_t f, std::size_t i) { return placed[f].kept[i] && inRange(fibers[f].samples[i], 0.); };
    started = Clock::now();
    std::vector<std::vector<uint64_t>> fiberBlocks(n);
    objects::parallelFor(n, workers, [&](std::size_t f) {
        auto& keys = fiberBlocks[f];
        for (std::size_t i = 0; i < fibers[f].samples.size(); ++i) if (keeps(f, i)) keys.push_back(blockKeyOf(fibers[f].samples[i].point));
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    });
    std::vector<uint64_t> blocks;
    for (auto& keys : fiberBlocks) { blocks.insert(blocks.end(), keys.begin(), keys.end()); std::vector<uint64_t>().swap(keys); }
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    std::vector<BlockClass> blockClass(blocks.size());
    objects::parallelFor(blocks.size(), workers, [&](std::size_t b) { blockClass[b] = classify(blocks[b], seam); });
    const auto classOf = [&](uint64_t key) {
        return blockClass[std::size_t(std::lower_bound(blocks.begin(), blocks.end(), key) - blocks.begin())];
    };

    // Entries: (block, side); a point's entry, or none (outside the range, or in an umbilicus block).
    const auto entryKeyOf = [&](std::size_t f, std::size_t i) -> std::optional<uint64_t> {
        if (!keeps(f, i)) return std::nullopt;
        const auto& s = fibers[f].samples[i];
        const auto key = blockKeyOf(s.point);
        const auto kind = classOf(key);
        if (kind == BlockClass::Umbilicus) return std::nullopt;
        auto side = FiberCacheSide::Whole;
        if (kind == BlockClass::Seam) side = seam.phase(pointOf(s.point)) < .5 ? FiberCacheSide::Past : FiberCacheSide::Before;
        return key * 4 + uint64_t(side);
    };
    std::vector<std::vector<uint64_t>> fiberEntries(n);
    objects::parallelFor(n, workers, [&](std::size_t f) {
        auto& keys = fiberEntries[f];
        for (std::size_t i = 0; i < fibers[f].samples.size(); ++i) if (const auto e = entryKeyOf(f, i)) keys.push_back(*e);
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    });
    std::vector<uint64_t> entries;
    for (auto& keys : fiberEntries) { entries.insert(entries.end(), keys.begin(), keys.end()); std::vector<uint64_t>().swap(keys); }
    std::sort(entries.begin(), entries.end());
    entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
    const std::size_t E = entries.size();
    // Per point its entry index, -1 for none.
    std::vector<std::vector<int32_t>> entryOf(n);
    if (E >= std::size_t(std::numeric_limits<int32_t>::max())) throw std::runtime_error("fiber cache: too many blocks");
    objects::parallelFor(n, workers, [&](std::size_t f) {
        auto& out = entryOf[f];
        out.resize(fibers[f].samples.size());
        for (std::size_t i = 0; i < out.size(); ++i) {
            const auto e = entryKeyOf(f, i);
            out[i] = e ? int32_t(std::lower_bound(entries.begin(), entries.end(), *e) - entries.begin()) : -1;
        }
    });
    timings["blocks"] = seconds(started);
    progress("blocks", timings["blocks"].get<double>());

    // Placement in fiber order: the fibers in contiguous chunks; per chunk and entry a count, then a cursor.
    started = Clock::now();
    const std::size_t chunks = std::min(n, workers), per = chunks ? (n + chunks - 1) / chunks : 0;
    std::vector<std::vector<int64_t>> cursor(2 * chunks, std::vector<int64_t>(E, 0));  // [family * chunks + chunk][entry]
    objects::parallelFor(chunks, workers, [&](std::size_t c) {
        for (std::size_t f = c * per; f < std::min(n, (c + 1) * per); ++f) {
            auto& count = cursor[std::size_t(fibers[f].family) * chunks + c];
            for (const auto e : entryOf[f]) if (e >= 0) ++count[std::size_t(e)];
        }
    });
    geometry::FiberCacheArrays out;
    out.blocks.resize(E);
    int64_t total[2] = {0, 0};
    for (std::size_t e = 0; e < E; ++e) {
        const auto i = blockIndices(entries[e] / 4);
        auto& block = out.blocks[e];
        block.ix = int32_t(i[0]); block.iy = int32_t(i[1]); block.iz = int32_t(i[2]);
        block.side = int32_t(entries[e] % 4);
        block.hFirst = total[0]; block.vFirst = total[1];
        for (int family = 0; family < 2; ++family)
            for (std::size_t c = 0; c < chunks; ++c) {
                auto& slot = cursor[std::size_t(family) * chunks + c][e];
                const int64_t count = slot;
                slot = total[family];
                total[family] += count;
            }
        block.hCount = total[0] - block.hFirst; block.vCount = total[1] - block.vFirst;
    }
    out.hXyz.resize(3 * std::size_t(total[0])); out.hNormal.resize(3 * std::size_t(total[0])); out.hWinding.resize(std::size_t(total[0]));
    out.vXyz.resize(3 * std::size_t(total[1])); out.vNormal.resize(3 * std::size_t(total[1])); out.vWinding.resize(std::size_t(total[1]));
    out.vLift.resize(std::size_t(total[1]));
    out.hFiber.resize(std::size_t(total[0])); out.vFiber.resize(std::size_t(total[1]));
    std::atomic<std::size_t> withLift{0};
    objects::parallelFor(chunks, workers, [&](std::size_t c) {
        std::size_t lifted = 0;
        for (std::size_t f = c * per; f < std::min(n, (c + 1) * per); ++f) {
            const int family = fibers[f].family;
            auto& next = cursor[std::size_t(family) * chunks + c];
            uint16_t* xyz = family ? out.vXyz.data() : out.hXyz.data();
            int16_t* normal = family ? out.vNormal.data() : out.hNormal.data();
            int16_t* winding = family ? out.vWinding.data() : out.hWinding.data();
            int32_t* fiber = family ? out.vFiber.data() : out.hFiber.data();
            for (std::size_t i = 0; i < entryOf[f].size(); ++i) {
                const auto e = entryOf[f][i];
                if (e < 0) continue;
                const auto& block = out.blocks[std::size_t(e)];
                const auto at = std::size_t(next[std::size_t(e)]++);
                const auto& s = fibers[f].samples[i];
                const int origin[3] = {block.ix * kFiberCacheBlockSize, block.iy * kFiberCacheBlockSize, block.iz * kFiberCacheBlockSize};
                for (int a = 0; a < 3; ++a) {
                    xyz[3 * at + a] = uint16_t(std::clamp<long>(std::lround((s.point[a] - origin[a]) * kFiberCachePositionScale), 0L, 65535L));
                    normal[3 * at + a] = int16_t(std::clamp<long>(std::lround(s.normal[a] * 32767.), -32767L, 32767L));
                }
                winding[at] = encodeChecked(placed[f].winding[i], "winding");
                fiber[at] = int32_t(f);
                if (family) {
                    const double l = lift[f][i];
                    out.vLift[at] = std::isfinite(l) ? int16_t(std::clamp<long>(std::lround(l / options.liftUnit), -32767L, 32767L))
                                                     : geometry::kFiberCacheNoLift;
                    lifted += std::isfinite(l);
                }
            }
        }
        withLift += lifted;
    });
    timings["place"] = seconds(started);
    progress("place", timings["place"].get<double>());

    if (report) {
        std::size_t fibersOf[2] = {0, 0}, samples[2] = {0, 0}, kept[2] = {0, 0}, outside[2] = {0, 0}, umbilicus[2] = {0, 0};
        for (std::size_t f = 0; f < n; ++f) {
            const int family = fibers[f].family;
            ++fibersOf[family];
            samples[family] += fibers[f].samples.size();
            for (std::size_t i = 0; i < fibers[f].samples.size(); ++i) {
                if (!placed[f].kept[i]) continue;
                ++kept[family];
                const auto& s = fibers[f].samples[i];
                if (!inRange(s, 0.)) ++outside[family];
                else if (classOf(blockKeyOf(s.point)) == BlockClass::Umbilicus) ++umbilicus[family];
            }
        }
        std::size_t seamBlocks = 0, umbilicusBlocks = 0;
        for (const auto kind : blockClass) { seamBlocks += kind == BlockClass::Seam; umbilicusBlocks += kind == BlockClass::Umbilicus; }
        *report = Json{
            {"fibers", {{"h", fibersOf[0]}, {"v", fibersOf[1]}}},
            {"samples", {{"h", samples[0]}, {"v", samples[1]}}},
            {"kept_samples", {{"h", kept[0]}, {"v", kept[1]}}},
            {"points", {{"h", total[0]}, {"v", total[1]}}},
            {"points_outside_z_range", {{"h", outside[0]}, {"v", outside[1]}}},
            {"points_in_umbilicus_blocks", {{"h", umbilicus[0]}, {"v", umbilicus[1]}}},
            {"blocks", blocks.size()}, {"seam_blocks", seamBlocks}, {"umbilicus_blocks_dropped", umbilicusBlocks},
            {"block_entries", E},
            {"lift", {{"crossings", crossingCount}, {"same_winding_crossings", sameWinding},
                      {"v_fibers_with_crossing", vFibersWithLift}, {"v_fibers_without_crossing", vFibersWithoutLift},
                      {"v_points_with_lift", withLift.load()}, {"v_points_without_lift", std::size_t(total[1]) - withLift.load()}}},
            {"timings", timings}};
    }
    return out;
}

namespace {

Json fileIdentity(const std::filesystem::path& path)
{
    const auto canonical = std::filesystem::canonical(path);
    const auto time = std::filesystem::last_write_time(canonical).time_since_epoch();
    return {{"path", canonical.string()}, {"bytes", std::filesystem::file_size(canonical)},
            {"modified_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(time).count()}};
}

// The winding direction and who states it: the store's umbilicus records (they must agree), else the open-data
// catalog's orientation of `volume`. Never guessed: unknown is an error.
std::pair<int, std::string> windingHandedness(const objects::ObjectCollection& store, const objects::CollectionTxn& txn,
                                              const std::string& volume)
{
    std::optional<int> stated;
    std::string source;
    store.scanObjects(txn, [&](const objects::CollectionObject& object) {
        if (const auto h = objects::umbilicusWindingHandedness(object.record)) {
            if (stated && *stated != *h) throw std::runtime_error("fiber cache: the store's umbilicus records state different winding handedness");
            stated = h;
            source = "store umbilicus: " + objects::umbilicusWindingHandednessSource(object.record);
        }
        return true;
    }, std::string("umbilicus"));
    if (stated) return {*stated, source};
    return vcr::catalog::catalogVolumeWindingHandedness(volume);
}

}  // namespace

Json ensureFiberCache(const std::filesystem::path& cache, const FiberCacheSource& source, const FiberCacheBuildOptions& options)
{
    const auto started = Clock::now();
    Json key{{"format", geometry::kFiberCacheVersion},
             {"winding_store", fileIdentity(source.windingStore)},
             {"umbilicus", fileIdentity(source.umbilicus)},
             {"winding_run", source.windingRun ? Json(*source.windingRun) : Json()},
             {"strip_run", source.stripRun ? Json(*source.stripRun) : Json()},
             {"sign_run", source.signRun ? Json(*source.signRun) : Json()},
             {"spacing", options.spacing}, {"max_gap", options.maxGap}, {"lift_reach", options.liftReach},
             {"lift_unit", options.liftUnit},
             {"z_range", options.zRange ? Json(*options.zRange) : Json()}};
    const auto keyText = key.dump();
    if (const auto info = geometry::readFiberCacheInfo(cache); info && info->key == keyText)
        return {{"cached", true}, {"key", key}, {"build", Json::parse(info->provenance)}, {"seconds", seconds(started)}};

    Json timings = Json::object(), provenance;
    auto at = Clock::now();
    objects::OpenOptions open;
    open.readOnly = true;
    auto store = objects::ObjectCollection::open(source.windingStore, open);
    const auto txn = store.read();
    const auto windingRun = objects::selectFiberGraphRun(store, txn, "winding", source.windingRun);
    // The strips are the extraction run's; their normals are signed by the store's normal-sign run.
    const auto runs = fiber_tracer::signedStripRuns(store, txn, source.signRun, source.stripRun);
    const auto [handedness, handednessSource] = windingHandedness(store, txn, runs.volume);
    timings["open"] = seconds(at);
    progress("open", timings["open"].get<double>());

    // The solve: per fiber family, enabled, winding, component; only the largest component's, and only fibers the
    // sign run signs.
    at = Clock::now();
    const auto solved = objects::readFiberGraphResultColumns(store, txn, windingRun);
    const auto signs = objects::readFiberGraphResultColumns(store, txn, runs.signRun);
    std::map<int64_t, std::size_t> componentSize;
    for (std::size_t r = 0; r < solved.fiberUuids.size(); ++r)
        if (solved.valid[r][3] && solved.valid[r][4]) ++componentSize[solved.integers[r][4]];
    if (componentSize.empty()) throw std::runtime_error("fiber cache: the winding run placed no fiber");
    const auto largest = std::max_element(componentSize.begin(), componentSize.end(),
                                          [](const auto& a, const auto& b) { return a.second < b.second; })->first;
    struct Row { std::size_t row; int sign; };
    std::vector<Row> rows;
    std::size_t unsigned_ = 0;
    for (std::size_t r = 0; r < solved.fiberUuids.size(); ++r) {
        const auto& v = solved.integers[r];
        const auto& ok = solved.valid[r];
        if (!(ok[0] && ok[1] && ok[3] && ok[4]) || v[1] == 0 || (v[0] != 0 && v[0] != 1) || v[4] != largest) continue;
        const auto found = std::lower_bound(signs.fiberUuids.begin(), signs.fiberUuids.end(), solved.fiberUuids[r]);
        const auto k = std::size_t(found - signs.fiberUuids.begin());
        if (found == signs.fiberUuids.end() || *found != solved.fiberUuids[r] || !signs.valid[k][2]
            || (signs.integers[k][2] != 1 && signs.integers[k][2] != -1)) { ++unsigned_; continue; }
        rows.push_back({r, int(signs.integers[k][2])});
    }
    timings["read_solve"] = seconds(at);
    progress("read_solve", timings["read_solve"].get<double>());
    if (rows.empty()) throw std::runtime_error("fiber cache: no fiber of the winding run's largest component is enabled, H or V, and signed");

    // Their strip samples: the whole run, every fiber whole; the normals signed.
    at = Clock::now();
    objects::StripSampleReader reader(store, txn, runs.stripRun);
    auto read = reader.all(options.workers);
    timings["read_strips"] = seconds(at);
    progress("read_strips", timings["read_strips"].get<double>());
    at = Clock::now();
    std::vector<int64_t> rowOf(read.size(), -1);
    for (std::size_t f = 0; f < read.size(); ++f) {
        const auto found = std::lower_bound(rows.begin(), rows.end(), read[f].samples.fiber,
            [&](const Row& row, const objects::StripFiberUuid& id) { return solved.fiberUuids[row.row] < id; });
        if (found != rows.end() && solved.fiberUuids[found->row] == read[f].samples.fiber) rowOf[f] = found - rows.begin();
    }
    std::vector<FiberCacheFiber> fibers(read.size());
    objects::parallelFor(read.size(), options.workers, [&](std::size_t f) {
        if (rowOf[f] < 0) return;
        const auto& row = rows[std::size_t(rowOf[f])];
        const auto& v = solved.integers[row.row];
        auto& in = read[f].samples.samples;
        auto& fiber = fibers[f];
        fiber.family = int(v[0]);
        fiber.winding = v[3];
        fiber.samples.reserve(in.size());
        for (const auto& s : in) {
            auto sample = fiber_tracer::toFiberStripSample(s);
            sample.normal *= double(row.sign);
            fiber.samples.push_back(sample);
        }
        std::vector<objects::StripSample>().swap(in);
    });
    std::vector<objects::StripPiece>().swap(read);
    std::erase_if(fibers, [](const FiberCacheFiber& f) { return f.samples.empty(); });
    const std::size_t readFibers = fibers.size();
    timings["convert_strips"] = seconds(at);
    progress("convert_strips", timings["convert_strips"].get<double>());
    std::size_t sampleCount = 0;
    for (const auto& f : fibers) sampleCount += f.samples.size();
    const std::size_t missing = rows.size() - readFibers;

    const auto umbilicus = objects::readUmbilicusFile(source.umbilicus);
    if (!umbilicus.metadataErrors.empty()) throw std::runtime_error("fiber cache: umbilicus metadata: " + umbilicus.metadataErrors.front());
    const geometry::WindingSeam seam(umbilicus.points, geometry::kFiberCacheSeamAngle, handedness);

    Json build;
    auto arrays = buildFiberCacheArrays(fibers, seam, options, &build);
    std::vector<FiberCacheFiber>().swap(fibers);
    at = Clock::now();
    provenance = Json{{"winding_run", windingRun}, {"strip_run", runs.stripRun}, {"sign_run", runs.signRun},
                      {"handedness", handedness}, {"handedness_source", handednessSource},
                      {"largest_component", largest}, {"solved_fibers", solved.fiberUuids.size()},
                      {"largest_component_fibers_unsigned", unsigned_}, {"signed_fibers", rows.size()},
                      {"fibers_read", readFibers}, {"fibers_without_strips", missing}, {"strip_samples", sampleCount}};
    provenance.update(build);
    for (const auto& [name, value] : timings.items()) provenance["timings"][name] = value;
    geometry::writeFiberCache(cache, arrays, options.spacing, options.liftUnit, keyText, provenance.dump());
    provenance["timings"]["write"] = seconds(at);
    progress("write", provenance["timings"]["write"].get<double>());
    return {{"cached", false}, {"key", key}, {"build", provenance}, {"seconds", seconds(started)}};
}

}  // namespace vc::fiber_graph
