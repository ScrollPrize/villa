// vc_winding_map <config.json>: the map of a whole scroll onto a straight spiral
// (vc_object_store geometry/WindingMap.hpp), solved on a fiber cache (vc/fiber_graph/FiberCacheBuild.hpp).
//
// Keys: cache (fiber cache file), out (directory). The umbilicus and the handedness are the cache's own (its key and
// provenance). Points: every `h_stride` (128) th H point, every `v_stride` (128) th V point lifted onto the H layer
// of its winding (V points without a lift are left out). Solve keys as WindingMapOptions: cells, axis_smooth,
// near_axis, bend, anchor, floors, soft, barrier, max_rounds, time_limit, converge,
// iterations, tolerance, workers, device.
// `box` ([[x, y, z], [x, y, z]], optional): only the points inside it, here and in the residuals.
// `cut` ({half: 100, spacing: 40}, optional): cut/winding_<w>.obj, every winding's sheet within `half` voxels of canonical
// height around the cell with the least determinant bound, `spacing` voxels apart, and cut/cut.json (that cell).
// Output: map.json; field.f32 + field.json (the spiral coordinate on a grid `field_cell` (64) voxels apart over the
// map's lattice); slice_z<z>.jpg at `slices` (3) heights, `slice_scale` (8) voxels per pixel: the map's sheets in
// white, H points green within half a winding of their sheet and red beyond, lifted V points cyan and magenta;
// report.json (also printed), with the residuals of every point of the cache.
#include "vc/fiber_graph/FiberCacheBuild.hpp"

#include <vc_object_store/ParallelFor.hpp>
#include <vc_object_store/geometry/WindingMap.hpp>
#include <vc_object_store/objects/UmbilicusFile.hpp>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <optional>

namespace {

using Json = nlohmann::json;
using vc::geometry::Point;
using vc::geometry::WindingMap;
using vc::geometry::FiberCacheView;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

// A cache point as the map takes it: where it is (a V point lifted onto its H layer), its winding and winding phase.
struct MapPoint { Point x; double winding, phase; };
// The points kept: inside the box.
struct Box {
    Point low{-1e300, -1e300, -1e300}, high{1e300, 1e300, 1e300};
    bool has(const Point& p) const { for (int a = 0; a < 3; ++a) if (p[a] < low[a] || p[a] > high[a]) return false; return true; }
};
std::optional<MapPoint> mapPoint(const FiberCacheView& v, const vc::geometry::WindingSeam& seam, const vc::geometry::FiberCacheBlock& block,
                                 bool vertical, int64_t i)
{
    float p[3];
    FiberCacheView::position(block, vertical ? v.vXyz : v.hXyz, i, p);
    MapPoint out{{p[0], p[1], p[2]}, double((vertical ? v.vWinding : v.hWinding)[i]), 0.};
    out.phase = seam.windingPhase(out.x);
    if (!vertical) return out;
    if (v.vLift[i] == vc::geometry::kFiberCacheNoLift) return std::nullopt;
    float n[3];
    FiberCacheView::normal(v.vNormal, i, n);
    const double lift = double(v.vLift[i]) * v.liftUnit;
    for (int a = 0; a < 3; ++a) out.x[std::size_t(a)] += lift * n[a];
    // The winding stays that of the unlifted point: a lift across the seam changes the phase by about a turn.
    const double lifted = seam.windingPhase(out.x);
    out.winding -= std::round(lifted - out.phase);
    out.phase = lifted;
    return out;
}

// |residual| of every cache point: percentiles and the fraction within half a winding, per family.
Json residuals(const WindingMap& map, const FiberCacheView& v, const vc::geometry::WindingSeam& seam, const Box& box, std::size_t workers)
{
    constexpr std::size_t bins = 2001;  // 1/100 windings, to 20
    std::vector<std::array<std::vector<uint64_t>, 2>> parts(workers);
    for (auto& p : parts) for (auto& h : p) h.assign(bins, 0);
    std::vector<std::array<uint64_t, 2>> outside(workers, {0, 0});
    std::vector<std::array<double, 2>> sums(workers, {0., 0.}), most(workers, {0., 0.});
    std::atomic<int64_t> next{0};
    vc::objects::parallelFor(workers, workers, [&](std::size_t w) {
        for (int64_t b; (b = next++) < v.blockCount;)
            for (int vertical = 0; vertical < 2; ++vertical) {
                const auto& block = v.blocks[b];
                const int64_t first = vertical ? block.vFirst : block.hFirst, count = vertical ? block.vCount : block.hCount;
                for (int64_t i = first; i < first + count; ++i) {
                    const auto point = mapPoint(v, seam, block, vertical, i);
                    if (!point || !box.has(point->x)) continue;
                    Point q;
                    if (!map.canonical(point->x, q)) { ++outside[w][std::size_t(vertical)]; continue; }
                    const double r = std::abs(map.residual(point->x, point->winding, point->phase));
                    ++parts[w][std::size_t(vertical)][std::min(bins - 1, std::size_t(r * 100.))];
                    sums[w][std::size_t(vertical)] += r;
                    most[w][std::size_t(vertical)] = std::max(most[w][std::size_t(vertical)], r);
                }
            }
    });
    Json out{{"unit", "windings from the sheet of the point's winding; percentiles of |residual|"}};
    for (int f = 0; f < 2; ++f) {
        std::vector<uint64_t> h(bins, 0);
        uint64_t total = 0, beyond = 0, within = 0;
        double sum = 0, largest = 0;
        for (std::size_t w = 0; w < workers; ++w) {
            sum += sums[w][std::size_t(f)];
            largest = std::max(largest, most[w][std::size_t(f)]);
            for (std::size_t k = 0; k < bins; ++k) h[k] += parts[w][std::size_t(f)][k];
            beyond += outside[w][std::size_t(f)];
        }
        for (const auto c : h) total += c;
        for (std::size_t k = 0; k < 50; ++k) within += h[k];
        const auto at = [&](double fraction) {
            uint64_t seen = 0;
            for (std::size_t k = 0; k < bins; ++k) if ((seen += h[k]) >= uint64_t(fraction * double(total))) return double(k) / 100.;
            return 20.;
        };
        out[f ? "v_lifted" : "h"] = {{"points", total}, {"outside_lattice", beyond}, {"mean", total ? sum / double(total) : 0.},
                                     {"p50", at(.5)}, {"p90", at(.9)}, {"p99", at(.99)}, {"max", largest},
                                     {"within_half_winding", total ? double(within) / double(total) : 0.}};
    }
    return out;
}

std::pair<Point, Point> extent(const WindingMap& map)
{
    Point low, high;
    for (int a = 0; a < 3; ++a) { low[a] = map.origin[a]; high[a] = map.origin[a] + double(map.shape[a] - 1) * map.cell; }
    return {low, high};
}

Json writeField(const WindingMap& map, const std::filesystem::path& dir, double cell, std::size_t workers)
{
    const auto [low, high] = extent(map);
    std::array<int64_t, 3> size;
    for (int a = 0; a < 3; ++a) size[a] = int64_t(std::floor((high[a] - low[a]) / cell)) + 1;
    std::vector<float> field(std::size_t(size[0] * size[1] * size[2]));
    vc::objects::parallelFor(std::size_t(size[2] * size[1]), workers, [&](std::size_t row) {
        const int64_t k = int64_t(row) / size[1], j = int64_t(row) % size[1];
        for (int64_t i = 0; i < size[0]; ++i) {
            Point q;
            map.canonical({low[0] + double(i) * cell, low[1] + double(j) * cell, low[2] + double(k) * cell}, q);
            field[std::size_t((k * size[1] + j) * size[0] + i)] = float(map.coil(q));
        }
    });
    std::ofstream(dir / "field.f32", std::ios::binary).write(reinterpret_cast<const char*>(field.data()), std::streamsize(field.size() * 4));
    Json info{{"origin", low}, {"cell", cell}, {"size_xyz", size}, {"dtype", "float32"}, {"order", "x fastest, then y, then z"},
              {"value", "spiral coordinate (sheet + winding phase): canonical radius over pitch"}};
    std::ofstream(dir / "field.json") << info.dump(1);
    return info;
}

void writeSlice(const WindingMap& map, const FiberCacheView& v, const vc::geometry::WindingSeam& seam, double z, double scale,
                const std::filesystem::path& path, std::size_t workers)
{
    const auto [low, high] = extent(map);
    const int width = int(std::ceil((high[0] - low[0]) / scale)), height = int(std::ceil((high[1] - low[1]) / scale));
    cv::Mat3b image(height, width, cv::Vec3b(40, 40, 40));
    vc::objects::parallelFor(std::size_t(height), workers, [&](std::size_t r) {
        for (int c = 0; c < width; ++c) {
            Point q;
            map.canonical({low[0] + (c + .5) * scale, low[1] + (double(r) + .5) * scale, z}, q);
            const double sheet = map.coil(q) - map.phase(q);
            if (std::abs(sheet - std::round(sheet)) * map.pitch < .6 * scale) image(int(r), c) = cv::Vec3b(200, 200, 200);
        }
    });
    for (int64_t b = 0; b < v.blockCount; ++b) {
        const auto& block = v.blocks[b];
        const double z0 = double(block.iz) * vc::geometry::kFiberCacheBlockSize;
        if (z0 > z + 8. || z0 + vc::geometry::kFiberCacheBlockSize < z - 8.) continue;
        for (int vertical = 0; vertical < 2; ++vertical) {
            const int64_t first = vertical ? block.vFirst : block.hFirst, count = vertical ? block.vCount : block.hCount;
            for (int64_t i = first; i < first + count; ++i) {
                const auto point = mapPoint(v, seam, block, vertical, i);
                if (!point || std::abs(point->x[2] - z) > 8.) continue;
                const bool on = std::abs(map.residual(point->x, point->winding, point->phase)) < .5;
                const int c = int((point->x[0] - low[0]) / scale), r = int((point->x[1] - low[1]) / scale);
                if (c < 0 || r < 0 || c >= width || r >= height) continue;
                image(r, c) = vertical ? (on ? cv::Vec3b(255, 255, 0) : cv::Vec3b(255, 0, 255)) : (on ? cv::Vec3b(0, 220, 0) : cv::Vec3b(0, 0, 255));
            }
        }
    }
    if (!cv::imwrite(path.string(), image, {cv::IMWRITE_JPEG_QUALITY, 90})) throw std::runtime_error("cannot write " + path.string());
}

// One OBJ per canonical sheet the points reach (named by input winding), with mesh stats: edge lengths, triangle
// areas, and folded triangles (their normal against the direction in which the spiral coordinate rises).
Json writeSheets(const WindingMap& map, double lowest, double highest, const std::filesystem::path& dir, double spacing, std::size_t workers,
                double heightLow = NAN, double heightHigh = NAN)
{
    std::filesystem::create_directories(dir);
    Json out = Json::array();
    std::vector<double> edges, areas;
    uint64_t folded = 0, triangles = 0;
    for (int64_t k = std::max<int64_t>(0, int64_t(std::floor(lowest))); k <= int64_t(std::floor(highest)); ++k) {
        const auto grid = map.sheet(double(k), spacing, workers, heightLow, heightHigh);
        const auto at = [&](int64_t r, int64_t c) { return grid.vertices[std::size_t(r * grid.columns + c)]; };
        const auto good = [&](const Point& p) { return std::isfinite(p[0]); };
        std::ofstream obj(dir / ("winding_" + std::to_string(k - map.offset) + ".obj"));
        std::vector<int64_t> index(grid.vertices.size(), 0);
        int64_t vertices = 0;
        for (std::size_t v = 0; v < grid.vertices.size(); ++v)
            if (good(grid.vertices[v])) {
                index[v] = ++vertices;
                obj << "v " << grid.vertices[v][0] << ' ' << grid.vertices[v][1] << ' ' << grid.vertices[v][2] << '\n';
            }
        uint64_t sheetTriangles = 0, sheetFolded = 0;
        const auto triangle = [&](int64_t r0, int64_t c0, int64_t r1, int64_t c1, int64_t r2, int64_t c2) {
            const Point a = at(r0, c0), b = at(r1, c1), c = at(r2, c2);
            if (!good(a) || !good(b) || !good(c)) return;
            obj << "f " << index[std::size_t(r0 * grid.columns + c0)] << ' ' << index[std::size_t(r1 * grid.columns + c1)] << ' '
                << index[std::size_t(r2 * grid.columns + c2)] << '\n';
            const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
            const double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
            areas.push_back(.5 * std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]));
            edges.push_back(std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]));
            // d coil / d x at the centroid: J^T times d coil / d q.
            const Point m{(a[0] + b[0] + c[0]) / 3., (a[1] + b[1] + c[1]) / 3., (a[2] + b[2] + c[2]) / 3.};
            Point q;
            double j[9];
            map.canonical(m, q, j);
            const double rq = std::hypot(q[0], q[1]), dq[2] = {q[0] / rq, q[1] / rq};
            double rising = 0.;
            for (int x = 0; x < 3; ++x) rising += n[x] * (dq[0] * j[x] + dq[1] * j[3 + x]);
            ++sheetTriangles;
            sheetFolded += rising * double(map.handedness) > 0.;
        };
        for (int64_t r = 0; r + 1 < grid.rows; ++r)
            for (int64_t c = 0; c + 1 < grid.columns; ++c) {
                triangle(r, c, r, c + 1, r + 1, c + 1);
                triangle(r, c, r + 1, c + 1, r + 1, c);
            }
        triangles += sheetTriangles;
        out.push_back({{"winding", k - map.offset}, {"vertices", vertices}, {"grid_vertices", grid.vertices.size()},
                       {"triangles", sheetTriangles}, {"folded", sheetFolded}});
        folded += sheetFolded;
    }
    const auto stats = [](std::vector<double> v) -> Json {
        if (v.empty()) return nullptr;
        std::sort(v.begin(), v.end());
        const auto at = [&](double f) { return v[std::min(v.size() - 1, std::size_t(f * double(v.size())))]; };
        return {{"min", v.front()}, {"p01", at(.01)}, {"p50", at(.5)}, {"p99", at(.99)}, {"max", v.back()}};
    };
    // Folded: triangles whose orientation differs from the sheet's own majority, counted below per sheet.
    uint64_t minority = 0;
    for (auto& s : out) {
        const uint64_t f = s["folded"], t = s["triangles"];
        s["folded"] = std::min(f, t - f);
        minority += std::min(f, t - f);
    }
    (void)folded;
    return {{"spacing_voxels", spacing}, {"triangles", triangles}, {"folded_triangles", minority},
            {"edge_length_voxels", stats(std::move(edges))}, {"triangle_area_voxels2", stats(std::move(areas))}, {"per_winding", out}};
}

int run(const Json& cfg)
{
    const auto started = Clock::now();
    const std::filesystem::path cachePath = cfg.at("cache").get<std::string>(), out = cfg.at("out").get<std::string>();
    std::filesystem::create_directories(out);
    vc::geometry::WindingMapOptions o;
    o.cells = cfg.value("cells", o.cells);
    o.axisSmooth = cfg.value("axis_smooth", o.axisSmooth);
    o.nearAxis = cfg.value("near_axis", o.nearAxis);
    o.bend = cfg.value("bend", o.bend);
    o.anchor = cfg.value("anchor", o.anchor);
    o.floors = cfg.value("floors", o.floors);
    o.soft = cfg.value("soft", o.soft);
    o.barrier = cfg.value("barrier", o.barrier);
    o.maxRounds = cfg.value("max_rounds", o.maxRounds);
    o.seconds = cfg.value("time_limit", o.seconds);
    o.converge = cfg.value("converge", o.converge);
    o.iterations = cfg.value("iterations", o.iterations);
    o.tolerance = cfg.value("tolerance", o.tolerance);
    o.workers = cfg.value("workers", o.workers);
    o.device = cfg.value("device", o.device);
    o.progress = [&](const std::string& what) { std::cerr << "[" << int64_t(seconds(started)) << " s] " << what << std::endl; };

    const auto host = vc::geometry::readFiberCache(cachePath, o.workers);
    const auto key = Json::parse(host.info.key), provenance = Json::parse(host.info.provenance);
    const auto umbilicus = vc::objects::readUmbilicusFile(key.at("umbilicus").at("path").get<std::string>());
    const vc::geometry::WindingSeam seam(umbilicus.points, vc::fiber_graph::kFiberCacheSeamAngle, provenance.at("handedness").get<int>());
    const auto v = host.view();
    o.progress("cache loaded");

    Box box;
    if (cfg.contains("box")) { box.low = cfg.at("box").at(0).get<Point>(); box.high = cfg.at("box").at(1).get<Point>(); }
    std::vector<double> xyz, winding, phase;
    const auto hStride = cfg.value("h_stride", int64_t(128)), vStride = cfg.value("v_stride", int64_t(128));
    for (int vertical = 0; vertical < 2; ++vertical)
        for (int64_t b = 0; b < v.blockCount; ++b) {
            const auto& block = v.blocks[b];
            const int64_t first = vertical ? block.vFirst : block.hFirst, count = vertical ? block.vCount : block.hCount;
            const int64_t stride = vertical ? vStride : hStride;
            for (int64_t i = first + (stride - first % stride) % stride; i < first + count; i += stride) {
                const auto point = mapPoint(v, seam, block, vertical, i);
                if (!point || !box.has(point->x)) continue;
                xyz.insert(xyz.end(), point->x.begin(), point->x.end());
                winding.push_back(point->winding);
                phase.push_back(point->phase);
            }
        }
    Json report{{"cache", cachePath}, {"points", winding.size()}, {"h_stride", hStride}, {"v_stride", vStride}};
    Json fit;
    const auto map = vc::geometry::solveWindingMap(xyz, winding, phase, seam, o, &fit);
    report["fit"] = fit;
    std::ofstream(out / "map.json") << map.json().dump();
    auto at = Clock::now();
    report["residuals_all_points"] = residuals(map, v, seam, box, o.workers);
    report["residuals_seconds"] = seconds(at);
    o.progress("residuals of all points");
    report["field"] = writeField(map, out, cfg.value("field_cell", 64.), o.workers);
    {
        at = Clock::now();
        const auto [least, most] = std::minmax_element(winding.begin(), winding.end());
        report["sheets"] = writeSheets(map, *least + double(map.offset), *most + double(map.offset), out / "sheets",
                                       cfg.value("sheet_spacing", map.cell), o.workers);
        report["sheets_seconds"] = seconds(at);
        // The cells nearest a fold; with `cut`, every winding's sheet in a band around the height of the worst.
        Json nearFold = Json::array();
        for (const auto& [centre, bound] : map.leastBoundCells(10, o.workers)) nearFold.push_back({{"centre", centre}, {"bound", bound}});
        report["least_bound_cells"] = nearFold;
        if (cfg.contains("cut")) {
            const Point centre = nearFold.at(0).at("centre").get<Point>();
            const double half = cfg.at("cut").value("half", 100.);
            report["cut"] = writeSheets(map, *least + double(map.offset), *most + double(map.offset), out / "cut", cfg.at("cut").value("spacing", 40.),
                                        o.workers, centre[2] - half, centre[2] + half);
            report["cut"]["centre"] = centre;
            report["cut"].erase("per_winding");
            std::ofstream(out / "cut" / "cut.json") << Json{{"centre", centre}, {"half", half}, {"bound", nearFold.at(0).at("bound")}}.dump(1);
        }
        o.progress("sheets written: " + std::to_string(report["sheets"]["triangles"].get<uint64_t>()) + " triangles, " +
                   std::to_string(report["sheets"]["folded_triangles"].get<uint64_t>()) + " folded");
    }
    const auto [low, high] = extent(map);
    const int slices = cfg.value("slices", 3);
    for (int s = 1; s <= slices; ++s) {
        const double z = std::round(low[2] + (high[2] - low[2]) * s / (slices + 1));
        writeSlice(map, v, seam, z, cfg.value("slice_scale", 8.), out / ("slice_z" + std::to_string(int64_t(z)) + ".jpg"), o.workers);
    }
    report["seconds"] = seconds(started);
    std::ofstream(out / "report.json") << report.dump(1);
    std::cout << report.dump(1) << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        if (argc != 2) {
            std::cerr << "usage: vc_winding_map <config.json>\n";
            return 2;
        }
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error(std::string("cannot read ") + argv[1]);
        Json cfg;
        in >> cfg;
        return run(cfg);
    } catch (const std::exception& problem) {
        std::cerr << "vc_winding_map: " << problem.what() << '\n';
        return 1;
    }
}
