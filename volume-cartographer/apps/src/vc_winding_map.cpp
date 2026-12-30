// vc_winding_map <config.json>: the map of a whole scroll onto a straight spiral
// (vc_object_store geometry/WindingMap.hpp), solved on a fiber cache (vc_object_store geometry/FiberCache.hpp).
//
// Keys: cache (fiber cache file), out (directory). The umbilicus and the handedness are the cache's own (its key and
// provenance). Points (selectPoints, the one selection for the fit and everything reported): every H point of the cache and every V point lifted onto the H layer of its winding (V points
// without a lift are left out), inside `box`, and of those only the ones at least near_axis from the umbilicus; how densely a fiber is sampled is the cache's spacing. Solve keys as WindingMapOptions: cells, axis_smooth,
// near_axis, bend, bend_scale ({from, power}), anchor, floors, soft, barrier, huber, max_rounds, coarse, centre ({below, windings}), fiber_weights ({from, width, window}), core ({margin, height, rank}), time_limit, converge,
// iterations, tolerance, workers, device.
// `box` ([[x, y, z], [x, y, z]], optional): only the points inside it, here and in the residuals.
// `cut` ({half: 100, spacing: 40}, optional): cut/winding_<w>.obj, every winding's sheet within `half` voxels of canonical
// height around the cell with the least determinant bound, `spacing` voxels apart, and cut/cut.json (that cell).
// Output: map.npz; levels/map_<cell>.npz (each level's map, loadable with `map`; WindingMap::write: NumPy npz, sparse nodes); field.f32 + field.json (the spiral coordinate on a grid `field_cell` (64) voxels apart over the
// map's lattice); slice_z<z>.jpg at `slices` (3) heights, `slice_scale` (8) voxels per pixel: the map's sheets in
// white, H points green within half a winding of their sheet and red beyond, lifted V points cyan and magenta;
// report.json (also printed), with the residuals of the points.
// `map` (optional): a map .npz to load instead of solving. `weights` (optional): a levels/weights_<cell>.f32 of a run on
// the same cache and box: the residuals of the points with fiber weight >= 1/2, and per fiber fibers.csv (fiberStats) (levels/: map_<cell>.npz, and with
// fiber_weights weights_<cell>.f32 and fibers_<cell>.csv, per point its fiber's weight, float32, in point order: H then lifted V, by block). `sheets_every` (1): only every n-th winding's sheet.
// `sheet_windings` ([first, last], counted from the points' lowest winding): only those windings' sheets. `sheet_slices` ({z: [...], half: 32, spacing: 16}): slices_obj/z_<z>/winding_<w>.obj,
// those sheets within `half` voxels of each canonical height. Sheet OBJs have quads where all four corners are.
// `samples` ({volume: CT OME-Zarr, level: 1, cache_dir, with_v: false, least: 10, count: 6, separation: 3000, half: 750, thickness: 8,
// whole: false, planes: [fiber, x, y, z], at: [[x, y, z], ...], surfaces: [{name, path (tifxyz)}, ...]}, optional): samples/sample_<k>/, layered TIFF slices around the points farthest from their
// sheets, or with `at` around the H points nearest those given (writeSamples).

#include <vc_object_store/ParallelFor.hpp>
#include <vc_object_store/geometry/FiberCache.hpp>
#include <vc_object_store/geometry/FiberCachePoints.hpp>
#include <vc_object_store/geometry/WindingMap.hpp>
#include <vc_object_store/objects/UmbilicusFile.hpp>

#include <unordered_map>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <vc_reader/grid.hpp>
#include <vc_reader/image_write.hpp>
#include <vc_reader/tifxyz.hpp>
#include <vc_reader/zarr.hpp>

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <set>

namespace {

using Json = nlohmann::json;
using vc::geometry::Point;
using vc::geometry::WindingMap;
using vc::geometry::FiberCacheView;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

// The points kept: inside the box.
struct Box { Point low{-1e300, -1e300, -1e300}, high{1e300, 1e300, 1e300}; };

// The points of the fit, selected once: the cache points as the map takes them (FiberCachePoints.hpp, V points without
// a lift left out) inside the box, of those the ones windingMapPoints keeps (away from the umbilicus). The solve and
// every residual, statistic, sample and slice use these and no others.
struct Points : vc::geometry::FiberCachePoints {
    double residual(const WindingMap& map, std::size_t i) const { return map.residual(at(i), winding[i], phase[i]); }
};
Points selectPoints(const FiberCacheView& v, const vc::geometry::WindingSeam& seam, const Box& box, const vc::geometry::WindingMapOptions& o)
{
    const auto all = vc::geometry::fiberCachePoints(v, seam, box.low, box.high, false, o.workers);
    return {all.select(vc::geometry::windingMapPoints(all.xyz, seam, o))};
}

// |residual| of the points (as solved) whose fiber weight is at least 1/2: count, median, p90, p99, max, fraction within
// half a winding.
Json trustedResiduals(const WindingMap& map, const Points& points, std::span<const double> weight, std::size_t workers)
{
    std::vector<std::size_t> trusted;
    for (std::size_t i = 0; i < weight.size(); ++i) if (weight[i] >= .5) trusted.push_back(i);
    std::vector<double> r(trusted.size());
    vc::objects::parallelFor(trusted.size(), workers, [&](std::size_t k) {
        r[k] = std::abs(points.residual(map, trusted[k]));
    });
    std::sort(r.begin(), r.end());
    const auto at = [&](double q) { return r.empty() ? 0. : r[std::min(r.size() - 1, std::size_t(q * double(r.size())))]; };
    const double within = double(std::lower_bound(r.begin(), r.end(), .5) - r.begin());
    return {{"points", r.size()}, {"of", weight.size()}, {"p50", at(.5)}, {"p90", at(.9)}, {"p99", at(.99)}, {"max", r.empty() ? 0. : r.back()},
            {"within_half_winding", r.empty() ? 0. : within / double(r.size())}};
}
// Per fiber (points with weights): its points, weight, mean signed and largest |residual|, the largest |rolling mean|
// of its signed residual over the points of the fiber within 1.5 and 2.5 `interval`s (traced) of each of its points
// (about 3 and 5 points along it), and centroid, written to `path`
// (CSV); returned, per weight bin, the fibers, their points, the median of their largest |residual| and how many
// have one beyond 2, 5, 10 and 20 windings.
Json fiberStats(const WindingMap& map, const Points& points, std::span<const double> weight, double interval, std::size_t workers,
                const std::filesystem::path& path)
{
    std::vector<double> r(points.size());
    vc::objects::parallelFor(points.size(), workers, [&](std::size_t i) { r[i] = points.residual(map, i); });
    struct Fiber { int64_t points = 0; double weight = 0, sum = 0, most = 0, rolling[2] = {0, 0}; Point centre{0, 0, 0}; std::vector<std::size_t> at; };
    std::unordered_map<int64_t, Fiber> fibers;
    for (std::size_t i = 0; i < r.size(); ++i) {
        auto& f = fibers[points.fiber[i]];
        ++f.points; f.weight = weight[i]; f.sum += r[i]; f.most = std::max(f.most, std::abs(r[i]));
        for (int a = 0; a < 3; ++a) f.centre[std::size_t(a)] += points.xyz[3 * i + std::size_t(a)];
        f.at.push_back(i);
    }
    std::vector<Fiber*> list;
    for (auto& [id, f] : fibers) list.push_back(&f);
    vc::objects::parallelFor(list.size(), workers, [&](std::size_t n) {
        auto& f = *list[n];
        for (const auto i : f.at) {
            double sum[2] = {0, 0}, number[2] = {0, 0};
            for (const auto j : f.at) {
                const Point &a = points.traced[i], &b = points.traced[j];
                const double d = std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
                for (int w = 0; w < 2; ++w) if (d <= (1.5 + w) * interval) { sum[w] += r[j]; number[w] += 1; }
            }
            for (int w = 0; w < 2; ++w) f.rolling[w] = std::max(f.rolling[w], std::abs(sum[w] / number[w]));
        }
    });
    std::ofstream csv(path);
    csv << "fiber,points,weight,mean_signed_residual,max_abs_residual,max_rolling3,max_rolling5,x,y,z\n";
    const std::vector<double> edges{0., .1, .25, .5, .75, .9, 1.0000001};
    const std::vector<double> beyond{2., 5., 10., 20.};
    std::vector<std::vector<double>> most(edges.size() - 1);
    std::vector<int64_t> binPoints(edges.size() - 1, 0);
    std::vector<std::vector<int64_t>> over(edges.size() - 1, std::vector<int64_t>(beyond.size(), 0));
    for (const auto& [id, f] : fibers) {
        csv << id << ',' << f.points << ',' << f.weight << ',' << f.sum / double(f.points) << ',' << f.most << ',' << f.rolling[0] << ',' << f.rolling[1];
        for (int a = 0; a < 3; ++a) csv << ',' << f.centre[std::size_t(a)] / double(f.points);
        csv << '\n';
        const std::size_t b = std::size_t(std::upper_bound(edges.begin(), edges.end(), f.weight) - edges.begin()) - 1;
        if (b >= most.size()) continue;
        most[b].push_back(f.most); binPoints[b] += f.points;
        for (std::size_t k = 0; k < beyond.size(); ++k) over[b][k] += f.most > beyond[k];
    }
    Json out = Json::array();
    for (std::size_t b = 0; b < most.size(); ++b) {
        auto& m = most[b];
        double median = 0;
        if (!m.empty()) { std::nth_element(m.begin(), m.begin() + std::ptrdiff_t(m.size() / 2), m.end()); median = m[m.size() / 2]; }
        out.push_back({{"weight_from", edges[b]}, {"weight_to", std::min(1., edges[b + 1])}, {"fibers", m.size()}, {"points", binPoints[b]},
                       {"median_max_abs_residual", median}, {"max_beyond_2", over[b][0]}, {"max_beyond_5", over[b][1]},
                       {"max_beyond_10", over[b][2]}, {"max_beyond_20", over[b][3]}});
    }
    return out;
}
std::string describeFibers(const Json& bins)
{
    std::string text = "fibers by weight (fibers, points, median of their largest |residual|, fibers with one beyond 2/5/10/20 windings):";
    for (const auto& b : bins) {
        char line[256];
        std::snprintf(line, sizeof line, "\n  [%.2f, %.2f]: %lld fibers, %lld points, median %.2f, beyond %lld/%lld/%lld/%lld", b["weight_from"].get<double>(),
                      b["weight_to"].get<double>(), (long long)b["fibers"].get<int64_t>(), (long long)b["points"].get<int64_t>(),
                      b["median_max_abs_residual"].get<double>(), (long long)b["max_beyond_2"].get<int64_t>(), (long long)b["max_beyond_5"].get<int64_t>(),
                      (long long)b["max_beyond_10"].get<int64_t>(), (long long)b["max_beyond_20"].get<int64_t>());
        text += line;
    }
    return text;
}
std::string describeTrusted(const Json& t)
{
    return std::to_string(t["points"].get<std::size_t>()) + " of " + std::to_string(t["of"].get<std::size_t>()) + " points with fiber weight >= 1/2: median " +
           std::to_string(t["p50"].get<double>()) + ", p90 " + std::to_string(t["p90"].get<double>()) + ", p99 " + std::to_string(t["p99"].get<double>()) +
           ", max " + std::to_string(t["max"].get<double>()) + " windings; " + std::to_string(100. * t["within_half_winding"].get<double>()) + " % within half a winding";
}

// |residual| of the points: percentiles and the fraction within half a winding, per family, and of the H points by
// how many windings their sheet is above the hollow core at their height (WindingMap::coreCoil).
Json residuals(const WindingMap& map, const Points& points, std::size_t workers)
{
    constexpr std::size_t bins = 2001;  // 1/100 windings, to 20
    constexpr std::array<double, 6> bands{-HUGE_VAL, 5., 10., 20., 40., HUGE_VAL};  // windings above the core
    constexpr std::size_t groups = 2 + bands.size() - 1;
    struct Part { std::array<std::vector<uint64_t>, groups> h; std::array<uint64_t, groups> outside{}; std::array<double, groups> sum{}, most{}; };
    std::vector<Part> parts(workers);
    for (auto& p : parts) for (auto& h : p.h) h.assign(bins, 0);
    const std::size_t per = (points.size() + workers - 1) / workers;
    vc::objects::parallelFor(workers, workers, [&](std::size_t w) {
        auto& part = parts[w];
        for (std::size_t i = w * per; i < std::min(points.size(), (w + 1) * per); ++i) {
            const Point x = points.at(i);
            std::size_t of[2] = {points.vertical[i], groups};
            if (!points.vertical[i]) {
                const double above = points.winding[i] + double(map.offset) + points.phase[i] - map.coreCoil(x[2]);
                for (std::size_t band = 0; band + 1 < bands.size(); ++band) if (above >= bands[band] && above < bands[band + 1]) of[1] = 2 + band;
            }
            Point q;
            const bool inside = map.canonical(x, q);
            const double r = inside ? std::abs(points.residual(map, i)) : 0.;
            for (const auto g : of) {
                if (g == groups) continue;
                if (!inside) { ++part.outside[g]; continue; }
                ++part.h[g][std::min(bins - 1, std::size_t(r * 100.))];
                part.sum[g] += r;
                part.most[g] = std::max(part.most[g], r);
            }
        }
    });
    Json out{{"unit", "windings from the sheet of the point's winding; percentiles of |residual|"}, {"h_by_windings_above_core", Json::array()}};
    for (std::size_t g = 0; g < groups; ++g) {
        std::vector<uint64_t> h(bins, 0);
        uint64_t total = 0, beyond = 0, within = 0;
        double sum = 0, largest = 0;
        for (const auto& part : parts) {
            sum += part.sum[g];
            largest = std::max(largest, part.most[g]);
            for (std::size_t k = 0; k < bins; ++k) h[k] += part.h[g][k];
            beyond += part.outside[g];
        }
        for (const auto c : h) total += c;
        for (std::size_t k = 0; k < 50; ++k) within += h[k];
        const auto at = [&](double fraction) {
            uint64_t seen = 0;
            for (std::size_t k = 0; k < bins; ++k) if ((seen += h[k]) >= uint64_t(fraction * double(total))) return double(k) / 100.;
            return 20.;
        };
        Json stats{{"points", total}, {"outside_lattice", beyond}, {"mean", total ? sum / double(total) : 0.},
                   {"p50", at(.5)}, {"p90", at(.9)}, {"p99", at(.99)}, {"max", largest},
                   {"within_half_winding", total ? double(within) / double(total) : 0.}};
        if (g < 2) out[g ? "v_lifted" : "h"] = stats;
        else {
            stats["from"] = g == 2 ? Json(nullptr) : Json(bands[g - 2]);
            stats["to"] = g + 1 == groups ? Json(nullptr) : Json(bands[g - 1]);
            out["h_by_windings_above_core"].push_back(stats);
        }
    }
    return out;
}

Json writeField(const WindingMap& map, const std::filesystem::path& dir, double cell, std::size_t workers)
{
    const auto [low, high] = map.extent();
    std::array<int64_t, 3> size;
    for (int a = 0; a < 3; ++a) size[a] = int64_t(std::floor((high[a] - low[a]) / cell)) + 1;
    std::vector<float> field(std::size_t(size[0] * size[1] * size[2]));
    vc::objects::parallelFor(std::size_t(size[2] * size[1]), workers, [&](std::size_t row) {
        const int64_t k = int64_t(row) / size[1], j = int64_t(row) % size[1];
        for (int64_t i = 0; i < size[0]; ++i) {
            Point q;
            const Point x{low[0] + double(i) * cell, low[1] + double(j) * cell, low[2] + double(k) * cell};
            map.canonical(x, q);
            field[std::size_t((k * size[1] + j) * size[0] + i)] = map.hollow(x, q) ? NAN : float(map.coil(q));
        }
    });
    std::ofstream(dir / "field.f32", std::ios::binary).write(reinterpret_cast<const char*>(field.data()), std::streamsize(field.size() * 4));
    Json info{{"origin", low}, {"cell", cell}, {"size_xyz", size}, {"dtype", "float32"}, {"order", "x fastest, then y, then z"},
              {"value", "spiral coordinate (sheet + winding phase): canonical radius over pitch; NaN in the hollow core"}};
    std::ofstream(dir / "field.json") << info.dump(1);
    return info;
}

void writeSlice(const WindingMap& map, const Points& points, double z, double scale, const std::filesystem::path& path, std::size_t workers)
{
    const auto [low, high] = map.extent();
    const int width = int(std::ceil((high[0] - low[0]) / scale)), height = int(std::ceil((high[1] - low[1]) / scale));
    cv::Mat3b image(height, width, cv::Vec3b(40, 40, 40));
    vc::objects::parallelFor(std::size_t(height), workers, [&](std::size_t r) {
        for (int c = 0; c < width; ++c) {
            Point q;
            const Point x{low[0] + (c + .5) * scale, low[1] + (double(r) + .5) * scale, z};
            map.canonical(x, q);
            if (map.hollow(x, q)) continue;
            const double sheet = map.coil(q) - map.phase(q);
            if (std::abs(sheet - std::round(sheet)) * map.pitch < .6 * scale) image(int(r), c) = cv::Vec3b(200, 200, 200);
        }
    });
    for (std::size_t i = 0; i < points.size(); ++i) {
        const Point x = points.at(i);
        if (std::abs(x[2] - z) > 8.) continue;
        const bool on = std::abs(points.residual(map, i)) < .5;
        const int c = int((x[0] - low[0]) / scale), r = int((x[1] - low[1]) / scale);
        if (c < 0 || r < 0 || c >= width || r >= height) continue;
        image(r, c) = points.vertical[i] ? (on ? cv::Vec3b(255, 255, 0) : cv::Vec3b(255, 0, 255)) : (on ? cv::Vec3b(0, 220, 0) : cv::Vec3b(0, 0, 255));
    }
    if (!cv::imwrite(path.string(), image, {cv::IMWRITE_JPEG_QUALITY, 90})) throw std::runtime_error("cannot write " + path.string());
}

// One OBJ per canonical sheet the points reach (named by input winding), with mesh stats: edge lengths, triangle
// areas, and folded triangles (their normal against the direction in which the spiral coordinate rises).
Json writeSheets(const WindingMap& map, double lowest, double highest, const std::filesystem::path& dir, double spacing, std::size_t workers,
                double heightLow = NAN, double heightHigh = NAN, int64_t every = 1)
{
    std::filesystem::create_directories(dir);
    Json out = Json::array();
    std::vector<double> edges, areas;
    std::array<std::vector<double>, 2> turns;  // degrees: along the turn (columns), along the height (rows)
    uint64_t folded = 0, triangles = 0;
    for (int64_t k = std::max<int64_t>(0, int64_t(std::floor(lowest))); k <= int64_t(std::floor(highest)); ++k) {
        if ((k - map.offset) % every) continue;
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
        // (faces: a quad where all four corners are, else the triangles there are)
        const auto triangle = [&](int64_t r0, int64_t c0, int64_t r1, int64_t c1, int64_t r2, int64_t c2, bool face) {
            const Point a = at(r0, c0), b = at(r1, c1), c = at(r2, c2);
            if (!good(a) || !good(b) || !good(c)) return;
            if (face) obj << "f " << index[std::size_t(r0 * grid.columns + c0)] << ' ' << index[std::size_t(r1 * grid.columns + c1)] << ' '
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
                const bool quad = good(at(r, c)) && good(at(r, c + 1)) && good(at(r + 1, c + 1)) && good(at(r + 1, c));
                if (quad)
                    obj << "f " << index[std::size_t(r * grid.columns + c)] << ' ' << index[std::size_t(r * grid.columns + c + 1)] << ' '
                        << index[std::size_t((r + 1) * grid.columns + c + 1)] << ' ' << index[std::size_t((r + 1) * grid.columns + c)] << '\n';
                triangle(r, c, r, c + 1, r + 1, c + 1, !quad);
                triangle(r, c, r + 1, c + 1, r + 1, c, !quad);
            }
        // How far the sheet turns from one grid step to the next: the angle between the two steps at a vertex.
        for (int along = 0; along < 2; ++along)
            for (int64_t r = along; r + along < grid.rows; ++r)
                for (int64_t c = 1 - along; c + 1 - along < grid.columns; ++c) {
                    const Point a = at(r - along, c - 1 + along), b = at(r, c), d = at(r + along, c + 1 - along);
                    if (!good(a) || !good(b) || !good(d)) continue;
                    const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {d[0] - b[0], d[1] - b[1], d[2] - b[2]};
                    const double cross[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
                    turns[std::size_t(along)].push_back(57.29577951308232 * std::atan2(std::sqrt(cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]),
                                                                                      u[0] * w[0] + u[1] * w[1] + u[2] * w[2]));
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
        return {{"min", v.front()}, {"p01", at(.01)}, {"p50", at(.5)}, {"p90", at(.9)}, {"p99", at(.99)}, {"max", v.back()}};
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
            {"turn_angle_degrees", {{"unit", "angle between consecutive grid steps of a sheet, at every vertex"},
                                    {"along_turn", stats(std::move(turns[0]))}, {"along_height", stats(std::move(turns[1]))}}},
            {"edge_length_voxels", stats(std::move(edges))}, {"triangle_area_voxels2", stats(std::move(areas))}, {"per_winding", out}};
}

// Samples of the points farthest from their sheets (H points in the box; with `with_v` V points too, lifted as the fit takes them):
// the worst point, then each next worst at least `separation` voxels from those taken, `count` at most, none below
// `least` windings. Per sample, sample_<k>/: one TIFF per plane through the point, across its fiber (normal: the
// fiber's direction there) and normal to x, y and z, `half` voxels to each side (`whole`: over the map's lattice box), one pixel per voxel of CT level
// `level`, as layers (RGBA, transparent where empty): the CT; the fitted map's sheets where they cross the plane, in
// its winding's colour; the cache points within `thickness` voxels of the plane (V points where they were traced,
// not lifted), in their winding's colour, the sample's own fiber circled white; the same points by |residual|
// (green within 1/2 a winding, yellow within 2, red beyond); per point a line to where the map has its winding's sheet
// (its canonical point moved radially by its residual, mapped back, projected into the plane), in its winding's colour.
// With `at` the samples are the H points nearest the points given instead, with `fibers` (ids) each fiber's point
// farthest from its sheet. The sample's own fiber is drawn projected into every plane (all its points, ringed); the
// umbilicus at the point's height is a cyan diamond on the residual page. With `surfaces`, a page more per surface:
// where it crosses the plane, white. `own_fiber` false: the sample's own fiber is not projected and ringed. sample.json: the point, its winding and
// residual.
// Colours by winding: one hue per winding (golden-ratio steps), the same in every layer and sample.
cv::Vec4b windingColour(int64_t winding)
{
    const double hue = std::fmod(double(winding) * .6180339887498949 + 10., 1.) * 6.;
    const int sector = int(hue);
    const double f = hue - sector;
    const auto c = [](double v) { return std::uint8_t(std::lround(255 * v)); };
    double rgb[3];
    switch (sector) {
        case 0: rgb[0] = 1; rgb[1] = f; rgb[2] = 0; break;
        case 1: rgb[0] = 1 - f; rgb[1] = 1; rgb[2] = 0; break;
        case 2: rgb[0] = 0; rgb[1] = 1; rgb[2] = f; break;
        case 3: rgb[0] = 0; rgb[1] = 1 - f; rgb[2] = 1; break;
        case 4: rgb[0] = f; rgb[1] = 0; rgb[2] = 1; break;
        default: rgb[0] = 1; rgb[1] = 0; rgb[2] = 1 - f; break;
    }
    return {c(rgb[0]), c(rgb[1]), c(rgb[2]), 255};
}

Json writeSamples(const WindingMap& map, const Points& points, const vc::geometry::WindingSeam& seam, double interval,
                  const std::filesystem::path& dir, const Json& cfg, std::size_t workers)
{
    const double least = cfg.value("least", 10.), separation = cfg.value("separation", 3000.), half = cfg.value("half", 750.),
                 thickness = cfg.value("thickness", 8.);
    const int count = cfg.value("count", 6), families = cfg.value("with_v", false) ? 2 : 1;
    const bool showOwn = cfg.value("own_fiber", true);
    // The points beyond `least`, worst first.
    struct Far { double r; std::size_t point; };
    std::vector<std::vector<Far>> found(workers);
    const std::size_t per = (points.size() + workers - 1) / workers;
    vc::objects::parallelFor(workers, workers, [&](std::size_t w) {
        for (std::size_t i = w * per; i < std::min(points.size(), (w + 1) * per); ++i) {
            Point q;
            if (points.vertical[i] >= families || !map.canonical(points.at(i), q)) continue;
            const double r = std::abs(points.residual(map, i));
            if (r >= least) found[w].push_back({r, i});
        }
    });
    std::vector<Far> distant;
    for (auto& f : found) distant.insert(distant.end(), f.begin(), f.end());
    std::sort(distant.begin(), distant.end(), [](const Far& a, const Far& b) { return a.r > b.r; });
    std::vector<Far> taken;
    std::vector<Point> places;
    // With `at`: the H points nearest the points given, instead of the worst ones.
    for (const auto& given : cfg.value("at", Json::array())) {
        const Point p = given.get<Point>();
        Far best{-1, 0};
        double nearest = HUGE_VAL;
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (points.vertical[i]) continue;
            const Point& x = points.traced[i];
            const double d = std::hypot(x[0] - p[0], x[1] - p[1], x[2] - p[2]);
            if (d < nearest) { nearest = d; best = {0, i}; }
        }
        if (!std::isfinite(nearest)) throw std::runtime_error("samples: no H point near " + given.dump());
        best.r = std::abs(points.residual(map, best.point));
        taken.push_back(best);
        places.push_back(points.traced[best.point]);
    }
    // With `fibers` (ids as in the cache): each fiber's point farthest from its sheet.
    for (const auto& given : cfg.value("fibers", Json::array())) {
        const int64_t id = given.get<int64_t>();
        Far best{-1, 0};
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (points.fiber[i] != id) continue;
            const double r = std::abs(points.residual(map, i));
            if (r > best.r) best = {r, i};
        }
        if (best.r < 0) throw std::runtime_error("samples: no point of fiber " + given.dump());
        taken.push_back(best);
        places.push_back(points.traced[best.point]);
    }
    for (const auto& f : distant) {
        if (cfg.contains("at") || cfg.contains("fibers")) break;
        if (int(taken.size()) >= count) break;
        const Point x = points.traced[f.point];
        bool apart = true;
        for (const auto& p : places) if (std::hypot(x[0] - p[0], x[1] - p[1], x[2] - p[2]) < separation) apart = false;
        if (apart) { taken.push_back(f); places.push_back(x); }
    }
    // `surfaces` ([{name, path}], tifxyz): one more page each, the surface where it crosses the plane.
    struct Shown { std::string name; int64_t rows, columns; std::vector<float> xyz; std::vector<uint8_t> valid; };
    std::vector<Shown> shown;
    for (const auto& one : cfg.value("surfaces", Json::array())) {
        const auto grid = vcr::tifxyz::read(one.at("path").get<std::string>());
        const auto& xyz = grid.xyz();
        const auto& valid = grid.valid();
        shown.push_back({one.at("name").get<std::string>(), int64_t(grid.rows()), int64_t(grid.cols()), {xyz.begin(), xyz.end()}, {valid.begin(), valid.end()}});
    }
    vcr::zarr::OpenOptions openOptions;
    if (cfg.contains("cache_dir")) openOptions.cacheDirs = {cfg.at("cache_dir").get<std::string>()};
    auto ct = vcr::zarr::openPyramidLevel(cfg.at("volume").get<std::string>(), cfg.value("level", 1), openOptions);
    vcr::grid::Request request;
    request.levels = {vcr::zarr::gridLevel(ct)};
    const double pixel = ct.placement.scale[2];  // level-0 voxels per pixel (one pixel per voxel of the level)
    const bool whole = cfg.value("whole", false);
    const auto [latticeLow, latticeHigh] = map.extent();
    Json out = Json::array();
    for (std::size_t k = 0; k < taken.size(); ++k) {
        const auto& f = taken[k];
        const std::size_t self = f.point;
        const Point x = places[k];
        // The fiber's direction: between the points next to it of its fiber (when they are within 3 intervals).
        Point along{0, 0, 0};
        for (const std::size_t j : {self - 1, self + 1}) {
            if (j >= points.size() || points.fiber[j] != points.fiber[self]) continue;
            const Point& p = points.traced[j];
            const double d[3] = {p[0] - x[0], p[1] - x[1], p[2] - x[2]}, length = std::hypot(d[0], d[1], d[2]);
            if (length > 3 * interval || length == 0) continue;
            const double sign = j < self ? -1. : 1.;
            for (int a = 0; a < 3; ++a) along[std::size_t(a)] += sign * d[a] / length;
        }
        const Point mapped = points.at(self);
        const int64_t own = int64_t(points.winding[self]);
        const auto sampleDir = dir / ("sample_" + std::to_string(k));
        std::filesystem::create_directories(sampleDir);
        struct Frame { std::string name; Point normal; };
        std::vector<Frame> frames;
        if (std::hypot(along[0], along[1], along[2]) > 0) frames.push_back({"fiber", along});
        frames.push_back({"x", {1, 0, 0}}); frames.push_back({"y", {0, 1, 0}}); frames.push_back({"z", {0, 0, 1}});
        // `planes`: only those named (fiber, x, y, z).
        if (cfg.contains("planes")) {
            const auto wanted = cfg.at("planes").get<std::vector<std::string>>();
            std::erase_if(frames, [&](const Frame& f) { return std::find(wanted.begin(), wanted.end(), f.name) == wanted.end(); });
        }
        // Where the map has the point's own winding's sheet (its canonical point moved radially by its residual), and
        // which sheet it has at the point.
        Point own_sheet{NAN, NAN, NAN}, q0;
        double signedResidual = NAN, sheetThere = NAN;
        if (map.canonical(mapped, q0)) {
            signedResidual = points.residual(map, self);
            sheetThere = double(own) + signedResidual;
            const double radius = std::hypot(q0[0], q0[1]), scale = (radius - signedResidual * map.pitch) / radius;
            if (!(scale > 0 && map.volume({q0[0] * scale, q0[1] * scale, q0[2]}, own_sheet, false))) own_sheet = {NAN, NAN, NAN};
        }
        Json planesOut = Json::array();
        for (auto& frame : frames) {
            Point nrm = frame.normal;
            const double nl = std::hypot(nrm[0], nrm[1], nrm[2]);
            for (auto& c : nrm) c /= nl;
            // In-plane axes: dx across Z where possible (horizontal), dy = normal x dx.
            Point dx = std::abs(nrm[2]) < .9 ? Point{-nrm[1], nrm[0], 0} : Point{1, 0, 0};
            if (frame.name == "x") dx = {0, 1, 0};
            if (frame.name == "y") dx = {1, 0, 0};
            {
                const double d = dx[0] * nrm[0] + dx[1] * nrm[1] + dx[2] * nrm[2];
                for (int a = 0; a < 3; ++a) dx[std::size_t(a)] -= d * nrm[std::size_t(a)];
                const double l = std::hypot(dx[0], dx[1], dx[2]);
                for (auto& c : dx) c /= l;
            }
            Point dy{nrm[1] * dx[2] - nrm[2] * dx[1], nrm[2] * dx[0] - nrm[0] * dx[2], nrm[0] * dx[1] - nrm[1] * dx[0]};
            if (frame.name != "fiber" && frame.name != "z") dy = {0, 0, 1};  // x and y planes: Z down the image
            // The plane's extent along dx and dy from the point: `half` each way, or (whole) over the map's lattice box.
            double u0 = -half, u1 = half, w0 = -half, w1 = half;
            if (whole) {
                u0 = w0 = HUGE_VAL; u1 = w1 = -HUGE_VAL;
                for (int corner = 0; corner < 8; ++corner) {
                    double u = 0, w = 0;
                    for (int a = 0; a < 3; ++a) {
                        const double c = (corner >> a) & 1 ? latticeHigh[std::size_t(a)] : latticeLow[std::size_t(a)];
                        u += (c - x[std::size_t(a)]) * dx[std::size_t(a)];
                        w += (c - x[std::size_t(a)]) * dy[std::size_t(a)];
                    }
                    u0 = std::min(u0, u); u1 = std::max(u1, u); w0 = std::min(w0, w); w1 = std::max(w1, w);
                }
            }
            const int width = int(std::lround((u1 - u0) / pixel)) + 1, height = int(std::lround((w1 - w0) / pixel)) + 1;
            Point origin;
            for (int a = 0; a < 3; ++a) origin[std::size_t(a)] = x[std::size_t(a)] + u0 * dx[std::size_t(a)] + w0 * dy[std::size_t(a)];
            vcr::grid::Plane plane;
            for (int a = 0; a < 3; ++a) {
                plane.origin[std::size_t(a)] = float(origin[std::size_t(a)]);
                plane.dx[std::size_t(a)] = float(pixel * dx[std::size_t(a)]);
                plane.dy[std::size_t(a)] = float(pixel * dy[std::size_t(a)]);
                plane.normal[std::size_t(a)] = float(nrm[std::size_t(a)]);
            }
            plane.width = width; plane.height = height;
            const auto sampled = vcr::grid::sample(plane, request);
            const std::size_t pixels = std::size_t(width) * std::size_t(height);
            // The CT, stretched from its 1st to its 99.5th percentile.
            std::vector<float> finite;
            for (std::size_t i = 0; i < pixels; ++i) if (std::isfinite(sampled.values[i])) finite.push_back(sampled.values[i]);
            float lo = 0, hi = 1;
            if (!finite.empty()) {
                std::nth_element(finite.begin(), finite.begin() + std::ptrdiff_t(finite.size() / 100), finite.end());
                lo = finite[finite.size() / 100];
                std::nth_element(finite.begin(), finite.begin() + std::ptrdiff_t(finite.size() * 995 / 1000), finite.end());
                hi = std::max(lo + 1, finite[finite.size() * 995 / 1000]);
            }
            cv::Mat_<cv::Vec4b> ctPage(height, width, cv::Vec4b(0, 0, 0, 0)), modelPage(height, width, cv::Vec4b(0, 0, 0, 0)),
                fibersPage(height, width, cv::Vec4b(0, 0, 0, 0)), errorPage(height, width, cv::Vec4b(0, 0, 0, 0)),
                movesPage(height, width, cv::Vec4b(0, 0, 0, 0));
            for (std::size_t i = 0; i < pixels; ++i) {
                const float value = sampled.values[i];
                if (!std::isfinite(value)) continue;
                const auto g = std::uint8_t(std::clamp(255.f * (value - lo) / (hi - lo), 0.f, 255.f));
                ctPage(int(i / std::size_t(width)), int(i % std::size_t(width))) = {g, g, g, 255};
            }
            // The map's sheets: the winding (input numbering) at each pixel, a line where it changes.
            std::vector<double> wound(pixels, NAN);
            vc::objects::parallelFor(std::size_t(height), workers, [&](std::size_t row) {
                for (int col = 0; col < width; ++col) {
                    Point p, q;
                    for (int a = 0; a < 3; ++a) p[std::size_t(a)] = origin[std::size_t(a)] + pixel * (col * dx[std::size_t(a)] + double(row) * dy[std::size_t(a)]);
                    if (!map.canonical(p, q) || map.hollow(p, q)) continue;
                    // (as WindingMap::residual: the canonical phase, across the seam where the volume's is on its other side)
                    const double d = map.phase(q) - seam.windingPhase(p);
                    wound[row * std::size_t(width) + std::size_t(col)] = std::floor(map.coil(q) - map.phase(q) - double(map.offset) + std::rint(d));
                }
            });
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col) {
                    const double here = wound[std::size_t(row) * std::size_t(width) + std::size_t(col)];
                    if (!std::isfinite(here)) continue;
                    for (const auto [r2, c2] : {std::pair{row + 1, col}, std::pair{row, col + 1}}) {
                        if (r2 >= height || c2 >= width) continue;
                        const double there = wound[std::size_t(r2) * std::size_t(width) + std::size_t(c2)];
                        if (std::isfinite(there) && there != here) modelPage(row, col) = windingColour(int64_t(std::max(here, there)));
                    }
                }
            // The points near the plane.
            for (std::size_t i = 0; i < points.size(); ++i) {
                const Point& p = points.traced[i];
                double d[3], off = 0, u = 0, w = 0;
                for (int a = 0; a < 3; ++a) {
                    d[a] = p[std::size_t(a)] - origin[std::size_t(a)];
                    off += (p[std::size_t(a)] - x[std::size_t(a)]) * nrm[std::size_t(a)];
                    u += d[a] * dx[std::size_t(a)];
                    w += d[a] * dy[std::size_t(a)];
                }
                const bool ownFiber = showOwn && points.fiber[i] == points.fiber[self];  // drawn wherever it is: projected
                if (std::abs(off) > thickness && !ownFiber) continue;
                const int col = int(std::lround(u / pixel)), row = int(std::lround(w / pixel));
                if (col < 0 || row < 0 || col >= width || row >= height) continue;
                const int64_t label = int64_t(points.winding[i]);
                const cv::Point at(col, row);
                cv::circle(fibersPage, at, 2, windingColour(label), cv::FILLED);
                Point q;
                if (map.canonical(points.at(i), q)) {
                    const double signedR = points.residual(map, i), r = std::abs(signedR);
                    // Where its winding's sheet is: the canonical point moved radially by the residual, back in
                    // the volume, projected into the plane.
                    const double radius = std::hypot(q[0], q[1]), scale = (radius - signedR * map.pitch) / radius;
                    Point to;
                    if (scale > 0 && map.volume({q[0] * scale, q[1] * scale, q[2]}, to, false)) {
                        double tu = 0, tw = 0;
                        for (int a = 0; a < 3; ++a) {
                            tu += (to[std::size_t(a)] - origin[std::size_t(a)]) * dx[std::size_t(a)];
                            tw += (to[std::size_t(a)] - origin[std::size_t(a)]) * dy[std::size_t(a)];
                        }
                        cv::line(movesPage, at, cv::Point(int(std::lround(tu / pixel)), int(std::lround(tw / pixel))), windingColour(label), 1,
                                 cv::LINE_AA);
                    }
                    cv::circle(errorPage, at, 2, r < .5 ? cv::Vec4b(0, 255, 0, 255) : r < 2 ? cv::Vec4b(255, 255, 0, 255) : cv::Vec4b(255, 0, 0, 255),
                               cv::FILLED);
                }
                if (ownFiber) cv::circle(fibersPage, at, 5, cv::Vec4b(255, 255, 255, 255), 1);
            }
            cv::drawMarker(errorPage, cv::Point(int(std::lround(-u0 / pixel)), int(std::lround(-w0 / pixel))), cv::Vec4b(255, 255, 255, 255), cv::MARKER_CROSS, 21, 1);
            // The umbilicus at the point's height, projected into the plane (cyan diamond, on the residual page).
            const auto offAxis = seam.relative(x);
            const Point axisAt{x[0] - offAxis[0], x[1] - offAxis[1], x[2]};
            double au = 0, aw = 0;
            for (int a = 0; a < 3; ++a) {
                au += (axisAt[std::size_t(a)] - origin[std::size_t(a)]) * dx[std::size_t(a)];
                aw += (axisAt[std::size_t(a)] - origin[std::size_t(a)]) * dy[std::size_t(a)];
            }
            cv::drawMarker(errorPage, cv::Point(int(std::lround(au / pixel)), int(std::lround(aw / pixel))), cv::Vec4b(0, 255, 255, 255), cv::MARKER_DIAMOND, 25, 2);
            vcr::sources::TiffOptions tiff;
            // The surfaces: per quad the line between the two places its edges cross the plane.
            std::vector<cv::Mat_<cv::Vec4b>> surfacePages;
            for (const auto& surface : shown) {
                cv::Mat_<cv::Vec4b> page(height, width, cv::Vec4b(0, 0, 0, 0));
                const auto corner = [&](int64_t r, int64_t c, double& off, double& u, double& w) {
                    const auto i = std::size_t(r * surface.columns + c);
                    if (!surface.valid[i]) return false;
                    off = u = w = 0;
                    for (int a = 0; a < 3; ++a) {
                        const double p = surface.xyz[3 * i + std::size_t(a)];
                        off += (p - x[std::size_t(a)]) * nrm[std::size_t(a)];
                        u += (p - origin[std::size_t(a)]) * dx[std::size_t(a)];
                        w += (p - origin[std::size_t(a)]) * dy[std::size_t(a)];
                    }
                    return true;
                };
                for (int64_t r = 0; r + 1 < surface.rows; ++r)
                    for (int64_t c = 0; c + 1 < surface.columns; ++c) {
                        double off[4], u[4], w[4];
                        if (!corner(r, c, off[0], u[0], w[0]) || !corner(r, c + 1, off[1], u[1], w[1]) || !corner(r + 1, c + 1, off[2], u[2], w[2]) ||
                            !corner(r + 1, c, off[3], u[3], w[3])) continue;
                        std::vector<cv::Point> crossings;
                        for (int e = 0; e < 4; ++e) {
                            const int f = (e + 1) % 4;
                            if ((off[e] < 0) == (off[f] < 0)) continue;
                            const double t = off[e] / (off[e] - off[f]);
                            crossings.emplace_back(int(std::lround((u[e] + t * (u[f] - u[e])) / pixel)), int(std::lround((w[e] + t * (w[f] - w[e])) / pixel)));
                        }
                        if (crossings.size() == 2) cv::line(page, crossings[0], crossings[1], cv::Vec4b(255, 255, 255, 255), 1, cv::LINE_AA);
                    }
                surfacePages.push_back(page);
            }
            tiff.compression = "lzw"; tiff.pages = 5 + int(shown.size()); tiff.alpha = true; tiff.pixelUm = 2.4 * pixel;
            vcr::sources::TiffWriter writer(sampleDir / (frame.name + ".tif"), "|u1", height, width, 4, tiff);
            writer.writePage(ctPage.data, "ct");
            writer.writePage(modelPage.data, "map sheets");
            writer.writePage(fibersPage.data, "fibers by winding");
            writer.writePage(errorPage.data, "fibers by residual");
            writer.writePage(movesPage.data, "moves to own sheet");
            for (std::size_t n = 0; n < shown.size(); ++n) writer.writePage(surfacePages[n].data, shown[n].name);
            writer.finish();
            double tu = 0, tw = 0;
            for (int a = 0; a < 3; ++a) {
                tu += (own_sheet[std::size_t(a)] - origin[std::size_t(a)]) * dx[std::size_t(a)];
                tw += (own_sheet[std::size_t(a)] - origin[std::size_t(a)]) * dy[std::size_t(a)];
            }
            planesOut.push_back({{"plane", frame.name}, {"size_px", {width, height}}, {"point_px", {std::lround(-u0 / pixel), std::lround(-w0 / pixel)}},
                                 {"own_sheet_px", std::isfinite(tu) ? Json{tu / pixel, tw / pixel} : Json(nullptr)},
                                 {"umbilicus_px", {au / pixel, aw / pixel}}});
        }
        const auto offAxis = seam.relative(x);
        Json one{{"point", x}, {"fiber", points.fiber[self]}, {"umbilicus_distance_voxels", std::hypot(offAxis[0], offAxis[1])}, {"winding", own}, {"residual_windings", f.r}, {"family", points.vertical[self] ? "v" : "h"}, {"fiber_direction", along},
                 {"signed_residual_windings", signedResidual}, {"map_sheet_at_point", sheetThere},
                 {"own_sheet_point", std::isfinite(own_sheet[0]) ? Json(own_sheet) : Json(nullptr)},
                 {"move_voxels", std::isfinite(own_sheet[0]) ? Json(std::hypot(own_sheet[0] - x[0], own_sheet[1] - x[1], own_sheet[2] - x[2])) : Json(nullptr)},
                 {"half", half}, {"pixel_voxels", pixel}, {"planes", planesOut}};
        std::ofstream(sampleDir / "sample.json") << one.dump(1);
        out.push_back(one);
    }
    return {{"beyond_least", distant.size()}, {"least", least}, {"samples", out}};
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
    if (cfg.contains("core")) {
        const auto& c = cfg.at("core");
        o.coreMargin = c.value("margin", o.coreMargin);
        o.coreHeight = c.value("height", o.coreHeight);
        o.coreRank = c.value("rank", o.coreRank);
    }
    o.bend = cfg.value("bend", o.bend);
    o.anchor = cfg.value("anchor", o.anchor);
    if (cfg.contains("bend_scale")) {
        o.bendFrom = cfg.at("bend_scale").value("from", o.bendFrom);
        o.bendPower = cfg.at("bend_scale").value("power", o.bendPower);
    }
    o.floors = cfg.value("floors", o.floors);
    o.soft = cfg.value("soft", o.soft);
    o.barrier = cfg.value("barrier", o.barrier);
    o.huber = cfg.value("huber", o.huber);
    o.maxRounds = cfg.value("max_rounds", o.maxRounds);
    o.coarse = cfg.value("coarse", o.coarse);
    if (cfg.contains("centre")) {
        const auto& c = cfg.at("centre");
        o.centreBelow = c.value("below", o.centreBelow);
        o.centreWindings = c.value("windings", o.centreWindings);
    }
    if (cfg.contains("fiber_weights")) {
        const auto& w = cfg.at("fiber_weights");
        o.fiberFrom = w.value("from", o.fiberFrom); o.fiberWidth = w.value("width", o.fiberWidth);
        o.fiberWindow = w.value("window", o.fiberWindow);
    }
    o.seconds = cfg.value("time_limit", o.seconds);
    o.converge = cfg.value("converge", o.converge);
    o.iterations = cfg.value("iterations", o.iterations);
    o.tolerance = cfg.value("tolerance", o.tolerance);
    o.workers = cfg.value("workers", o.workers);
    o.device = cfg.value("device", o.device);
    std::mutex printing;  // (the level writer prints from its own thread)
    o.progress = [&](const std::string& what) {
        const std::lock_guard lock(printing);
        std::cerr << "[" << int64_t(seconds(started)) << " s] " << what << std::endl;
    };

    const auto host = vc::geometry::readFiberCache(cachePath, o.workers);
    const auto seam = vc::objects::fiberCacheSeam(host.info);
    const auto v = host.view();
    o.progress("cache loaded");

    Box box;
    if (cfg.contains("box")) { box.low = cfg.at("box").at(0).get<Point>(); box.high = cfg.at("box").at(1).get<Point>(); }
    const Points points = selectPoints(v, seam, box, o);
    Json report{{"cache", cachePath}, {"points", points.size()}, {"spacing", host.info.interval}};
    // The H points per winding: how many, of how many fibers, and how much of the height they cover (bins of 500 voxels with a point).
    {
        struct Of { uint64_t points = 0; std::set<int64_t> fibers, heights; };
        std::map<int64_t, Of> by;
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (points.vertical[i]) continue;
            auto& of = by[int64_t(std::llround(points.winding[i]))];
            ++of.points; of.fibers.insert(points.fiber[i]); of.heights.insert(int64_t(std::floor(points.at(i)[2] / 500.)));
        }
        Json list = Json::array();
        for (const auto& [winding, of] : by)
            list.push_back({{"winding", winding}, {"points", of.points}, {"fibers", of.fibers.size()}, {"height_bins_500", of.heights.size()}});
        report["h_points_by_winding"] = list;
    }
    Json fit, levels = Json::array();
    // Each level's outputs are written on a thread of their own while the solve goes on (one level at a time, in
    // order: a level's writing waits for the one before); it gets half the workers, the solve the other half.
    const std::size_t writers = std::max<std::size_t>(1, o.workers / 2);
    o.workers = std::max<std::size_t>(1, o.workers - writers);
    const auto writeLevel = [&](const WindingMap& level, double cell, std::span<const double> weight) {
        const std::size_t workers = writers;
        const auto at = Clock::now();
        const Json all = residuals(level, points, workers);
        const Json& h = all["h"];
        levels.push_back({{"cell", cell}, {"residuals", all}, {"seconds", seconds(at)}});
        std::filesystem::create_directories(out / "levels");
        level.write(out / "levels" / ("map_" + std::to_string(int64_t(cell)) + ".npz"));
        if (!weight.empty()) {
            const std::vector<float> w(weight.begin(), weight.end());
            std::ofstream(out / "levels" / ("weights_" + std::to_string(int64_t(cell)) + ".f32"), std::ios::binary)
                .write(reinterpret_cast<const char*>(w.data()), std::streamsize(w.size() * sizeof(float)));
            const Json t = trustedResiduals(level, points, weight, workers);
            levels.back()["trusted"] = t;
            levels.back()["fibers_by_weight"] = fiberStats(level, points, weight, host.info.interval, workers,
                                                           out / "levels" / ("fibers_" + std::to_string(int64_t(cell)) + ".csv"));
            o.progress("after the " + std::to_string(int64_t(cell)) + "-voxel level, " + describeTrusted(t) + "; " + describeFibers(levels.back()["fibers_by_weight"]));
        }
        o.progress("all points after the " + std::to_string(int64_t(cell)) + "-voxel level: mean " + std::to_string(h["mean"].get<double>()) +
                   ", median " + std::to_string(h["p50"].get<double>()) + ", p99 " + std::to_string(h["p99"].get<double>()) + ", max " +
                   std::to_string(h["max"].get<double>()) + " windings; " + std::to_string(100. * h["within_half_winding"].get<double>()) +
                   " % within half a winding (" + std::to_string(seconds(at)) + " s)");
    };
    std::future<void> writing;
    o.levelDone = [&](const WindingMap& done, double cell, std::span<const double> given) {
        if (writing.valid()) writing.get();
        writing = std::async(std::launch::async, [&, level = done, cell, weight = std::vector<double>(given.begin(), given.end())] {
            writeLevel(level, cell, weight);
        });
    };
    const bool loaded = cfg.contains("map");
    const auto map = loaded ? WindingMap::read(cfg.at("map").get<std::string>())
                            : vc::geometry::solveWindingMap(points.xyz, points.winding, points.phase, points.fiber, seam, o, &fit);
    if (writing.valid()) writing.get();
    o.workers += writers;
    if (!loaded) {
        report["fit"] = fit;
        report["residuals_all_points_per_level"] = levels;
        map.write(out / "map.npz");
    }
    // `weights` (a levels/weights_<cell>.f32 of a run on the same cache and box): the map's residuals on its trusted points.
    if (cfg.contains("weights")) {
        std::vector<float> w(points.size());
        std::ifstream file(cfg.at("weights").get<std::string>(), std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(w.data()), std::streamsize(w.size() * sizeof(float))) || file.peek() != EOF)
            throw std::runtime_error("vc_winding_map: the weights do not match the points");
        const std::vector<double> weight(w.begin(), w.end());
        report["residuals_trusted_points"] = trustedResiduals(map, points, weight, o.workers);
        report["fibers_by_weight"] = fiberStats(map, points, weight, host.info.interval, o.workers, out / "fibers.csv");
        o.progress(describeFibers(report["fibers_by_weight"]));
        o.progress("the map on " + describeTrusted(report["residuals_trusted_points"]));
    }
    auto at = Clock::now();
    report["residuals_all_points"] = residuals(map, points, o.workers);
    report["residuals_seconds"] = seconds(at);
    o.progress("residuals of all points");
    report["field"] = writeField(map, out, cfg.value("field_cell", 64.), o.workers);
    {
        at = Clock::now();
        const auto [leastPoint, mostPoint] = std::minmax_element(points.winding.begin(), points.winding.end());
        // `sheet_windings` ([first, last], counted from the points' lowest winding): only those windings' sheets.
        double leastWinding = *leastPoint, mostWinding = *mostPoint;
        if (cfg.contains("sheet_windings")) {
            mostWinding = std::min(mostWinding, leastWinding + cfg.at("sheet_windings").at(1).get<double>());
            leastWinding += cfg.at("sheet_windings").at(0).get<double>();
        }
        const double* const least = &leastWinding;
        const double* const most = &mostWinding;
        // `sheet_slices` ({z: [...], half: 32, spacing: 16}): per height slices_obj/z_<z>/winding_<w>.obj, every such
        // winding's sheet within `half` voxels of that canonical height.
        if (cfg.contains("sheet_slices")) {
            const auto& slice = cfg.at("sheet_slices");
            const double half = slice.value("half", 32.);
            report["sheet_slices"] = Json::array();
            for (const double z : slice.at("z").get<std::vector<double>>())
                report["sheet_slices"].push_back(writeSheets(map, *least + double(map.offset), *most + double(map.offset), out / "slices_obj" / ("z_" + std::to_string(int64_t(z))),
                            slice.value("spacing", 16.), o.workers, z - half, z + half));
            for (auto& one : report["sheet_slices"]) one.erase("per_winding");
            o.progress("sheet slices written");
        }
        report["sheets"] = writeSheets(map, *least + double(map.offset), *most + double(map.offset), out / "sheets",
                                       cfg.value("sheet_spacing", map.cell), o.workers, NAN, NAN, cfg.value("sheets_every", int64_t(1)));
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
    if (cfg.contains("samples")) {
        at = Clock::now();
        report["samples"] = writeSamples(map, points, seam, host.info.interval, out / "samples", cfg.at("samples"), o.workers);
        report["samples_seconds"] = seconds(at);
        o.progress("samples written: " + std::to_string(report["samples"]["samples"].size()) + " of " +
                   std::to_string(report["samples"]["beyond_least"].get<uint64_t>()) + " points beyond " + std::to_string(report["samples"]["least"].get<double>()) + " windings");
    }
    const auto [low, high] = map.extent();
    const int slices = cfg.value("slices", 3);
    for (int s = 1; s <= slices; ++s) {
        const double z = std::round(low[2] + (high[2] - low[2]) * s / (slices + 1));
        writeSlice(map, points, z, cfg.value("slice_scale", 8.), out / ("slice_z" + std::to_string(int64_t(z)) + ".jpg"), o.workers);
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
