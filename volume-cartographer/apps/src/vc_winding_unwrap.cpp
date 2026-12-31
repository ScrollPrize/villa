// vc_winding_unwrap <config.json>: a whole scroll unwrapped to one flat spiral surface, section by section along the
// spiral, from its winding map (vc_object_store geometry/WindingMap.hpp).
//
// The map's spiral (WindingMap::spiral: rows along the canonical height, columns along the spiral from its inside
// out) is flattened once (evenWindingSurface without a field: its cells squares of the coarse step). Its columns are
// laid out in sections that overlap, and each section is solved on its own with the band solve (geometry/WindingSlab.hpp,
// solveWindingBand) from the coarse step down to `step`, started from the flattened spiral alone: the field through the
// fibers of the windings around the section's own, the surface fitted to its level set 0. No section knows of another,
// so they run in any order and in separate processes (`first`, `count`); vc_winding_stitch joins them in the overlaps.
//
// Fibers: the cache's points (FiberCachePoints.hpp; V points also without a lift; read section by section, each its own
// box of the cache: no point arrays of the whole scroll), each weighted by its fiber's
// contradiction of the map: the weight the map's run wrote for it (vc_winding_map with fiber_weights: fibers.csv beside
// map.npz, levels/fibers_<cell>.csv beside levels/map_<cell>.npz; without that file the run fails). A point's winding relative to the section's sheet: its turn
// (winding + map offset + phase) less the section's turn at its phase; H points within `windings` hold the field at
// that value, V points bound it between their layer and the next (at the traced point and `v_clearance` of the way to
// the lifted one), as vc_winding_surface's.
//
// Keys:
//   map        winding map .npz (vc_winding_map levels/map_<cell>.npz)
//   cache      fiber cache of the same solve, any density (vc_fiber_cache)
//   out        output directory
//   step       the finest surface step, voxels (16); the band's stages set the coarse step: step * 2^(stages - 1)
//   z_range    optional [low, high]: canonical heights of the spiral (default the map's)
//   crop       optional {center: [x, y, z], half_size}: only the sheet through the centre within the box (sets the
//              turns and heights; over turn_range and z_range)
//   turn_range optional [low, high]: the spiral's turns, counted from the centre (default the points' 0.01 % and 99.99 % quantiles of the
//              trusted H points)
//   sections   {turn: the most of a turn a section spans (0.75), width: its arc, voxels (unlimited), overlap: the arc a
//              section shares with the one before it (2048, at most half of it), only (all): the layout's sections
//              (layout.json) this run solves, in that order, less those its output has already, count (0: all): at most this many,
//              windings (2.5), map_limit (none: with it, sections only where the map's median error per turn is at most this,
//              windings; a section with a turn over 0.5 is told in any case; the unwrap starts at the first turn within
//              the limit; first_turn (0): no turn inside this one), margin (300): voxels of the field box around the samples and the surface,
//              spare (0.05): this share of a section's diagonal more rows and columns on every side. Those points are solved with
//              the surface's own terms alone while they are outside what the section's own start covers of the map's
//              plane (the arc along the turn, the height: its target), and are
//              fitted to the sheet once they move into it (WindingBandOptions::outside), so that the surface covers the
//              target wherever the fit moves it along the sheet; only the points in the target are placed. A section
//              whose target reaches the grid's border is told: its spare is used up, run it with more}
//   field      as vc_winding_surface's (WindingOptionsJson.hpp), and v_clearance (0.1), v_weight (1), v_offset_weight (1)
//   band       as vc_winding_surface's (stages, levels, cells, pull, ...)
//   device     CUDA device of the field solves and fits (-1: CPU), workers (32)
//   spiral     optional: another run's spiral.bin, read in place of making the spiral (default: this output's own, if
//              it is of the same map, step, turns and heights; an error if the named one is not)
//   verbose    true: the field solves' progress
//   slice      {centre, half, step, box_step}: the map's and each stage's field on the three axis planes through `centre`, its V bounds in
//              that box and, with `box_step`, the field on the whole box (see the fitted hook)
//   support    {stride (4), most (2048), samples (false)}: the support of every `stride`-th point of a section's surface is written
//              (windingFieldReach from the section's H samples: voxels up to which the plate carries the field
//              there, at most `most`); with only (false) true the run takes the sections its output has already,
//              reads their surfaces and writes their support without solving them; with samples true
//              also what the section's field is solved from, into its folder: samples_<count>.f64 (per H sample x, y,
//              z, its winding from the section's sheet, its weight, its fiber) and bounds_<count>.f64 (per V bound x,
//              y, z, the winding it lies above, its weight, its fiber), float64
//   stop_cell  the section stops after the stage of this field cell and keeps that stage's fit (for looking at a stage)
//   obj        true: obj/section_<k>/ spiral.obj (the section's start from the spiral, placed points), start.obj (filled),
//              stage_<cell>_start.obj and stage_<cell>.obj (each stage's surface before and after its fit, points in the
//              field, coloured by the distance from the level set: blue on it, red half a step and more off), fibers_h_sheet / fibers_h_other / fibers_v.obj
//   render     optional {volume (CT OME-Zarr), cache_dir, level (default: nearest the pixel size), widest (65000),
//              height (pixels; default one pixel a point, or every stride-th within `widest`)}:
//              surface.jpg, the CT at the surface's points, one pixel per point (every n-th to stay within `widest`)
//   fibers     true: spiral_fibers_h_<count>.f32 and spiral_fibers_v_<count>.f32, per trusted H and V point of the cache that has a place on the flattened spiral
//              (flat/), in the cache's order, float32: its column and row there (on the sheet of its solved winding:
//              the column whose turn, the spiral point's sheet plus the map's phase there, is the point's winding with the map's phase at
//              it, the row nearest to it there; never the sheet merely nearest to it), its fiber, its own turn less
//              the map's turn where it lies, its distance from that place, voxels, its x, y, z and its winding
//   debug      true: section_<k>_start.txt (x y z valid per start point), section_<k>_samples.txt (x y z value per H sample)
//              and map_error.txt (x y z, own turn, |map - own|, weight per point of the map check)
// Output: flat/ (tifxyz, the flattened spiral at the coarse step), spiral.bin (the same, exact, to be read back), layout.json (every section's columns and turns),
// sections/<k>/ (surface/: tifxyz of the section alone at `step`, section.json: its columns, rows, turns, finest stage,
// failure, stages and timings, start_step (the step its solve started at: a start that fails is tried again one stage
// finer, failed_starts); support_<rows>x<columns>.f32: the support of every `stride`-th point, float32 row by
// row, not a number where the point is not placed, and support.json: stride, rows, columns, quantiles), surface.jpg (render): the CT at its points), surface/ (tifxyz, this run's sections on one surface where they are
// consecutive, a later one over an earlier in the overlap), report.json.
#include "WindingOptionsJson.hpp"

#include <vc_object_store/ParallelFor.hpp>
#include <vc_object_store/geometry/FiberCache.hpp>
#include <vc_object_store/geometry/FiberCachePoints.hpp>
#include <vc_object_store/geometry/WindingMap.hpp>
#include <vc_object_store/objects/UmbilicusFile.hpp>
#include "WindingObj.hpp"
#include "WindingSurfaceIo.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace {

using Json = nlohmann::json;
using vc::geometry::Point;
using vc::geometry::WindingSurface;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

bool finite(const Point& p) { return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]); }

int run(const Json& cfg)
{
    const auto started = Clock::now();
    const auto tell = [&](const std::string& what) { std::cerr << "[" << int64_t(seconds(started)) << " s] " << what << std::endl; };
    const std::filesystem::path out = cfg.at("out").get<std::string>();
    std::filesystem::create_directories(out);
    const std::size_t workers = cfg.value("workers", std::size_t{32});
    const int device = cfg.value("device", -1);
    const double step = cfg.value("step", 16.);
    const Json fieldCfg = cfg.value("field", Json::object()), bandCfg = cfg.value("band", Json::object()), sectionCfg = cfg.value("sections", Json::object());
    auto fieldOptions = windingFieldOptions(fieldCfg, workers);
    fieldOptions.cell = step;
    fieldOptions.device = device;
    if (cfg.value("verbose", false)) fieldOptions.progress = [&](const std::string& what) { std::cerr << "[" << int64_t(seconds(started)) << " s] " << what << std::endl; };
    const auto band = windingBandOptions(bandCfg);
    const int64_t factor = int64_t(1) << (band.stages - 1);
    const double coarseStep = step * double(factor);
    if (device >= 0) vc::geometry::startWindingFieldDevice(device);

    const auto map = vc::geometry::WindingMap::read(cfg.at("map").get<std::string>());
    const auto host = vc::geometry::readFiberCache(cfg.at("cache").get<std::string>(), workers);
    const auto seam = vc::objects::fiberCacheSeam(host.info);
    const double interval = host.info.interval;
    // With a crop: the sheet through the box's centre, where it is in the box.
    std::array<double, 2> cropTurns{}, cropHeights{};
    if (cfg.contains("crop")) {
        // Its heights, and the turns around the centre's
        // over which the spiral (at the centre's height, in steps of 1/1000 turn) stays in the box's x and y.
        const Point centre = cfg.at("crop").at("center").get<Point>();
        const double size = cfg.at("crop").at("half_size").get<double>();
        Point q;
        if (!map.canonical(centre, q)) throw std::runtime_error("the crop's centre is not in the map");
        const double turn = map.coil(q);
        std::vector<double> probe;
        for (int k = -500; k <= 500; ++k) probe.push_back(turn + k / 1000.);
        const auto ring = map.spiral(probe, {centre[2]}, workers);
        const auto inside = [&](std::size_t k) {
            const auto& p = ring.vertices[k];
            return finite(p) && std::abs(p[0] - centre[0]) <= size && std::abs(p[1] - centre[1]) <= size;
        };
        // The map's turn of a point and the spiral's do not share their phase's origin: anchored at the probe nearest the
        // centre (in x and y).
        std::size_t nearest = 0;
        double best = HUGE_VAL;
        for (std::size_t k = 0; k < probe.size(); ++k) {
            const auto& p = ring.vertices[k];
            if (!finite(p)) continue;
            const double d = std::hypot(p[0] - centre[0], p[1] - centre[1]);
            if (d < best) { best = d; nearest = k; }
        }
        if (!inside(nearest)) throw std::runtime_error("the spiral of the crop's centre's turn does not pass through its box");
        std::size_t a = nearest, b = nearest;
        while (a > 0 && inside(a - 1)) --a;
        while (b + 1 < probe.size() && inside(b + 1)) ++b;
        cropTurns = {ring.coils[a], ring.coils[b]};
        cropHeights = {centre[2] - size, centre[2] + size};
        tell("crop: turn " + std::to_string(ring.coils[nearest]) + " nearest the centre (" + std::to_string(best) + " voxels off), turns " + std::to_string(cropTurns[0]) + " to " + std::to_string(cropTurns[1]) + ", z " +
             std::to_string(cropHeights[0]) + " to " + std::to_string(cropHeights[1]));
    }
    const auto cache = host.view();
    tell("cache read: " + std::to_string(cache.hCount) + " H and " + std::to_string(cache.vCount) + " V points in " + std::to_string(cache.blockCount) + " blocks");
    Json report{{"map", cfg.at("map")}, {"cache", cfg.at("cache")}, {"interval", interval}, {"step", step}, {"coarse_step", coarseStep}};

    // The fibers' weights against the map, as the map's run wrote them: fibers.csv beside map.npz, fibers_<cell>.csv
    // beside map_<cell>.npz (its lines: fiber, points, weight, ...), by the cache's fiber. A fiber the map's run had
    // no point of has 1.
    std::vector<float> fiberWeight;
    const auto weightOf = [&](int64_t fiber) { return fiber >= 0 && std::size_t(fiber) < fiberWeight.size() ? double(fiberWeight[std::size_t(fiber)]) : 1.; };
    {
        const std::filesystem::path mapFile = cfg.at("map").get<std::string>();
        const std::string stem = mapFile.stem().string();
        if (stem.rfind("map", 0) != 0) throw std::runtime_error("the map " + mapFile.string() + " is not named map[_<cell>].npz: its fibers' weights have no file");
        const auto weightsPath = mapFile.parent_path() / ("fibers" + stem.substr(3) + ".csv");
        std::ifstream file(weightsPath, std::ios::binary | std::ios::ate);
        if (!file) throw std::runtime_error("the map's fiber weights " + weightsPath.string() + " are missing (vc_winding_map with fiber_weights writes them)");
        std::string text(std::size_t(file.tellg()), '\0');
        file.seekg(0); file.read(text.data(), std::streamsize(text.size()));
        // In parts on the threads, each from the first line that starts in it.
        const std::size_t parts = 4 * workers, each = text.size() / parts + 1;
        std::vector<std::vector<std::pair<int64_t, float>>> read(parts);
        std::vector<uint8_t> bad(parts, 0);
        vc::objects::parallelFor(parts, workers, [&](std::size_t part) {
            const char* const end = text.data() + text.size();
            const char* at = text.data() + std::min(text.size(), part * each);
            const char* const stop = text.data() + std::min(text.size(), (part + 1) * each);
            const auto line = [&] { while (at < end && *at != '\n') ++at; if (at < end) ++at; };
            if (!part || at[-1] != '\n') line();  // the header, or the line the part before reads
            for (; at < stop; line()) {
                int64_t id, number; float w;
                auto got = std::from_chars(at, end, id);
                if (got.ec == std::errc() && got.ptr < end) got = std::from_chars(got.ptr + 1, end, number);
                if (got.ec == std::errc() && got.ptr < end) {
                    // strtof, not from_chars: Apple's libc++ has no floating-point from_chars before macOS 26.
                    // `text` is NUL-terminated, so the parse stops inside it.
                    char* after = nullptr;
                    w = std::strtof(got.ptr + 1, &after);
                    got = {after, after == got.ptr + 1 ? std::errc::invalid_argument : std::errc()};
                }
                if (got.ec != std::errc() || id < 0) { bad[part] = 1; return; }
                read[part].push_back({id, w}); at = got.ptr;
            }
        });
        if (std::any_of(bad.begin(), bad.end(), [](uint8_t b) { return b != 0; })) throw std::runtime_error("the map's fiber weights " + weightsPath.string() + ": a line is not fiber,points,weight,...");
        int64_t most = -1; std::size_t fibers = 0;
        for (const auto& part : read) { fibers += part.size(); for (const auto& [id, w] : part) most = std::max(most, id); }
        fiberWeight.assign(std::size_t(most + 1), 1.f);
        for (const auto& part : read) for (const auto& [id, w] : part) fiberWeight[std::size_t(id)] = w;
        const Json weighed{{"file", weightsPath.string()}, {"fibers", fibers}};
        report["fiber_weights"] = weighed;
        tell("fiber weights: " + weighed.dump());
    }

    // One pass over the cache's points, by block on the threads: per block the turns (winding + offset + phase) and
    // phases of its points as traced (a section reads the blocks its samples can be in); the trusted H ones (weight
    // >= 1/2) counted by whole turn, and how well the map's spiral represents the fibers, per turn: of every 64th
    // trusted H point the map's turn at it less the point's own; per whole turn the median |difference| (windings).
    // A section with a turn over half a winding is told (the spiral may be no start for its fit there); with
    // `map_limit`, one over that is left out.
    const double mapLimit = sectionCfg.value("map_limit", HUGE_VAL);
    std::vector<double> mapError;  // per whole turn from 0: the median |difference|, NaN without points
    constexpr int64_t turnsBelow = 64;  // the trusted counts start at turn -turnsBelow
    std::vector<int64_t> trustedByTurn;
    struct BlockTurns { float coilLow = HUGE_VALF, coilHigh = -HUGE_VALF, phaseLow = HUGE_VALF, phaseHigh = -HUGE_VALF; };
    std::vector<BlockTurns> blockTurns(std::size_t(cache.blockCount));
    {
        struct Sample { Point at; double coil, difference, weight; };
        struct Part { std::vector<int64_t> trusted; std::vector<Sample> sampled; };
        const std::size_t parts = std::min<std::size_t>(std::size_t(cache.blockCount), 16 * workers);
        std::vector<Part> scanned(parts);
        vc::objects::parallelFor(parts, workers, [&](std::size_t part) {
            Part& my = scanned[part];
            for (auto b = std::size_t(cache.blockCount) * part / parts; b < std::size_t(cache.blockCount) * (part + 1) / parts; ++b) {
                const auto& block = cache.blocks[b];
                BlockTurns& turns = blockTurns[b];
                const auto place = [&](const uint16_t* xyz, const int16_t* winding, int64_t i, Point& at) {
                    float p[3];
                    vc::geometry::FiberCacheView::position(block, xyz, i, p);
                    at = {p[0], p[1], p[2]};
                    const double phase = seam.windingPhase(at), coil = double(winding[i]) + double(map.offset) + phase;
                    turns.coilLow = std::min(turns.coilLow, float(coil)); turns.coilHigh = std::max(turns.coilHigh, float(coil));
                    turns.phaseLow = std::min(turns.phaseLow, float(phase)); turns.phaseHigh = std::max(turns.phaseHigh, float(phase));
                    return coil;
                };
                Point at;
                for (int64_t i = block.vFirst; i < block.vFirst + block.vCount; ++i) place(cache.vXyz, cache.vWinding, i, at);
                for (int64_t i = block.hFirst; i < block.hFirst + block.hCount; ++i) {
                    const double coil = place(cache.hXyz, cache.hWinding, i, at);
                    const double w = weightOf(cache.hFiber[i]);
                    if (w < .5) continue;
                    const auto turn = std::size_t(std::max<int64_t>(0, int64_t(std::floor(coil)) + turnsBelow));
                    if (my.trusted.size() <= turn) my.trusted.resize(turn + 1, 0);
                    ++my.trusted[turn];
                    if (i % 64 || coil < 0) continue;
                    Point q;
                    if (map.canonical(at, q) && !map.hollow(at, q)) my.sampled.push_back({at, coil, std::abs(map.coil(q) - coil), w});
                }
            }
        });
        for (const Part& my : scanned) {
            if (trustedByTurn.size() < my.trusted.size()) trustedByTurn.resize(my.trusted.size(), 0);
            for (std::size_t t = 0; t < my.trusted.size(); ++t) trustedByTurn[t] += my.trusted[t];
        }
        std::vector<std::vector<double>> byTurn(std::size_t(std::max<int64_t>(1, int64_t(trustedByTurn.size()) - turnsBelow)) + 1);
        for (const Part& my : scanned) for (const Sample& one : my.sampled) byTurn[std::size_t(one.coil)].push_back(one.difference);
        if (cfg.value("debug", false)) {
            std::ofstream file(out / "map_error.txt");
            for (const Part& my : scanned) for (const Sample& one : my.sampled) file << one.at[0] << ' ' << one.at[1] << ' ' << one.at[2] << ' ' << one.coil << ' ' << one.difference << ' ' << one.weight << '\n';
        }
        mapError.assign(byTurn.size(), NAN);
        Json table = Json::array();
        std::string line = "map error by turn (turn: median |map - fiber| windings, % within 1/2, points):";
        for (std::size_t t = 0; t < byTurn.size(); ++t) {
            auto& d = byTurn[t];
            if (d.size() < 20) continue;
            std::sort(d.begin(), d.end());
            mapError[t] = d[d.size() / 2];
            const double within = double(std::lower_bound(d.begin(), d.end(), .5) - d.begin()) / double(d.size());
            table.push_back({{"turn", t}, {"median", mapError[t]}, {"within_half", within}, {"points", d.size()}});
            char cell[64];
            std::snprintf(cell, sizeof cell, " %zu: %.2f %.0f%% %zu;", t, mapError[t], 100 * within, d.size());
            line += cell;
        }
        report["map_error_by_turn"] = table;
        tell(line);
    }
    // The largest of the turns' errors over a range of turns (those with points).
    const auto mapOff = [&](double low, double high) {
        double most = 0;
        for (auto t = std::max<int64_t>(0, int64_t(std::floor(low))); t <= int64_t(std::floor(high)) && t < int64_t(mapError.size()); ++t)
            if (!std::isnan(mapError[std::size_t(t)])) most = std::max(most, mapError[std::size_t(t)]);
        return most;
    };
    const auto mapFits = [&](double low, double high) { return mapOff(low, high) <= mapLimit; };
    // The unwrap starts at the innermost turn of the data at which the map fits (later turns the map does not fit are
    // skipped section by section); with `first_turn` not inside that turn.
    double firstTurn = sectionCfg.value("first_turn", 0.);
    while (firstTurn < double(mapError.size()) && !mapFits(firstTurn, firstTurn)) firstTurn = std::floor(firstTurn) + 1;
    if (firstTurn >= double(mapError.size())) throw std::runtime_error("the map fits no turn");
    report["first_turn"] = firstTurn;
    tell("first turn " + std::to_string(firstTurn));

    // The spiral, from the inside out, and flattened.
    double coilLow, coilHigh;
    const auto [lowest, highest] = map.heights();
    double heightLow = cfg.contains("z_range") ? cfg.at("z_range").at(0).get<double>() : lowest;
    double heightHigh = cfg.contains("z_range") ? cfg.at("z_range").at(1).get<double>() : highest;
    if (cfg.contains("crop")) { coilLow = cropTurns[0]; coilHigh = cropTurns[1]; heightLow = cropHeights[0]; heightHigh = cropHeights[1]; }
    else if (cfg.contains("turn_range")) { coilLow = cfg.at("turn_range").at(0).get<double>(); coilHigh = cfg.at("turn_range").at(1).get<double>(); }
    else {
        // The whole turns of the trusted H points, without a ten-thousandth of them at either end.
        int64_t all = 0;
        for (const auto n : trustedByTurn) all += n;
        if (!all) throw std::runtime_error("the cache has no trusted H point");
        const auto turnOfRank = [&](int64_t rank) {
            std::size_t t = 0;
            for (int64_t before = 0; before + trustedByTurn[t] <= rank; ++t) before += trustedByTurn[t];
            return double(int64_t(t) - turnsBelow);
        };
        coilLow = turnOfRank(all / 10000); coilHigh = turnOfRank(all - 1 - all / 10000) + 1;
    }
    coilLow = std::max(coilLow, firstTurn);
    if (!(coilHigh > coilLow)) throw std::runtime_error("the turns lie inside the first turn " + std::to_string(firstTurn));
    // The spiral's rows and columns, so that they lie about the coarse step apart in the volume (the map is not
    // isometric): a probe spiral at the coarse step in canonical space gives the volume's spacing of its columns (the
    // median over its rows) and of its rows (over its columns); the grid takes their cumulative lengths. Odd counts of
    // rows and columns (the band's surfaces are refined about their middle).
    //
    // The flattened spiral is kept in spiral.bin (a line of JSON: what it was made from, its rows and columns and its
    // part of the report; then float64 its columns' turns and its points, and a byte per point: placed) and read back
    // in place of all this when it was made from the same map, step, turns and heights; `spiral` names another run's.
    const std::filesystem::path spiralPath = cfg.contains("spiral") ? std::filesystem::path(cfg.at("spiral").get<std::string>()) : out / "spiral.bin";
    const std::string mapPath = cfg.at("map").get<std::string>();
    const Json spiralKey{{"map", mapPath}, {"map_bytes", std::filesystem::file_size(mapPath)},
                         {"map_written", std::filesystem::last_write_time(mapPath).time_since_epoch().count()},
                         {"coarse_step", coarseStep}, {"turns", {coilLow, coilHigh}}, {"heights", {heightLow, heightHigh}}};
    std::vector<double> coils;
    WindingSurface flat;
    bool spiralRead = false;
    if (std::ifstream file(spiralPath, std::ios::binary); file) {
        std::string line;
        std::getline(file, line);
        const Json head = Json::parse(line);
        if (head.at("key") == spiralKey) {
            flat.rows = head.at("rows").get<int64_t>(); flat.columns = head.at("columns").get<int64_t>();
            coils.resize(head.at("turns").get<std::size_t>()); flat.xyz.resize(std::size_t(3 * flat.rows * flat.columns)); flat.valid.resize(std::size_t(flat.rows * flat.columns));
            file.read(reinterpret_cast<char*>(coils.data()), std::streamsize(coils.size() * sizeof(double)));
            file.read(reinterpret_cast<char*>(flat.xyz.data()), std::streamsize(flat.xyz.size() * sizeof(double)));
            file.read(reinterpret_cast<char*>(flat.valid.data()), std::streamsize(flat.valid.size()));
            if (!file) throw std::runtime_error("the stored spiral " + spiralPath.string() + " is cut short");
            for (const char* part : {"spiral_rows_downward", "spiral", "flat"}) report[part] = head.at("report").at(part);
            spiralRead = true;
            tell("spiral: read from " + spiralPath.string() + ", " + std::to_string(flat.rows) + " x " + std::to_string(flat.columns) + " points");
        } else if (cfg.contains("spiral")) throw std::runtime_error("the stored spiral " + spiralPath.string() + " is of another map, step, turns or heights: " + head.at("key").dump() + ", wanted " + spiralKey.dump());
    } else if (cfg.contains("spiral")) throw std::runtime_error("no stored spiral " + spiralPath.string());
    if (!spiralRead) {
    std::vector<double> probeCoils{coilLow}, probeHeights;
    for (double arc = map.spiralArc(coilLow) + coarseStep; probeCoils.back() < coilHigh; arc += coarseStep) probeCoils.push_back(map.spiralCoil(arc));
    for (double z = heightLow; z < heightHigh + coarseStep; z += coarseStep) probeHeights.push_back(z);
    const auto probe = map.spiral(probeCoils, probeHeights, workers);
    const auto distance = [](const Point& a, const Point& b) { return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])); };
    // The cumulative volume length over the probe's gaps along one axis, the median gap where none is measured;
    // then the canonical places at every coarse step of it, an odd count.
    const auto resample = [&](const std::vector<double>& canonical, bool alongColumns) {
        const std::size_t gaps = canonical.size() - 1, across = std::size_t(alongColumns ? probe.rows : probe.columns);
        std::vector<double> gap(gaps, NAN), measured;
        for (std::size_t g = 0; g < gaps; ++g) {
            std::vector<double> d;
            for (std::size_t k = 0; k < across; ++k) {
                const auto a = alongColumns ? k * std::size_t(probe.columns) + g : g * std::size_t(probe.columns) + k;
                const auto b = alongColumns ? a + 1 : a + std::size_t(probe.columns);
                if (finite(probe.vertices[a]) && finite(probe.vertices[b])) d.push_back(distance(probe.vertices[a], probe.vertices[b]));
            }
            if (d.empty()) continue;
            std::nth_element(d.begin(), d.begin() + std::ptrdiff_t(d.size() / 2), d.end());
            gap[g] = d[d.size() / 2]; measured.push_back(gap[g]);
        }
        if (measured.empty()) throw std::runtime_error("the map has no spiral points over the range asked for");
        std::nth_element(measured.begin(), measured.begin() + std::ptrdiff_t(measured.size() / 2), measured.end());
        std::vector<double> length{0.};
        for (std::size_t g = 0; g < gaps; ++g) length.push_back(length.back() + (std::isnan(gap[g]) ? measured[measured.size() / 2] : gap[g]));
        const std::size_t count = (std::size_t(std::ceil(length.back() / coarseStep)) + 1) | 1;
        std::vector<double> out(count);
        for (std::size_t k = 0; k < count; ++k) {
            const double want = double(k) * coarseStep;
            const std::size_t g = std::min<std::size_t>(gaps - 1, std::size_t(std::upper_bound(length.begin(), length.end(), want) - length.begin()) - 1);
            const double f = (want - length[g]) / (length[g + 1] - length[g]);
            // Beyond the probe: on at the last gap's rate.
            out[k] = canonical[g] + f * (canonical[g + 1] - canonical[g]);
        }
        return out;
    };
    const auto coilsWanted = resample(probeCoils, true), heights = resample(probeHeights, false);
    auto grid = map.spiral(coilsWanted, heights, workers);
    coils = grid.coils;
    WindingSurface spiral;
    spiral.rows = grid.rows; spiral.columns = grid.columns;
    spiral.xyz.resize(std::size_t(3 * grid.rows * grid.columns)); spiral.valid.resize(std::size_t(grid.rows * grid.columns));
    for (std::size_t i = 0; i < grid.vertices.size(); ++i) {
        std::copy(grid.vertices[i].begin(), grid.vertices[i].end(), spiral.xyz.begin() + std::ptrdiff_t(3 * i));
        spiral.valid[i] = finite(grid.vertices[i]);
    }
    // Its grid normals (columns x rows) toward rising windings: away from the umbilicus; else the rows run downward.
    {
        int64_t outward = 0, inward = 0;
        for (int64_t r = 0; r + 1 < spiral.rows; r += std::max<int64_t>(1, spiral.rows / 16))
            for (int64_t c = 0; c + 1 < spiral.columns; c += std::max<int64_t>(1, spiral.columns / 64)) {
                const auto i = std::size_t(r * spiral.columns + c);
                if (!spiral.valid[i] || !spiral.valid[i + 1] || !spiral.valid[i + std::size_t(spiral.columns)]) continue;
                const auto p = pointOf(spiral.xyz, i), a = pointOf(spiral.xyz, i + 1), b = pointOf(spiral.xyz, i + std::size_t(spiral.columns));
                const double u[3] = {a[0] - p[0], a[1] - p[1], a[2] - p[2]}, v[3] = {b[0] - p[0], b[1] - p[1], b[2] - p[2]};
                const double n[2] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2]};
                const auto radial = seam.relative(p);
                ++(n[0] * radial[0] + n[1] * radial[1] > 0 ? outward : inward);
            }
        report["spiral_rows_downward"] = inward > outward;
        if (inward > outward) {
            for (int64_t r = 0; r < spiral.rows / 2; ++r)
                for (int64_t c = 0; c < spiral.columns; ++c) {
                    const auto i = std::size_t(r * spiral.columns + c), j = std::size_t((spiral.rows - 1 - r) * spiral.columns + c);
                    for (int a = 0; a < 3; ++a) std::swap(spiral.xyz[3 * i + a], spiral.xyz[3 * j + a]);
                    std::swap(spiral.valid[i], spiral.valid[j]);
                }
        }
    }
    report["spiral"] = {{"turns", {coilLow, coilHigh}}, {"rows", spiral.rows}, {"columns", spiral.columns},
                        {"valid", double(std::count(spiral.valid.begin(), spiral.valid.end(), 1)) / double(spiral.valid.size())}};
    tell("spiral: turns " + std::to_string(coilLow) + " to " + std::to_string(coilHigh) + ", " + std::to_string(spiral.rows) + " x " +
         std::to_string(spiral.columns) + " points at " + std::to_string(coarseStep) + " voxels, " +
         std::to_string(100. * report["spiral"]["valid"].get<double>()) + " % placed");
    flat = vc::geometry::evenWindingSurface(spiral, coarseStep, workers);
    // Placed where the map has the point and it is not in the hollow core.
    vc::objects::parallelFor(flat.valid.size(), workers, [&](std::size_t i) {
        Point q;
        const auto p = pointOf(flat.xyz, i);
        flat.valid[i] = map.canonical(p, q) && !map.hollow(p, q);
    });
    report["flat"] = {{"edges_p1_median_p99_max", edgeStats(flat)}, {"valid", double(std::count(flat.valid.begin(), flat.valid.end(), 1)) / double(flat.valid.size())}};
    {
        std::ofstream file(out / "spiral.bin", std::ios::binary);
        file << Json{{"key", spiralKey}, {"rows", flat.rows}, {"columns", flat.columns}, {"turns", coils.size()},
                     {"report", {{"spiral_rows_downward", report["spiral_rows_downward"]}, {"spiral", report["spiral"]}, {"flat", report["flat"]}}}}.dump() << '\n';
        file.write(reinterpret_cast<const char*>(coils.data()), std::streamsize(coils.size() * sizeof(double)));
        file.write(reinterpret_cast<const char*>(flat.xyz.data()), std::streamsize(flat.xyz.size() * sizeof(double)));
        file.write(reinterpret_cast<const char*>(flat.valid.data()), std::streamsize(flat.valid.size()));
        if (!file) throw std::runtime_error("the spiral could not be stored in " + (out / "spiral.bin").string());
    }
    }
    writeSurface(out / "flat", flat, coarseStep);
    tell("flattened: edges p1/median/p99/max " + report["flat"]["edges_p1_median_p99_max"].dump() + " voxels");
    if (cfg.value("fibers", false)) {
        // The turn of every placed point of the spiral: its sheet (the map's turn there less its phase, whole) plus the
        // map's phase there, so that a turn names a sheet and a place around it. The turn of every column: their median.
        std::vector<double> coilAt(flat.valid.size(), NAN);
        vc::objects::parallelFor(flat.valid.size(), workers, [&](std::size_t k) {
            Point q;
            if (flat.valid[k] && map.canonical(pointOf(flat.xyz, k), q)) coilAt[k] = std::round(map.coil(q) - map.phase(q)) + map.phase(q);
        });
        std::vector<double> turnOf(std::size_t(flat.columns), NAN);
        vc::objects::parallelFor(std::size_t(flat.columns), workers, [&](std::size_t c) {
            std::vector<double> here;
            for (int64_t r = 0; r < flat.rows; ++r) {
                const auto k = std::size_t(r * flat.columns) + c;
                if (coilAt[k] == coilAt[k]) here.push_back(coilAt[k]);
                Point q;
                if (flat.valid[k] && map.canonical(pointOf(flat.xyz, k), q)) here.push_back(map.coil(q));
            }
            if (here.empty()) return;
            std::nth_element(here.begin(), here.begin() + std::ptrdiff_t(here.size() / 2), here.end());
            turnOf[c] = here[here.size() / 2];
        });
        std::vector<std::pair<double, int64_t>> byTurn;  // the columns that have a turn, by it
        for (int64_t c = 0; c < flat.columns; ++c) if (turnOf[std::size_t(c)] == turnOf[std::size_t(c)]) byTurn.emplace_back(turnOf[std::size_t(c)], c);
        std::sort(byTurn.begin(), byTurn.end());
        if (byTurn.size() < 2) throw std::runtime_error("fibers: the flattened spiral has no two columns with a turn");
        const std::size_t parts = std::min<std::size_t>(std::size_t(cache.blockCount), 16 * workers);
        std::vector<std::vector<float>> placed[2] = {std::vector<std::vector<float>>(parts), std::vector<std::vector<float>>(parts)};  // H, V
        vc::objects::parallelFor(parts, workers, [&](std::size_t part) {
            for (auto b = std::size_t(cache.blockCount) * part / parts; b < std::size_t(cache.blockCount) * (part + 1) / parts; ++b) {
                const auto& block = cache.blocks[b];
                for (int family = 0; family < 2; ++family) {
                auto& my = placed[family][part];
                const uint16_t* xyz = family ? cache.vXyz : cache.hXyz;
                const int16_t* winding = family ? cache.vWinding : cache.hWinding;
                const int32_t* fiber = family ? cache.vFiber : cache.hFiber;
                const int64_t first = family ? block.vFirst : block.hFirst, last = first + (family ? block.vCount : block.hCount);
                for (int64_t i = first; i < last; ++i) {
                    if (weightOf(fiber[i]) < .5) continue;
                    float f[3];
                    vc::geometry::FiberCacheView::position(block, xyz, i, f);
                    const Point at{f[0], f[1], f[2]};
                    // Its turn: its solved winding with the map's phase at it. The column of that turn, the row of
                    // that column nearest to it, then in that row the column whose own turn at the row is its turn,
                    // and the row once more: the place on the sheet of its winding, whichever sheet is nearest to it.
                    Point q;
                    if (!map.canonical(at, q)) continue;
                    const double angle = seam.windingPhase(at);
                    double shift = map.phase(q) - angle;
                    shift -= std::round(shift);
                    const double coil = double(winding[i]) + double(map.offset) + angle + shift;
                    if (coil < byTurn.front().first || coil > byTurn.back().first) continue;
                    auto next = std::lower_bound(byTurn.begin(), byTurn.end(), std::make_pair(coil, int64_t{-1}));
                    if (next != byTurn.begin() && coil - (next - 1)->first < next->first - coil) --next;
                    int64_t c = next->second, r = -1;
                    const auto rowOf = [&](int64_t column) {
                        double least = HUGE_VAL; int64_t best = -1;
                        for (int64_t row = 0; row < flat.rows; ++row) {
                            const auto k = std::size_t(row * flat.columns + column);
                            if (coilAt[k] != coilAt[k]) continue;
                            const auto p = pointOf(flat.xyz, k);
                            const double d = (at[0] - p[0]) * (at[0] - p[0]) + (at[1] - p[1]) * (at[1] - p[1]) + (at[2] - p[2]) * (at[2] - p[2]);
                            if (d < least) { least = d; best = row; }
                        }
                        return best;
                    };
                    r = rowOf(c);
                    if (r < 0) continue;
                    for (int round = 0; round < 2; ++round) {
                        double least = HUGE_VAL; int64_t best = c;
                        for (int64_t other = std::max<int64_t>(0, c - 16); other <= std::min(flat.columns - 1, c + 16); ++other) {
                            const double d = std::abs(coilAt[std::size_t(r * flat.columns + other)] - coil);
                            if (d < least) { least = d; best = other; }
                        }
                        c = best;
                        const int64_t row = rowOf(c);
                        if (row < 0) break;
                        r = row;
                    }
                    const auto k = std::size_t(r * flat.columns + c);
                    if (coilAt[k] != coilAt[k]) continue;
                    const auto p = pointOf(flat.xyz, k);
                    // Within the cell: along the row by the turn, along the column by the point's place on the edge.
                    double column = double(c), row = double(r);
                    Point place = p;
                    for (const int64_t side : {int64_t{1}, int64_t{-1}}) {
                        if (c + side < 0 || c + side >= flat.columns) continue;
                        const double there = coilAt[k + std::size_t(side)];
                        if (there != there || there == coilAt[k]) continue;
                        const double share = (coil - coilAt[k]) / (there - coilAt[k]);
                        if (share < 0 || share > .5) continue;
                        const auto e = pointOf(flat.xyz, k + std::size_t(side));
                        column += double(side) * share;
                        for (int a = 0; a < 3; ++a) place[a] += share * (e[a] - p[a]);
                        break;
                    }
                    for (const int64_t side : {int64_t{1}, int64_t{-1}}) {
                        if (r + side < 0 || r + side >= flat.rows) continue;
                        const auto o = std::size_t((r + side) * flat.columns + c);
                        if (coilAt[o] != coilAt[o]) continue;
                        const auto e = pointOf(flat.xyz, o);
                        double ee = 0, de = 0;
                        for (int a = 0; a < 3; ++a) { ee += (e[a] - p[a]) * (e[a] - p[a]); de += (at[a] - place[a]) * (e[a] - p[a]); }
                        const double share = ee > 0 ? de / ee : -1;
                        if (share < 0 || share > .5) continue;
                        row += double(side) * share;
                        for (int a = 0; a < 3; ++a) place[a] += share * (e[a] - p[a]);
                        break;
                    }
                    const double away = std::sqrt((at[0] - place[0]) * (at[0] - place[0]) + (at[1] - place[1]) * (at[1] - place[1]) + (at[2] - place[2]) * (at[2] - place[2]));
                    for (const double value : {column, row, double(fiber[i]), coil - map.coil(q), away, at[0], at[1], at[2], double(winding[i])}) my.push_back(float(value));
                }
                }
            }
        });
        for (int family = 0; family < 2; ++family) {
            std::size_t count = 0;
            for (const auto& my : placed[family]) count += my.size() / 9;
            std::ofstream file(out / ((family ? "spiral_fibers_v_" : "spiral_fibers_h_") + std::to_string(count) + ".f32"), std::ios::binary);
            for (const auto& my : placed[family]) file.write(reinterpret_cast<const char*>(my.data()), std::streamsize(my.size() * sizeof(float)));
            if (!file) throw std::runtime_error("the fibers on the spiral could not be written");
            report[family ? "spiral_fibers_v" : "spiral_fibers_h"] = count;
            tell(std::string("fibers on the flattened spiral: ") + std::to_string(count) + (family ? " V points" : " H points"));
        }
    }

    const int64_t allColumns = (flat.columns - 1) * factor + 1;  // of the unwrapped spiral at the finest step
    const double width = sectionCfg.value("width", 1e12), maxTurn = sectionCfg.value("turn", .75), overlap = sectionCfg.value("overlap", 2048.);
    const double windings = sectionCfg.value("windings", 2.5), margin = sectionCfg.value("margin", 300.), spare = sectionCfg.value("spare", .05);
    if (!(spare >= 0)) throw std::runtime_error("sections.spare is a share, 0 or more");
    const int64_t most = sectionCfg.value("count", int64_t{0});
    const double vClearance = fieldCfg.value("v_clearance", .1), vWeight = fieldCfg.value("v_weight", 1.), vOffsetWeight = fieldCfg.value("v_offset_weight", 1.);
    // A fine column's turn (between the coarse columns').
    const auto coilAt = [&](int64_t f) {
        const int64_t c = std::min<int64_t>(f / factor, int64_t(coils.size()) - 2);
        return coils[std::size_t(c)] + (coils[std::size_t(c + 1)] - coils[std::size_t(c)]) * double(f - c * factor) / double(factor);
    };
    const auto turnArc = [&](double at) { return 6.283185307179586 * map.pitch * at; };
    // The sections' columns: each of `width` (an even count of coarse cells, so odd columns) and of at most `turn` of a
    // turn, the next one back over the last `overlap` of it (at most half of it).
    const int64_t pair = 2 * factor;
    std::vector<std::array<int64_t, 2>> layout;
    for (int64_t from = 0;;) {
        int64_t to = std::min(allColumns - 1, from + (int64_t(std::ceil(width / step)) + pair - 1) / pair * pair);
        while (to - from > 2 * pair && coilAt(to) - coilAt(from) > maxTurn) to -= pair;
        layout.push_back({from, to});
        if (to == allColumns - 1) break;
        from = to - std::max<int64_t>(pair, std::min(int64_t(std::ceil(overlap / step)) / pair * pair, (to - from) / 2 / pair * pair));
    }
    // This run's sections: those of `only` in its order (all), without the ones its output folder has already (with
    // the support alone: those it has), the first `count`.
    const Json supportCfg = cfg.value("support", Json::object());
    const bool supportOnly = supportCfg.value("only", false);
    std::vector<int64_t> wanted;
    {
        std::vector<int64_t> asked;
        if (sectionCfg.contains("only")) asked = sectionCfg.at("only").get<std::vector<int64_t>>();
        else for (int64_t k = 0; k < int64_t(layout.size()); ++k) asked.push_back(k);
        for (const int64_t k : asked) {
            if (k < 0 || k >= int64_t(layout.size())) throw std::runtime_error("no section " + std::to_string(k) + ": there are " + std::to_string(layout.size()));
            if (std::filesystem::exists(out / "sections" / std::to_string(k) / "section.json") != supportOnly) continue;
            if (!most || int64_t(wanted.size()) < most) wanted.push_back(k);
        }
    }
    {
        Json all = Json::array();
        for (std::size_t k = 0; k < layout.size(); ++k) all.push_back({{"section", k}, {"columns", layout[k]}, {"turns", {coilAt(layout[k][0]), coilAt(layout[k][1])}}});
        report["layout"] = all;
        std::ofstream(out / "layout.json") << Json{{"step", step}, {"rows", (flat.rows - 1) * factor + 1}, {"columns", allColumns}, {"sections", all}}.dump(1);
    }
    // Consecutive sections also on one surface: its columns from the first's to the last's.
    const bool together = !supportOnly && !wanted.empty() && wanted.back() - wanted.front() + 1 == int64_t(wanted.size());
    const int64_t windowFrom = together ? layout[std::size_t(wanted.front())][0] : 0;
    WindingSurface fine;
    fine.rows = (flat.rows - 1) * factor + 1; fine.columns = together ? layout[std::size_t(wanted.back())][1] - windowFrom + 1 : 0;
    fine.xyz.assign(std::size_t(3 * fine.rows * fine.columns), NAN); fine.valid.assign(std::size_t(fine.rows * fine.columns), 0);
    tell("unwrapped surface: " + std::to_string(fine.rows) + " x " + std::to_string(allColumns) + " points in " + std::to_string(layout.size()) + " sections, " +
         std::to_string(wanted.size()) + " of them in this run");
    Json sections = Json::array();
    std::string holed;
    for (const int64_t section : wanted) {
        const auto sectionStarted = Clock::now();
        const int64_t from = layout[std::size_t(section)][0], to = layout[std::size_t(section)][1];
        const int64_t columns = (to - from) / factor + 1;
        // Its start at the coarse step: the flattened spiral.
        const auto startAt = [&](int64_t r, int64_t j, bool& valid) {
            const auto flatAt = std::size_t(r * flat.columns + (from + j * factor) / factor);
            valid = flat.valid[flatAt];
            return flat.xyz.data() + 3 * flatAt;
        };
        // Over the rows (coarse) from the first to the last with a placed point: the target is cut to what the map
        // covers by the points' activity, not here.
        int64_t rowFrom = flat.rows, rowTo = -1;
        for (int64_t r = 0; r < flat.rows; ++r)
            for (int64_t j = 0; j < columns; ++j) { bool v; startAt(r, j, v); if (v) { rowFrom = std::min(rowFrom, r); rowTo = r; break; } }
        if (rowTo < 0) {
            tell("section " + std::to_string(section) + ": columns " + std::to_string(from) + "-" + std::to_string(to) + " have no placed start point: left unplaced");
            sections.push_back({{"section", section}, {"columns", {from, to}}, {"skipped", true}});
            continue;
        }
        if ((rowTo - rowFrom) % 2) { if (rowTo + 1 < flat.rows) ++rowTo; else if (rowFrom > 0) --rowFrom; }
        if (rowTo - rowFrom < 2) throw std::runtime_error("a section has fewer than three rows");
        // With spare rows and columns around it (`spare` of its diagonal on every side; an even count of coarse cells): the spiral's where it has
        // them, beyond it unplaced (filled below). `target`: the section's own points.
        const int64_t spareRows = 2 * int64_t(std::ceil(spare * std::hypot(double(rowTo - rowFrom), double(columns - 1)) / 2)), spareColumns = spareRows;
        const int64_t fineRowFrom = (rowFrom - spareRows) * factor, gridFrom = from - spareColumns * factor, gridTo = to + spareColumns * factor;
        WindingSurface start;
        start.rows = rowTo - rowFrom + 1 + 2 * spareRows; start.columns = columns + 2 * spareColumns;
        start.xyz.assign(std::size_t(3 * start.rows * start.columns), 0.); start.valid.assign(std::size_t(start.rows * start.columns), 0);
        std::vector<uint8_t> target(start.valid.size(), 0);
        for (int64_t r = 0; r < start.rows; ++r) for (int64_t j = 0; j < start.columns; ++j) {
            const auto i = std::size_t(r * start.columns + j);
            const int64_t flatRow = rowFrom - spareRows + r, flatColumn = from / factor + j - spareColumns;
            target[i] = r >= spareRows && r < start.rows - spareRows && j >= spareColumns && j < start.columns - spareColumns;
            if (flatRow < 0 || flatRow >= flat.rows || flatColumn < 0 || flatColumn >= flat.columns) continue;
            const auto flatAt = std::size_t(flatRow * flat.columns + flatColumn);
            std::copy_n(flat.xyz.begin() + std::ptrdiff_t(3 * flatAt), 3, start.xyz.begin() + std::ptrdiff_t(3 * i));
            start.valid[i] = flat.valid[flatAt];
        }
        // Its unplaced border (the spare beyond the spiral, and the spiral's own unplaced rim): each line's straight
        // continuation from its outermost placed points (by the slope over four of them), first along the rows, then
        // along the columns. (What is left unplaced is filled below.)
        {
            const auto carry = [&](int64_t count, int64_t stride, int64_t line) {
                const auto at = [&](int64_t k) { return std::size_t(line + k * stride); };
                for (const int64_t inward : {int64_t{1}, int64_t{-1}}) {
                    int64_t edge = inward > 0 ? 0 : count - 1;
                    while (edge >= 0 && edge < count && !start.valid[at(edge)]) edge += inward;
                    const int64_t other = edge + 4 * inward;
                    if (edge < 0 || edge >= count || other < 0 || other >= count || !start.valid[at(other)]) continue;
                    for (int64_t k = edge - inward; k >= 0 && k < count; k -= inward) {
                        for (std::size_t e = 0; e < 3; ++e) start.xyz[3 * at(k) + e] = start.xyz[3 * at(edge) + e] + (start.xyz[3 * at(edge) + e] - start.xyz[3 * at(other) + e]) / 4 * double(std::abs(k - edge));
                        start.valid[at(k)] = 1;
                    }
                }
            };
            for (int64_t j = 0; j < start.columns; ++j) carry(start.rows, start.columns, j);
            for (int64_t r = 0; r < start.rows; ++r) carry(start.columns, 1, r * start.columns);
        }
        const int64_t coarseRows = start.rows;
        // The samples: the points of the windings around the section's sheet, at the phases it spans.
        // Over the phases of its start surface, not of its columns' turns alone: the columns are evened in arc length,
        // (and the solved part has moved along the sheet), so a column's phase varies with the row, by more than the
        // margin where the radius does. With the columns' turns alone, rows ran out of samples before the section's end.
        double low = coilAt(from), high = coilAt(to);
        {
            const double middle = .5 * (low + high), middlePhase = middle - std::floor(middle);
            double least = low - middle, most = high - middle;
            for (std::size_t i = 0; i < start.valid.size(); ++i) {
                Point q;
                if (!target[i] || !start.valid[i] || !map.canonical(pointOf(start.xyz, i), q)) continue;
                double d = map.phase(q) - middlePhase;
                d -= std::round(d);
                least = std::min(least, d); most = std::max(most, d);
            }
            low = middle + least; high = middle + most;
        }
        const double centre = .5 * (low + high), half = .5 * (high - low) + margin / turnArc(centre);
        if (!mapFits(low, high)) {
            tell("section " + std::to_string(section) + ": columns " + std::to_string(from) + "-" + std::to_string(to) + " (turns " + std::to_string(low) + "-" +
                 std::to_string(high) + "): the map is off by more than " + std::to_string(mapLimit) + " windings there: left unplaced");
            sections.push_back({{"section", section}, {"columns", {from, to}}, {"turns", {low, high}}, {"skipped", "map"}});
            continue;
        }
        if (const double off = mapOff(low, high); off > .5)
            tell("section " + std::to_string(section) + ": warning: the map is off by " + std::to_string(off) + " windings (a turn's median) in its turns " + std::to_string(low) + "-" +
                 std::to_string(high) + ": the spiral may be a poor start there");
        // Over the heights of its start surface.
        double zLow = HUGE_VAL, zHigh = -HUGE_VAL;
        for (std::size_t i = 0; i < start.valid.size(); ++i) if (target[i] && start.valid[i]) { zLow = std::min(zLow, start.xyz[3 * i + 2]); zHigh = std::max(zHigh, start.xyz[3 * i + 2]); }
        const double centrePhase = centre - std::floor(centre);
        // The cache's points of the blocks its samples can be in: by their points' turns (a sample's is within
        // `windings` and a half of the sheet's at its phase), phases (within `half` of the centre's) and heights (as
        // traced), with a turn and a twentieth of one to spare for a V point's lift.
        const auto points = [&] {
            std::vector<int64_t> blocks;
            for (int64_t b = 0; b < cache.blockCount; ++b) {
                const BlockTurns& turns = blockTurns[std::size_t(b)];
                if (!(turns.coilHigh >= centre - half - windings - 2) || !(turns.coilLow <= centre + half + windings + 2)) continue;
                const double z = double(cache.blocks[b].iz) * vc::geometry::kFiberCacheBlockSize;
                if (z + vc::geometry::kFiberCacheBlockSize < zLow - margin || z > zHigh + margin) continue;
                const double wide = .5 * double(turns.phaseHigh - turns.phaseLow) + .05;
                double d = .5 * double(turns.phaseHigh + turns.phaseLow) - centrePhase;
                d -= std::round(d);
                if (std::abs(d) <= half + wide) blocks.push_back(b);
            }
            return vc::geometry::fiberCachePoints(cache, seam, blocks, true, workers);
        }();
        // The parts of the points in turn, each part's picks put after one another in order (the cache has millions
        // of points in a section's turns).
        struct Picked {
            std::vector<double> xyz, value, sampleWeight, boundXyz, boundLow, boundHigh, boundWeight, boundFiber;
            std::vector<std::size_t> hSource, vSource;
            Point low{1e300, 1e300, 1e300}, high{-1e300, -1e300, -1e300};
        };
        const std::size_t grain = 65536;
        std::vector<Picked> picked((points.size() + grain - 1) / grain);
        vc::objects::parallelFor(picked.size(), workers, [&](std::size_t part) {
            Picked& my = picked[part];
            const auto widen = [&](const Point& p) { for (int a = 0; a < 3; ++a) { my.low[a] = std::min(my.low[a], p[a]); my.high[a] = std::max(my.high[a], p[a]); } };
            for (auto i = part * grain; i < std::min(points.size(), (part + 1) * grain); ++i) {
                double d = points.phase[i] - centrePhase;
                d -= std::round(d);
                if (std::abs(d) > half) continue;
                const double label = std::round(points.winding[i] + double(map.offset) + points.phase[i] - (centre + d));
                const Point at = points.at(i);
                if (points.traced[i][2] < zLow - margin || points.traced[i][2] > zHigh + margin) continue;
                const double w = interval * weightOf(points.fiber[i]);
                if (!points.vertical[i]) {
                    if (std::abs(label) > windings) continue;
                    my.xyz.insert(my.xyz.end(), at.begin(), at.end()); my.value.push_back(label); my.sampleWeight.push_back(w); my.hSource.push_back(i);
                    widen(at);
                    continue;
                }
                // A V point lies between its layer and the next.
                if (std::abs(label + .5) > windings) continue;
                const Point& traced = points.traced[i];
                my.boundXyz.insert(my.boundXyz.end(), traced.begin(), traced.end()); my.boundLow.push_back(label); my.boundHigh.push_back(label + 1); my.boundWeight.push_back(vWeight * w); my.boundFiber.push_back(double(points.fiber[i]));
                my.vSource.push_back(i);
                widen(traced);
                if (!points.lifted[i]) continue;
                if (vClearance > 0) {
                    const Point nearby{traced[0] + vClearance * (at[0] - traced[0]), traced[1] + vClearance * (at[1] - traced[1]), traced[2] + vClearance * (at[2] - traced[2])};
                    my.boundXyz.insert(my.boundXyz.end(), nearby.begin(), nearby.end()); my.boundLow.push_back(label); my.boundHigh.push_back(label + 1); my.boundWeight.push_back(vWeight * w); my.boundFiber.push_back(double(points.fiber[i]));
                } else if (vOffsetWeight > 0) {
                    my.xyz.insert(my.xyz.end(), at.begin(), at.end()); my.value.push_back(label); my.sampleWeight.push_back(vOffsetWeight * w);
                    widen(at);
                }
            }
        });
        std::vector<double> xyz, value, sampleWeight, boundXyz, boundLow, boundHigh, boundWeight;
        std::vector<double> boundFiber;  // per V bound: its fiber
        std::vector<std::size_t> hSource, vSource;  // the cache points of the H samples and of the traced V bounds (obj)
        Point boxLow{1e300, 1e300, 1e300}, boxHigh{-1e300, -1e300, -1e300};
        for (const Picked& my : picked) {
            const auto add = [](auto& to, const auto& from) { to.insert(to.end(), from.begin(), from.end()); };
            add(xyz, my.xyz); add(value, my.value); add(sampleWeight, my.sampleWeight); add(boundXyz, my.boundXyz); add(boundLow, my.boundLow); add(boundHigh, my.boundHigh);
            add(boundWeight, my.boundWeight); add(boundFiber, my.boundFiber); add(hSource, my.hSource); add(vSource, my.vSource);
            for (int a = 0; a < 3; ++a) { boxLow[a] = std::min(boxLow[a], my.low[a]); boxHigh[a] = std::max(boxHigh[a], my.high[a]); }
        }
        picked = {};
        const auto widen = [&](const Point& p) { for (int a = 0; a < 3; ++a) { boxLow[a] = std::min(boxLow[a], p[a]); boxHigh[a] = std::max(boxHigh[a], p[a]); } };
        // A section without the samples of a field (inside the data's innermost winding, beyond its height) stays unplaced.
        const int64_t least = sectionCfg.value("least_samples", int64_t{1000});
        if (int64_t(value.size()) < least) {
            tell("section " + std::to_string(section) + ": columns " + std::to_string(from) + "-" + std::to_string(to) + " (turns " + std::to_string(low) + "-" +
                 std::to_string(high) + ") have " + std::to_string(value.size()) + " H samples, fewer than " + std::to_string(least) + ": left unplaced");
            sections.push_back({{"section", section}, {"columns", {from, to}}, {"turns", {low, high}}, {"samples", value.size()}, {"skipped", true}});
            continue;
        }
        tell("section " + std::to_string(section) + ": columns " + std::to_string(from) + "-" + std::to_string(to) + ", rows " + std::to_string(fineRowFrom) + "-" +
              std::to_string(fineRowFrom + (coarseRows - 1) * factor) + " (turns " + std::to_string(low) + "-" + std::to_string(high) + "), " + std::to_string(value.size()) + " H samples, " + std::to_string(boundLow.size()) + " V bounds");
        // The support of a surface's points (see `support`), into the section's folder.
        const auto writeSupport = [&](const std::vector<double>& surfacePoints, const std::vector<uint8_t>& placed, int64_t rows, int64_t columns) {
            const auto supportStarted = Clock::now();
            const int64_t stride = supportCfg.value("stride", int64_t{4}), R = (rows - 1) / stride + 1, C = (columns - 1) / stride + 1;
            std::vector<double> at(std::size_t(3 * R * C), NAN);
            for (int64_t r = 0; r < R; ++r) for (int64_t c = 0; c < C; ++c) {
                const auto i = std::size_t(r * stride * columns + c * stride);
                if (placed[i]) std::copy_n(surfacePoints.begin() + std::ptrdiff_t(3 * i), 3, at.begin() + std::ptrdiff_t(3 * (r * C + c)));
            }
            const double most = supportCfg.value("most", 2048.);
            const std::vector<float> reach = vc::geometry::windingFieldReach(xyz, sampleWeight, at, fieldOptions.spacing, fieldOptions.bend, most, workers);
            const auto folder = out / "sections" / std::to_string(section);
            std::filesystem::create_directories(folder);
            std::ofstream(folder / ("support_" + std::to_string(R) + "x" + std::to_string(C) + ".f32"), std::ios::binary).write(reinterpret_cast<const char*>(reach.data()), std::streamsize(reach.size() * sizeof(float)));
            std::vector<float> sorted;
            for (const float v : reach) if (!std::isnan(v)) sorted.push_back(v);
            std::sort(sorted.begin(), sorted.end());
            const auto quantile = [&](double q) { return sorted.empty() ? 0. : double(sorted[std::min(sorted.size() - 1, std::size_t(q * double(sorted.size())))]); };
            const Json about{{"stride", stride}, {"rows", R}, {"columns", C}, {"most", most}, {"bend", fieldOptions.bend}, {"spacing", fieldOptions.spacing}, {"samples", value.size()},
                             {"reach_voxels_p10_median_p90_p99", {quantile(.1), quantile(.5), quantile(.9), quantile(.99)}}, {"seconds", seconds(supportStarted)}};
            std::ofstream(folder / "support.json") << about.dump(1);
            if (supportCfg.value("samples", false)) {
                const auto dump = [&](const std::string& name, const std::vector<double>& where, const std::vector<double>& what, const std::vector<double>& heavy, const auto& fiberOf) {
                    std::vector<double> rows(6 * what.size());
                    for (std::size_t i = 0; i < what.size(); ++i) {
                        std::copy_n(where.begin() + std::ptrdiff_t(3 * i), 3, rows.begin() + std::ptrdiff_t(6 * i));
                        rows[6 * i + 3] = what[i]; rows[6 * i + 4] = heavy[i]; rows[6 * i + 5] = fiberOf(i);
                    }
                    std::ofstream(folder / (name + "_" + std::to_string(what.size()) + ".f64"), std::ios::binary).write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(double)));
                };
                dump("samples", xyz, value, sampleWeight, [&](std::size_t i) { return hSource.size() == value.size() ? double(points.fiber[hSource[i]]) : -1.; });
                dump("bounds", boundXyz, boundLow, boundWeight, [&](std::size_t i) { return boundFiber[i]; });
            }
            tell("section " + std::to_string(section) + ": support of " + std::to_string(sorted.size()) + " points, reach p10, median, p90, p99 " + about["reach_voxels_p10_median_p90_p99"].dump() + " voxels, " + std::to_string(seconds(supportStarted)) + " s");
        };
        if (supportOnly) {
            const auto grid = vcr::tifxyz::read((out / "sections" / std::to_string(section) / "surface").string());
            const auto& stored = grid.xyz();
            const auto& placed = grid.valid();
            writeSupport(std::vector<double>(stored.begin(), stored.end()), std::vector<uint8_t>(placed.begin(), placed.end()), grid.rows(), grid.cols());
            continue;
        }
        if (cfg.value("debug", false)) {
            std::ofstream starts(out / ("section_" + std::to_string(section) + "_start.txt")), samples(out / ("section_" + std::to_string(section) + "_samples.txt"));
            for (std::size_t i = 0; i < start.valid.size(); ++i) starts << start.xyz[3 * i] << ' ' << start.xyz[3 * i + 1] << ' ' << start.xyz[3 * i + 2] << ' ' << int(start.valid[i]) << '\n';
            for (std::size_t i = 0; i < value.size(); ++i) samples << xyz[3 * i] << ' ' << xyz[3 * i + 1] << ' ' << xyz[3 * i + 2] << ' ' << value[i] << '\n';
        }
        // With `obj`: the section's spiral start, its fibers (H of its own winding, other H, V) and later each stage's fit.
        const bool objects = cfg.value("obj", false);
        const auto objFolder = out / "obj" / ("section_" + std::to_string(section));
        if (objects) {
            std::filesystem::create_directories(objFolder);
            writeSurfaceObj(objFolder / "spiral.obj", start);
            const auto fibers = [&](const std::string& name, const std::vector<std::size_t>& source, bool traced, const std::function<bool(std::size_t)>& keep) {
                std::vector<std::size_t> of;
                for (std::size_t k = 0; k < source.size(); ++k) if (keep(k)) of.push_back(source[k]);
                std::sort(of.begin(), of.end());
                std::vector<double> at;
                for (const auto i : of) { const Point p = traced ? points.traced[i] : points.at(i); at.insert(at.end(), p.begin(), p.end()); }
                writeLinesObj(objFolder / (name + ".obj"), at, [&](std::size_t k) { return of[k + 1] == of[k] + 1 && points.fiber[of[k]] == points.fiber[of[k + 1]]; });
            };
            fibers("fibers_h_sheet", hSource, false, [&](std::size_t k) { return value[k] == 0; });
            fibers("fibers_h_other", hSource, false, [&](std::size_t k) { return value[k] != 0; });
            fibers("fibers_v", vSource, true, [](std::size_t) { return true; });
        }
        // With the spare points: the surface may move that far, and the field has no nodes beyond its box.
        for (std::size_t i = 0; i < start.valid.size(); ++i) if (start.valid[i]) widen(pointOf(start.xyz, i));
        for (int a = 0; a < 3; ++a) { boxLow[a] -= margin; boxHigh[a] += margin; }
        // The first stage starts as the map: its spiral coordinate less the section's at that phase, in windings, on
        // nodes half the first stage's step apart (the solve's nodes lie between them) near the start, where the map has
        // the point, outside its hollow core.
        // (`firstStep`: the first stage's step; a start one stage finer than the run's has its own.)
        const WindingSurface fieldStart = start;  // the start's points as they are here: `target` is theirs
        const auto mapField = [&](double firstStep) {
            vc::geometry::WindingField initial;
            const double cell = firstStep / 2;
            for (int a = 0; a < 3; ++a) {
                initial.origin[a] = std::floor(boxLow[a] / cell) * cell - 2 * cell;
                initial.shape[a] = int64_t(std::ceil((boxHigh[a] - initial.origin[a]) / cell)) + 3;
                initial.blocks[a] = (initial.shape[a] + 7) / 8;
            }
            initial.cell = cell;
            // Only the blocks (8 places a side) the first stage's band reaches: within its cells and six more of a start
            // point, and the start points' spacing.
            const double nearby = (band.cells + 6) * firstStep + coarseStep;
            std::vector<uint8_t> wanted(std::size_t(initial.blocks[0] * initial.blocks[1] * initial.blocks[2]), 0);
            for (std::size_t p = 0; p < fieldStart.valid.size(); ++p) {
                if (!target[p]) continue;
                int64_t lo[3], hi[3];
                for (int a = 0; a < 3; ++a) {
                    lo[a] = std::clamp<int64_t>(int64_t(std::floor((fieldStart.xyz[3 * p + std::size_t(a)] - nearby - initial.origin[a]) / (8 * cell))), 0, initial.blocks[a] - 1);
                    hi[a] = std::clamp<int64_t>(int64_t(std::floor((fieldStart.xyz[3 * p + std::size_t(a)] + nearby - initial.origin[a]) / (8 * cell))), 0, initial.blocks[a] - 1);
                }
                for (int64_t bk = lo[2]; bk <= hi[2]; ++bk) for (int64_t bj = lo[1]; bj <= hi[1]; ++bj) for (int64_t bi = lo[0]; bi <= hi[0]; ++bi)
                    wanted[std::size_t((bk * initial.blocks[1] + bj) * initial.blocks[0] + bi)] = 1;
            }
            // Block by block (most of the box's places are in no wanted block): its 512 values, not a number where it has no node.
            std::vector<std::size_t> blocks;
            for (std::size_t b = 0; b < wanted.size(); ++b) if (wanted[b]) blocks.push_back(b);
            std::vector<double> at(blocks.size() * 512, NAN);
            vc::objects::parallelFor(blocks.size(), workers, [&](std::size_t n) {
                const int64_t b = int64_t(blocks[n]), bi = b % initial.blocks[0], bj = b / initial.blocks[0] % initial.blocks[1], bk = b / (initial.blocks[0] * initial.blocks[1]);
                for (int local = 0; local < 512; ++local) {
                    const int64_t i = 8 * bi + (local & 7), j = 8 * bj + (local >> 3 & 7), k = 8 * bk + (local >> 6);
                    if (i >= initial.shape[0] || j >= initial.shape[1] || k >= initial.shape[2]) continue;
                    const Point x{initial.origin[0] + double(i) * cell, initial.origin[1] + double(j) * cell, initial.origin[2] + double(k) * cell};
                    Point q;
                    if (!map.canonical(x, q) || map.hollow(x, q)) continue;
                    // Not at the umbilicus (the nodes of the cells it runs through): no winding there.
                    if (const auto radial = seam.relative(x); std::hypot(radial[0], radial[1]) < cell) continue;
                    double d = map.phase(q) - centrePhase;
                    d -= std::round(d);
                    // Not around to the far side, where d jumps by a turn (and past the centre).
                    if (std::abs(d) > std::min(.45, half + .15)) continue;
                    at[n * 512 + std::size_t(local)] = map.coil(q) - (centre + d);
                }
            });
            initial.block.assign(std::size_t(initial.blocks[0] * initial.blocks[1] * initial.blocks[2]), -1);
            for (std::size_t n = 0; n < blocks.size(); ++n) {
                const double* values = at.data() + n * 512;
                if (std::all_of(values, values + 512, [](double v) { return std::isnan(v); })) continue;
                initial.block[blocks[n]] = int32_t(initial.slot.size() / 512);
                initial.slot.resize(initial.slot.size() + 512, -1);
                for (int local = 0; local < 512; ++local) {
                    if (std::isnan(values[local])) continue;
                    initial.slot[initial.slot.size() - 512 + std::size_t(local)] = int32_t(initial.values.size());
                    initial.values.push_back(values[local]);
                }
            }
            for (auto& slot : initial.slot) if (slot < 0) slot = int32_t(initial.values.size());
            initial.values.push_back(0.);
            tell("section " + std::to_string(section) + ": the map's field on " + std::to_string(initial.values.size() - 1) + " nodes of " + std::to_string(int64_t(cell)) + " voxels");
            return initial;
        };
        vc::geometry::WindingField initial = mapField(coarseStep);
        // With `slice` {centre [x,y,z], half, step}: a field on the three axis planes through the centre,
        // slice_<name>_<xy|xz|yz>.f32 (float32, n x n with n = 2 half / step + 1, rows along the plane's second axis,
        // windings relative to the sheet's, not a number outside the field); here the map's, slice_start_*.
        const auto writeSlices = [&](const vc::geometry::WindingField& field, const std::string& name) {
            const Json& sliceCfg = cfg.at("slice");
            const auto centre = sliceCfg.at("centre").get<std::array<double,3>>();
            const double half = sliceCfg.at("half").get<double>(), sliceStep = sliceCfg.value("step", 8.);
            const std::int64_t n = std::int64_t(2 * half / sliceStep) + 1;
            const char* names[3] = {"xy", "xz", "yz"};
            const int axes[3][2] = {{0, 1}, {0, 2}, {1, 2}};
            for (int plane = 0; plane < 3; ++plane) {
                std::vector<float> values(std::size_t(n * n));
                vc::objects::parallelFor(values.size(), workers, [&](std::size_t i) {
                    Point at{centre[0], centre[1], centre[2]};
                    at[std::size_t(axes[plane][0])] += -half + double(std::int64_t(i) % n) * sliceStep;
                    at[std::size_t(axes[plane][1])] += -half + double(std::int64_t(i) / n) * sliceStep;
                    double v; Point gradient;
                    values[i] = field.sample(at, v, gradient) ? float(v) : NAN;
                });
                std::ofstream(out / ("slice_" + name + "_" + names[plane] + ".f32"), std::ios::binary)
                    .write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(float)));
            }
        };
        if (cfg.contains("slice")) writeSlices(initial, "start");
        // The band solve, the held part kept at the solved surface at every stage.
        std::vector<uint8_t> onSheet;
        Json stages = Json::array();
        vc::geometry::WindingBandHooks hooks;
        // The field at the stage's surface points, windings (not a number outside the field).
        const auto fieldAt = [&](const vc::geometry::WindingBandStage& info) {
            std::vector<double> off(info.surface->valid.size(), NAN);
            vc::objects::parallelFor(off.size(), workers, [&](std::size_t i) {
                double v; Point gradient;
                if (info.field->sample(pointOf(info.surface->xyz, i), v, gradient)) off[i] = v;
            });
            return off;
        };
        const auto writeStageObj = [&](const vc::geometry::WindingBandStage& info, const std::vector<double>& off, const std::string& suffix) {
            WindingSurface shown = *info.surface;
            std::vector<double> shade(off.size());
            for (std::size_t i = 0; i < off.size(); ++i) { shown.valid[i] = !std::isnan(off[i]); shade[i] = 2 * std::abs(off[i]) * fieldOptions.spacing / info.step; }
            writeSurfaceObj(objFolder / ("stage_" + std::to_string(int64_t(info.cell)) + suffix + ".obj"), shown, &shade);
            // And as a grid, stage_<cell><suffix>_<rows>x<columns>.f64: per point x, y, z and the field there (windings from
            // the sheet; not a number outside the field).
            std::vector<double> grid(4 * off.size());
            for (std::size_t i = 0; i < off.size(); ++i) { std::copy_n(info.surface->xyz.begin() + std::ptrdiff_t(3 * i), 3, grid.begin() + std::ptrdiff_t(4 * i)); grid[4 * i + 3] = off[i]; }
            std::ofstream(objFolder / ("stage_" + std::to_string(int64_t(info.cell)) + suffix + "_" + std::to_string(info.surface->rows) + "x" + std::to_string(info.surface->columns) + ".f64"), std::ios::binary)
                .write(reinterpret_cast<const char*>(grid.data()), std::streamsize(grid.size() * sizeof(double)));
        };
        hooks.hold = [&](const vc::geometry::WindingBandStage& info) {
            if (objects) writeStageObj(info, fieldAt(info), "_start");
        };
        std::vector<uint8_t> inField;
        // The last stage fitted: kept (refined to the step) if a finer one fails.
        WindingSurface lastFit;
        std::vector<uint8_t> lastField;   // its points the field has nodes for
        double lastCell = 0, lastStep = 0;
        double readoutSeconds = 0;  // the stages' readouts below, not part of the solve
        hooks.fitted = [&](const vc::geometry::WindingBandStage& info) {
            const auto readoutStarted = Clock::now();
            onSheet = *info.onSheet;
            // Placed where the field reaches (beyond the data it has no nodes).
            const std::vector<double> sheetOff = fieldAt(info);
            inField.assign(onSheet.size(), 0);
            lastField.assign(inField.size(), 0);
            for (std::size_t i = 0; i < inField.size(); ++i) { lastField[i] = !std::isnan(sheetOff[i]); inField[i] = lastField[i] && (!info.active || (*info.active)[i]); }
            const double wantedPoints = std::max(1., info.active ? double(std::count(info.active->begin(), info.active->end(), 1)) : double(onSheet.size()));
            for (std::size_t i = 0; info.active && i < onSheet.size(); ++i) onSheet[i] = onSheet[i] && (*info.active)[i];
            lastFit = *info.surface;
            lastFit.valid = inField;
            lastCell = info.cell; lastStep = info.step;
            if (objects) writeStageObj(info, sheetOff, "");
            // With `slice`: the stage's field on the three planes (writeSlices), slice_<cell>_<xy|xz|yz>.f32.
            if (cfg.contains("slice")) {
                const Json& sliceCfg = cfg.at("slice");
                const auto centre = sliceCfg.at("centre").get<std::array<double,3>>();
                const double half = sliceCfg.at("half").get<double>(), sliceStep = sliceCfg.value("step", 8.);
                const std::int64_t n = std::int64_t(2 * half / sliceStep) + 1;
                // And the V bounds in that box, slice_<cell>_v.f64: per bound float64 x, y, z, its lower bound, the field
                // there (not a number without one), its fiber.
                {
                    std::vector<double> rows;
                    for (std::size_t i = 0; i < boundLow.size(); ++i) {
                        const Point at{boundXyz[3*i], boundXyz[3*i + 1], boundXyz[3*i + 2]};
                        if (std::abs(at[0] - centre[0]) > half || std::abs(at[1] - centre[1]) > half || std::abs(at[2] - centre[2]) > half) continue;
                        double v; Point gradient;
                        const bool has = info.field->sample(at, v, gradient);
                        rows.insert(rows.end(), {at[0], at[1], at[2], boundLow[i], has ? v : NAN, boundFiber[i]});
                    }
                    std::ofstream(out / ("slice_" + std::to_string(int64_t(info.cell)) + "_v.f64"), std::ios::binary)
                        .write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(double)));
                }
                // With `box_step`: the field on the whole box at that step, box_<cell>.f32 (float32 m x m x m, x fastest).
                if (sliceCfg.contains("box_step")) {
                    const double boxStep = sliceCfg.at("box_step").get<double>();
                    const std::int64_t m = std::int64_t(2 * half / boxStep) + 1;
                    std::vector<float> values(std::size_t(m * m * m));
                    vc::objects::parallelFor(values.size(), workers, [&](std::size_t i) {
                        const Point at{centre[0] - half + double(std::int64_t(i) % m) * boxStep, centre[1] - half + double(std::int64_t(i) / m % m) * boxStep, centre[2] - half + double(std::int64_t(i) / (m * m)) * boxStep};
                        double v; Point gradient;
                        values[i] = info.field->sample(at, v, gradient) ? float(v) : NAN;
                    });
                    std::ofstream(out / ("box_" + std::to_string(int64_t(info.cell)) + ".f32"), std::ios::binary)
                        .write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(float)));
                }
                writeSlices(*info.field, std::to_string(int64_t(info.cell)));
            }
            std::vector<double> sheetAbs;
            for (const double v : sheetOff) if (!std::isnan(v)) sheetAbs.push_back(std::abs(v) * fieldOptions.spacing);
            std::nth_element(sheetAbs.begin(), sheetAbs.begin() + std::ptrdiff_t(sheetAbs.size() / 2), sheetAbs.end());
            const double sheetMedian = sheetAbs.empty() ? NAN : sheetAbs[sheetAbs.size() / 2];
            if (cfg.value("debug", false)) {
                // Median signed distance of the surface from the level set (+: toward rising windings), voxels, in 8 row bands (z) by 4 column bands.
                const int64_t rows = info.surface->rows, columns = info.surface->columns;
                std::string table = "section " + std::to_string(section) + ", " + std::to_string(int(info.cell)) +
                                    "-voxel stage: median field at the surface (voxels, +: toward rising windings), rows down, columns across:";
                for (int a = 0; a < 8; ++a) {
                    table += "\n   ";
                    for (int b = 0; b < 4; ++b) {
                        std::vector<double> here;
                        for (int64_t r = rows * a / 8; r < rows * (a + 1) / 8; ++r) for (int64_t c = columns * b / 4; c < columns * (b + 1) / 4; ++c)
                            if (const double v = sheetOff[std::size_t(r * columns + c)]; !std::isnan(v)) here.push_back(v * fieldOptions.spacing);
                        std::nth_element(here.begin(), here.begin() + std::ptrdiff_t(here.size() / 2), here.end());
                        table += " " + (here.empty() ? std::string("      -") : std::to_string(here[here.size() / 2]).substr(0, 7));
                    }
                }
                tell(table);
            }
            // The field at the H samples against their windings: median |difference| and the share within half a winding.
            std::vector<double> off(value.size(), NAN);
            vc::objects::parallelFor(value.size(), workers, [&](std::size_t i) {
                double v; Point gradient;
                if (info.field->sample(pointOf(xyz, i), v, gradient)) off[i] = std::abs(v - value[i]);
            });
            std::erase_if(off, [](double v) { return std::isnan(v); });
            std::sort(off.begin(), off.end());
            const double offMedian = off.empty() ? NAN : off[off.size() / 2];
            const double offWithin = off.empty() ? NAN : double(std::lower_bound(off.begin(), off.end(), .5) - off.begin()) / double(off.size());
            const double reached = double(off.size()) / double(std::max<std::size_t>(1, value.size()));
            static const vc::geometry::WindingFieldLevelReport none;
            const auto& level = info.field->levels.empty() ? none : info.field->levels.back();
            stages.push_back({{"cell", info.cell}, {"solve_seconds", info.solveSeconds}, {"fit_seconds", info.fitSeconds},
                              {"on_sheet", double(std::count(onSheet.begin(), onSheet.end(), 1)) / wantedPoints},
                              {"in_field", double(std::count(inField.begin(), inField.end(), 1)) / wantedPoints},
                              {"surface_off_voxels_median", sheetMedian},
                              {"solved_nodes", info.field->levels.empty() ? 0 : info.field->levels.back().solvedNodes},
                              {"samples_in_field", reached}, {"sample_off_windings_median", offMedian}, {"samples_within_half_winding", offWithin},
                              {"rounds", info.field->levels.empty() ? 0 : info.field->levels.back().rounds},
                              {"converged", !info.field->levels.empty() && info.field->levels.back().converged},
                              {"field_setup_seconds", level.setupSeconds}, {"field_start_seconds", level.startSeconds}, {"field_device_seconds", level.solveSeconds},
                              {"field_iterations", level.iterations}, {"refine_seconds", info.refineSeconds}, {"even_seconds", info.fit.evenSeconds},
                              {"fit_device_seconds", info.fit.fitSeconds}, {"fit_steps", info.fit.steps}, {"fit_iterations", info.fit.iterations},
                              {"fit_whole", info.fit.whole}, {"fit_shortened", info.fit.shortened}, {"fit_scaled", info.fit.scaled}, {"fit_downhill", info.fit.downhill},
                              {"fit_missed", info.fit.missed}, {"fit_limited", info.fit.limited}, {"fit_passes", info.fit.passes},
                              {"fit_region_steps", info.fit.regionSteps}, {"fit_region_taken", info.fit.regionTaken}});
            tell("section " + std::to_string(section) + ", " + std::to_string(int64_t(info.cell)) + "-voxel stage parts: field setup " + std::to_string(level.setupSeconds) + " s, start " +
                 std::to_string(level.startSeconds) + " s, solve " + std::to_string(level.solveSeconds) + " s (" + std::to_string(level.rounds) + " Newton steps, " + std::to_string(level.iterations) +
                 " CG iterations, " + std::to_string(level.solvedNodes) + " solved nodes); surface refine " + std::to_string(info.refineSeconds) + " s, even " + std::to_string(info.fit.evenSeconds) +
                 " s, fit " + std::to_string(info.fit.fitSeconds) + " s (" + std::to_string(info.fit.steps) + " Newton steps, " + std::to_string(info.fit.iterations) + " CG iterations, " +
                 std::to_string(info.surface->rows * info.surface->columns) + " points; steps whole " + std::to_string(info.fit.whole) + ", shortened " + std::to_string(info.fit.shortened) +
                 ", scaled " + std::to_string(info.fit.scaled) + ", downhill " + std::to_string(info.fit.downhill) + ", missed " + std::to_string(info.fit.missed) + ", points limited " +
                 std::to_string(100. * info.fit.limited) + " %; " + std::to_string(info.fit.passes) + " region passes, " + std::to_string(info.fit.regionSteps) +
                 " tile steps, " + std::to_string(info.fit.regionTaken) + " taken)");
            tell("section " + std::to_string(section) + ", " + std::to_string(int64_t(info.cell)) + "-voxel stage: solve " + std::to_string(info.solveSeconds) + " s, fit " +
                 std::to_string(info.fitSeconds) + " s (" + std::to_string(stages.back()["rounds"].get<int>()) + " field rounds, " + (stages.back()["converged"].get<bool>() ? "converged" : "NOT converged") +
                 "); surface: " + std::to_string(100. * stages.back()["on_sheet"].get<double>()) + " % within half a step of the sheet, " + std::to_string(100. * stages.back()["in_field"].get<double>()) +
                 " % in the field, median |field| there " + std::to_string(sheetMedian) + " voxels; H samples: " + std::to_string(100. * reached) + " % in the field, median |field - winding| " + std::to_string(offMedian) + ", " + std::to_string(100. * offWithin) + " % within half a winding");
            readoutSeconds += seconds(readoutStarted);
            if (cfg.value("stop_cell", 0.) == info.cell) throw std::runtime_error("stopped after this stage (stop_cell)");
        };
        // Its unplaced points filled smoothly (the solve's own closing and continuing would extrapolate them point by
        // point, which grows without bound across a wide gap between placed parts).
        start = vc::geometry::filledWindingSurface(std::move(start));
        if (objects) writeSurfaceObj(objFolder / "start.obj", start);
        // A stage the solve fails on: the section keeps the last stage fitted, refined to the step; with none it stays
        // unplaced.
        WindingSurface surface;
        std::string failure;
        const double preparedSeconds = seconds(sectionStarted);
        // The section's target: what its own start points cover of the map's plane (the arc along the turn from the
        // section's middle, at its radius, and the height), on a grid of 64 voxels: one part, without gaps and without
        // bays narrower than eight cells. `outside`: how far outside it a
        // place is, voxels (inside: less than 0), from the distances on that grid.
        const double targetArc = turnArc(centre), targetCell = 64;
        const auto planeOf = [&](const Point& p, double& arc) {
            Point q;
            if (!map.canonical(p, q)) return false;
            double d = map.phase(q) - centrePhase;
            d -= std::round(d);
            arc = d * targetArc;
            return true;
        };
        double arcLow = HUGE_VAL, arcHigh = -HUGE_VAL, heightLow = HUGE_VAL, heightHigh = -HUGE_VAL;
        std::vector<double> planeArc(start.valid.size(), NAN);
        for (std::size_t i = 0; i < start.valid.size(); ++i) {
            if (!target[i] || !planeOf(pointOf(start.xyz, i), planeArc[i])) { planeArc[i] = NAN; continue; }
            arcLow = std::min(arcLow, planeArc[i]); arcHigh = std::max(arcHigh, planeArc[i]);
            heightLow = std::min(heightLow, start.xyz[3 * i + 2]); heightHigh = std::max(heightHigh, start.xyz[3 * i + 2]);
        }
        const int64_t planePad = 16, planeClose = 4;
        const int64_t planeColumns = int64_t((arcHigh - arcLow) / targetCell) + 2 * planePad + 2, planeRows = int64_t((heightHigh - heightLow) / targetCell) + 2 * planePad + 2;
        const double planeArcFrom = arcLow - double(planePad) * targetCell, planeHeightFrom = heightLow - double(planePad) * targetCell;
        std::vector<float> planeFar(std::size_t(planeRows * planeColumns));
        {
            std::vector<uint8_t> covered(planeFar.size(), 0);
            for (int64_t r = 0; r + 1 < start.rows; ++r) for (int64_t j = 0; j + 1 < start.columns; ++j) {
                const std::size_t corner[4] = {std::size_t(r * start.columns + j), std::size_t(r * start.columns + j + 1), std::size_t((r + 1) * start.columns + j), std::size_t((r + 1) * start.columns + j + 1)};
                if (std::isnan(planeArc[corner[0]]) || std::isnan(planeArc[corner[1]]) || std::isnan(planeArc[corner[2]]) || std::isnan(planeArc[corner[3]])) continue;
                // As many places along a side as cover its longest in the plane twice per cell.
                double longest = 0;
                for (const auto& side : {std::array<int, 2>{0, 1}, {2, 3}, {0, 2}, {1, 3}, {0, 3}, {1, 2}})
                    longest = std::max(longest, std::hypot(planeArc[corner[side[0]]] - planeArc[corner[side[1]]], start.xyz[3 * corner[side[0]] + 2] - start.xyz[3 * corner[side[1]] + 2]));
                const int parts = std::max(1, int(std::ceil(2 * longest / targetCell)));
                for (int a = 0; a <= parts; ++a) for (int b = 0; b <= parts; ++b) {
                    const double u = double(a) / parts, v = double(b) / parts, w[4] = {(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v};
                    double arc = 0, height = 0;
                    for (int k = 0; k < 4; ++k) { arc += w[k] * planeArc[corner[k]]; height += w[k] * start.xyz[3 * corner[k] + 2]; }
                    covered[std::size_t(int64_t((height - planeHeightFrom) / targetCell) * planeColumns + int64_t((arc - planeArcFrom) / targetCell))] = 1;
                }
            }
            // One part with no gaps: of the covered cells the largest connected part, and with it every cell that
            // part encloses.
            const auto reached = [&](const std::vector<std::size_t>& from, bool through) {
                std::vector<uint8_t> seen(covered.size(), 0);
                std::vector<std::size_t> queue;
                for (const auto n : from) if (bool(covered[n]) == through && !seen[n]) { seen[n] = 1; queue.push_back(n); }
                for (std::size_t head = 0; head < queue.size(); ++head) {
                    const int64_t r = int64_t(queue[head]) / planeColumns, c = int64_t(queue[head]) % planeColumns;
                    for (const auto& step : {std::array<int64_t, 2>{0, 1}, {0, -1}, {1, 0}, {-1, 0}}) {
                        const int64_t r1 = r + step[0], c1 = c + step[1];
                        if (r1 < 0 || r1 >= planeRows || c1 < 0 || c1 >= planeColumns) continue;
                        const auto n = std::size_t(r1 * planeColumns + c1);
                        if (bool(covered[n]) == through && !seen[n]) { seen[n] = 1; queue.push_back(n); }
                    }
                }
                return std::pair{seen, queue.size()};
            };
            {
                std::vector<uint8_t> best, done(covered.size(), 0);
                std::size_t most = 0;
                for (std::size_t n = 0; n < covered.size(); ++n) {
                    if (!covered[n] || done[n]) continue;
                    auto [seen, size] = reached({n}, true);
                    for (std::size_t k = 0; k < seen.size(); ++k) done[k] = done[k] || seen[k];
                    if (size > most) { most = size; best = std::move(seen); }
                }
                if (best.empty()) throw std::runtime_error("section " + std::to_string(section) + ": its start covers nothing of the map's plane");
                covered = best;
            }
            const auto enclose = [&] {
                std::vector<std::size_t> border;
                for (int64_t c = 0; c < planeColumns; ++c) { border.push_back(std::size_t(c)); border.push_back(std::size_t((planeRows - 1) * planeColumns + c)); }
                for (int64_t r = 0; r < planeRows; ++r) { border.push_back(std::size_t(r * planeColumns)); border.push_back(std::size_t(r * planeColumns + planeColumns - 1)); }
                const auto open = reached(border, false).first;
                for (std::size_t n = 0; n < covered.size(); ++n) covered[n] = !open[n];
            };
            enclose();
            // The distance to the nearest covered cell, and to the nearest one not covered (two passes over the 8 neighbours).
            const auto distances = [&](bool to) {
                std::vector<float> distant(covered.size());
                for (std::size_t n = 0; n < distant.size(); ++n) distant[n] = bool(covered[n]) == to ? 0.f : 1e9f;
                const float diagonal = std::sqrt(2.f);
                const auto take = [&](int64_t r, int64_t c, int64_t dr, int64_t dc, float cost) {
                    if (r + dr < 0 || r + dr >= planeRows || c + dc < 0 || c + dc >= planeColumns) return;
                    float& here = distant[std::size_t(r * planeColumns + c)];
                    here = std::min(here, distant[std::size_t((r + dr) * planeColumns + c + dc)] + cost);
                };
                for (int64_t r = 0; r < planeRows; ++r) for (int64_t c = 0; c < planeColumns; ++c) { take(r, c, 0, -1, 1); take(r, c, -1, 0, 1); take(r, c, -1, -1, diagonal); take(r, c, -1, 1, diagonal); }
                for (int64_t r = planeRows - 1; r >= 0; --r) for (int64_t c = planeColumns - 1; c >= 0; --c) { take(r, c, 0, 1, 1); take(r, c, 1, 0, 1); take(r, c, 1, 1, diagonal); take(r, c, 1, -1, diagonal); }
                return distant;
            };
            // No narrow bays in its outline (the points are kept in the part a little beyond it, which would close a
            // bay's mouth and leave its inside as a gap of the surface): closed by `planeClose` cells, grown by that
            // many and shrunk again.
            {
                const std::vector<float> grown = distances(true);
                for (std::size_t n = 0; n < covered.size(); ++n) covered[n] = grown[n] <= float(planeClose);
                const std::vector<float> shrunk = distances(false);
                for (std::size_t n = 0; n < covered.size(); ++n) covered[n] = shrunk[n] > float(planeClose);
                enclose();
            }
            const std::vector<float> toCovered = distances(true), toOpen = distances(false);
            for (std::size_t n = 0; n < planeFar.size(); ++n) planeFar[n] = float(targetCell) * (covered[n] ? .5f - toOpen[n] : toCovered[n] - .5f);
        }
        // With `debug`: target_<rows>x<columns>.f32 in the output folder, the distances (rows: height, columns: arc).
        if (cfg.value("debug", false))
            std::ofstream(out / ("section_" + std::to_string(section) + "_target_" + std::to_string(planeRows) + "x" + std::to_string(planeColumns) + ".f32"), std::ios::binary)
                .write(reinterpret_cast<const char*>(planeFar.data()), std::streamsize(planeFar.size() * sizeof(float)));
        const auto outside = [&](const Point& p) {
            double arc;
            if (!planeOf(p, arc)) return double(NAN);  // the map does not have the place
            // Between the cells' middles; beyond the grid its border's, and how far beyond.
            const double x = (arc - planeArcFrom) / targetCell - .5, y = (p[2] - planeHeightFrom) / targetCell - .5;
            const double cx = std::clamp(x, 0., double(planeColumns - 1)), cy = std::clamp(y, 0., double(planeRows - 1));
            const int64_t c = std::min<int64_t>(int64_t(cx), planeColumns - 2), r = std::min<int64_t>(int64_t(cy), planeRows - 2);
            const double u = cx - double(c), v = cy - double(r);
            const auto at = [&](int64_t dr, int64_t dc) { return double(planeFar[std::size_t((r + dr) * planeColumns + c + dc)]); };
            return (1 - v) * ((1 - u) * at(0, 0) + u * at(0, 1)) + v * ((1 - u) * at(1, 0) + u * at(1, 1)) + targetCell * std::hypot(x - cx, y - cy);
        };
        auto sectionBand = band;
        if (spareRows || spareColumns) sectionBand.outside = outside;
        // The own target (without the spare): the part is what is connected to it on the grid (WindingBandOptions::own).
        sectionBand.own = {double(spareRows) / double(start.rows - 1), double(start.rows - 1 - spareRows) / double(start.rows - 1),
                           double(spareColumns) / double(start.columns - 1), double(start.columns - 1 - spareColumns) / double(start.columns - 1)};
        // A start that fails is tried again one stage finer (the start surface refined twofold, the map's field on that
        // stage's nodes), down to two stages (one alone would need the map's field on the finest nodes over the whole band):
        // near the centre the coarse stages cannot hold the turn. The last start's
        // failure is the section's.
        Json failedStarts = Json::array();
        for (;;) {
            try {
                surface = vc::geometry::solveWindingBand(xyz, value, sampleWeight, boundXyz, boundLow, boundHigh, boundWeight, {}, {}, {}, boxLow, boxHigh,
                                                         start, nullptr, &initial, step, fieldOptions, sectionBand, hooks);
                failure.clear();
                break;
            } catch (const std::exception& e) {
                failure = e.what();
                if (sectionBand.stages == 2 || cfg.contains("stop_cell")) break;
                const double firstStep = step * double(int64_t(1) << (sectionBand.stages - 1));
                failedStarts.push_back({{"step", firstStep}, {"failure", failure}, {"finest_cell", lastCell}});
                tell("section " + std::to_string(section) + ": the start at " + std::to_string(int64_t(firstStep)) + " voxels failed, starting at " +
                     std::to_string(int64_t(firstStep / 2)) + ": " + failure);
                --sectionBand.stages;
                start = vc::geometry::refineWindingSurface(start, 2);
                initial = mapField(firstStep / 2);
                stages = Json::array();
                onSheet.clear(); inField.clear(); lastField.clear();
                lastFit = {}; lastCell = 0; lastStep = 0;
            }
        }
        if (!failure.empty()) {
            if (!(lastCell > 0)) {
                tell("section " + std::to_string(section) + ": columns " + std::to_string(from) + "-" + std::to_string(to) + " failed, left unplaced: " + failure);
                sections.push_back({{"section", section}, {"columns", {from, to}}, {"turns", {low, high}}, {"failed", failure}});
                continue;
            }
            surface = vc::geometry::refineWindingSurface(lastFit, int(std::lround(lastStep / step)));
            inField = surface.valid;
            onSheet.assign(surface.valid.size(), 0);
            tell("section " + std::to_string(section) + ": a finer stage failed, the " + std::to_string(int64_t(lastCell)) + "-voxel stage's fit kept: " + failure);
        }
        const double solvedSeconds = seconds(sectionStarted);
        // Into the run's surface (over what a section before it has put there) and, for the stitching, its own folder.
        if (onSheet.size() != surface.valid.size() || surface.rows != (coarseRows - 1) * factor + 1 || surface.columns != gridTo - gridFrom + 1) throw std::runtime_error("the section's surface is not of its rows and columns");
        // Placed: in the field and in the target. A target that reaches the grid's border has used up the spare there.
        std::vector<uint8_t> wanted(surface.valid.size(), 1);
        Json usedUp = nullptr;
        if (sectionBand.outside) {
            wanted = vc::geometry::windingSurfacePart(surface, outside, sectionBand.own, workers);
            for (std::size_t i = 0; i < wanted.size(); ++i) { inField[i] = (lastField.size() == wanted.size() ? lastField[i] : inField[i]) && wanted[i]; onSheet[i] = onSheet[i] && wanted[i]; }
            int64_t used[4] = {};
            for (int64_t c = 0; c < surface.columns; ++c) { used[0] += wanted[std::size_t(c)]; used[1] += wanted[std::size_t((surface.rows - 1) * surface.columns + c)]; }
            for (int64_t r = 0; r < surface.rows; ++r) { used[2] += wanted[std::size_t(r * surface.columns)]; used[3] += wanted[std::size_t(r * surface.columns + surface.columns - 1)]; }
            if (used[0] || used[1] || used[2] || used[3]) {
                usedUp = {{"first_row", double(used[0]) / double(surface.columns)}, {"last_row", double(used[1]) / double(surface.columns)},
                          {"first_column", double(used[2]) / double(surface.rows)}, {"last_column", double(used[3]) / double(surface.rows)}};
                tell("WARNING: section " + std::to_string(section) + ": its spare is used up: its target reaches the grid's border (share of the first row, last row, first column, last column in it: " +
                     std::to_string(100. * double(used[0]) / double(surface.columns)) + ", " + std::to_string(100. * double(used[1]) / double(surface.columns)) + ", " +
                     std::to_string(100. * double(used[2]) / double(surface.rows)) + ", " + std::to_string(100. * double(used[3]) / double(surface.rows)) + " %): run it with a larger sections.spare (" + std::to_string(spare) + ")");
            }
        }
        const double wantedPoints = std::max(1., double(std::count(wanted.begin(), wanted.end(), 1)));
        for (int64_t r = 0; together && r < surface.rows; ++r) for (int64_t j = 0; j < surface.columns; ++j) {
            const int64_t fineRow = fineRowFrom + r, fineColumn = gridFrom - windowFrom + j;
            const auto i = std::size_t(r * surface.columns + j);
            if (!inField[i] || fineRow < 0 || fineRow >= fine.rows || fineColumn < 0 || fineColumn >= fine.columns) continue;
            const auto f = std::size_t(fineRow * fine.columns + fineColumn);
            std::copy(surface.xyz.begin() + std::ptrdiff_t(3 * i), surface.xyz.begin() + std::ptrdiff_t(3 * i + 3), fine.xyz.begin() + std::ptrdiff_t(3 * f));
            fine.valid[f] = 1;
        }
        // Edges between placed points alone.
        WindingSurface placed = surface;
        placed.valid = inField;
        Json one{{"section", section}, {"finest_cell", lastCell}, {"failure", failure.empty() ? Json(nullptr) : Json(failure)}, {"columns", {gridFrom, gridTo}}, {"rows", {fineRowFrom, fineRowFrom + surface.rows - 1}}, {"turns", {low, high}},
                 {"start_step", step * double(int64_t(1) << (sectionBand.stages - 1))}, {"failed_starts", failedStarts},
                 {"target_columns", {from, to}}, {"spare", {{"share", spare}, {"rows", spareRows * factor}, {"columns", spareColumns * factor}, {"used_up", usedUp}}},
                 {"samples", value.size()}, {"bounds", boundLow.size()}, {"box", {boxLow, boxHigh}}, {"stages", stages},
                 {"edges_p1_median_p99_max", edgeStats(placed)},
                 {"on_sheet", double(std::count(onSheet.begin(), onSheet.end(), 1)) / wantedPoints},
                 {"in_field", double(std::count(inField.begin(), inField.end(), 1)) / wantedPoints}, {"seconds", seconds(sectionStarted)},
                 {"prepare_seconds", preparedSeconds}, {"solve_seconds", solvedSeconds - preparedSeconds}, {"readout_seconds", readoutSeconds}};
        // A section with a hole is written, as an error: it is not to be worked with.
        const auto holes = vc::geometry::windingSurfaceHoles(surface.rows, surface.columns, inField);
        one["holes"] = {{"points", holes.points}, {"rows", holes.rows}, {"columns", holes.columns}};
        one["error"] = holes.points ? Json("the surface has holes: " + holes.told()) : Json(nullptr);
        // With `debug`: section_<k>_placed_<rows>x<columns>.f32 in the output folder, per point how far outside the
        // target it is (voxels), and .u8: 1 the field has nodes for it, 2 in the target.
        if (cfg.value("debug", false) && sectionBand.outside && lastField.size() == wanted.size()) {
            std::vector<float> distant(wanted.size());
            std::vector<uint8_t> bits(wanted.size());
            vc::objects::parallelFor(distant.size(), workers, [&](std::size_t i) { distant[i] = float(outside(pointOf(surface.xyz, i))); bits[i] = uint8_t(lastField[i] | (wanted[i] << 1) | (surface.valid[i] << 2)); });
            std::vector<float> where(surface.xyz.begin(), surface.xyz.end());
            std::ofstream(out / ("section_" + std::to_string(section) + "_points_" + std::to_string(surface.rows) + "x" + std::to_string(surface.columns) + ".f32"), std::ios::binary).write(reinterpret_cast<const char*>(where.data()), std::streamsize(where.size() * sizeof(float)));
            const std::string name = "section_" + std::to_string(section) + "_placed_" + std::to_string(surface.rows) + "x" + std::to_string(surface.columns);
            std::ofstream(out / (name + ".f32"), std::ios::binary).write(reinterpret_cast<const char*>(distant.data()), std::streamsize(distant.size() * sizeof(float)));
            std::ofstream(out / (name + ".u8"), std::ios::binary).write(reinterpret_cast<const char*>(bits.data()), std::streamsize(bits.size()));
            // section_<k>_samples_outside_<count>.f32: the same distance per H sample, in the order of samples_<count>.f64.
            std::vector<float> sampleFar(value.size());
            vc::objects::parallelFor(sampleFar.size(), workers, [&](std::size_t i) { sampleFar[i] = float(outside(pointOf(xyz, i))); });
            std::ofstream(out / ("section_" + std::to_string(section) + "_samples_outside_" + std::to_string(sampleFar.size()) + ".f32"), std::ios::binary).write(reinterpret_cast<const char*>(sampleFar.data()), std::streamsize(sampleFar.size() * sizeof(float)));
        }
        if (holes.points) { holed += "\n  section " + std::to_string(section) + ": " + holes.told(); tell("ERROR: section " + std::to_string(section) + " has holes: " + holes.told()); }
        sections.push_back(one);
        {
            const auto folder = out / "sections" / std::to_string(section);
            WindingSurface own = surface;
            own.valid = inField;
            writeSurface(folder / "surface", own, step);
            if (cfg.contains("support")) writeSupport(own.xyz, own.valid, own.rows, own.columns);
            if (cfg.contains("render")) { one["render"] = render(own, step, cfg.at("render"), folder / "surface.jpg"); sections.back() = one; }
            std::ofstream(folder / "section.json") << one.dump(1);
        }
        tell("section " + std::to_string(section) + " done: columns " + std::to_string(from) + "-" + std::to_string(to) + " of " + std::to_string(allColumns) +
             " (turns " + std::to_string(low) + "-" + std::to_string(high) + "), " + std::to_string(100. * one["on_sheet"].get<double>()) + " % within half a step of the sheet, " +
             std::to_string(100. * one["in_field"].get<double>()) + " % in the field (placed), edges " +
             one["edges_p1_median_p99_max"].dump() + ", " + std::to_string(seconds(sectionStarted)) + " s (of them " +
             std::to_string(preparedSeconds) + " before the solve, " + std::to_string(seconds(sectionStarted) - solvedSeconds) + " after it, " + std::to_string(readoutSeconds) + " for the stages' readouts)");
        report["sections"] = sections;
    }
    if (together) writeSurface(out / "surface", fine, step);
    report["seconds"] = seconds(started);
    std::ofstream(out / "report.json") << report.dump(1);
    tell("unwrapped: " + std::to_string(sections.size()) + " sections");
    if (!holed.empty()) throw std::runtime_error("sections with holes (written, each marked with its `error`):" + holed);
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) { std::cerr << "usage: vc_winding_unwrap <config.json>\n"; return 2; }
#ifdef __GLIBC__
    // Every stage allocates its large arrays anew (hundreds of megabytes per field level). By default each is mapped
    // fresh and unmapped after, and filling it the first time takes its pages one fault at a time: several times
    // the cost of what is then computed into it. Kept in the heap instead, freed memory is used again as it is.
    mallopt(M_MMAP_MAX, 0);
    mallopt(M_TRIM_THRESHOLD, std::numeric_limits<int>::max());
    mallopt(M_TOP_PAD, 256 << 20);
#endif
    try {
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error(std::string("cannot read ") + argv[1]);
        return run(Json::parse(in));
    } catch (const std::exception& e) {
        std::cerr << "vc_winding_unwrap: " << e.what() << std::endl;
        return 1;
    }
}
