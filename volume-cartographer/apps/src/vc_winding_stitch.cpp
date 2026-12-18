// vc_winding_stitch <config.json>: neighbouring sections of vc_winding_unwrap, each solved on its own, stitched and
// flattened into one surface.
//
// Neighbouring sections share a part of the sheet (the overlap of the layout), but not at the same places of their
// grids: each has slid along the sheet on its own. Every pair's seam is solved on its own (geometry/WindingSlab.hpp,
// stitchWindingSurfaces): the smooth shift between the two grids over the shared part, and how much of each the
// stitched surface takes there, going over fast where the two agree and over a long way where they are apart. The
// sections are then put on one plane by maps to each section's own grid, solved in scale space (from the sections'
// chained affine maps, neighbours tied in the seams' bands), and where on the flat surface every point of that plane
// lies is solved against the shapes on the sheet itself; the flat surface is read through both.
//
// Keys:
//   sections   the sections' folders (vc_winding_unwrap's sections/<k>/: surface/, section.json), any order; they must
//              follow each other in the layout
//   out        output directory
//   seam_stride, seam_pad, seam_steps, seam_rate   WindingStitchOptions (seamSteps, seamRate)
//   seam_smooth   WindingStitchOptions::smooth in voxels (16 points)
//   seam_holes    true: a seam line that cuts samples away from the surfaces' ends (a hole of the stitched surface) is no error (false)
//   seam_cache    a folder of the seams' results, each keyed by what it is computed from: a seam found there is read,
//                 not computed again; one computed is written there (WindingStitchOptions::seamCache; none)
//   flat_cell, flat_start   the nodes of the map's finest grid and of the grid it starts on, voxels apart (4 and 128
//              points)
//   flat_steps, flat_surface_steps, flat_rate, flat_surface_rate, flat_smooth   WindingStitchOptions::flatSteps,
//              flatSurfaceSteps, flatRate, flatSurfaceRate, flatSmooth
//   flat_piece, flat_overlap, flat_coarse   voxels (0: the result's map in one descent; 4096; 64), flat_rounds (1)
//   flat_cut_seam true: seam samples whose places on the second section are closed or turned over, or that the
//                 flattening's pull leaves too far, are cut (holes), told per seam as flatten_samples_cut (true)
//   flat_spill_devices  other GPUs for the output's map's whole-frame arrays, read over the links between the GPUs ([])
//              WindingStitchOptions::flatPiece, flatOverlap, flatCoarse, flatRounds
//   support_cut   voxels (0: no cut, the sections are cut in the seams only): the parts at each section's first and last rows whose support
//              (vc_winding_unwrap `support`: sections/<k>/support_<rows>x<columns>.f32, support.json) is over this
//              are cut off before the seams (cutUnsupportedEnds); support_close (128), support_smooth (256): voxels
//              its `close` and `smooth` stand for
//   write_sections   true: the sections as they enter the seams (after the cut), to sections/<k>/ (surface/ as
//              tifxyz, section.json with their rows and columns)
//   device     CUDA device of the seams and the flattening (-1: the host)
//   render     optional, as vc_winding_unwrap's: flattened.jpg
//   workers    32
// Output: flattened/ (tifxyz), seam_<a>_<b>.png (per sample of the shared part: grey, the distance between the two
// surfaces where one alone is read, voxels, 0 black to 32 and more white; the band, where both are read, yellow where
// they are the same to red where 32 voxels and more apart; cyan the seam line (the second surface's share passes a
// half); magenta cut; blue the first surface alone, green the second alone, dark grey neither), seam_<a>_<b>_<rows>x<columns>.f32 (the picture's values), report.json (per seam the shift, the shared columns, the distances between the two
// over the shared part and where the stitched surface goes over, the width of the going over; per section its flat
// metric; the flattening's stages; the flat surface's edge lengths).
#include "WindingSurfaceIo.hpp"

#include <vc_object_store/ParallelFor.hpp>

#include <array>
#include <chrono>
#include <fstream>
#include <iostream>

namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct Section { int64_t number = 0; std::array<int64_t, 2> columns{}, rows{}; int64_t finest = 0; vc::geometry::WindingSection surface; double cut = 0; };

int run(const Json& cfg)
{
    const auto started = Clock::now();
    const auto tell = [&](const std::string& what) { std::cerr << "[" << int64_t(std::chrono::duration<double>(Clock::now() - started).count()) << " s] " << what << std::endl; };
    const std::filesystem::path out = cfg.at("out").get<std::string>();
    std::filesystem::create_directories(out);
    const std::size_t workers = cfg.value("workers", std::size_t{32});
    // The sections, read side by side.
    const auto& folders = cfg.at("sections");
    std::vector<Section> sections(folders.size());
    std::vector<double> steps(folders.size(), 0.);
    std::vector<std::string> failed(folders.size());
    vc::objects::parallelFor(folders.size(), std::min<std::size_t>(workers, 16), [&](std::size_t k) {
        try {
            const std::filesystem::path at = folders[k].get<std::string>();
            std::ifstream in(at / "section.json");
            if (!in) throw std::runtime_error("no section.json in " + at.string());
            const auto about = Json::parse(in);
            Section& s = sections[k];
            s.number = about.at("section").get<int64_t>(); s.columns = about.at("columns").get<std::array<int64_t, 2>>(); s.rows = about.at("rows").get<std::array<int64_t, 2>>();
            s.finest = about.at("finest_cell").get<int64_t>();
            const auto grid = vcr::tifxyz::read((at / "surface").string());
            steps[k] = 1 / grid.metadata().scale[0];
            s.surface.rows = grid.rows(); s.surface.columns = grid.cols();
            s.surface.xyz = grid.xyz();
            s.surface.valid = grid.valid();
            if (s.surface.rows != s.rows[1] - s.rows[0] + 1 || s.surface.columns != s.columns[1] - s.columns[0] + 1) throw std::runtime_error("section " + std::to_string(s.number) + ": its surface is not of its rows and columns");
            // A section with a hole is not worked with, wherever the hole is (the end cut would take some away).
            if (const auto holes = vc::geometry::windingSurfaceHoles(s.surface.rows, s.surface.columns, s.surface.valid); holes.points)
                throw std::runtime_error("section " + std::to_string(s.number) + " has holes: " + holes.told());
            if (const double limit = cfg.value("support_cut", 0.); limit > 0) {
                std::ifstream supportIn(at / "support.json");
                if (!supportIn) throw std::runtime_error("section " + std::to_string(s.number) + " has no support (vc_winding_unwrap `support`), which support_cut needs");
                const auto support = Json::parse(supportIn);
                const int64_t stride = support.at("stride").get<int64_t>(), rows = support.at("rows").get<int64_t>(), columns = support.at("columns").get<int64_t>();
                std::vector<float> reach(std::size_t(rows * columns));
                std::ifstream file(at / ("support_" + std::to_string(rows) + "x" + std::to_string(columns) + ".f32"), std::ios::binary);
                if (!file.read(reinterpret_cast<char*>(reach.data()), std::streamsize(reach.size() * sizeof(float)))) throw std::runtime_error("section " + std::to_string(s.number) + ": its support file is not of its rows and columns");
                const double cell = double(stride) * steps[k];
                s.cut = vc::geometry::cutUnsupportedEnds(s.surface, reach, rows, columns, stride, limit, int64_t(std::llround(cfg.value("support_close", 128.) / cell)), int64_t(std::llround(cfg.value("support_smooth", 256.) / cell)));
            }
        } catch (const std::exception& e) { failed[k] = e.what(); }
    });
    std::string whys;
    for (const auto& why : failed) if (!why.empty()) whys += "\n  " + why;
    if (!whys.empty()) throw std::runtime_error("sections that cannot be stitched:" + whys);
    const double step = steps.empty() ? 0. : steps[0];
    for (const double here : steps) if (std::abs(here - step) > 1e-6 * step) throw std::runtime_error("the sections' steps differ");
    if (sections.size() < 2) throw std::runtime_error("fewer than two sections");
    std::sort(sections.begin(), sections.end(), [](const Section& a, const Section& b) { return a.columns[0] < b.columns[0]; });
    Json report{{"step", step}};
    std::vector<const vc::geometry::WindingSection*> surfaces;
    std::vector<int64_t> first;
    for (std::size_t k = 0; k < sections.size(); ++k) {
        surfaces.push_back(&sections[k].surface);
        if (k) first.push_back(sections[k].columns[0] - sections[k - 1].columns[0]);
    }
    tell("read " + std::to_string(sections.size()) + " sections");
    {
        Json cuts = Json::array();
        for (const Section& s : sections) cuts.push_back({{"section", s.number}, {"placed_points_cut", s.cut}});
        report["unsupported_ends_cut"] = cuts;
        tell("unsupported ends cut: " + cuts.dump());
        if (cfg.value("write_sections", false)) for (const Section& s : sections) {
            const auto to = out / "sections" / std::to_string(s.number);
            writeSurface(to / "surface", s.surface, step);
            std::ofstream(to / "section.json") << Json{{"section", s.number}, {"rows", s.rows}, {"columns", s.columns}}.dump(1) << "\n";
        }
    }
    vc::geometry::WindingStitchOptions stitch;
    stitch.stride = cfg.value("seam_stride", stitch.stride); stitch.pad = cfg.value("seam_pad", stitch.pad); stitch.seamSteps = cfg.value("seam_steps", stitch.seamSteps); stitch.seamRate = cfg.value("seam_rate", stitch.seamRate);
    stitch.smooth = cfg.value("seam_smooth", stitch.smooth * step) / step;
    stitch.seamHoles = cfg.value("seam_holes", false);
    stitch.seamCache = cfg.value("seam_cache", std::string());
    stitch.seamGap = std::int64_t(std::llround(cfg.value("seam_gap", double(stitch.seamGap) * step) / step));
    stitch.device = cfg.value("device", -1); stitch.workers = workers;
    stitch.flatCell = std::max<int64_t>(1, int64_t(std::llround(cfg.value("flat_cell", double(stitch.flatCell) * step) / step)));
    stitch.flatStart = std::max<int64_t>(1, int64_t(std::llround(cfg.value("flat_start", double(stitch.flatStart) * step) / step)));
    stitch.flatSteps = cfg.value("flat_steps", stitch.flatSteps); stitch.flatSurfaceSteps = cfg.value("flat_surface_steps", stitch.flatSurfaceSteps);
    stitch.flatRate = cfg.value("flat_rate", stitch.flatRate); stitch.flatSurfaceRate = cfg.value("flat_surface_rate", stitch.flatSurfaceRate); stitch.flatSmooth = cfg.value("flat_smooth", stitch.flatSmooth);
    const auto points = [&](const char* key, std::int64_t& value) { value = std::int64_t(std::llround(cfg.value(key, double(value) * step) / step)); };
    points("flat_piece", stitch.flatPiece); points("flat_overlap", stitch.flatOverlap); points("flat_coarse", stitch.flatCoarse); stitch.flatRounds = cfg.value("flat_rounds", stitch.flatRounds); stitch.flatCutSeam = cfg.value("flat_cut_seam", true); stitch.flatSpill = cfg.value("flat_spill_devices", std::vector<int>{}); stitch.tell = tell;
    vc::geometry::WindingStitchReport stitched;
    Json seams = Json::array();
    // The seams' report, pictures and values: written also when the flattening fails (the seams are what it failed on).
    const auto writeSeams = [&] {
    for (std::size_t k = 0; k < stitched.seams.size(); ++k) {
        const auto& seam = stitched.seams[k];
        seams.push_back({{"sections", {sections[k].number, sections[k + 1].number}}, {"finest_cells", {sections[k].finest, sections[k + 1].finest}}, {"shift_rows_columns", seam.shift},
                         {"shift_off_median_rows_columns_most", seam.warp}, {"shared_arc_voxels", double(seam.shared) * step}, {"shared_from_column_of_the_first", seam.firstColumn}, {"placed_in_both", seam.matched},
                         {"apart_voxels_median_p99_max", seam.apart}, {"at_seam_voxels_median_p99_max", seam.atSeam},
                         {"seam_width_voxels_least_median_most", {seam.width[0] * step, seam.width[1] * step, seam.width[2] * step}}, {"added_slope_most", seam.slope / step}, {"affine_maps_leave_rms_points", seam.left},
                         {"no_room_for_the_margin", {{"samples_cut", seam.cut}, {"samples_left", seam.tight}, {"first_last_row_voxels", {double(seam.tightRows[0]) * step, double(seam.tightRows[1]) * step}}}},
                         {"flatten_samples_cut", {{"places_turned", seam.turnedCut}, {"pull_too_far", seam.farCut}}},
                         {"band_over_a_step_apart", {{"share_of_rows", seam.costly}, {"first_last_row_voxels", {double(seam.costlyRows[0]) * step, double(seam.costlyRows[1]) * step}}, {"most_voxels", seam.costlyMost}}}});
        if (seam.costly > 0) tell("WARNING: seam " + std::to_string(sections[k].number) + "|" + std::to_string(sections[k + 1].number) + ": in " + std::to_string(100 * seam.costly) + " % of the rows the band lies on samples " + std::to_string(int64_t(step)) +
                                  " or more voxels apart (most " + std::to_string(seam.costlyMost) + " voxels), between " + std::to_string(double(seam.costlyRows[0]) * step) + " and " + std::to_string(double(seam.costlyRows[1]) * step) + " voxels down section " + std::to_string(sections[k].number));
        if (seam.tight > 0) tell("WARNING: seam " + std::to_string(sections[k].number) + "|" + std::to_string(sections[k + 1].number) + ": " + std::to_string(seam.tight) + " samples have no room for the share's margin (an end of each section within it), between " +
                                 std::to_string(double(seam.tightRows[0]) * step) + " and " + std::to_string(double(seam.tightRows[1]) * step) + " voxels down section " + std::to_string(sections[k].number));
        std::vector<uint8_t> picture(std::size_t(3 * seam.rows * seam.columns));
        for (int64_t r = 0; r < seam.rows; ++r) for (int64_t c = 0; c < seam.columns; ++c) {
            const auto n = std::size_t(r * seam.columns + c);
            const float apart = seam.apartAt[n], share = seam.shareAt[n];
            const auto far = uint8_t(std::clamp(255 * double(apart) / 32, 0., 255.));
            const bool line = apart >= 0 && ((c + 1 < seam.columns && seam.apartAt[n + 1] >= 0 && (share < .5f) != (seam.shareAt[n + 1] < .5f)) ||
                                             (r + 1 < seam.rows && seam.apartAt[n + std::size_t(seam.columns)] >= 0 && (share < .5f) != (seam.shareAt[n + std::size_t(seam.columns)] < .5f)));
            const std::array<uint8_t, 3> colour = seam.cutAt[n] ? std::array<uint8_t, 3>{255, 0, 255} : apart == -1 ? std::array<uint8_t, 3>{40, 60, 150} : apart == -2 ? std::array<uint8_t, 3>{40, 130, 60} : apart < 0 ? std::array<uint8_t, 3>{50, 50, 50} :
                                                 line ? std::array<uint8_t, 3>{0, 255, 255} : share > 0 && share < 1 ? std::array<uint8_t, 3>{255, uint8_t(255 - far), 0} : std::array<uint8_t, 3>{far, far, far};
            for (std::size_t x = 0; x < 3; ++x) picture[3 * n + x] = colour[x];
        }
        vcr::sources::writeImage(out / ("seam_" + std::to_string(sections[k].number) + "_" + std::to_string(sections[k + 1].number) + ".png"), {picture.data(), "|u1", int(seam.rows), int(seam.columns), 3}, 90);
        // The picture's values: seam_<a>_<b>_<rows>x<columns>.f32, three planes of float32 row by row: the distance
        // (voxels; -1 the first surface alone, -2 the second alone, other negatives neither), the second surface's
        // share, 1 where cut.
        {
            std::vector<float> raw(seam.apartAt.begin(), seam.apartAt.end());
            raw.insert(raw.end(), seam.shareAt.begin(), seam.shareAt.end());
            for (const auto cut : seam.cutAt) raw.push_back(cut ? 1.f : 0.f);
            std::ofstream(out / ("seam_" + std::to_string(sections[k].number) + "_" + std::to_string(sections[k + 1].number) + "_" + std::to_string(seam.rows) + "x" + std::to_string(seam.columns) + ".f32"), std::ios::binary)
                .write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size() * sizeof(float)));
        }
    }
    };
    const auto flat = [&] {
        try { return vc::geometry::stitchWindingSurfaces(surfaces, first, step, stitch, &stitched); }
        catch (...) { writeSeams(); throw; }
    }();
    report["seam_cache"] = {{"fits_read", stitched.fitsRead}, {"fits_computed", stitched.fitsComputed}, {"lines_read", stitched.linesRead}, {"lines_computed", stitched.linesComputed}};
    report["seconds"] = {{"seam_fit", stitched.fitSeconds}, {"seam_line", stitched.lineSeconds}, {"affine_start", stitched.placeSeconds}, {"flatten", stitched.flatSeconds}};
    tell("stitched and flattened: " + report["seconds"].dump());
    writeSeams();
    for (std::size_t k = 0; k + 1 < sections.size(); ++k)
        if (sections[k + 1].columns[0] > sections[k].columns[1] || sections[k + 1].columns[1] <= sections[k].columns[1]) throw std::runtime_error("sections " + std::to_string(sections[k].number) + " and " + std::to_string(sections[k + 1].number) + " do not follow each other");
    report["seams"] = seams;
    Json metric = Json::array(), stages = Json::array();
    for (std::size_t k = 0; k < stitched.metric.size(); ++k) {
        const auto& g = stitched.metric[k];
        metric.push_back({{"section", sections[k].number}, {"flat_points_per_row", std::sqrt(g[0])}, {"flat_points_per_column", std::sqrt(g[2])}, {"cosine", g[1] / std::sqrt(g[0] * g[2])}});
    }
    for (const auto& stage : stitched.stages)
        stages.push_back({{"node_spacing_voxels", double(stage.spacing) * step}, {"nodes", stage.nodes}, {"against", stage.surface ? "sheet" : "section grids"}, {"steps", stage.steps},
                          {"lengths_off_rms_first_last", stage.off}, {"sections_apart_in_bands_rms_points_first_last", stage.apart}, {"seconds", stage.seconds}});
    report["section_metric"] = metric; report["flatten_stages"] = stages;
    Json maps = Json::array();
    for (std::size_t k = 1; k < stitched.maps.size(); ++k) {
        const auto& m = stitched.maps[k];
        maps.push_back({{"section", sections[k].number}, {"seam_part_corners_off_turned", {m.corners[0], m.off[0], m.turned[0]}}, {"fitted_part_corners_off_turned", {m.corners[1], m.off[1], m.turned[1]}},
                        {"off_at_output_rows", m.rows}, {"off_at_output_columns", m.columns}});
    }
    report["section_maps_checked"] = maps;
    const double placed = double(std::count(flat.valid.begin(), flat.valid.end(), 1)), unjoined = stitched.stages.empty() ? 0. : double(stitched.stages.back().unjoined);
    const auto since = [](std::chrono::steady_clock::time_point from) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count(); };
    auto began = std::chrono::steady_clock::now();
    report["flattened"] = {{"edges_p1_median_p99_max", edgeStats(flat, workers)}, {"placed", placed / double(flat.valid.size())}, {"rows", flat.rows}, {"columns", flat.columns},
                           {"left_out_between_sections_that_do_not_overlap", unjoined / std::max(1., placed + unjoined)}};
    report["seconds"]["edge_statistics"] = since(began);
    tell("flattened: " + report["flattened"].dump() + ", " + std::to_string(since(began)) + " s");
    began = std::chrono::steady_clock::now();
    writeSurface(out / "flattened", flat, step, workers);
    report["seconds"]["write"] = since(began);
    tell("written: " + std::to_string(since(began)) + " s");
    if (cfg.contains("render")) { report["render"] = render(flat, step, cfg.at("render"), out / "flattened.jpg"); tell("rendered " + report["render"].dump()); }
    std::ofstream(out / "report.json") << report.dump(1);
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) { std::cerr << "usage: vc_winding_stitch <config.json>\n"; return 2; }
    try {
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error(std::string("cannot read ") + argv[1]);
        return run(Json::parse(in));
    } catch (const std::exception& e) {
        std::cerr << "vc_winding_stitch: " << e.what() << std::endl;
        return 1;
    }
}
