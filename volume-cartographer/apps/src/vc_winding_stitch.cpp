// vc_winding_stitch <config.json>: neighbouring sections of vc_winding_unwrap, each solved on its own, stitched and
// flattened into one surface.
//
// Neighbouring sections share a part of the sheet (the overlap of the layout), but not at the same places of their
// grids: each has slid along the sheet on its own. Every pair's seam is solved on its own (geometry/WindingSlab.hpp,
// stitchWindingSurfaces): the smooth shift between the two grids over the shared part, and how much of each the
// stitched surface takes there, going over fast where the two agree and over a long way where they are apart. The
// flat surface is then a map from its points to each section's own grid, solved in scale space (from the sections'
// chained affine maps, neighbours tied in the seams' bands; first against the sections' own grids, at the last against
// the lengths on the sheet itself), and read through the maps: the stitched surface is never stored.
//
// Keys:
//   sections   the sections' folders (vc_winding_unwrap's sections/<k>/: surface/, section.json), any order; they must
//              follow each other in the layout
//   out        output directory
//   seam_stride, seam_pad, seam_levels, seam_rounds, seam_sweeps   WindingStitchOptions
//   seam_smooth   WindingStitchOptions::smooth in voxels (16 points)
//   flat_cell, flat_start   the nodes of the map's finest grid and of the grid it starts on, voxels apart (4 and 128
//              points)
//   flat_steps, flat_surface_steps, flat_rate, flat_surface_rate, flat_tie   WindingStitchOptions::flatSteps,
//              flatSurfaceSteps, flatRate, flatSurfaceRate, flatTie
//   device     CUDA device of the seams and the flattening (-1: the host)
//   render     optional, as vc_winding_unwrap's: flattened.jpg
//   workers    32
// Output: flattened/ (tifxyz), seam_<a>_<b>.png (per sample of the shared part, left: the distance between the two
// surfaces, voxels, 0 black to 32 and more white, grey 128 where one is unplaced; right: the share of the second
// surface, 0 black to 1 white), report.json (per seam the shift, the shared columns, the distances between the two
// over the shared part and where the stitched surface goes over, the width of the going over; per section its flat
// metric; the flattening's stages; the flat surface's edge lengths).
#include "WindingSurfaceIo.hpp"

#include <vc_object_store/ParallelFor.hpp>

#include <chrono>
#include <fstream>
#include <iostream>

namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct Section { int64_t number = 0; std::array<int64_t, 2> columns{}, rows{}; int64_t finest = 0; vc::geometry::WindingSection surface; };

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
        } catch (const std::exception& e) { failed[k] = e.what(); }
    });
    for (const auto& why : failed) if (!why.empty()) throw std::runtime_error(why);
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
    vc::geometry::WindingStitchOptions stitch;
    stitch.stride = cfg.value("seam_stride", stitch.stride); stitch.pad = cfg.value("seam_pad", stitch.pad); stitch.sweeps = cfg.value("seam_sweeps", stitch.sweeps);
    stitch.levels = cfg.value("seam_levels", stitch.levels); stitch.rounds = cfg.value("seam_rounds", stitch.rounds); stitch.smooth = cfg.value("seam_smooth", stitch.smooth * step) / step;
    stitch.device = cfg.value("device", -1); stitch.workers = workers;
    stitch.flatCell = std::max<int64_t>(1, int64_t(std::llround(cfg.value("flat_cell", double(stitch.flatCell) * step) / step)));
    stitch.flatStart = std::max<int64_t>(1, int64_t(std::llround(cfg.value("flat_start", double(stitch.flatStart) * step) / step)));
    stitch.flatSteps = cfg.value("flat_steps", stitch.flatSteps); stitch.flatSurfaceSteps = cfg.value("flat_surface_steps", stitch.flatSurfaceSteps);
    stitch.flatRate = cfg.value("flat_rate", stitch.flatRate); stitch.flatSurfaceRate = cfg.value("flat_surface_rate", stitch.flatSurfaceRate); stitch.flatTie = cfg.value("flat_tie", stitch.flatTie); stitch.tell = tell;
    vc::geometry::WindingStitchReport stitched;
    const auto flat = vc::geometry::stitchWindingSurfaces(surfaces, first, step, stitch, &stitched);
    report["seconds"] = {{"seam_fit", stitched.fitSeconds}, {"seam_line", stitched.lineSeconds}, {"affine_start", stitched.placeSeconds}, {"flatten", stitched.flatSeconds}};
    tell("stitched and flattened: " + report["seconds"].dump());
    Json seams = Json::array();
    for (std::size_t k = 0; k < stitched.seams.size(); ++k) {
        const auto& seam = stitched.seams[k];
        seams.push_back({{"sections", {sections[k].number, sections[k + 1].number}}, {"finest_cells", {sections[k].finest, sections[k + 1].finest}}, {"shift_rows_columns", seam.shift},
                         {"shift_off_median_rows_columns_most", seam.warp}, {"shared_arc_voxels", double(seam.shared) * step}, {"placed_in_both", seam.matched},
                         {"apart_voxels_median_p99_max", seam.apart}, {"at_seam_voxels_median_p99_max", seam.atSeam},
                         {"seam_width_voxels_least_median_most", {seam.width[0] * step, seam.width[1] * step, seam.width[2] * step}}, {"added_slope_most", seam.slope / step}, {"affine_maps_leave_rms_points", seam.left}});
        std::vector<uint8_t> picture(std::size_t(seam.rows * 2 * seam.columns));
        for (int64_t r = 0; r < seam.rows; ++r) for (int64_t c = 0; c < seam.columns; ++c) {
            const auto n = std::size_t(r * seam.columns + c);
            picture[std::size_t(r * 2 * seam.columns + c)] = seam.apartAt[n] < 0 ? 128 : uint8_t(std::clamp(8 + 247 * double(seam.apartAt[n]) / 32, 8., 255.));
            picture[std::size_t(r * 2 * seam.columns + seam.columns + c)] = uint8_t(std::clamp(255 * double(seam.shareAt[n]), 0., 255.));
        }
        vcr::sources::writeImage(out / ("seam_" + std::to_string(sections[k].number) + "_" + std::to_string(sections[k + 1].number) + ".png"), {picture.data(), "|u1", int(seam.rows), int(2 * seam.columns), 1}, 90);
    }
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
    report["flattened"] = {{"edges_p1_median_p99_max", edgeStats(flat)}, {"placed", double(std::count(flat.valid.begin(), flat.valid.end(), 1)) / double(flat.valid.size())}, {"rows", flat.rows}, {"columns", flat.columns}};
    tell("flattened: " + report["flattened"].dump());
    writeSurface(out / "flattened", flat, step);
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
