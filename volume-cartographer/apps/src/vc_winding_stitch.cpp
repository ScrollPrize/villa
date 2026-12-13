// vc_winding_stitch <config.json>: neighbouring sections of vc_winding_unwrap, each solved on its own, joined into one
// surface and flattened.
//
// Neighbouring sections share a part of the sheet (the overlap of the layout), but not at the same places of their
// grids: each has slid along the sheet on its own. So each section is first laid on the grid of the surface joined so
// far, by the 2D match of the two surfaces where they meet (geometry/WindingSlab.hpp, alignWindingSurface), and the two
// are then joined along a seam (joinWindingSurfaces): where they lie nearest each other, going over from one to the
// other across `blend` voxels. The joined surface is then flattened (evenWindingSurface without a field: its points
// moved within it until its cells are squares of the step).
//
// Keys:
//   sections   the sections' folders (vc_winding_unwrap's sections/<k>/: surface/, section.json), any order; they must
//              follow each other in the layout
//   out        output directory
//   blend      voxels of arc over which a seam goes from one section to the next (512)
//   reach      voxels of arc at the end of one section and the start of the next that are matched (8192)
//   within     a point is matched to the other surface within this many voxels (40: under the distance of two wraps)
//   flatten    false: the joined surface is not flattened (true)
//   render     optional, as vc_winding_unwrap's: flattened.jpg (stitched.jpg without `flatten`)
//   workers    32
// Output: stitched/ (tifxyz, the joined surface), flattened/ (tifxyz), seam_<a>_<b>.png (an overlap's distance between
// the two surfaces, voxels, 0 black to 32 and more white, with the seam's column), report.json (per seam the match,
// the arc the two share, the distances between them over the overlap and at the seam; edge lengths before and after
// the flattening).
#include "WindingSurfaceIo.hpp"

#include <chrono>
#include <fstream>
#include <iostream>

namespace {

using Json = nlohmann::json;
using vc::geometry::WindingSurface;
using Clock = std::chrono::steady_clock;

struct Section { int64_t number = 0; std::array<int64_t, 2> columns{}, rows{}; int64_t finest = 0; WindingSurface surface; };

int run(const Json& cfg)
{
    const auto started = Clock::now();
    const auto tell = [&](const std::string& what) { std::cerr << "[" << int64_t(std::chrono::duration<double>(Clock::now() - started).count()) << " s] " << what << std::endl; };
    const std::filesystem::path out = cfg.at("out").get<std::string>();
    std::filesystem::create_directories(out);
    const std::size_t workers = cfg.value("workers", std::size_t{32});
    std::vector<Section> sections;
    double step = 0;
    for (const auto& folder : cfg.at("sections")) {
        const std::filesystem::path at = folder.get<std::string>();
        std::ifstream in(at / "section.json");
        if (!in) throw std::runtime_error("no section.json in " + at.string());
        const auto about = Json::parse(in);
        Section s;
        s.number = about.at("section").get<int64_t>(); s.columns = about.at("columns").get<std::array<int64_t, 2>>(); s.rows = about.at("rows").get<std::array<int64_t, 2>>();
        s.finest = about.at("finest_cell").get<int64_t>();
        const auto grid = vcr::tifxyz::read((at / "surface").string());
        const double here = 1 / grid.metadata().scale[0];
        if (step != 0 && std::abs(here - step) > 1e-6 * step) throw std::runtime_error("the sections' steps differ");
        step = here;
        s.surface = readSurface(at / "surface");
        if (s.surface.rows != s.rows[1] - s.rows[0] + 1 || s.surface.columns != s.columns[1] - s.columns[0] + 1) throw std::runtime_error("section " + std::to_string(s.number) + ": its surface is not of its rows and columns");
        sections.push_back(std::move(s));
    }
    if (sections.size() < 2) throw std::runtime_error("fewer than two sections");
    std::sort(sections.begin(), sections.end(), [](const Section& a, const Section& b) { return a.columns[0] < b.columns[0]; });
    // `s` with unplaced rows before and after it.
    const auto padded = [](const WindingSurface& s, int64_t before, int64_t after) {
        if (!before && !after) return s;
        WindingSurface all;
        all.rows = before + s.rows + after; all.columns = s.columns;
        all.xyz.assign(std::size_t(3 * all.rows * all.columns), NAN); all.valid.assign(std::size_t(all.rows * all.columns), 0);
        std::copy(s.xyz.begin(), s.xyz.end(), all.xyz.begin() + std::ptrdiff_t(3 * before * all.columns));
        std::copy(s.valid.begin(), s.valid.end(), all.valid.begin() + std::ptrdiff_t(before * all.columns));
        return all;
    };
    const int64_t blend = int64_t(std::llround(cfg.value("blend", 512.) / step)), reach = int64_t(std::llround(cfg.value("reach", 8192.) / step));
    const double within = cfg.value("within", 40.);
    Json report{{"step", step}};
    Json seams = Json::array();
    WindingSurface joined = sections[0].surface;
    for (std::size_t k = 1; k < sections.size(); ++k) {
        const auto& before = sections[k - 1];
        const auto& s = sections[k];
        if (s.columns[0] > before.columns[1] || s.columns[1] <= before.columns[1]) throw std::runtime_error("sections " + std::to_string(before.number) + " and " + std::to_string(s.number) + " do not follow each other");
        // The section on the joined surface's grid, both on the rows either has.
        vc::geometry::WindingAlignReport match;
        auto placed = vc::geometry::alignWindingSurface(joined, s.surface, reach, within, 4, workers, &match);
        const int64_t rowLow = std::min<int64_t>(0, placed.firstRow), rowHigh = std::max(joined.rows, placed.firstRow + placed.surface.rows) - 1;
        const auto right = padded(placed.surface, placed.firstRow - rowLow, rowHigh - (placed.firstRow + placed.surface.rows - 1));
        joined = padded(joined, -rowLow, rowHigh - (joined.rows - 1));
        const int64_t overlap = joined.columns - placed.firstColumn;
        Json one{{"sections", {before.number, s.number}}, {"finest_cells", {before.finest, s.finest}}, {"matched", match.matched}, {"shared_arc_voxels_least_median_most", {match.sharedColumns[0] * step, match.sharedColumns[1] * step, match.sharedColumns[2] * step}},
                 {"row_shift_least_most", match.rowShift}, {"column_shift_least_most", match.columnShift}, {"off_shift_cells_median_p99_max", match.offMap}, {"off_surface_voxels_median_p99_max", match.offSurface},
                 {"first_row", placed.firstRow}, {"overlap_columns", overlap}};
        if (placed.firstColumn < 0 || overlap < 3 || overlap >= right.columns) throw std::runtime_error("sections " + std::to_string(before.number) + " and " + std::to_string(s.number) + " do not meet: " + one.dump());
        // The distances between the two over the overlap as a picture: 0 black to 32 voxels and more white, grey where
        // one is unplaced, the seam's column black.
        std::vector<uint8_t> strip(std::size_t(joined.rows * overlap), 128);
        for (int64_t r = 0; r < joined.rows; ++r) for (int64_t c = 0; c < overlap; ++c) {
            const auto a = std::size_t(r * joined.columns + joined.columns - overlap + c), b = std::size_t(r * right.columns + c);
            if (!joined.valid[a] || !right.valid[b]) continue;
            const auto p = pointOf(joined.xyz, a), q = pointOf(right.xyz, b);
            const double d = std::sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]));
            strip[std::size_t(r * overlap + c)] = uint8_t(std::clamp(8 + 247 * d / 32, 8., 255.));
        }
        vc::geometry::WindingSeamReport seam;
        joined = vc::geometry::joinWindingSurfaces(joined, right, overlap, blend, &seam);
        for (int64_t r = 0; r < joined.rows; ++r) strip[std::size_t(r * overlap + seam.column[std::size_t(r)])] = 0;
        vcr::sources::writeImage(out / ("seam_" + std::to_string(before.number) + "_" + std::to_string(s.number) + ".png"), {strip.data(), "|u1", int(joined.rows), int(overlap), 1}, 90);
        one.update({{"placed_in_both", seam.both}, {"apart_voxels_median_p99_max", seam.apart}, {"apart_along_normal_voxels_median_p99_max", seam.apartNormal},
                    {"at_seam_voxels_median_p99_max", seam.seam}, {"at_seam_along_normal_voxels_median_p99_max", seam.seamNormal}});
        seams.push_back(one);
        tell("seam " + std::to_string(before.number) + "|" + std::to_string(s.number) + ": " + one.dump());
    }
    report["seams"] = seams;
    report["stitched"] = {{"edges_p1_median_p99_max", edgeStats(joined)}, {"placed", double(std::count(joined.valid.begin(), joined.valid.end(), 1)) / double(joined.valid.size())}};
    writeSurface(out / "stitched", joined, step);
    tell("stitched: " + std::to_string(joined.rows) + " x " + std::to_string(joined.columns) + " points, edges p1/median/p99/max " + report["stitched"]["edges_p1_median_p99_max"].dump());
    const bool flatten = cfg.value("flatten", true);
    if (flatten) {
        const auto began = Clock::now();
        // Flattened at the placed points; those unplaced in the joined surface stay so. (The flattening takes odd
        // sides: an unplaced last row or column more where a side is even.)
        if (joined.rows % 2 == 0) joined = padded(joined, 0, 1);
        if (joined.columns % 2 == 0) {
            WindingSurface wider;
            wider.rows = joined.rows; wider.columns = joined.columns + 1;
            wider.xyz.assign(std::size_t(3 * wider.rows * wider.columns), NAN); wider.valid.assign(std::size_t(wider.rows * wider.columns), 0);
            for (int64_t r = 0; r < joined.rows; ++r) {
                std::copy_n(joined.xyz.begin() + std::ptrdiff_t(3 * r * joined.columns), 3 * joined.columns, wider.xyz.begin() + std::ptrdiff_t(3 * r * wider.columns));
                std::copy_n(joined.valid.begin() + std::ptrdiff_t(r * joined.columns), joined.columns, wider.valid.begin() + std::ptrdiff_t(r * wider.columns));
            }
            joined = std::move(wider);
        }
        auto flat = vc::geometry::evenWindingSurface(joined, step, workers);
        flat.valid = joined.valid;
        report["flattened"] = {{"edges_p1_median_p99_max", edgeStats(flat)}, {"seconds", std::chrono::duration<double>(Clock::now() - began).count()}};
        writeSurface(out / "flattened", flat, step);
        tell("flattened: edges p1/median/p99/max " + report["flattened"]["edges_p1_median_p99_max"].dump() + ", " + report["flattened"]["seconds"].dump() + " s");
        joined = std::move(flat);
    }
    if (cfg.contains("render")) { report["render"] = render(joined, step, cfg.at("render"), out / (flatten ? "flattened.jpg" : "stitched.jpg")); tell("rendered " + report["render"].dump()); }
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
