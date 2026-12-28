// vc_tomography_calibration: the calibration of an acquisition.
//
//   vc_tomography_calibration check-record <scan.h5> [<more scans.h5> ...] [--no-frames] [--checks LIST] [--out DIR]
//                                    [--inventory DIR] [--json FILE] [--threads N] [--frames N] [--rows N] [--blocks N]
//                                    [--position-target PX] [--radius PX] [--device cpu|cuda|auto]
//   vc_tomography_calibration geometry <scan.h5> [<more scans.h5> ...] --out FILE [--row-time-us US] [--rows-from-middle] [--order N | --radial-map] [--share-detector-with MASTER] [--patch N] [--reduce N | --bin B] [--projections STORE.zarr] [--cache_dir DIR]
//                                [--threads N] [--device cpu|cuda|auto]
//   vc_tomography_calibration intensity <scan> <scan> [<more scans> ...] --geometry FILE --out DIR [--no-progress]
//   vc_tomography_calibration reference <mosaic geometry.json> <reference geometry.json> --projections DIR --z H [H ...] --out FILE
//                                [--reference-projections DIR] [--scan NAME] [--rows N] [--slack PX] [--place AX AY] [--height UM] [--no-ratio]
//                                [--set KEY=VALUE ...] [--cache_dir DIR] [--stream_dir DIR] [--device cpu|cuda|auto]
//   vc_tomography_calibration selftest [--device cpu|cuda|auto]
//
// reference measures where a scan of the whole sample at a coarser pixel (its own geometry calibration, the second
// file) stands against a mosaic (the first): its place on the mosaic's canvas, its pixel over the mosaic's and its
// heights against the mosaic's, at each of the mosaic's slices H, from the tiles' rows and its own. They are those
// at which the relation between its values and the tiles' leaves the least residual over the rays both recorded. It
// writes the mosaic's calibration with their mean as "reference" to FILE, which the whole-canvas reconstruction
// then takes the reference from (`--set reference=<reference geometry.json>`). --projections: the folder of the scan
// folders (the reference's too, unless --reference-projections); --rows: heights of the reference tried either side
// of where the records put it (default 24, in its rows); --slack: how far its place may move from where it starts
// (default 200, in the mosaic's pixels); --place, --height: where the search starts (its axis on the canvas in the
// mosaic's pixels, its heights against the mosaic's in um) when the records do not say or are far off; --no-ratio:
// its pixel ratio is left as the records have it; --set: the mosaic's settings and the reconstruction's parameters,
// as vc_tomography_reconstruct takes them (the projection filters the slices will be made with). It is vc_tomography::MosaicReconstruction::measure_reference (vc_tomography/mosaic.hpp).
//
// intensity makes the intensity calibration of scans moved sideways (the scan with the rotation axis in its field
// first) in the frame its geometry calibration (FILE,
// made by `geometry`) merges the scans in: the darks and flats reduced, the weight maps, the detector's blur field
// and every scan's placement. It writes calibration_arrays.bin and calibration.json to DIR, which the
// reconstruction takes as its cache directory, and reuses what is there when it is of the same acquisition. The
// scans: master files or scan directories, in the order the geometry calibration has them. It is
// vc_tomography::calibration::calibrate_intensity (vc_tomography/calibration/intensity.hpp).
//
// geometry measures the detector's map and the places of the scans of one sample from their own frames (a scan
// alone, a pair moved sideways, the tiles of a mosaic; a scan with the rotation axis inside the detector's field
// first) and writes them as JSON, which the reconstruction reads for a pair (vc_tomography/geometry.hpp). A mosaic's
// tiles (the reference tile first) are placed against each other from their comparisons in projections, starting at
// the record's motors'; the file then holds every tile's place, which the whole-canvas reconstruction reads. --row-time-us:
// override the signed time per stored row (0 disables correction). By default use a refill or the helix's own
// full-turn or opposite views. --rows-from-middle: the camera's two halves are read at once, the row
// time counted from the middle row to both ends; a row time not given is then measured from the frames between
// scans at different heights where no refill gives it. A single helix defaults to the observable detector map.
// Pairs and mosaics default to a cubic detector map. --order 0 disables the map.
// --radial-map fits four independent radial terms on a mosaic. On other scans it ties them to one coefficient.
// --reduce N: measured on the frames at 1/2^N, from their JPEG 2000 codestreams or a store's level (--projections).
// --bin B: measured on the frames read in bins of B x B stored pixels, each the bin's mean (any frames: a detector's
// mean binning done on reading). Either way the file is written in stored pixels.
// --cache_dir DIR: the scans' reduced darks and flats are taken from DIR (darks_flats_<scan>.bin), reduced and kept
// there first if missing; a reconstruction given the same --cache_dir then reads no dark or flat frame again.
// --patch N: the plan's blocks are cut into patches of N x N (default 128), each registered once. It is
// vc_tomography::calibration::geometry_calibration::calibrate_geometry (vc_tomography/calibration/geometry_calibration.hpp).
//
// check-record checks what the acquisition record states, against itself and against the raw frames; it writes
// findings and changes nothing. --no-frames: the record against itself alone (the same as --checks record).
// One scan; or two scans that differ in the lateral stage of the rotation axis, the one with the axis inside the
// detector's field first; or the tiles of a mosaic (scans that differ in where the sample sits on the rotation
// stage), the reference tile first. The view checks cover the first two; a mosaic's comparisons are placed
// through the Python session. --radius: the lever arm of the angle targets where it is not the detector's width
// (default for tiles: from their layout). --inventory-step N: the inventory reads one frame in N (1: every frame;
// default: every frame, but one in 16 of a stretch that is stored compressed and has no recorded statistics to
// compare its frames with). LIST is a comma-separated
// subset of record,inventory,series,beam,views (default: all; beam needs the inventory). The inventory reads
// every frame; --out DIR keeps it (inventory_<scan>.bin) and --inventory DIR takes it from there instead.
// The blocks of the view checks are registered on the GPU when there is one (--device auto, the default).
// Everything of check-record is vc_tomography::calibration::run_record_checks (vc_tomography/calibration/record_checks.hpp).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "vc_tomography/mosaic.hpp"
#include "vc_tomography/remote.hpp"
#include "vc_tomography/reconstruction.hpp"
#include "vc_tomography/calibration/geometry_calibration.hpp"
#include "vc_tomography/calibration/intensity.hpp"
#include "vc_tomography/calibration/scan.hpp"
#include "vc_tomography/calibration/registration.hpp"
#include "vc_tomography/calibration/record_checks.hpp"
#include "io/command_line.hpp"
#include "io/paths.hpp"

using namespace vc_tomography;
using namespace vc_tomography::calibration;
using command_line::Args;
using command_line::say;

namespace {

int usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  vc_tomography_calibration check-record <scan.h5> [<more scans.h5> ...] [--no-frames] [--checks record,inventory,series,beam,views]\n"
                 "                                   [--out DIR] [--inventory DIR] [--json FILE] [--threads N] [--frames N] [--rows N] [--blocks N]\n"
                 "                                   [--columns N (0: full)] [--column-fraction F (0..1)]\n"
                 "                                   [--position-target PX (default 0.01)] [--radius PX] [--inventory-step N] [--device cpu|cuda|auto]\n"
                 "  vc_tomography_calibration geometry <scan.h5> [<more scans.h5> ...] --out FILE [--row-time-us US] [--rows-from-middle] [--order N | --radial-map] [--share-detector-with MASTER] [--patch N] [--reduce N | --bin B] [--projections STORE.zarr]\n"
                 "                               [--cache_dir DIR] [--preset default|fast | --fast] [--no-check-blocked] [--threads N] [--device cpu|cuda|auto]\n"
                 "      One helix defaults to the observable detector map. Pairs and mosaics default to a cubic polynomial (--order 3). --order 0 disables the map.\n"
                 "      --radial-map fits four independent radial terms for mosaics and one radial coefficient for other scans.\n"
                 "  vc_tomography_calibration intensity <scan> <scan> [<more scans> ...] --geometry FILE --out DIR [--no-progress]\n"
                 "  vc_tomography_calibration reference <mosaic geometry.json> <reference geometry.json> --projections DIR --z H [H ...] --out FILE\n"
                 "                               [--reference-projections DIR] [--scan NAME] [--rows N] [--slack PX] [--place AX AY] [--height UM] [--no-ratio]\n"
                 "                               [--set KEY=VALUE ...] [--cache_dir DIR] [--stream_dir DIR] [--device cpu|cuda|auto]\n"
                 "  vc_tomography_calibration selftest [--device cpu|cuda|auto]\n");
    return 2;
}

// vc_tomography_calibration geometry: the arguments after the command
int run_geometry_calibration(int argc, char** argv) {
    namespace gc = vc_tomography::calibration::geometry_calibration;
    const command_line::Spec spec{{{"out", 1, 's'}, {"row_time_us", 1, 'f'}, {"rows_from_middle", 0, 'b'}, {"order", 1, 'i'}, {"radial_map", 0, 'b'}, {"share_detector_with", 1, 's'},
                                   {"patch", 1, 'i'}, {"reduce", 1, 'i'}, {"bin", 1, 'i'}, {"projections", 1, 's'}, {"cache_dir", 1, 's'}, {"threads", 1, 'i'},
                                   {"preset", 1, 's'}, {"fast", 0, 'b'}, {"no_check_blocked", 0, 'b'}, {"device", 1, 's'}},
                                  {}, "scans", true};
    const Args a{command_line::parse(argc - 1, argv + 1, spec)};
    const std::vector<std::string> scans = a.texts("scans");
    const std::string out = a.text("out");
    if (scans.empty() || out.empty()) return usage();
    gc::Options opt;
    if (a.get("row_time_us")) opt.row_time = a.number("row_time_us") * 1e-6;
    opt.rows_from_middle = a.flag("rows_from_middle");
    if (a.get("order")) opt.order = static_cast<int>(a.number("order"));
    opt.radial_map = a.flag("radial_map");
    if (a.get("share_detector_with")) opt.share_detector_with = a.text("share_detector_with");
    if (a.get("patch")) opt.patch = static_cast<int>(a.number("patch"));
    if (a.get("reduce")) opt.reduce = static_cast<int>(a.number("reduce"));
    if (a.get("bin")) opt.bin = static_cast<int>(a.number("bin"));
    if (a.get("projections")) opt.projections = a.text("projections");
    if (a.get("cache_dir")) opt.cache_dir = a.text("cache_dir");
    if (a.get("threads")) opt.threads = static_cast<int>(a.number("threads"));
    if (a.get("preset")) {
        const std::string preset = a.text("preset");
        if (preset == "fast") opt.fast = true;
        else if (preset != "default" && !preset.empty())
            throw Error("geometry calibration: preset must be 'default' or 'fast', not '" + preset + "'");
    }
    if (a.flag("fast")) opt.fast = true;
    if (a.flag("no_check_blocked")) opt.check_blocked = false;
    opt.device = parse_device(a.get("device") ? a.text("device") : "auto", true);
    opt.log = say;
    const std::string cal = gc::calibrate_geometry(scans, opt);
    gc::save_text(cal, out);
    std::printf("written to %s\n", out.c_str());
    return 0;
}

// vc_tomography_calibration reference: the arguments after the command
int run_reference(int argc, char** argv) {
    const command_line::Spec spec{{{"projections", 1, 's'}, {"reference_projections", 1, 's'}, {"z", -1, 'i'}, {"out", 1, 's'}, {"scan", 1, 's'}, {"rows", 1, 'i'},
                                   {"slack", 1, 'f'}, {"place", 2, 'f'}, {"height", 1, 'f'}, {"no_ratio", 0, 'b'}, {"set", -2, 's'}, {"cache_dir", 1, 's'}, {"stream_dir", 1, 's'}, {"device", 1, 's'}},
                                  {}, "geometry", true};
    const Args a{command_line::parse(argc - 1, argv + 1, spec)};
    const std::vector<std::string> files = a.texts("geometry");
    if (files.size() != 2 || !a.get("projections") || !a.get("z") || !a.get("out")) return usage();
    std::vector<std::string> sets;
    if (a.get("set"))
        for (const Json& s : a.get("set")->array) sets.push_back(s.string);
    MosaicOptions o = mosaic_settings(sets);
    o.device = parse_device(a.get("device") ? a.text("device") : "auto", true);
    if (a.get("cache_dir")) o.cache_dir = a.text("cache_dir");
    o.log = say;
    o.reference.geometry = io::read_text(files[1]);
    o.reference.projections = a.get("reference_projections") ? a.text("reference_projections") : a.text("projections");
    if (a.get("scan")) o.reference.scan = a.text("scan");
    o.reference.slack = a.get("slack") ? a.number("slack") : 200.0;
    if (a.get("place")) {
        const std::vector<double> place = a.numbers("place");
        o.reference.ax = place[0], o.reference.ay = place[1];
    }
    if (a.get("height")) o.reference.height_um = a.number("height");
    if (a.get("stream_dir")) set_stream_directory(a.text("stream_dir"));
    ReferenceSearch search;
    if (a.get("rows")) search.rows = static_cast<int>(a.number("rows"));
    search.ratio = !a.flag("no_ratio");
    MosaicReconstruction mosaic(a.text("projections"), io::read_text(files[0]), o);
    std::vector<ReferenceMeasurement> measured;
    for (int h : a.ints("z")) {
        const ReferenceMeasurement m = mosaic.measure_reference(h, search);
        std::printf("slice %d: place (%.2f, %.2f) px, pixel ratio %.5f, height %+.1f um (its slice %.2f); residual %.5f, %.5f at the place it started from; %s\n", m.slice, m.ax, m.ay,
                    m.pixel_ratio, m.height_um, m.reference_slice, m.relation.residual, m.at_start.residual, m.converged ? "converged" : "NOT converged");
        measured.push_back(m);
    }
    for (const ReferenceMeasurement& m : measured)
        if (!m.converged) throw Error("the reference's place or height did not settle at slice " + std::to_string(m.slice) + "; nothing written");
    geometry_calibration::save_text(mosaic.calibration_with_reference(measured), a.text("out"));
    std::printf("written to %s\n", a.text("out").c_str());
    return 0;
}

std::string base_name(const std::string& p) { return io::basename(p); }

// vc_tomography_calibration intensity: the arguments after the command
int run_intensity_calibration(int argc, char** argv) {
    const command_line::Spec spec{{{"geometry", 1, 's'}, {"out", 1, 's'}, {"no_progress", 0, 'b'}}, {}, "scans", true};
    const Args a{command_line::parse(argc - 1, argv + 1, spec)};
    const std::vector<std::string> paths = a.texts("scans");
    const std::string geometry_path = a.text("geometry"), out = a.text("out");
    const bool progress = !a.flag("no_progress");
    if (paths.size() < 2 || geometry_path.empty() || out.empty()) return usage();
    const auto log = say;
    std::vector<Scan> scans;
    for (const std::string& path : paths) scans.push_back(open_scan(path));
    const geometry::Calibration geo = geometry::Calibration::load(geometry_path);
    const std::vector<std::string> made = geo.scans();
    bool same = made.size() == scans.size();
    for (std::size_t k = 0; same && k < scans.size(); ++k) same = base_name(made[k]) == base_name(scans[k].master);
    if (!same) throw Error("the geometry calibration " + geometry_path + " was made from other scans (or in another order)");
    std::vector<std::vector<double>> angles, heights;
    std::vector<const Scan*> all;
    for (const Scan& sc : scans) {
        angles.push_back(sc.unwrapped_angles_deg);
        heights.push_back(geo.heights_rows(sc.z_translation_m, sc.pixel_size_m));
        all.push_back(&sc);
    }
    const geometry::MergedLayout layout = geo.merged_layout(geo.scan_poses(angles, heights), heights);
    calibrate_intensity(all, layout, out, log, progress);
    std::printf("written to %s (calibration_arrays.bin, calibration.json)\n", out.c_str());
    return 0;
}

// vc_tomography_calibration check-record / selftest: the arguments after the command
int run_record_checks_command(const std::string& command, int argc, char** argv) {
    const command_line::Spec spec{{{"json", 1, 's'}, {"no_frames", 0, 'b'}, {"out", 1, 's'}, {"checks", 1, 's'}, {"inventory", 1, 's'},
                                   {"threads", 1, 'i'}, {"frames", 1, 'i'}, {"rows", 1, 'i'}, {"columns", 1, 'i'}, {"column_fraction", 1, 'f'},
                                   {"blocks", 1, 'i'}, {"position_target", 1, 'f'}, {"radius", 1, 'f'}, {"inventory_step", 1, 'i'}, {"device", 1, 's'}},
                                  {}, "scans", true};
    const Args a{command_line::parse(argc - 1, argv + 1, spec)};
    const auto whole = [&](const char* k, int& v) {
        if (a.get(k)) v = static_cast<int>(a.number(k));
    };
    RecordCheckOptions opt;
    opt.print = true;
    if (a.flag("no_frames")) opt.checks = "record";
    if (a.get("out")) opt.out_dir = a.text("out");
    if (a.get("checks")) opt.checks = a.text("checks");
    if (a.get("inventory")) opt.inventory_dir = a.text("inventory");
    whole("threads", opt.threads);
    whole("frames", opt.view.frames);
    whole("rows", opt.view.rows);
    whole("columns", opt.view.columns);
    whole("blocks", opt.view.blocks);
    whole("inventory_step", opt.inventory_step);
    if (a.get("column_fraction")) opt.view.column_fraction = a.number("column_fraction");
    if (a.get("position_target")) opt.view.eps = a.number("position_target");
    if (a.get("radius")) opt.radius_px = a.number("radius");
    opt.view.device = parse_device(a.get("device") ? a.text("device") : "auto", true);
    if (command == "selftest") return registration_selftest(true, opt.view.device) ? 0 : 1;
    const std::vector<std::string> scans = a.texts("scans");
    if (scans.empty()) return usage();
    const Report report = run_record_checks(scans, opt);
    if (a.get("json")) io::write_text(a.text("json"), report.json(), false);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    const std::string command = argv[1];
    return command_line::tool_main("vc_tomography_calibration", [&] {
        if (command == "geometry") return run_geometry_calibration(argc, argv);
        if (command == "intensity") return run_intensity_calibration(argc, argv);
        if (command == "reference") return run_reference(argc, argv);
        if (command == "check-record" || command == "selftest") return run_record_checks_command(command, argc, argv);
        if (command == "-h" || command == "--help") throw command_line::Exit{"help"};
        return usage();
    }, usage);
}
