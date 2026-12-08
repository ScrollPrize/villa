// vc_tomography_reconstruct: slices of an acquisition (a helical pair, a scan with the rotation axis in its field and
// several moved sideways beside it, a grid of circular scans, or a mosaic's tiles) from the raw projection folders,
// or from a projection store of them (vc_tomography::Reconstruction, vc_tomography/reconstruction.hpp).
//
// Two modes:
//
// * fractions (independent single slices, TIFF; PNG previews opt in with --previews):
//     vc_tomography_reconstruct PROJ -n 8 --tag baseline
//     vc_tomography_reconstruct PROJ --fractions 0.4 0.5 --set "filters=paganin(delta_beta=500)+unsharp(sigma=1.2,coeff=4)" --tag db500
//
// * range (contiguous slices, reconstructed in chunks of --chunk slices; OME-Zarr by default):
//     vc_tomography_reconstruct PROJ --z Z0 Z1 --roi X0 X1 Y0 Y1 --uint8 --tag block
//     vc_tomography_reconstruct PROJ --heights H0 H1 --format tiff --tag block_tif
//
//   --z uses volume slice indices (z = view height - first doable height, z = 0 at the top); --heights uses vc_tomography
//   view heights; both are [start, end). --roi X0 X1 Y0 Y1 crops each slice ([start, end)). Output: volume.zarr
//   (float32 OME-Zarr, raw chunks), volume_uint8.zarr with --uint8 (window --u8_window, lossless vc-delta3d chunks,
//   0 outside the reconstruction disk); empty chunks are not written; or float32/ (and uint8/) TIFF stacks with
//   --format tiff; manifest.json. --uint8_only writes the uint8 version alone.
//   --part_of_z A B: the run is one part of a volume of slices [A, B) that several runs write (on machines of their
//   own, say): its stores are laid out as that volume's, hold its own slices (--z, on z-chunks: multiples of the
//   zarr chunk from A) and the coarser levels' chunks wholly inside them, and a record of the part. Copied over each
//   other, the parts' stores make one; vc_tomography_assemble then completes it (the levels' chunks across parts, the
//   group's attributes). The parts must share calibration, options and window (assemble checks).
//   Store layout: --zarr_version 3 writes Zarr v3 with OME-NGFF 0.5 attributes (default 2: v2, NGFF 0.4);
//   --zarr_shards S0 S1 ... shards level l in cubes of S_l voxels (levels past the list: the last one), chunks are then
//   kept at --zarr_chunks on every level, and parts start on level 0's shards; --zarr_name NAME names the multiscale
//   image; --ngff_translation pooling leaves the origin out of the translations (only the pooling offset; default
//   origin); --metadata_json writes metadata.json last, the reconstruction's record (by assemble for parts).
//   The vesuvius-atlas compressed layout: --uint8_only --u8_compression vc-delta3d --u8_delta3d_preset fast (the
//   defaults; vc-delta3d is always lossless, quant 1) --zarr_version 3 --zarr_chunks 64 64 64 --levels 8
//   --zarr_shards 1024 1024 512 256 128 64 1024 1024 --zarr_name / --ngff_translation pooling --metadata_json, parts
//   on multiples of 2048 slices (so levels 1-5 have one writer per shard too).
//
// Units: attenuation in cm^-1 by default; --set mode=legacy_reference gives the reference workflow's units (half of
// it) and conventions. The default uint8 window is the reference one in the run's units.
// Calibration is computed once and cached (--cache_dir): the geometry calibration (geometry.json; --set
// geometry=PATH names one made before) and the intensity calibration (calibration_arrays.bin, calibration.json).
// PROJECTIONS may be a remote location (a public S3 prefix: s3://bucket/prefix, its https address, or the address a
// bucket's browser page shows; vc_tomography/remote.hpp). Nothing is downloaded beforehand: frames are requested by
// byte ranges, and the frame files a range of slices comes back to chunk after chunk are held in --stream_dir
// (default OUT/stream) only while later chunks of the run still read them: as many as fit at once in 70 % of its free
// space (the rest for the output, other users of the disk and a kubelet's eviction threshold, 10 % of a node's disk
// by default), or --stream_max_gb GIB (those that save the most transfer first; the others are read by byte ranges).
// While a chunk waits for its frames, a line every --fetch_report SECONDS (default 30; 0: none) says what has been
// fetched.
// --scans NAME ...: the scans are taken from these folders below PROJECTIONS alone (each searched for the scans it
// holds), so that PROJECTIONS may hold more than this acquisition: a session's RAW_DATA, each scan in a folder of
// its own (--scans <base>_HA <base>_TA). Without it, all scans below PROJECTIONS make one acquisition.
// --projection_store STORE.zarr --reduce R: the frames, darks and flats are read from a projection store at its
// level R (1, 2, 3: a half, a quarter, an eighth of the detector), PROJECTIONS then holding the scans' master files
// alone; the slices are of those frames (pixels 2^R times the stored ones), and of each scan the frames the
// geometry calibration was made on are used.
// --bin B: the frames read in bins of B x B stored pixels, each the bin's mean (a detector's mean binning, done on
// reading; any B, the rows and columns beyond the last whole bin left out), the darks and flats binned the same way;
// the slices are of the binned frames (pixels B times the stored ones). Not with --reduce. A geometry calibration the
// run makes in its cache is measured on the binned frames too; one given (--set geometry=FILE) is used as it is.
// A mosaic (--set geometry=FILE names a joint geometry calibration of tiles: scans at several places on the rotation
// stage, each with its place): the whole mosaic is reconstructed as one slice by one filtered backprojection
// (vc_tomography::MosaicReconstruction, vc_tomography/mosaic.hpp). Slices are numbered in doable view heights
// (--fractions, -n, --z or --heights); ranges write OME-Zarr by default (with --uint8 / --uint8_only zeroed outside
// the tiles' discs so empty chunks are skipped) or TIFF with --format tiff; --roi crops; --keep_tiles keeps every
// tile's reconstructor between chunks (faster, more device memory); --set tile_taper=N, tile_levels=false,
// tile_rebin=..., angle_bin=B change the blend and angular binning.
// --config FILE: a JSON object of options (keys = option names without the dashes); the command line wins. Each run
// saves its config.json, which reruns it.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

#include "vc_tomography/kernels.hpp"
#include "vc_tomography/mosaic.hpp"
#include "vc_tomography/progress.hpp"
#include "vc_tomography/reconstruction.hpp"
#include "vc_tomography/reference.hpp"
#include "vc_tomography/remote.hpp"
#include "vc_tomography/zarr.hpp"
#include "io/command_line.hpp"
#include "io/images.hpp"
#include "io/json.hpp"
#include "io/source.hpp"

using namespace vc_tomography;
namespace fs = std::filesystem;

namespace {

using namespace vc_tomography::command_line;

// slices and previews as files (vc_reader's writers): TIFF uncompressed, as tifffile.imwrite writes them
void write_tiff(const std::string& path, const float* data, int ny, int nx) { io::write_tiff(path, data, "<f4", ny, nx); }
void write_tiff(const std::string& path, const std::uint8_t* data, int ny, int nx) { io::write_tiff(path, data, "|u1", ny, nx); }
using io::to_u8;
using io::write_png;

const Spec& option_spec() {
    static const Spec spec{{
                               {"config", 1, 's'},         {"n_slices", 1, 'i'},       {"range", 2, 'f'},           {"object_extent", 2, 'f'},
                               {"fractions", -1, 'f'},     {"z", 2, 'i'},              {"heights", 2, 'i'},         {"roi", 4, 'i'},
                               {"format", 1, 's'},         {"uint8", 0, 'b'},          {"uint8_only", 0, 'b'},      {"u8_window", 2, 'f'},
                               {"bbox", 4, 'i'},           {"reference_volume", 1, 's'}, {"reference_scale", 1, 'i'}, {"reference_cache", 1, 's'},
                               {"chunk", 1, 'i'},          {"zarr_chunks", 3, 'i'},    {"levels", 1, 'i'},          {"compression", 1, 's'},
                               {"u8_compression", 1, 's'}, {"u8_delta3d_preset", 1, 's'}, {"tag", 1, 's'},          {"out_root", 1, 's'},
                               {"previews", 0, 'b'},       {"no_preview", 0, 'b'},     {"overwrite", 0, 'b'},       {"set", -2, 's'},
                               {"device", 1, 's'},         {"cache_dir", 1, 's'},      {"projections", 1, 's'},
                               {"projection_store", 1, 's'}, {"reduce", 1, 'i'},          {"stream_dir", 1, 's'},          {"keep_tiles", 0, 'b'},
                               {"stream_max_gb", 1, 'f'},
                               {"bin", 1, 'i'},
                               {"fetch_report", 1, 'f'},   {"part_of_z", 2, 'i'},      {"scans", -1, 's'},
                               {"zarr_version", 1, 'i'},   {"zarr_shards", -1, 'i'},   {"zarr_name", 1, 's'},       {"ngff_translation", 1, 's'},
                               {"metadata_json", 0, 'b'},
                           },
                           {{"-n", "n_slices"}},
                           "projections",
                           false};
    return spec;
}

int usage() {
    std::fprintf(stderr,
                 "usage: vc_tomography_reconstruct [PROJECTIONS] [--config FILE] [-n N] [--range R0 R1] [--object_extent A B] [--fractions F ...]\n"
                 "                           [--z Z0 Z1 | --heights H0 H1] [--roi X0 X1 Y0 Y1] [--bbox X0 X1 Y0 Y1] [--format zarr|tiff]\n"
                 "                           [--uint8] [--uint8_only] [--u8_window LO HI] [--reference_volume ZARR] [--reference_scale LEVEL]\n"
                 "                           [--reference_cache DIR] [--chunk N] [--zarr_chunks CZ CY CX] [--levels N] [--compression none|zlib]\n"
                 "                           [--u8_compression vc-delta3d|none|zlib] [--u8_delta3d_preset fast|medium|slow|slower|delta]\n"
                 "                           [--tag TAG] [--out_root DIR] [--previews] [--overwrite] [--set KEY=VALUE ...] [--device cuda|cpu]\n"
                 "                           [--cache_dir DIR] [--projection_store STORE.zarr] [--reduce 0|1|2|3] [--bin B] [--keep_tiles]\n"
                 "                           [--stream_dir DIR] [--stream_max_gb GIB] [--fetch_report SECONDS] [--part_of_z A B]\n"
                 "                           [--scans NAME ...]\n"
                 "                           [--zarr_version 2|3] [--zarr_shards S0 S1 ...] [--zarr_name NAME] [--ngff_translation origin|pooling]\n"
                 "                           [--metadata_json]\n"
                 "(see the head of tools/vc_tomography_reconstruct.cpp and docs/reconstruction.md)\n");
    return 2;
}

std::string now_iso() { return command_line::now(command_line::kIso); }
std::string now_tag() { return command_line::now(command_line::kTag); }
double since(std::chrono::steady_clock::time_point t0) { return command_line::seconds_since(t0); }

// The store layout options every OME-Zarr output takes (--zarr_version, --zarr_shards, --zarr_name, --ngff_translation,
// --metadata_json); the NGFF version follows the Zarr version (0.4 with v2, 0.5 with v3).
void store_layout(const Args& a, OmeZarrOptions& o) {
    o.zarr_version = static_cast<int>(a.number("zarr_version"));
    if (o.zarr_version != 2 && o.zarr_version != 3) fail("--zarr_version is 2 or 3");
    o.ngff = o.zarr_version == 3 ? "0.5" : "0.4";
    if (a.get("zarr_shards")) {
        if (o.zarr_version != 3) fail("--zarr_shards needs --zarr_version 3");
        for (const int edge : a.ints("zarr_shards")) o.shards.push_back({edge, edge, edge});
    }
    if (a.get("zarr_name")) o.name = a.text("zarr_name");
    const std::string translation = a.text("ngff_translation");
    if (translation != "origin" && translation != "pooling") fail("--ngff_translation is origin or pooling");
    o.origin_in_translation = translation == "origin";
    o.metadata_json = a.flag("metadata_json");
}

std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}



// While a run on remote projections waits for frames its bar stands still. Every `seconds` in which no slice was
// finished and bytes arrived, this says above the bar what has been fetched: the frame files fetched whole of those
// the plan holds, the bytes received, their rate over that time, and what the stream directory holds.
class FetchReport {
  public:
    FetchReport(ProgressBar& bar, std::size_t planned_files, double seconds) : bar_(bar), planned_(planned_files) {
        if (seconds > 0) thread_ = std::thread([this, seconds] { run(seconds); });
    }
    ~FetchReport() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }
    FetchReport(const FetchReport&) = delete;
    FetchReport& operator=(const FetchReport&) = delete;

  private:
    void run(double seconds) {
        std::uint64_t slices = bar_.count(), bytes = remote_counts().bytes;
        auto t = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(m_);
        while (!cv_.wait_for(lock, std::chrono::duration<double>(seconds), [this] { return stop_; })) {
            const RemoteCounts c = remote_counts();
            const std::uint64_t done = bar_.count();
            const auto now = std::chrono::steady_clock::now();
            if (done == slices && c.bytes > bytes) {
                const double gib = 1 << 30, dt = std::chrono::duration<double>(now - t).count();
                char line[240];
                if (planned_)
                    std::snprintf(line, sizeof line, "fetching: %llu of %zu frame files whole, %.1f GiB received, %.0f MB/s, %.1f GiB held", static_cast<unsigned long long>(c.files),
                                  planned_, static_cast<double>(c.bytes) / gib, static_cast<double>(c.bytes - bytes) / 1e6 / dt, static_cast<double>(c.held_bytes) / gib);
                else
                    std::snprintf(line, sizeof line, "fetching: %.1f GiB received in %llu requests, %.0f MB/s", static_cast<double>(c.bytes) / gib,
                                  static_cast<unsigned long long>(c.requests), static_cast<double>(c.bytes - bytes) / 1e6 / dt);
                bar_.write(line);
            }
            slices = done, bytes = c.bytes, t = now;
        }
    }
    ProgressBar& bar_;
    std::size_t planned_;
    std::mutex m_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::thread thread_;
};

// the image's mean over blocks of f x f pixels, f = max(1, rows // size)
std::vector<float> downsample(const float* img, int ny, int nx, int size, int& oy, int& ox) {
    const int f = std::max(1, ny / size);
    oy = ny / f, ox = nx / f;
    std::vector<float> out(static_cast<std::size_t>(oy) * ox);
    for (int y = 0; y < oy; ++y)
        for (int x = 0; x < ox; ++x) {
            double s = 0;
            for (int a = 0; a < f; ++a)
                for (int b = 0; b < f; ++b) s += img[static_cast<std::size_t>(y * f + a) * nx + x * f + b];
            out[static_cast<std::size_t>(y) * ox + x] = static_cast<float>(s / (f * f));
        }
    return out;
}

struct Preview {
    std::vector<std::uint8_t> pixels;
    int ny = 0, nx = 0;
};

void contact_sheet(const std::string& path, const std::vector<Preview>& previews) {
    const int n = static_cast<int>(previews.size());
    const int cols = std::min(5, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n)))));
    const int rows = (n + cols - 1) / cols;
    int s = 0, w = 0;
    for (const auto& p : previews) s = std::max(s, p.ny), w = std::max(w, p.nx);
    std::vector<std::uint8_t> sheet(static_cast<std::size_t>(rows) * s * cols * w, 0);
    for (int k = 0; k < n; ++k) {
        const Preview& p = previews[static_cast<std::size_t>(k)];
        for (int y = 0; y < p.ny; ++y)
            std::copy(p.pixels.begin() + static_cast<std::ptrdiff_t>(y) * p.nx, p.pixels.begin() + static_cast<std::ptrdiff_t>(y + 1) * p.nx,
                      sheet.begin() + static_cast<std::ptrdiff_t>((k / cols) * s + y) * cols * w + (k % cols) * w);
    }
    write_png(path, sheet.data(), rows * s, cols * w);
}

Json reference_description(const ReferenceMask& ref) {
    const auto f = ref.factors();
    const auto l = ref.level_shape();
    return Json::dict()
        .set("location", Json::of(ref.location()))
        .set("scale", Json::whole_number(ref.scale()))
        .set("factors", Json::list().add(Json::whole_number(f[0])).add(Json::whole_number(f[1])).add(Json::whole_number(f[2])))
        .set("level_shape", Json::list().add(Json::whole_number(l[0])).add(Json::whole_number(l[1])).add(Json::whole_number(l[2])))
        .set("slice_ratio", Json::of(ref.slice_ratio()));
}

Json ints_json(const std::vector<int>& v) {
    Json j = Json::list();
    for (int x : v) j.add(Json::whole_number(x));
    return j;
}

struct Run {
    Args a;
    Reconstruction* r = nullptr;
    std::string out;
    Json manifest;
    std::array<double, 2> window{};
    std::unique_ptr<ReferenceMask> reference;
    std::optional<SliceRoi> roi, bbox;
    int N = 0, lo = 0, hi = 0;

    void save_manifest() const { write_text(out + "/manifest.json", manifest.text()); }
    Json& slices() {
        if (Json* s = manifest.find("slices")) return *s;
        fail("manifest without slices");
    }

    void fractions_mode() {
        std::vector<double> fractions = a.numbers("fractions");
        if (fractions.empty()) {
            const auto ext = a.numbers("object_extent"), range = a.numbers("range");
            const double A = ext[0], B = ext[1], f0 = A + (B - A) * range[0], f1 = A + (B - A) * range[1];
            const int n = static_cast<int>(a.number("n_slices"));
            if (n == 1) fractions = {0.5 * (f0 + f1)};
            else
                for (int i = 0; i < n; ++i) fractions.push_back(f0 + (f1 - f0) * i / (n - 1));
        }
        const bool previews = a.flag("previews");
        const bool uint8 = a.flag("uint8"), uint8_only = a.flag("uint8_only");
        if (previews) fs::create_directories(out + "/preview");
        std::vector<Preview> sheet;
        auto rec = r->reconstructor();
        const SliceRoi area = roi ? *roi : SliceRoi{0, N, 0, N};
        const int ny = area.y1 - area.y0, nx = area.x1 - area.x0;
        ProgressBar bar(fractions.size(), "slices", "slice");
        std::vector<float> img(static_cast<std::size_t>(ny) * nx);
        std::vector<std::uint8_t> u8(img.size());
        for (double f : fractions) {
            const SliceInfo si = r->slice_info(f);
            const auto t0 = std::chrono::steady_clock::now();
            const int z = si.view_height - lo;
            SliceOutput o;
            o.f32 = img.data();
            o.u8 = u8.data();
            o.u8_lo = window[0], o.u8_hi = window[1];
            o.u8_zero_outside = false;  // (single slices keep their values outside the reconstruction disk)
            if (reference) o.u8_mask = reference->read(z, z + 1, area);
            o.region = bbox;
            rec->reconstruct(si.view_height, si.view_height + 1, o, nullptr, &area, 0, 0, &bar);
            const double dt = since(t0);
            bar.set_postfix("write");
            char name[64];
            std::snprintf(name, sizeof name, "slice_f%.4f", f);
            Json entry = Json::dict()
                             .set("name", Json::of(std::string(name)))
                             .set("fraction", Json::of(f))
                             .set("view_height", Json::whole_number(si.view_height))
                             .set("z", Json::whole_number(z))
                             .set("nabu_index", Json::whole_number(si.nabu_index))
                             .set("height_mm", Json::of(si.height_mm))
                             .set("seconds", Json::of(std::round(dt * 100) / 100));
            std::string path;
            if (!uint8_only) {
                path = out + "/" + name + ".tiff";
                entry.set("tiff", Json::of(path));
                write_tiff(path, img.data(), ny, nx);
            }
            if (uint8) {
                const std::string p8 = out + "/" + name + "_uint8.tif";
                entry.set("tiff_uint8", Json::of(p8));
                write_tiff(p8, u8.data(), ny, nx);
                if (path.empty()) path = p8;
            }
            if (previews) {
                const std::string pp = out + "/preview/" + name + ".png";
                entry.set("preview", Json::of(pp));
                write_png(pp, u8.data(), ny, nx);
                Preview p;
                const auto small = downsample(img.data(), ny, nx, 512, p.ny, p.nx);
                p.pixels = to_u8(small.data(), p.ny, p.nx, window);
                sheet.push_back(std::move(p));
            }
            slices().add(entry);
            bar.write("f=" + fmt("%.4f", f) + " h=" + std::to_string(si.view_height) + " z=" + std::to_string(z) + " (" + fmt("%.2f", si.height_mm) + " mm) " +
                      fmt("%.1f", dt) + "s -> " + path);
            save_manifest();
        }
        bar.close();
        if (!sheet.empty()) contact_sheet(out + "/contact_sheet.png", sheet);
    }

    void range_mode() {
        int h0, h1;
        if (a.get("z")) {
            const auto z = a.ints("z");
            h0 = z[0] + lo, h1 = z[1] + lo;
        } else {
            const auto h = a.ints("heights");
            h0 = h[0], h1 = h[1];
        }
        if (!(lo <= h0 && h0 < h1 && h1 <= hi))
            fail("range outside the doable view heights [" + std::to_string(lo) + ", " + std::to_string(hi) + ") (z [0, " + std::to_string(hi - lo) + "))");
        const SliceRoi area = roi ? *roi : SliceRoi{0, N, 0, N};
        const int n = h1 - h0, ny = area.y1 - area.y0, nx = area.x1 - area.x0, z0 = h0 - lo;
        // one part of a volume of slices [vol0, vol1) (--part_of_z); else the volume is this run's slices
        int vol0 = z0, vol1 = z0 + n;
        const bool in_parts = a.get("part_of_z") != nullptr;
        if (in_parts) {
            const auto pz = a.ints("part_of_z");
            vol0 = pz[0], vol1 = pz[1];
            if (a.text("format") != "zarr") fail("--part_of_z writes Zarr stores (--format zarr)");
            if (!(0 <= vol0 && vol0 <= z0 && z0 + n <= vol1 && vol1 <= hi - lo))
                fail("--part_of_z " + std::to_string(vol0) + " " + std::to_string(vol1) + ": the volume must hold this run's slices [" + std::to_string(z0) + ", " +
                     std::to_string(z0 + n) + ") and lie in [0, " + std::to_string(hi - lo) + ")");
            manifest.put("part_of_z", ints_json({vol0, vol1}));
        }
        const int chunk = static_cast<int>(a.number("chunk"));
        const std::string format = a.text("format");
        const bool uint8 = a.flag("uint8"), uint8_only = a.flag("uint8_only");
        manifest.put("view_heights", ints_json({h0, h1}));
        manifest.put("z", ints_json({z0, z0 + n}));
        manifest.put("roi_xyxy", ints_json({area.x0, area.x1, area.y0, area.y1}));
        manifest.put("shape_zyx", ints_json({n, ny, nx}));
        manifest.put("chunk", Json::whole_number(chunk));
        manifest.put("format", Json::of(format));
        if (reference) manifest.put("reference_volume", reference_description(*reference));
        if (bbox) manifest.put("bbox_xyxy", ints_json({bbox->x0, bbox->x1, bbox->y0, bbox->y1}));
        Json vc_tomography_attrs = Json::dict();
        for (const char* k : {"created", "projections", "mode", "params", "provenance", "view_heights", "z", "roi_xyxy", "chunk"}) vc_tomography_attrs.set(k, *manifest.find(k));
        const Json provenance = Json::dict().set("vc_tomography", vc_tomography_attrs).set("vc_tomography_calibration", *manifest.find("calibration"));
        Json u8_attrs = provenance;
        u8_attrs.set("vc_tomography_uint8_window", Json::list().add(Json::of(window[0])).add(Json::of(window[1])));
        if (reference) u8_attrs.set("vc_tomography_reference_volume", reference_description(*reference));
        std::vector<std::pair<std::string, std::unique_ptr<OmeZarrWriter>>> writers;
        Json outputs = Json::dict();
        const double vox = r->main().pixel_size_m * 1e6;
        const std::string tag = a.text("tag");
        if (format == "zarr") {
            ZarrIndex chunks{128, 128, 128};  // 32-aligned for vc-delta3d presets
            if (a.get("zarr_chunks")) {
                const auto c = a.ints("zarr_chunks");
                chunks = {c[0], c[1], c[2]};
            }
            const auto options = [&](const char* dtype, const std::string& compression, const std::string& name, const Json& attrs) {
                OmeZarrOptions o;
                o.shape = {vol1 - vol0, ny, nx};
                o.dtype = dtype;
                o.chunks = chunks;
                o.voxel_size_um = vox;
                o.origin = {vol0, area.y0, area.x0};
                o.levels = static_cast<int>(a.number("levels"));
                o.compression = compression;
                o.name = in_parts ? std::string() : name;  // (a part's: the store's, alike in every part)
                if (in_parts) o.part = {z0 - vol0, z0 + n - vol0};
                o.attrs_json = attrs.text();
                o.overwrite = a.flag("overwrite");
                store_layout(a, o);
                return o;
            };
            if (!uint8_only)
                writers.emplace_back("float32", std::make_unique<OmeZarrWriter>(out + "/volume.zarr", options("<f4", a.text("compression"), tag + " float32", provenance)));
            if (uint8) {
                OmeZarrOptions o = options("|u1", a.text("u8_compression"), tag + " uint8", u8_attrs);
                o.delta3d_preset = a.text("u8_delta3d_preset");
                writers.emplace_back("uint8", std::make_unique<OmeZarrWriter>(out + "/volume_uint8.zarr", o));
            }
            for (const auto& [k, w] : writers) outputs.set(k, Json::of(w->path()));
        } else {
            if (!uint8_only) outputs.set("float32", Json::of(out + "/float32"));
            if (uint8) outputs.set("uint8", Json::of(out + "/uint8"));
            for (const auto& kv : outputs.object) fs::create_directories(kv.second.string);
        }
        manifest.put("outputs", outputs);
        save_manifest();
        const auto t_all = std::chrono::steady_clock::now();
        auto rec = r->reconstructor();
        std::vector<std::pair<int, int>> chunks;
        for (int c0 = h0; c0 < h1; c0 += chunk) chunks.emplace_back(c0, std::min(h1, c0 + chunk));
        std::size_t held_files = 0;
        if (is_remote(a.text("projections"))) {
            // what of the remote frames this run reads again in a later chunk is held on disk until then, as much as
            // the stream directory takes: 70 % of its free space, or --stream_max_gb. (Free space less 2 GiB filled a
            // node's disk past the kubelet's eviction threshold, with the slices still to be written beside it.)
            std::int64_t room = INT64_MAX;
            std::string where;
            if (a.get("stream_max_gb")) {
                room = static_cast<std::int64_t>(a.number("stream_max_gb") * static_cast<double>(std::int64_t{1} << 30));
                where = "--stream_max_gb";
            } else {
                std::error_code ec;
                fs::create_directories(stream_directory(), ec);
                const fs::space_info space = fs::space(stream_directory(), ec);
                if (!ec) {
                    room = static_cast<std::int64_t>(0.7 * static_cast<double>(space.available));
                    where = "70 % of the stream directory's free space";
                }
            }
            const SliceReconstructor::StreamPlan held = rec->plan(chunks, room);
            held_files = held.files;
            const auto gib = [](std::int64_t b) { return static_cast<double>(b) / (1 << 30); };
            char line[600];
            std::string fewer;
            if (held.files < held.wanted_files) {
                std::snprintf(line, sizeof line, " (%zu of the %zu worth holding, %.1f GiB, fit %s, %.1f GiB)", held.files, held.wanted_files,
                              gib(held.wanted_bytes), where.c_str(), gib(room));
                fewer = line;
            }
            if (held.files) {
                std::snprintf(line, sizeof line, "streaming: %zu frame files (%.1f GiB) are fetched whole and held while later chunks read them, at most %.1f GiB at once; "
                              "the rest is read by byte ranges", held.files, gib(held.bytes), gib(held.peak_bytes));
                say(line + fewer);
            } else {
                say("streaming: every frame is read by byte ranges; nothing is held on disk" + fewer);
            }
        }
        // the reference volume's mask of a chunk is read while the chunk before it reconstructs (two buffers in turn)
        const auto read_mask = [&](std::size_t i) {
            return std::async(std::launch::async, [&, i] { return reference->read(chunks[i].first - lo, chunks[i].second - lo, area, static_cast<int>(i % 2)); });
        };
        std::future<OutputMask> pending;
        if (reference) pending = read_mask(0);
        OmeZarrWriter* f32_to = nullptr;
        OmeZarrWriter* u8_to = nullptr;
        for (auto& [k, w] : writers) (k == "float32" ? f32_to : u8_to) = w.get();
        std::vector<float> vol;
        std::vector<std::uint8_t> vol8;
        Preview mid;
        const int h_mid = (h0 + h1) / 2;
        {
            ProgressBar bar(static_cast<std::uint64_t>(n), "reconstruct", "slice");
            const FetchReport fetching(bar, held_files, is_remote(a.text("projections")) ? a.number("fetch_report") : 0.0);
            for (std::size_t i = 0; i < chunks.size(); ++i) {
                const auto [c0, c1] = chunks[i];
                SliceOutput o;
                if (reference) {
                    o.u8_mask = pending.get();
                    if (i + 1 < chunks.size()) pending = read_mask(i + 1);
                }
                const std::size_t px = static_cast<std::size_t>(c1 - c0) * ny * nx;
                if (!uint8_only) {
                    if (f32_to) o.f32_sink = f32_to;
                    else vol.resize(px), o.f32 = vol.data();
                }
                if (uint8) {
                    if (u8_to) o.u8_sink = u8_to;
                    else vol8.resize(px), o.u8 = vol8.data();
                    o.u8_lo = window[0], o.u8_hi = window[1];
                    const Json* clip = Json::parse(r->parameters()).find("clip_outer_circle");
                    o.u8_zero_outside = clip && clip->is(Json::Bool) && clip->boolean;
                }
                o.sink_z = c0 - h0 + (z0 - vol0);
                o.region = bbox;
                const int next_lo = i + 1 < chunks.size() ? chunks[i + 1].first : 0, next_hi = i + 1 < chunks.size() ? chunks[i + 1].second : 0;
                rec->reconstruct(c0, c1, o, nullptr, &area, next_lo, next_hi, &bar);
                bar.set_postfix("write");
                if (format != "zarr") {
                    for (int k = 0; k < c1 - c0; ++k) {
                        char name[32];
                        const int zz = c0 + k - lo;
                        if (!uint8_only) {
                            std::snprintf(name, sizeof name, "/float32/z%05d.tiff", zz);
                            write_tiff(out + name, vol.data() + static_cast<std::size_t>(k) * ny * nx, ny, nx);
                        }
                        if (uint8) {
                            std::snprintf(name, sizeof name, "/uint8/z%05d.tif", zz);
                            write_tiff(out + name, vol8.data() + static_cast<std::size_t>(k) * ny * nx, ny, nx);
                        }
                    }
                    if (c0 <= h_mid && h_mid < c1 && a.flag("previews")) {
                        const std::size_t at = static_cast<std::size_t>(h_mid - c0) * ny * nx;
                        mid.ny = ny, mid.nx = nx;
                        mid.pixels = uint8_only ? std::vector<std::uint8_t>(vol8.begin() + static_cast<std::ptrdiff_t>(at), vol8.begin() + static_cast<std::ptrdiff_t>(at) + ny * nx)
                                                : to_u8(vol.data() + at, ny, nx, window);
                    }
                }
            }
        }
        Json written = Json::dict();
        for (auto& [kind, w] : writers) {
            std::unique_ptr<ProgressBar> level_bar;  // one bar per pyramid level
            const std::string k = kind;
            w->close([&](int l, std::int64_t slabs) -> std::function<void()> {
                level_bar = std::make_unique<ProgressBar>(static_cast<std::uint64_t>(slabs), k + " level " + std::to_string(l), "slab");
                ProgressBar* b = level_bar.get();
                return [b] { b->update(); };
            });
            level_bar.reset();
            written.set(kind, Json::dict().set("written", Json::whole_number(w->n_written())).set("skipped_empty", Json::whole_number(w->n_skipped())));
        }
        if (!writers.empty()) manifest.put("chunks_written", written);
        if (!writers.empty() && a.flag("previews")) {  // the middle slice, as stored
            const int k = h_mid - h0 + (z0 - vol0);
            mid.ny = ny, mid.nx = nx;
            OmeZarrWriter* w = u8_to ? u8_to : f32_to;
            if (u8_to) {
                mid.pixels.resize(static_cast<std::size_t>(ny) * nx);
                w->read(0, k, k + 1, mid.pixels.data());
            } else {
                std::vector<float> s(static_cast<std::size_t>(ny) * nx);
                w->read(0, k, k + 1, s.data());
                mid.pixels = to_u8(s.data(), ny, nx, window);
            }
        }
        if (!mid.pixels.empty()) write_png(out + "/preview_mid.png", mid.pixels.data(), mid.ny, mid.nx);
        manifest.put("seconds", Json::of(std::round(since(t_all) * 10) / 10));
        if (is_remote(a.text("projections"))) {
            const RemoteCounts c = remote_counts();
            manifest.put("remote", Json::dict()
                                       .set("requests", Json::of(static_cast<double>(c.requests)))
                                       .set("bytes", Json::of(static_cast<double>(c.bytes)))
                                       .set("files_held", Json::of(static_cast<double>(c.files)))
                                       .set("bytes_of_files_held", Json::of(static_cast<double>(c.file_bytes)))
                                       .set("most_bytes_held_at_once", Json::of(static_cast<double>(c.held_peak))));
        }
        save_manifest();
    }
};

// The geometry calibration a run names (--set geometry=FILE), if it is of a mosaic's tiles (a scan of it sits elsewhere
// on the rotation stage than the anchor): its text; else nothing.
std::optional<std::string> mosaic_geometry(const std::vector<std::string>& sets) {
    std::string path;
    for (const std::string& s : sets)
        if (s.rfind("geometry=", 0) == 0) path = s.substr(9);
    if (path.empty() || !fs::exists(path)) return std::nullopt;
    std::ifstream f(path);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const Json cal = Json::parse(text);
    const Json* layout = cal.find("layout");
    const Json* scans = layout ? layout->find("scans") : nullptr;
    if (!scans || !scans->is(Json::Array)) return std::nullopt;
    for (const Json& sc : scans->array)
        if (const Json* moved = sc.find("moved_on_stage"); moved && moved->is(Json::Bool) && moved->boolean) return text;
    return std::nullopt;
}

// Zero uint8 pixels outside the union of a mosaic's tile discs so empty Zarr chunks are skipped.
void mask_mosaic_discs_u8(std::uint8_t* out, int ny, int nx, const SliceRoi& R, int half, int cols, const std::vector<MosaicTile>& tiles) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < ny; ++r) {
        std::vector<std::pair<int, int>> spans;
        const double Y = R.y0 + r - half;
        for (const MosaicTile& t : tiles) {
            const double radius = std::max(t.rot_center, static_cast<double>(cols - 1) - t.rot_center);
            const double dy = Y - t.ay;
            if (std::fabs(dy) > radius) continue;
            const double w = std::sqrt(radius * radius - dy * dy);
            spans.emplace_back(static_cast<int>(std::ceil(half + t.ax - w)) - R.x0, static_cast<int>(std::floor(half + t.ax + w)) + 1 - R.x0);
        }
        std::sort(spans.begin(), spans.end());
        std::uint8_t* row = out + static_cast<std::size_t>(r) * nx;
        int x = 0;
        for (const auto& [a, b] : spans) {
            if (a > x) std::fill(row + x, row + std::min(a, nx), std::uint8_t{0});
            x = std::max(x, std::min(b, nx));
            if (x >= nx) break;
        }
        if (x < nx) std::fill(row + std::max(x, 0), row + nx, std::uint8_t{0});
    }
}

// A mosaic: whole-canvas slices as OME-Zarr (default in range mode) or TIFF.
int run_mosaic(const Args& a, const std::vector<std::string>& sets, const std::string& geometry, const std::string& outdir, Device dev, const std::string& cache, bool range_mode,
               bool /*format_given*/) {
    const auto t0 = std::chrono::steady_clock::now();
    if (a.get("reference_volume") || a.get("bbox")) fail("a mosaic takes no --reference_volume or --bbox");
    // (its tiles are the geometry's scans, and its store is written whole by one run: not yet in parts)
    if (a.get("part_of_z") || a.get("scans")) fail("a mosaic takes no --part_of_z or --scans");
    const std::string format = a.text("format");
    // the settings: the geometry is given here; tile_taper and tile_levels are the blend's, the rest every tile's pipeline's
    MosaicOptions o;
    std::vector<std::string> rest;
    for (const std::string& s : sets) {
        if (s.rfind("geometry=", 0) == 0) continue;
        if (s.rfind("tile_taper=", 0) == 0) o.taper = std::stoi(s.substr(11));
        else if (s.rfind("tile_levels=", 0) == 0) o.levels = s.substr(12) != "false" && s.substr(12) != "0";
        else if (s.rfind("tile_rebin=", 0) == 0) {
            const auto value = s.substr(11);
            if (value == "linear" || value == "lanczos3" || value == "measured" || value == "exposure") {
                o.rebin_angles = true;
                o.rebin_kernel = value;
                continue;
            }
            o.rebin_kernel = "two_pass";
            if (value != "true" && value != "false" && value != "1" && value != "0") fail("tile_rebin expects true, false, linear, lanczos3, measured or exposure");
            o.rebin_angles = value == "true" || value == "1";
        } else rest.push_back(s);
    }
    o.device = dev;
    o.params = parse_settings(rest);
    o.cache_dir = cache;
    o.keep_tiles = a.flag("keep_tiles");
    o.log = say;
    if (a.get("projection_store")) o.projection_store = fs::absolute(a.text("projection_store")).lexically_normal().string();
    if (a.get("reduce")) o.reduce = static_cast<int>(a.number("reduce"));
    if (a.get("bin")) o.bin = static_cast<int>(a.number("bin"));
    MosaicReconstruction r(a.text("projections"), geometry, o);
    const auto [lo, hi] = r.doable();
    const int N = r.size();
    const Json mosaic_info = Json::parse(r.info_json());
    const int half = static_cast<int>(mosaic_info.find("half")->number);
    const int cols = static_cast<int>(mosaic_info.find("columns")->number);
    say("setup " + fmt("%.1f", since(t0)) + "s: a mosaic of " + std::to_string(r.tiles().size()) + " tiles, slices [" + std::to_string(lo) + ", " + std::to_string(hi) + "), canvas " +
        std::to_string(N) + " x " + std::to_string(N) + " px of " + fmt("%.3f", r.pixel_size_m() * 1e6) + " um, max_chunk=" + std::to_string(r.max_chunk()));
    SliceRoi area{0, N, 0, N};
    if (a.get("roi")) {
        const auto v = a.ints("roi");
        if (!(0 <= v[0] && v[0] < v[1] && v[1] <= N && 0 <= v[2] && v[2] < v[3] && v[3] <= N)) fail("--roi must lie within [0, " + std::to_string(N) + "]");
        area = SliceRoi{v[0], v[1], v[2], v[3]};
    }
    const int ny = area.y1 - area.y0, nx = area.x1 - area.x0;
    const bool uint8 = a.flag("uint8"), uint8_only = a.flag("uint8_only");
    const std::array<double, 2> window = a.get("u8_window") ? std::array<double, 2>{a.numbers("u8_window")[0], a.numbers("u8_window")[1]} : display_window("corrected");
    Json manifest = Json::dict()
                        .set("created", Json::of(now_iso()))
                        .set("projections", Json::of(a.text("projections")))
                        .set("device", Json::of(a.text("device")))
                        .set("method", Json::of(std::string("whole-canvas filtered backprojection of a mosaic (vc_tomography/mosaic.hpp)")))
                        .set("mosaic", mosaic_info)
                        .set("roi_xyxy", ints_json({area.x0, area.x1, area.y0, area.y1}))
                        .set("uint8_window", Json::list().add(Json::of(window[0])).add(Json::of(window[1])))
                        .set("vc_tomography", Json::of(build_revision()))
                        .set("slices", Json::list());
    const int chunk = range_mode ? std::max(1, std::min(static_cast<int>(a.number("chunk")), r.max_chunk())) : 1;

    if (range_mode && format == "zarr") {
        const auto z = a.get("z") ? a.ints("z") : a.ints("heights");
        if (!(lo <= z[0] && z[0] < z[1] && z[1] <= hi)) fail("range outside the slices [" + std::to_string(lo) + ", " + std::to_string(hi) + ")");
        const int h0 = z[0], h1 = z[1], n_total = h1 - h0;
        manifest.put("view_heights", ints_json({h0, h1}));
        manifest.put("shape_zyx", ints_json({n_total, ny, nx}));
        manifest.put("chunk", Json::whole_number(chunk));
        manifest.put("format", Json::of(format));
        Json vc_tomography_attrs = Json::dict();
        for (const char* k : {"created", "projections", "method", "mosaic", "view_heights", "roi_xyxy", "chunk"}) vc_tomography_attrs.set(k, *manifest.find(k));
        const Json provenance = Json::dict().set("vc_tomography", vc_tomography_attrs);
        Json u8_attrs = provenance;
        u8_attrs.set("vc_tomography_uint8_window", Json::list().add(Json::of(window[0])).add(Json::of(window[1])));
        ZarrIndex zchunks{128, 128, 128};
        if (a.get("zarr_chunks")) {
            const auto c = a.ints("zarr_chunks");
            zchunks = {c[0], c[1], c[2]};
        }
        const double vox = r.pixel_size_m() * 1e6;
        const std::string tag = a.text("tag");
        const auto zopts = [&](const char* dtype, const std::string& compression, const std::string& name, const Json& attrs) {
            OmeZarrOptions zo;
            zo.shape = {n_total, ny, nx};
            zo.dtype = dtype;
            zo.chunks = zchunks;
            zo.voxel_size_um = vox;
            zo.origin = {h0, area.y0, area.x0};
            zo.levels = static_cast<int>(a.number("levels"));
            zo.compression = compression;
            zo.name = name;
            zo.attrs_json = attrs.text();
            zo.overwrite = a.flag("overwrite");
            store_layout(a, zo);
            return zo;
        };
        std::vector<std::pair<std::string, std::unique_ptr<OmeZarrWriter>>> writers;
        Json outputs = Json::dict();
        if (!uint8_only)
            writers.emplace_back("float32", std::make_unique<OmeZarrWriter>(outdir + "/volume.zarr", zopts("<f4", a.text("compression"), tag + " float32", provenance)));
        if (uint8) {
            OmeZarrOptions zo = zopts("|u1", a.text("u8_compression"), tag + " uint8", u8_attrs);
            zo.delta3d_preset = a.text("u8_delta3d_preset");
            writers.emplace_back("uint8", std::make_unique<OmeZarrWriter>(outdir + "/volume_uint8.zarr", zo));
        }
        for (const auto& [k, w] : writers) outputs.set(k, Json::of(w->path()));
        manifest.put("outputs", outputs);
        write_text(outdir + "/manifest.json", manifest.text());
        OmeZarrWriter* f32_to = nullptr;
        OmeZarrWriter* u8_to = nullptr;
        for (auto& [k, w] : writers) (k == "float32" ? f32_to : u8_to) = w.get();
        const auto t_all = std::chrono::steady_clock::now();
        std::vector<float> img;
        std::vector<std::uint8_t> u8;
        {
            ProgressBar bar(static_cast<std::uint64_t>(n_total), "reconstruct", "slice");
            const FetchReport fetching(bar, 0, is_remote(a.text("projections")) ? a.number("fetch_report") : 0.0);
            for (int c0 = h0; c0 < h1; c0 += chunk) {
                const int c1 = std::min(h1, c0 + chunk), nc = c1 - c0;
                const std::size_t plane = static_cast<std::size_t>(ny) * nx;
                img.resize(static_cast<std::size_t>(nc) * plane);
                const auto tc = std::chrono::steady_clock::now();
                r.reconstruct(c0, c1, img.data(), &area);
                const double dt = since(tc) / nc;
                bar.set_postfix("write");
                if (f32_to) f32_to->write(c0 - h0, nc, img.data());
                if (u8_to) {
                    u8.resize(img.size());
                    for (int y = 0; y < nc; ++y) {
                        std::vector<std::uint8_t> sl8 = to_u8(img.data() + static_cast<std::size_t>(y) * plane, ny, nx, window);
                        mask_mosaic_discs_u8(sl8.data(), ny, nx, area, half, cols, r.tiles());
                        std::memcpy(u8.data() + static_cast<std::size_t>(y) * plane, sl8.data(), plane);
                    }
                    u8_to->write(c0 - h0, nc, u8.data());
                }
                for (int y = 0; y < nc; ++y) {
                    Json levels = Json::list();
                    for (double v : r.levels()[static_cast<std::size_t>(y)]) levels.add(Json::of(v));
                    manifest.find("slices")->add(Json::dict()
                                                     .set("slice", Json::whole_number(c0 + y))
                                                     .set("seconds", Json::of(std::round(dt * 100) / 100))
                                                     .set("tile_levels", levels)
                                                     .set("angle_spread_bins", Json::of(r.angle_spread()[static_cast<std::size_t>(y)])));
                }
                bar.update(static_cast<std::uint64_t>(nc));
                bar.write("slices " + std::to_string(c0) + ".." + std::to_string(c1 - 1) + " " + fmt("%.1f", dt) + "s/slice");
                write_text(outdir + "/manifest.json", manifest.text());
            }
        }
        Json written = Json::dict();
        for (auto& [kind, w] : writers) {
            std::unique_ptr<ProgressBar> level_bar;
            const std::string k = kind;
            w->close([&](int l, std::int64_t slabs) -> std::function<void()> {
                level_bar = std::make_unique<ProgressBar>(static_cast<std::uint64_t>(slabs), k + " level " + std::to_string(l), "slab");
                ProgressBar* b = level_bar.get();
                return [b] { b->update(); };
            });
            level_bar.reset();
            written.set(kind, Json::dict().set("written", Json::whole_number(w->n_written())).set("skipped_empty", Json::whole_number(w->n_skipped())));
        }
        manifest.put("chunks_written", written);
        if (a.flag("previews")) {
            const int k = n_total / 2;
            OmeZarrWriter* w = u8_to ? u8_to : f32_to;
            if (u8_to) {
                std::vector<std::uint8_t> mid(static_cast<std::size_t>(ny) * nx);
                w->read(0, k, k + 1, mid.data());
                write_png(outdir + "/preview_mid.png", mid.data(), ny, nx);
            } else if (f32_to) {
                std::vector<float> mid(static_cast<std::size_t>(ny) * nx);
                w->read(0, k, k + 1, mid.data());
                const auto mid8 = to_u8(mid.data(), ny, nx, window);
                write_png(outdir + "/preview_mid.png", mid8.data(), ny, nx);
            }
        }
        manifest.put("seconds", Json::of(std::round(since(t_all) * 10) / 10));
        if (is_remote(a.text("projections"))) {
            const RemoteCounts c = remote_counts();
            manifest.put("remote", Json::dict()
                                       .set("requests", Json::of(static_cast<double>(c.requests)))
                                       .set("bytes", Json::of(static_cast<double>(c.bytes)))
                                       .set("files_held", Json::of(static_cast<double>(c.files)))
                                       .set("bytes_of_files_held", Json::of(static_cast<double>(c.file_bytes)))
                                       .set("most_bytes_held_at_once", Json::of(static_cast<double>(c.held_peak))));
        }
        write_text(outdir + "/manifest.json", manifest.text());
        say("done in " + fmt("%.0f", since(t0)) + "s -> " + outdir);
        return 0;
    }

    // TIFF mode (fractions or explicit --format tiff)
    std::vector<int> wanted;
    if (range_mode) {
        const auto z = a.get("z") ? a.ints("z") : a.ints("heights");
        if (!(lo <= z[0] && z[0] < z[1] && z[1] <= hi)) fail("range outside the slices [" + std::to_string(lo) + ", " + std::to_string(hi) + ")");
        for (int h = z[0]; h < z[1]; ++h) wanted.push_back(h);
    } else {
        std::vector<double> fractions = a.numbers("fractions");
        if (fractions.empty()) {
            const auto range = a.numbers("range");
            const int n = static_cast<int>(a.number("n_slices"));
            for (int i = 0; i < n; ++i) fractions.push_back(n == 1 ? 0.5 * (range[0] + range[1]) : range[0] + (range[1] - range[0]) * i / (n - 1));
        }
        for (double f : fractions) wanted.push_back(std::clamp(lo + static_cast<int>(std::lround(f * (hi - lo - 1))), lo, hi - 1));
    }
    std::vector<float> img;
    for (std::size_t i = 0; i < wanted.size();) {
        std::size_t j = i + 1;
        while (j < wanted.size() && static_cast<int>(j - i) < chunk && wanted[j] == wanted[j - 1] + 1) ++j;
        const int h0 = wanted[i], n = static_cast<int>(j - i);
        img.resize(static_cast<std::size_t>(n) * ny * nx);
        const auto t = std::chrono::steady_clock::now();
        r.reconstruct(h0, h0 + n, img.data(), &area);
        const double dt = since(t) / n;
        for (int y = 0; y < n; ++y) {
            char name[64];
            std::snprintf(name, sizeof name, "slice_%05d", h0 + y);
            const float* one = img.data() + static_cast<std::size_t>(y) * ny * nx;
            Json levels = Json::list();
            for (double v : r.levels()[static_cast<std::size_t>(y)]) levels.add(Json::of(v));
            Json entry = Json::dict()
                             .set("name", Json::of(std::string(name)))
                             .set("slice", Json::whole_number(h0 + y))
                             .set("seconds", Json::of(std::round(dt * 100) / 100))
                             .set("tile_levels", levels)
                             .set("angle_spread_bins", Json::of(r.angle_spread()[static_cast<std::size_t>(y)]));
            std::string path;
            if (!uint8_only) {
                path = outdir + "/" + name + ".tiff";
                entry.set("tiff", Json::of(path));
                write_tiff(path, one, ny, nx);
            }
            if (uint8) {
                const std::string p8 = outdir + "/" + name + "_uint8.tif";
                entry.set("tiff_uint8", Json::of(p8));
                write_tiff(p8, to_u8(one, ny, nx, window).data(), ny, nx);
                if (path.empty()) path = p8;
            }
            manifest.find("slices")->add(entry);
            say("slice " + std::to_string(h0 + y) + " " + fmt("%.1f", dt) + "s -> " + path);
        }
        write_text(outdir + "/manifest.json", manifest.text());
        i = j;
    }
    say("done in " + fmt("%.0f", since(t0)) + "s -> " + outdir);
    return 0;
}

int run(int argc, char** argv) {
    Json given = parse(argc, argv, option_spec());
    if (const Json* np = given.find("no_preview"))  // (--no_preview: the default)
        if (np->boolean) given.put("previews", Json::of_bool(false));
    // the defaults, then the config file, then the command line
    Json all = in_effect(Json::dict()
                             .set("n_slices", Json::whole_number(5))
                             .set("range", Json::list().add(Json::of(1.0 / 6)).add(Json::of(5.0 / 6)))
                             .set("object_extent", Json::list().add(Json::of(0.0)).add(Json::of(1.0)))
                             .set("reference_scale", Json::whole_number(0))
                             .set("fetch_report", Json::of(30.0))
                             .set("chunk", Json::whole_number(32))
                             .set("levels", Json::whole_number(1))
                             .set("zarr_version", Json::whole_number(2))
                             .set("ngff_translation", Json::of("origin"))
                             .set("compression", Json::of("none"))
                             .set("u8_compression", Json::of("vc-delta3d"))
                             .set("u8_delta3d_preset", Json::of("fast"))
                             .set("out_root", Json::of(fs::absolute("vc_tomography_slices").string()))
                             .set("set", Json::list())
                             .set("device", Json::of("cuda")),
                         given, option_spec(), [](const std::string& k, const Json& v, Json& clean) {
                             if (k != "no_preview") return false;
                             clean.put("previews", Json::of_bool(!(v.is(Json::Bool) && v.boolean)));
                             return true;
                         });
    const auto merge = [&](const Json& from) {
        for (const auto& [k, v] : from.object) all.put(k, v);
    };
    Args a{all};
    if (a.text("projections").empty()) fail("projections folder missing (positional argument or 'projections' in --config)");

    const bool range_mode = a.get("z") || a.get("heights");
    if (a.get("z") && a.get("heights")) fail("use either --z or --heights");
    if (range_mode && a.get("fractions")) fail("--fractions cannot be combined with --z/--heights");
    if (!a.get("format")) merge(Json::dict().set("format", Json::of(range_mode ? "zarr" : "tiff")));
    a.all = all;
    const std::string format = a.text("format");
    if (format != "zarr" && format != "tiff") fail("--format is zarr or tiff");
    if (!range_mode && format == "zarr") fail("OME-Zarr output needs a contiguous range (--z or --heights)");
    if (a.number("chunk") < 1) fail("--chunk must be >= 1");
    if (a.flag("uint8_only")) merge(Json::dict().set("uint8", Json::of_bool(true)));
    a.all = all;
    if (a.get("reference_volume") && !a.flag("uint8")) fail("--reference_volume masks the uint8 output: add --uint8 or --uint8_only");
    const std::string device = a.text("device");
    const Device dev = parse_device(device);

    if (!a.get("tag")) merge(Json::dict().set("tag", Json::of(now_tag())));
    merge(Json::dict()
              .set("projections", Json::of(io::source::absolute(a.text("projections"))))  // (a folder, or a remote location)
              .set("out_root", Json::of(fs::absolute(a.text("out_root")).lexically_normal().string())));
    a.all = all;
    const std::string outdir = a.text("out_root") + "/" + a.text("tag");
    if (fs::exists(outdir) && !a.flag("overwrite")) fail(outdir + " exists (use another --tag or --overwrite)");
    fs::create_directories(outdir);
    write_text(outdir + "/config.json", all.text());  // rerun with: vc_tomography_reconstruct --config config.json
    // Remote projections (vc_tomography/remote.hpp): the frame files a range of slices comes back to are held in the
    // stream directory while later chunks of this run still read them, and deleted as soon as none does.
    struct OwnStreamDirectory {  // the default one is this run's: removed when the run ends (its files are gone by then)
        std::string path;
        ~OwnStreamDirectory() {
            std::error_code ec;
            if (!path.empty()) fs::remove(path, ec);
        }
    } own_stream;
    if (is_remote(a.text("projections"))) {
        if (!a.get("stream_dir")) own_stream.path = outdir + "/stream";
        set_stream_directory(a.get("stream_dir") ? fs::absolute(a.text("stream_dir")).lexically_normal().string() : own_stream.path);
        say("projections are read from " + a.text("projections") + "; frame files a run comes back to are held in " + stream_directory() + " while it does");
    }
    const std::string cache = a.get("cache_dir") ? a.text("cache_dir") : a.text("out_root") + "/_calibration";
    std::vector<std::string> sets;
    for (const Json& s : a.get("set")->array) sets.push_back(s.string);

    if (const std::optional<std::string> tiles = mosaic_geometry(sets)) return run_mosaic(a, sets, *tiles, outdir, dev, cache, range_mode, given.find("format") != nullptr);

    const auto t0 = std::chrono::steady_clock::now();
    Reconstruction::Options opt;
    opt.cache_dir = cache;
    opt.device = dev;
    opt.log = say;
    opt.progress = true;
    if (a.get("projection_store")) opt.projection_store = fs::absolute(a.text("projection_store")).lexically_normal().string();
    if (a.get("reduce")) opt.reduce = static_cast<int>(a.number("reduce"));
    if (a.get("bin")) opt.bin = static_cast<int>(a.number("bin"));
    if (const Json* scans = a.get("scans"))
        for (const Json& s : scans->array) opt.scans.push_back(s.string);
    Reconstruction r(a.text("projections"), parse_settings(sets), opt);
    Run run;
    run.a = a;
    run.r = &r;
    run.out = outdir;
    std::tie(run.lo, run.hi) = r.doable();
    run.N = r.reconstructor()->grid_size();
    run.window = a.get("u8_window") ? std::array<double, 2>{a.numbers("u8_window")[0], a.numbers("u8_window")[1]} : display_window(r.mode());
    const Json info = Json::parse(r.info());
    say("setup " + fmt("%.1f", since(t0)) + "s: doable view heights [" + std::to_string(run.lo) + ", " + std::to_string(run.hi) + ") (z 0.." +
        std::to_string(run.hi - run.lo - 1) + "), rotation axis " + fmt("%.3f", r.rot_center()) + ", grid " + std::to_string(run.N) + ", margin " +
        std::to_string(static_cast<int>(info.find("margin")->number)));
    if (a.get("reference_volume")) {
        try {
            run.reference = std::make_unique<ReferenceMask>(a.text("reference_volume"), static_cast<int>(a.number("reference_scale")),
                                                            std::array<std::int64_t, 3>{run.hi - run.lo, run.N, run.N}, a.text("reference_cache"));
        } catch (const std::exception& e) {
            fail(std::string("--reference_volume: ") + e.what());
        }
        const auto f = run.reference->factors();
        const auto l = run.reference->level_shape();
        say("reference volume " + a.text("reference_volume") + ": uint8 output masked where its level " + std::to_string(run.reference->scale()) + " (" +
            std::to_string(l[0]) + "x" + std::to_string(l[1]) + "x" + std::to_string(l[2]) + ", " + std::to_string(f[0]) + "x" + std::to_string(f[1]) + "x" +
            std::to_string(f[2]) + " voxels each) is 0");
        if (run.reference->slice_ratio() != 1)
            say("  the reference has " + fmt("%.5f", run.reference->slice_ratio()) + " slices per slice of this reconstruction (another helical pitch calibration): its "
                "slices are spread evenly over the " + std::to_string(run.hi - run.lo) + " of the reconstruction; the mask is placed to within a few slices");
    }
    const auto box = [&](const char* k, std::optional<SliceRoi>& dst) {
        if (!a.get(k)) return;
        const auto v = a.ints(k);
        if (!(0 <= v[0] && v[0] < v[1] && v[1] <= run.N && 0 <= v[2] && v[2] < v[3] && v[3] <= run.N))
            fail(std::string("--") + k + " must lie within [0, " + std::to_string(run.N) + "]");
        dst = SliceRoi{v[0], v[1], v[2], v[3]};
    };
    box("roi", run.roi);
    box("bbox", run.bbox);
    Json scan_names = Json::list();  // the acquisition's scans, the main scan first (with --scans: of those folders)
    for (const calibration::Scan& sc : r.scans()) scan_names.add(Json::of(sc.name));
    run.manifest = Json::dict()
                       .set("created", Json::of(now_iso()))
                       .set("projections", Json::of(a.text("projections")))
                       .set("scans", scan_names)
                       .set("device", Json::of(device))
                       .set("mode", Json::of(r.mode()))
                       .set("params", Json::parse(r.parameters()))
                       .set("provenance", Json::parse(r.provenance()))
                       .set("calibration", Json::parse(r.intensity().json()))
                       .set("uint8_window", Json::list().add(Json::of(run.window[0])).add(Json::of(run.window[1])))
                       // what can be reconstructed: view heights [lo, hi), slices (z) [0, hi - lo)
                       .set("doable_view_heights", Json::list().add(Json::whole_number(run.lo)).add(Json::whole_number(run.hi)))
                       .set("doable_z", Json::list().add(Json::whole_number(0)).add(Json::whole_number(run.hi - run.lo)))
                       .set("slices", Json::list());
    if (range_mode) run.range_mode();
    else run.fractions_mode();
    say("done in " + fmt("%.0f", since(t0)) + "s -> " + outdir);
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return command_line::tool_main("vc_tomography_reconstruct", [&] { return run(argc, argv); }, usage); }
