#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vc_tomography::notebook {

// Paths are relative to the notebook root, with '/' separators. Discovery reads
// directory metadata only. It never decodes a TIFF, opens a volume or runs code.
struct Experiment {
    std::string directory;
    std::string page;  // .ipynb or .md, empty for an image-only experiment
    std::int64_t modified_ns = 0;  // page timestamp, or latest image for an image-only entry
    std::vector<std::string> images;
    std::vector<std::string> previews;
    std::vector<std::string> notes;
    std::vector<std::string> results;  // CSV/JSON tables under results/
    std::string family;  // experiments/<family>/<experiment>, empty for a flat or standalone study
};

struct Catalog {
    std::string page;  // optional top-level notebook
    std::vector<std::string> notes;
    std::vector<Experiment> experiments;
};

// experiments/<experiment>, experiments/<family>/<experiment>, or one experiment at root.
// Discovery stops at a published experiment and never descends into private inputs.
// Hidden entries and symlinks are skipped. Names are returned in lexical order.
Catalog discover(const std::string& root);

// One quantitative 2D slice per TIFF, with a lossless predictor. PNG is
// reserved for uint8 displays (gray, gray-alpha, RGB or RGBA). No implicit
// change of precision or display window. dtype is a NumPy typestr.
// When pyramid is true, appends 2x box-averaged FILETYPE_REDUCEDIMAGE overview
// IFDs (lossless, tiled) down to <= 2048 px so cold overview & zoom loads avoid
// decoding the full-resolution plane. Optional linear physical mapping (scale,
// offset) is recorded in TIFFTAG_IMAGEDESCRIPTION without modifying samples.
void write_image(const std::string& path, const void* data, const std::string& dtype,
                 std::int64_t rows, std::int64_t cols, int channels = 1,
                 std::optional<double> pixel_um = std::nullopt,
                 bool pyramid = false,
                 std::optional<double> scale = std::nullopt,
                 std::optional<double> offset = std::nullopt);

struct Raster {
    std::vector<std::uint8_t> bytes;
    std::string dtype;
    std::int64_t width = 0;
    std::int64_t height = 0;
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    int step = 1;
    std::optional<double> scale;
    std::optional<double> offset;
    bool used_pyramid = false;
};

// Reads a TIFF overview (step == 0) or 512x512 tile (step in {1,2,4,8,16} at
// full-resolution origin x,y) directly from built-in FILETYPE_REDUCEDIMAGE
// pyramid IFDs when present. If the file has no pyramid IFDs, sets
// used_pyramid = false (and still returns metadata/scale/offset) so callers can
// use their standard full-resolution reader.
Raster read_pyramid_raster(const std::string& path, int step = 0, std::int64_t x = 0, std::int64_t y = 0);

// Header-only check of a published output. Throws on an unsupported format,
// compression, predictor, or shape. Source data are outside this policy.
void check_image(const std::string& path);

}  // namespace vc_tomography::notebook
