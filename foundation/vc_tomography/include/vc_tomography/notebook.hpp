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
};

struct Catalog {
    std::string page;  // optional top-level notebook
    std::vector<std::string> notes;
    std::vector<Experiment> experiments;
};

// One directory per experiment in experiments/, or a single experiment at root.
// Hidden entries and symlinks are skipped. Names are returned in lexical order.
Catalog discover(const std::string& root);

// One quantitative 2D slice per TIFF, with a lossless predictor. PNG is
// reserved for uint8 displays (gray, gray-alpha, RGB or RGBA). No implicit
// change of precision or display window. dtype is a NumPy typestr.
void write_image(const std::string& path, const void* data, const std::string& dtype,
                 std::int64_t rows, std::int64_t cols, int channels = 1,
                 std::optional<double> pixel_um = std::nullopt);

// Header-only check of a published output. Throws on an unsupported format,
// compression, predictor, or shape. Source data are outside this policy.
void check_image(const std::string& path);

}  // namespace vc_tomography::notebook
