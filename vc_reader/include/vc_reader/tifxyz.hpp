#pragma once
// Surfaces stored as tifxyz directories: x.tif, y.tif, z.tif, meta.json and an optional
// mask.tif, local or remote. The one module that knows the file layout: Reader decodes
// windows of the stored grid with their validity, Surface holds a whole grid in memory,
// and positions between vertices come from vcr::grid.
#include "vc_reader/grid.hpp"
#include "vc_reader/source_reader.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vcr::tifxyz {

using Bounds = std::array<double, 6>;  // x min, y min, z min, x max, y max, z max

struct Metadata {
    std::string uuid;
    std::array<double, 2> scale{1, 1};  // stored cells per full-resolution pixel: rows, columns
    std::optional<Bounds> bbox;
    std::optional<double> area;
    nlohmann::json extra = nlohmann::json::object();  // every other meta.json field
    [[nodiscard]] nlohmann::json document() const;
};

// The extent of a grid at full resolution: as vc_render_tifxyz sizes its output, the stored
// scale taken as float32, rounded half up, at least 1. A scale that is not a positive finite
// float32 leaves the stored extent.
[[nodiscard]] std::int64_t fullExtent(std::int64_t stored, double scale);

// Whether a stored bounding box holds tifxyz's -1 missing-point marker, so is not a real extent.
[[nodiscard]] bool hasMissingMarker(const Bounds& bbox);

// Whether stored XYZ coordinates are a valid vertex: all finite and nonnegative. A negative
// coordinate marks the vertex invalid, whatever its value.
[[nodiscard]] inline bool vertexValid(const float* xyz)
{
    return xyz[0] >= 0 && xyz[1] >= 0 && xyz[2] >= 0 && std::isfinite(xyz[0]) && std::isfinite(xyz[1]) && std::isfinite(xyz[2]);
}

// A stored grid's spacing, measured: the median 3-D distance between neighbouring valid vertices
// whose distance is finite and nonzero, along a column (rows), along a row (columns) and over both,
// in the units of the coordinates (full-resolution voxels). An axis without such a pair has none.
struct GridSpacing {
    std::optional<double> rows, cols, both;
    std::int64_t rowPairs = 0, colPairs = 0;  // distances measured along rows and along columns
};
// Which medians measureSpacing computes; the others stay empty. All pairs share one buffer, so asking for the
// median over both axes costs no extra memory.
enum SpacingMedian : unsigned { kSpacingRows = 1, kSpacingCols = 2, kSpacingBoth = 4, kSpacingAll = 7 };
struct SpacingOptions {
    // Which vertices count. Unset: vertexValid. Set: x is not this marker (QuadSurface stores -1), and with
    // requireFinite all three coordinates are finite as well.
    std::optional<float> invalidMarker;
    bool requireFinite = true;
    std::size_t rowStride = 0;            // floats from one row to the next; 0 means cols * 3
    std::int64_t maxPairs = 0;            // > 0: each axis on a lattice of about this many valid pairs (one per
                                          // cell, start rows/columns offset by the golden ratio so periodic gaps
                                          // are not stepped over); if it measures nothing, every q-th pair that does
    unsigned medians = kSpacingAll;       // SpacingMedian bits
};
[[nodiscard]] GridSpacing measureSpacing(const float* xyz, std::int64_t rows, std::int64_t cols, const SpacingOptions& options = {});

// How far a grid's measured spacing is from the one its scale (rows, columns) implies, one stored
// vertex every 1/scale full-resolution pixels: measured * scale - 1 per axis, none where the
// spacing could not be measured. vc_render_tifxyz sizes its output from the scale, so a large
// deviation means the render comes out stretched or squeezed along that axis. By default each
// axis is measured on about 2^20 pairs. The per-axis medians are always computed.
struct ScaleCheck {
    GridSpacing measured;
    std::array<std::optional<double>, 2> deviation;  // rows, columns
};
[[nodiscard]] ScaleCheck checkScale(const float* xyz, std::int64_t rows, std::int64_t cols, const std::array<double, 2>& scale,
                                    SpacingOptions options = {.maxPairs = std::int64_t(1) << 20});

// The raster of a full-resolution window over a grid stored at `scale` (rows, columns):
// `start` and `size` in rows and columns of full-resolution pixels, one pixel each.
[[nodiscard]] grid::Raster fullRaster(const std::array<double, 2>& scale, const std::array<std::int64_t, 2>& start, const std::array<std::int64_t, 2>& size);

// A window of a stored grid: rows x cols x 3 XYZ floats as stored, and which vertices are
// valid (vertexValid, and the mask when one was read).
struct Coordinates {
    std::int64_t rows = 0, cols = 0;
    std::array<std::int64_t, 2> whole{};  // rows, cols of the grid
    std::vector<float> xyz;
    std::vector<std::uint8_t> valid;
    std::size_t storedBytes = 0;  // coordinate bytes decoded for this window
};

// meta.json of a tifxyz directory. Scale must be two positive finite numbers.
[[nodiscard]] Metadata parseMetadata(const nlohmann::json& document, const std::string& location);
[[nodiscard]] Metadata readMetadata(const std::string& location, const sources::OptionsFor& options = {});
// Inspect the stored YX shape using only the x coordinate image's header.
[[nodiscard]] std::array<std::int64_t, 2> storedShape(const std::string& location, const sources::OptionsFor& options = {});

// mask.tif at `location` for a grid of rows x cols: nonzero where allowed, empty when there is none.
// Its first page counts; at an integer multiple of the grid a vertex needs its whole block, any
// other shape raises.
[[nodiscard]] std::vector<std::uint8_t> readMask(const std::string& location, std::int64_t rows, std::int64_t cols, const sources::OptionsFor& options = {});

// One tifxyz directory open for windowed reads: x.tif, y.tif, z.tif and, with `useMask`,
// mask.tif (none when there is no file). Reads go through source readers with `settings`,
// their caches included; a window decodes only the strips and tiles it touches.
class Reader {
public:
    explicit Reader(std::string location, bool useMask = true, sources::SourceReader::Settings settings = {});
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    [[nodiscard]] const std::string& location() const;
    [[nodiscard]] const Metadata& metadata() const;
    [[nodiscard]] std::array<std::int64_t, 2> shape() const;  // rows, cols
    // The window (row, column, rows, columns), inside the grid.
    [[nodiscard]] Coordinates window(const std::array<std::int64_t, 4>& window);
    [[nodiscard]] Coordinates whole();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Surface {
public:
    // `xyz` holds rows x cols x 3 XYZ floats. An explicit mask supplies in-memory validity,
    // including negative real coordinates; without it use the file-format vertex rule.
    // Nonfinite vertices are always invalid; invalid coordinates are set to -1, unless
    // `keepCoordinates`, for writing stored data back with its placeholders as they are.
    Surface(std::int64_t rows, std::int64_t cols, std::vector<float> xyz, std::vector<std::uint8_t> mask, Metadata metadata, std::string location = {}, bool keepCoordinates = false);

    [[nodiscard]] std::int64_t rows() const { return rows_; }
    [[nodiscard]] std::int64_t cols() const { return cols_; }
    [[nodiscard]] const std::vector<float>& xyz() const { return xyz_; }
    [[nodiscard]] const std::vector<std::uint8_t>& valid() const { return valid_; }
    [[nodiscard]] const Metadata& metadata() const { return metadata_; }
    [[nodiscard]] Metadata& metadata() { return metadata_; }
    [[nodiscard]] const std::string& location() const { return location_; }
    [[nodiscard]] std::array<std::int64_t, 2> fullShape() const;
    // The extent of the valid vertices; none without any.
    [[nodiscard]] std::optional<Bounds> bounds() const;
    // The surface in a volume `factor` times coarser: coordinates divided by it, scale multiplied.
    [[nodiscard]] Surface retargeted(double factor) const;

    // Positions and normals at `n` real-valued grid positions (`xy`: column, row pairs), NaN
    // where no patch covers one. Normals are as grid::Surface::resample gives them: with the
    // unit spacing here, unit normals (column direction x row direction).
    void pointsAt(const float* xy, std::size_t n, grid::Interpolation interpolation, float* xyz, float* normals = nullptr,
                  float* columnTangents = nullptr, float* rowTangents = nullptr) const;
    // The same at every pixel of a raster.
    void resample(const grid::Raster& raster, grid::Interpolation interpolation, float* xyz, float* normals = nullptr) const;
    // tifxyz::fullRaster at this surface's scale.
    [[nodiscard]] grid::Raster fullRaster(const std::array<std::int64_t, 2>& start, const std::array<std::int64_t, 2>& size) const;
    // The grid surface these queries use (built once per interpolation), e.g. to sample a
    // volume along it with grid::sample. It refers to this surface's vertices: valid while
    // this Surface lives.
    [[nodiscard]] const grid::Surface& interpolator(grid::Interpolation interpolation) const;

private:
    struct Interpolators;
    std::int64_t rows_ = 0, cols_ = 0;
    std::vector<float> xyz_;
    std::vector<std::uint8_t> valid_;
    Metadata metadata_;
    std::string location_;
    std::shared_ptr<Interpolators> interpolators_;
};

// A whole surface. Without `useMask`, mask.tif is ignored. A stored bounding box with a missing-point marker becomes the real extent.
[[nodiscard]] Surface read(const std::string& location, bool useMask = true, const sources::OptionsFor& options = {});

struct Entry {
    std::string location;
    Metadata metadata;
    std::string error;  // why its metadata could not be read; empty when it could
};
// Directories below `folder` holding x.tif, y.tif, z.tif and meta.json, by location. Only their
// metadata is read, except that with `zRange` a box with a missing-point marker is resolved from
// the coordinates to filter on it. A surface with no box is not filtered out.
[[nodiscard]] std::vector<Entry> list(const std::string& folder, bool recursive = true, const std::optional<std::array<double, 2>>& zRange = std::nullopt, const sources::OptionsFor& options = {});

struct Channel {
    std::string name;
    const void* data = nullptr;
    std::string dtype;
    std::int64_t rows = 0, cols = 0, components = 1;
};
struct WriteOptions {
    std::vector<Channel> channels;  // additional TIFFs; buffers live until write returns

    std::string compression = "lzw";  // as TiffOptions
    std::optional<int> tile = 1024;  // none: each image is one strip
    bool mask = true;  // write mask.tif (255 valid, 0 invalid)
    bool overwrite = false;
    std::optional<double> pixelUm;  // the TIFFs' resolution tags (micrometres per pixel); none without
    std::size_t workers = 0;  // threads for x, y, z and the mask (written at once, tiles made in parallel), at most
                              // min(32, the hardware's); 0: that limit
};
// Writes the directory through a temporary beside it. An existing `path` raises unless
// `overwrite`, which publishes new files with rollback while retaining sibling artifacts. Metadata carries the extent of the valid
// vertices (zeros without any). A surface without a UUID gets one, kept on `surface`.
void write(const std::filesystem::path& path, Surface& surface, const WriteOptions& options = {});
// The same of a grid of rows x cols vertices at `xyz` (three floats each) without a Surface: a vertex is valid where
// `valid` says so and it is finite; the others are written as -1. A metadata without a UUID gets one.
void write(const std::filesystem::path& path, std::int64_t rows, std::int64_t cols, const float* xyz, const std::uint8_t* valid, Metadata& metadata, const WriteOptions& options = {});

// A tifxyz written in column bands, for grids larger than memory: each band's columns, rows x width row-major (xyz
// interleaved, one valid byte, each channel as declared), go into whole TIFF tiles, so a band starts at a multiple of
// tile() columns and spans a multiple of it unless it ends the grid. Channels: name, dtype, components (rows / cols
// of the Channel are the grid's, data unused). finish() writes meta.json (box of the valid vertices) and publishes as
// write() does; a writer destroyed unfinished leaves nothing.
class BandWriter {
public:
    BandWriter(const std::filesystem::path& path, std::int64_t rows, std::int64_t cols, Metadata metadata, std::vector<Channel> channels, const WriteOptions& options = {});
    ~BandWriter();
    BandWriter(const BandWriter&) = delete;
    BandWriter& operator=(const BandWriter&) = delete;
    [[nodiscard]] std::int64_t tile() const;
    // The buffers hold rows of `pitch` vertices (0: width), the band's columns first.
    void writeColumns(std::int64_t col, std::int64_t width, const float* xyz, const std::uint8_t* valid, const std::vector<const void*>& channels, std::int64_t pitch = 0);
    void finish();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace vcr::tifxyz
