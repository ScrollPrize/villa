#include "vc_reader/publication.hpp"
#include <atomic>
#include <chrono>
#include "vc_reader/tifxyz.hpp"

#include "vc_reader/image_write.hpp"
#include "vc_reader/sources.hpp"
#include "vc_reader/native/utf8_path.hpp"
#include "vc_reader/zarr.hpp"
#include "vc_reader/zarr_write.hpp"
#include "../element_type.hpp"
#include "../rounding.hpp"
#include "../platform_io.hpp"
#include "../thread_pool.hpp"

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <exception>
#include <thread>

namespace vcr::tifxyz {
using nlohmann::json;
namespace {
[[noreturn]] void bad(const std::string& message) { throw std::invalid_argument(message); }
std::string trimmed(std::string text)
{
    text = withoutTrailingSlashes(std::move(text), true);
    return text;
}
std::string child(const std::string& location, const std::string& name) { return trimmed(location) + "/" + name; }
sources::OptionsFor resolved(const sources::OptionsFor& options) { return options ? options : sources::defaultOptions(); }
std::string readText(const std::string& location, const sources::OptionsFor& options)
{
    sources::EncodedFiles files(resolved(options));
    const auto opened = files.open(location);
    std::string text;
    char block[1 << 16];
    std::int64_t n;
    std::int64_t at = 0;
    while ((n = platform::pread(opened.fd, block, sizeof block, at)) > 0) {
        text.append(block, std::size_t(n));
        at += n;
    }
    files.close();
    return text;
}
// Settings for one-off reads: no decoded cache, no decode limit.
sources::SourceReader::Settings settingsOf(const sources::OptionsFor& options)
{
    sources::SourceReader::Settings settings;
    settings.options = resolved(options);
    settings.decodedCacheBytes = 0;
    settings.maxDecodeBytes = std::numeric_limits<std::size_t>::max() / 2;
    return settings;
}
// One image of the directory open with the declared axes (checked against the file).
std::unique_ptr<sources::SourceReader> openImage(const std::string& path, const char* role, std::vector<std::string> axes, const sources::SourceReader::Settings& settings)
{
    sources::Source source;
    source.id = path;
    source.storage.location = path;
    source.storage.format = "tiff";
    source.role = role;
    source.axes = std::move(axes);
    auto reader = std::make_unique<sources::SourceReader>(sources::finished(std::move(source)), settings);
    (void)reader->shape();
    return reader;
}
// mask.tif as YX or as pages (ZYX, the first counts); null when there is none.
std::unique_ptr<sources::SourceReader> openMask(const std::string& location, const sources::SourceReader::Settings& settings)
{
    const auto path = child(location, "mask.tif");
    try {
        try {
            return openImage(path, "label", {"y", "x"}, settings);
        } catch (const std::invalid_argument&) {
            return openImage(path, "label", {"z", "y", "x"}, settings);
        }
    } catch (const zarr::NotFound&) {
        return nullptr;
    }
}
// How a mask's pixels cover a grid of rows x cols: an integer number per vertex each way.
struct MaskGrid {
    std::int64_t factorY = 1, factorX = 1;
    bool pages = false;
};
MaskGrid maskGridOf(sources::SourceReader& mask, std::int64_t rows, std::int64_t cols, const std::string& location)
{
    const auto& shape = mask.shape();
    const auto height = shape[shape.size() - 2], width = shape[shape.size() - 1];
    if (height % rows || width % cols)
        bad(child(location, "mask.tif") + ": tifxyz mask shape (" + std::to_string(height) + ", " + std::to_string(width) + ") does not match the coordinate grid");
    return {height / rows, width / cols, shape.size() == 3};
}
// Clears `valid` of the vertices in the window (rows x cols from grid row r0, column c0) whose
// mask block has a zero pixel.
void applyMask(sources::SourceReader& mask, const MaskGrid& g, std::int64_t r0, std::int64_t c0, std::int64_t rows, std::int64_t cols, std::uint8_t* valid)
{
    std::vector<std::int64_t> start{r0 * g.factorY, c0 * g.factorX}, size{rows * g.factorY, cols * g.factorX};
    if (g.pages) {
        start.insert(start.begin(), 0);
        size.insert(size.begin(), 1);
    }
    const auto stored = mask.read(start, size);
    const auto item = stored.itemsize();
    const auto height = rows * g.factorY, width = cols * g.factorX;
    for (std::int64_t y = 0; y < height; ++y)
        for (std::int64_t x = 0; x < width; ++x) {
            const auto* p = stored.data.get() + (std::size_t(y) * std::size_t(width) + std::size_t(x)) * item;
            if (std::all_of(p, p + item, [](std::uint8_t b) { return b == 0; })) valid[std::size_t(y / g.factorY) * std::size_t(cols) + std::size_t(x / g.factorX)] = 0;
        }
}
// A block's values as floats, every `stride`th output.
void toFloats(const sources::Block& block, float* out, std::size_t stride)
{
    const auto type = elementOf(block.dtype);
    if (type.kind != 'f' && type.kind != 'u' && type.kind != 'i') bad("tifxyz coordinates of dtype " + block.dtype + " are not supported");
    const auto n = block.nbytes / type.itemsize;
    const auto* data = block.data.get();
    if (block.dtype == "<f4") {
        for (std::size_t i = 0; i < n; ++i) std::memcpy(out + i * stride, data + i * 4, 4);
        return;
    }
    for (std::size_t i = 0; i < n; ++i) out[i * stride] = float(type.load(data + i * type.itemsize));
}
std::string newUuid()
{
    std::random_device device;
    std::uint8_t b[16];
    for (auto& value : b) value = std::uint8_t(device());
    b[6] = std::uint8_t((b[6] & 0x0f) | 0x40);
    b[8] = std::uint8_t((b[8] & 0x3f) | 0x80);
    char text[37];
    std::snprintf(text, sizeof text, "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return text;
}
}  // namespace

std::int64_t fullExtent(std::int64_t stored, double scale)
{
    const float scale32 = float(scale);
    if (!std::isfinite(scale32) || scale32 <= 0) return std::max<std::int64_t>(1, stored);
    return std::max<std::int64_t>(1, nearest_index(double(stored) * (1.0 / double(scale32))));
}

bool hasMissingMarker(const Bounds& bbox)
{
    return std::any_of(bbox.begin(), bbox.end(), [](double v) { return v == -1.0; });
}

grid::Raster fullRaster(const std::array<double, 2>& scale, const std::array<std::int64_t, 2>& start, const std::array<std::int64_t, 2>& size)
{
    if (size[0] <= 0 || size[1] <= 0 || size[0] >= (1LL << 31) || size[1] >= (1LL << 31)) bad("full-resolution window must have a positive size");
    const auto [sy, sx] = scale;
    return grid::Raster{double(start[1]) * sx, double(start[0]) * sy, sx, sy, int(size[1]), int(size[0])};
}

// ---- Reader ----
struct Reader::Impl {
    std::string location;
    Metadata metadata;
    std::unique_ptr<sources::SourceReader> xyz[3], mask;
    MaskGrid maskGrid;
    std::array<std::int64_t, 2> shape{};
};

Reader::Reader(std::string location, bool useMask, sources::SourceReader::Settings settings) : impl_(std::make_unique<Impl>())
{
    auto& s = *impl_;
    s.location = trimmed(std::move(location));
    if (!settings.options) settings.options = sources::defaultOptions();
    s.metadata = readMetadata(s.location, settings.options);
    const char* names[3]{"x.tif", "y.tif", "z.tif"};
    for (std::size_t a = 0; a < 3; ++a) {
        s.xyz[a] = openImage(child(s.location, names[a]), "scalar", {"y", "x"}, settings);
        const auto& shape = s.xyz[a]->shape();
        if (!a) s.shape = {shape[0], shape[1]};
        else if (shape[0] != s.shape[0] || shape[1] != s.shape[1]) bad(s.location + ": tifxyz coordinates require matching YX grids");
    }
    if (useMask) {
        s.mask = openMask(s.location, settings);
        if (s.mask) s.maskGrid = maskGridOf(*s.mask, s.shape[0], s.shape[1], s.location);
    }
}

Reader::~Reader() = default;
const std::string& Reader::location() const { return impl_->location; }
const Metadata& Reader::metadata() const { return impl_->metadata; }
std::array<std::int64_t, 2> Reader::shape() const { return impl_->shape; }

Coordinates Reader::window(const std::array<std::int64_t, 4>& box)
{
    auto& s = *impl_;
    if (box[2] <= 0 || box[3] <= 0 || box[0] < 0 || box[1] < 0 || box[0] + box[2] > s.shape[0] || box[1] + box[3] > s.shape[1]) bad(s.location + ": window is outside the coordinate grid");
    Coordinates out;
    out.whole = s.shape;
    out.rows = box[2];
    out.cols = box[3];
    const auto cells = std::size_t(box[2]) * std::size_t(box[3]);
    out.xyz.resize(cells * 3);
    // The three coordinate images decode side by side, each into its own interleaved component.
    std::array<std::size_t, 3> stored{};
    ThreadPool pool(2);
    pool.parallel_for(3, [&](std::size_t a) {
        const auto block = s.xyz[a]->read({box[0], box[1]}, {box[2], box[3]});
        stored[a] = block.nbytes;
        toFloats(block, out.xyz.data() + a, 3);
    });
    for (const auto bytes : stored) out.storedBytes += bytes;
    out.valid.resize(cells);
    for (std::size_t i = 0; i < cells; ++i) out.valid[i] = vertexValid(out.xyz.data() + i * 3);
    if (s.mask) applyMask(*s.mask, s.maskGrid, box[0], box[1], box[2], box[3], out.valid.data());
    return out;
}

Coordinates Reader::whole() { return window({0, 0, impl_->shape[0], impl_->shape[1]}); }

// ---- Surface ----
struct Surface::Interpolators {
    std::once_flag once[2];
    std::unique_ptr<grid::Surface> surfaces[2];
};

namespace {
// `work(first, end, part)` over `parts` parts of [0, count) on as many threads (one where the count is small); the
// first exception of a part is raised after all are through.
template<class F> void inParts(std::size_t count, std::size_t parts, const F& work)
{
    parts = std::max<std::size_t>(1, std::min(parts, count >> 20));
    if (parts == 1) { work(std::size_t(0), count, std::size_t(0)); return; }
    std::vector<std::exception_ptr> errors(parts);
    std::vector<std::thread> threads;
    for (std::size_t p = 0; p < parts; ++p)
        threads.emplace_back([&, p] { try { work(count * p / parts, count * (p + 1) / parts, p); } catch (...) { errors[p] = std::current_exception(); } });
    for (auto& t : threads) t.join();
    for (const auto& e : errors) if (e) std::rethrow_exception(e);
}
// The most threads one call starts: the hardware's, and 32 at most.
std::size_t threadLimit() { return std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 32); }
}  // namespace

Surface::Surface(std::int64_t rows, std::int64_t cols, std::vector<float> xyz, std::vector<std::uint8_t> mask, Metadata metadata, std::string location, bool keepCoordinates)
    : rows_(rows), cols_(cols), xyz_(std::move(xyz)), metadata_(std::move(metadata)), location_(std::move(location)), interpolators_(std::make_shared<Interpolators>())
{
    if (rows <= 0 || cols <= 0 || rows >= (1LL << 30) || cols >= (1LL << 30)) bad("tifxyz grid must have positive rows and columns");
    const auto cells = std::size_t(rows) * std::size_t(cols);
    if (xyz_.size() != cells * 3) bad("tifxyz coordinates must hold rows x cols x 3 floats");
    if (!mask.empty() && mask.size() != cells) bad("tifxyz mask shape does not match the coordinate grid");
    valid_.resize(cells);
    // In parts on the bulk pool: each vertex on its own.
    auto& pool = bulkPool();
    const std::size_t parts = std::min<std::size_t>(cells / 65536 + 1, pool.size() + 1);
    pool.parallel_for(parts, [&](std::size_t part) {
        for (std::size_t i = cells * part / parts; i < cells * (part + 1) / parts; ++i) {
            float* p = xyz_.data() + i * 3;
            valid_[i] = std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
                (mask.empty() ? vertexValid(p) : mask[i] != 0);
            if (!valid_[i] && !keepCoordinates) p[0] = p[1] = p[2] = -1.f;
        }
    });
}

std::array<std::int64_t, 2> Surface::fullShape() const
{
    return {fullExtent(rows_, metadata_.scale[0]), fullExtent(cols_, metadata_.scale[1])};
}

namespace {
// The extent of the vertices `valid(i)` of `cells` at `xyz`.
template<class Valid> std::optional<Bounds> boundsOf(std::size_t cells, const float* xyz, const Valid& valid)
{
    // Per part of the vertices, then over the parts (the least and most of each are exact, in any order).
    const std::size_t parts = threadLimit();
    std::vector<std::array<float, 6>> part(parts);
    std::vector<char> seen(parts, 0);
    inParts(cells, parts, [&](std::size_t first, std::size_t end, std::size_t k) {
        std::array<float, 6> b{};
        bool any = false;
        for (std::size_t i = first; i < end; ++i) {
            if (!valid(i)) continue;
            const float* p = xyz + i * 3;
            for (int a = 0; a < 3; ++a) {
                b[a] = any ? std::min(b[a], p[a]) : p[a];
                b[a + 3] = any ? std::max(b[a + 3], p[a]) : p[a];
            }
            any = true;
        }
        part[k] = b; seen[k] = any;
    });
    float low[3], high[3];
    bool any = false;
    for (std::size_t k = 0; k < parts; ++k) {
        if (!seen[k]) continue;
        for (int a = 0; a < 3; ++a) {
            low[a] = any ? std::min(low[a], part[k][a]) : part[k][a];
            high[a] = any ? std::max(high[a], part[k][a + 3]) : part[k][a + 3];
        }
        any = true;
    }
    if (!any) return std::nullopt;
    return Bounds{low[0], low[1], low[2], high[0], high[1], high[2]};
}
}  // namespace

std::optional<Bounds> Surface::bounds() const
{
    return boundsOf(valid_.size(), xyz_.data(), [&](std::size_t i) { return valid_[i] != 0; });
}

Surface Surface::retargeted(double factor) const
{
    if (!std::isfinite(factor) || factor <= 0) bad("retarget factor must be positive and finite");
    auto xyz = xyz_;
    const float divisor = float(factor);
    for (std::size_t i = 0; i < valid_.size(); ++i)
        if (valid_[i])
            for (int a = 0; a < 3; ++a) xyz[i * 3 + std::size_t(a)] /= divisor;
    auto metadata = metadata_;
    metadata.scale = {metadata.scale[0] * factor, metadata.scale[1] * factor};
    metadata.area.reset();
    Surface out(rows_, cols_, std::move(xyz), valid_, std::move(metadata), location_);
    out.metadata_.bbox = out.bounds();
    return out;
}

const grid::Surface& Surface::interpolator(grid::Interpolation interpolation) const
{
    const auto k = std::size_t(interpolation == grid::Interpolation::Bicubic);
    std::call_once(interpolators_->once[k], [&] {
        grid::SurfaceOptions options;
        options.interpolation = interpolation;
        interpolators_->surfaces[k] = std::make_unique<grid::Surface>(grid::Vertices{xyz_.data(), int(rows_), int(cols_), std::size_t(cols_) * 3, nullptr, valid_.data()}, options);
    });
    return *interpolators_->surfaces[k];
}

void Surface::pointsAt(const float* xy, std::size_t n, grid::Interpolation interpolation, float* xyz, float* normals, float* columnTangents, float* rowTangents) const
{
    interpolator(interpolation).pointsAt(xy, n, xyz, normals, columnTangents, rowTangents);
}

void Surface::resample(const grid::Raster& raster, grid::Interpolation interpolation, float* xyz, float* normals) const
{
    interpolator(interpolation).resample(raster, xyz, normals);
}

grid::Raster Surface::fullRaster(const std::array<std::int64_t, 2>& start, const std::array<std::int64_t, 2>& size) const
{
    return tifxyz::fullRaster(metadata_.scale, start, size);
}

// ---- files ----
std::vector<std::uint8_t> readMask(const std::string& location, std::int64_t rows, std::int64_t cols, const sources::OptionsFor& options)
{
    const auto mask = openMask(location, settingsOf(options));
    if (!mask) return {};
    const auto g = maskGridOf(*mask, rows, cols, location);
    std::vector<std::uint8_t> valid(std::size_t(rows) * std::size_t(cols), 1);
    applyMask(*mask, g, 0, 0, rows, cols, valid.data());
    return valid;
}

json Metadata::document() const
{
    json out = extra;
    out["uuid"] = uuid;
    out["scale"] = {scale[1], scale[0]};
    if (bbox) out["bbox"] = {{(*bbox)[0],(*bbox)[1],(*bbox)[2]}, {(*bbox)[3],(*bbox)[4],(*bbox)[5]}};
    if (area) out["area"] = *area;
    return out;
}

std::array<std::int64_t, 2> storedShape(const std::string& location, const sources::OptionsFor& options)
{
    auto reader = openImage(child(location, "x.tif"), "scalar", {"y", "x"}, settingsOf(options));
    return {reader->shape()[0], reader->shape()[1]};
}

namespace {

// The median of [first, last): the element at position n / 2 in sorted order, i.e. the upper of the two middle
// elements when n is even (the element vc_grow_seg_from_segments' median_surface_step_vx took before it used this
// helper, so its values are unchanged). Reorders only that range.
std::optional<double> median(std::vector<double>::iterator first, std::vector<double>::iterator last)
{
    if (first == last) return std::nullopt;
    auto mid = first + (last - first) / 2;
    std::nth_element(first, mid, last);
    return *mid;
}

}  // namespace

GridSpacing measureSpacing(const float* xyz, std::int64_t rows, std::int64_t cols, const SpacingOptions& options)
{
    GridSpacing out;
    if (rows <= 0 || cols <= 0) return out;
    const std::size_t stride = options.rowStride ? options.rowStride : std::size_t(cols) * 3;
    const auto at = [&](std::int64_t r, std::int64_t c) { return xyz + std::size_t(r) * stride + std::size_t(c) * 3; };
    const auto ok = [&](std::int64_t r, std::int64_t c) {
        const float* p = at(r, c);
        if (!options.invalidMarker) return vertexValid(p);
        return p[0] != *options.invalidMarker &&
               (!options.requireFinite || (std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2])));
    };
    // One axis: pairs (r, c)-(r + dr, c + dc) on a lattice with the same step in both directions, so a
    // subsample covers the whole grid instead of aliasing with its width. When the grid has more pairs than
    // maxPairs, the step is chosen from the number of pairs whose two vertices are valid (one counting pass), not
    // from the grid size: a large grid that is mostly invalid (a small surface in a big raster) still gets about
    // maxPairs samples instead of a lattice that steps over most of its valid vertices. A fully valid grid gets
    // the same step as from its size.
    const auto validPairs = [&](std::int64_t dr, std::int64_t dc) {
        std::int64_t n = 0;
        for (std::int64_t r = 0; r + dr < rows; ++r)
            for (std::int64_t c = 0; c + dc < cols; ++c) n += ok(r, c) && ok(r + dr, c + dc);
        return n;
    };
    struct Lattice { std::int64_t step = 1, valid = 0; std::size_t reserve = 0; };
    const auto latticeOf = [&](std::int64_t dr, std::int64_t dc) {
        Lattice l;
        if (rows - dr <= 0 || cols - dc <= 0) return l;
        const std::int64_t pairs = (rows - dr) * (cols - dc);
        l.valid = pairs;
        if (options.maxPairs > 0 && pairs > options.maxPairs) {
            l.valid = validPairs(dr, dc);
            if (l.valid > options.maxPairs)
                l.step = std::int64_t(std::ceil(std::sqrt(double(l.valid) / double(options.maxPairs))));
        }
        // At most one distance per lattice pair and per valid pair, so the buffer never reallocates.
        const std::int64_t lattice = ((rows - dr + l.step - 1) / l.step) * ((cols - dc + l.step - 1) / l.step);
        l.reserve = std::size_t(std::min(lattice, l.valid));
        return l;
    };
    const unsigned want = options.medians;
    const bool needRows = want & (kSpacingRows | kSpacingBoth), needCols = want & (kSpacingCols | kSpacingBoth);
    const Lattice rowLattice = needRows ? latticeOf(1, 0) : Lattice{};
    const Lattice colLattice = needCols ? latticeOf(0, 1) : Lattice{};
    // All distances go into one buffer: those along rows first, then those along columns.
    std::vector<double> d;
    d.reserve(rowLattice.reserve + colLattice.reserve);
    // 0 for a pair that gives no spacing (coincident or not finite).
    const auto distance = [&](std::int64_t r, std::int64_t c, std::int64_t dr, std::int64_t dc) {
        const float* a = at(r, c);
        const float* b = at(r + dr, c + dc);
        // Float differences, squares summed in double: the same arithmetic as cv::norm(b - a) on Vec3f, so
        // callers that used it get identical values.
        const float x = b[0] - a[0], y = b[1] - a[1], z = b[2] - a[2];
        double s = 0;
        s += double(x) * double(x);
        s += double(y) * double(y);
        s += double(z) * double(z);
        const double v = std::sqrt(s);
        return std::isfinite(v) ? v : 0.0;
    };
    // With a step above 1, lattice row k starts at k * step plus an offset in [0, step) that follows the golden
    // ratio (k * 0.618... mod 1, times step), and lattice column m likewise, independently. A fixed offset (0 on
    // main) steps over every valid pair when the valid rows or columns repeat with a period that shares a factor
    // with the step, e.g. rows 1 and 2 of every four at step 2 or 4; the golden-ratio offsets spread the start
    // rows and columns over every residue of such short periods while keeping one sample per lattice cell, so
    // the count stays that of the fixed lattice. Integer arithmetic (Fibonacci hashing), so every platform
    // visits the same pairs.
    const auto start = [](std::int64_t k, std::int64_t step) {
        if (step <= 1) return k;
        const std::uint64_t frac = std::uint64_t(k) * 0x9E3779B97F4A7C15ull;  // 2^64 / golden ratio
        return k * step + std::int64_t(((frac >> 32) * std::uint64_t(step)) >> 32);
    };
    const auto axis = [&](std::int64_t dr, std::int64_t dc, const Lattice& l) {
        if (rows - dr <= 0 || cols - dc <= 0) return;
        const std::size_t before = d.size();
        for (std::int64_t k = 0;; ++k) {
            const std::int64_t r = start(k, l.step);
            if (r + dr >= rows) break;
            for (std::int64_t m = 0;; ++m) {
                const std::int64_t c = start(m, l.step);
                if (c + dc >= cols) break;
                if (!ok(r, c) || !ok(r + dr, c + dc)) continue;
                if (const double v = distance(r, c, dr, dc); v > 0) d.push_back(v);
            }
        }
        // A lattice that measures nothing falls back to every q-th measurable pair in grid order, no more than
        // the reserved count, so an axis without a measurement is one that has no measurable pairs at all.
        if (l.step <= 1 || l.valid <= 0 || d.size() != before) return;
        const std::int64_t q = (l.valid + std::int64_t(l.reserve) - 1) / std::int64_t(l.reserve);
        std::int64_t n = 0;
        for (std::int64_t r = 0; r + dr < rows; ++r)
            for (std::int64_t c = 0; c + dc < cols; ++c) {
                if (!ok(r, c) || !ok(r + dr, c + dc)) continue;
                if (const double v = distance(r, c, dr, dc); v > 0 && n++ % q == 0) d.push_back(v);
            }
    };
    if (needRows) axis(1, 0, rowLattice);
    const std::size_t nRows = d.size();
    if (needCols) axis(0, 1, colLattice);
    out.rowPairs = std::int64_t(nRows);
    out.colPairs = std::int64_t(d.size() - nRows);
    // The per-axis medians reorder only their own part, so the median of the whole buffer is unaffected.
    if (want & kSpacingRows) out.rows = median(d.begin(), d.begin() + std::ptrdiff_t(nRows));
    if (want & kSpacingCols) out.cols = median(d.begin() + std::ptrdiff_t(nRows), d.end());
    if (want & kSpacingBoth) out.both = median(d.begin(), d.end());
    return out;
}

ScaleCheck checkScale(const float* xyz, std::int64_t rows, std::int64_t cols, const std::array<double, 2>& scale, SpacingOptions options)
{
    ScaleCheck out;
    options.medians |= kSpacingRows | kSpacingCols;
    out.measured = measureSpacing(xyz, rows, cols, options);
    if (out.measured.rows) out.deviation[0] = *out.measured.rows * scale[0] - 1;
    if (out.measured.cols) out.deviation[1] = *out.measured.cols * scale[1] - 1;
    return out;
}

Metadata parseMetadata(const json& document, const std::string& location)
{
    Metadata out;
    if (!document.is_object()) bad(location + ": meta.json must be an object");
    const auto scale = document.value("scale", json::array());
    if (!scale.is_array() || scale.size() != 2 || !scale[0].is_number() || !scale[1].is_number() || !std::isfinite(scale[0].get<double>()) || !std::isfinite(scale[1].get<double>()) ||
        scale[0].get<double>() <= 0 || scale[1].get<double>() <= 0)
        bad("tifxyz scale must contain two positive finite UV scales");
    out.scale = {scale[1].get<double>(), scale[0].get<double>()};  // the file's order is x, y
    const auto slash = trimmed(location).find_last_of('/');
    const auto name = slash == std::string::npos ? trimmed(location) : trimmed(location).substr(slash + 1);
    out.uuid = document.contains("uuid") && document["uuid"].is_string() ? document["uuid"].get<std::string>() : name;
    if (document.contains("bbox") && document["bbox"].is_array() && document["bbox"].size() == 2) {
        const auto& low = document["bbox"][0];
        const auto& high = document["bbox"][1];
        if (low.is_array() && high.is_array() && low.size() == 3 && high.size() == 3)
            out.bbox = Bounds{low[0].get<double>(), low[1].get<double>(), low[2].get<double>(), high[0].get<double>(), high[1].get<double>(), high[2].get<double>()};
    }
    if (document.contains("area") && document["area"].is_number()) out.area = document["area"].get<double>();
    out.extra = document;
    for (const char* key : {"uuid", "scale", "bbox", "area"}) out.extra.erase(key);
    return out;
}

Metadata readMetadata(const std::string& location, const sources::OptionsFor& options)
{
    if (!zarr::isRemote(location)) files::recoverDirectory(utf8Path(location));
    return parseMetadata(json::parse(readText(child(location, "meta.json"), options)), location);
}

Surface read(const std::string& location, bool useMask, const sources::OptionsFor& options)
{
    Reader reader(location, useMask, settingsOf(options));
    auto stored = reader.whole();
    Surface out(stored.rows, stored.cols, std::move(stored.xyz), std::move(stored.valid), reader.metadata(), reader.location());
    if (out.metadata().bbox && hasMissingMarker(*out.metadata().bbox)) out.metadata().bbox = out.bounds();
    return out;
}

std::vector<Entry> list(const std::string& folder, bool recursive, const std::optional<std::array<double, 2>>& zRange, const sources::OptionsFor& options)
{
    const auto optionsFor = resolved(options);
    std::vector<Entry> out;
    std::vector<std::string> pending{trimmed(folder)};
    bool top = true;
    while (!pending.empty()) {
        const auto location = std::move(pending.back());
        pending.pop_back();
        const zarr::Store store(utf8Path(location), optionsFor(location).access);
        if (!top && store.exists("meta.json") && store.exists("x.tif") && store.exists("y.tif") && store.exists("z.tif")) {
            Entry entry;
            entry.location = location;
            try {
                entry.metadata = readMetadata(location, optionsFor);
                if (zRange) {
                    auto box = entry.metadata.bbox;
                    if (box && hasMissingMarker(*box)) box = read(location, true, optionsFor).bounds();
                    if (!box || ((*box)[2] <= (*zRange)[1] && (*box)[5] >= (*zRange)[0])) out.push_back(std::move(entry));
                } else {
                    out.push_back(std::move(entry));
                }
            } catch (const std::exception& e) {
                entry.error = e.what();
                out.push_back(std::move(entry));
            }
        }
        if (top || recursive)
            for (const auto& name : store.children()) pending.push_back(child(location, name));
        top = false;
    }
    std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) { return a.location < b.location; });
    return out;
}

namespace {
// A staging directory beside `path`, created, for a write published by files::publishDirectory.
std::filesystem::path stagingDirectory(const std::filesystem::path& path)
{
    namespace fs = std::filesystem;
    const auto parent = path.has_parent_path() ? path.parent_path() : fs::path(".");
    fs::create_directories(parent);
    static std::atomic<unsigned long long> sequence{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto temporary = parent / utf8Path(".tifxyz_tmp_" + utf8String(path.filename()) + "." +
        std::to_string(
#ifdef _WIN32
        ::_getpid()
#else
        ::getpid()
#endif
        ) + "." + std::to_string(stamp) + "." + std::to_string(sequence++));
    if (!fs::create_directory(temporary)) throw std::runtime_error("cannot create tifxyz staging directory");
    return temporary;
}
void checkChannels(const std::vector<Channel>& channels, bool needData)
{
    for (const auto& channel : channels)
        if (channel.name.empty() || channel.name == "." || channel.name == ".." ||
            channel.name.find_first_of("/\\") != std::string::npos ||
            channel.name == "x" || channel.name == "y" || channel.name == "z" || (needData && !channel.data))
            throw std::invalid_argument("invalid tifxyz channel name or buffer");
}
sources::TiffOptions tiffOf(const WriteOptions& options)
{
    sources::TiffOptions tiff;
    tiff.compression = options.compression;
    tiff.pixelUm = options.pixelUm;
    if (options.tile) tiff.tile = std::array<int, 2>{*options.tile, *options.tile};
    return tiff;
}
sources::TiffOptions channelTiff(sources::TiffOptions tiff, const Channel& channel)
{
    if (channel.components == 2 || channel.components > 4) tiff.compression = "lzw";
    return tiff;
}
void writeMetadata(const std::filesystem::path& directory, const Metadata& metadata, const std::optional<Bounds>& bounds)
{
    const auto box = bounds.value_or(Bounds{0, 0, 0, 0, 0, 0});
    json document = metadata.document();
    document["bbox"] = {{box[0], box[1], box[2]}, {box[3], box[4], box[5]}};
    if (!document.contains("type")) document["type"] = "seg";
    if (!document.contains("format")) document["format"] = "tifxyz";
    zarr::atomicWrite(directory / "meta.json", document.dump(2) + "\n");
}
}  // namespace

namespace {
// The grid's directory. `asStored`: the coordinates as they are at `xyz` (a Surface keeps those of its hidden
// vertices); else those of the vertices not valid are written as -1.
void writeGrid(const std::filesystem::path& path, std::int64_t rows, std::int64_t cols, const float* xyz, const std::uint8_t* given, Metadata& metadata, const WriteOptions& options, bool asStored)
{
    namespace fs = std::filesystem;
    if (rows <= 0 || cols <= 0 || rows >= (1LL << 30) || cols >= (1LL << 30)) throw std::invalid_argument("tifxyz grid must have positive rows and columns");
    std::lock_guard<std::recursive_mutex> lock(files::directoryMutex(path));
    files::recoverDirectory(path);
    if (fs::exists(path) && !options.overwrite) throw fs::filesystem_error("tifxyz directory already exists", path, std::make_error_code(std::errc::file_exists));
    if (metadata.uuid.empty()) metadata.uuid = newUuid();
    checkChannels(options.channels, true);
    const auto temporary = stagingDirectory(path);
    try {
        const auto tiff = tiffOf(options);
        const auto cells = std::size_t(rows) * std::size_t(cols);
        // x, y, z and the mask at once, each on its share of the workers: of an image with whole tiles, a row of tiles
        // at a time made from the vertices (with the tiles' zeros beyond the image's end, as a whole page has them)
        // and written in order; else the image whole.
        const char* names[4]{"x.tif", "y.tif", "z.tif", "mask.tif"};
        const std::size_t files = options.mask ? 4 : 3, workers = options.workers ? std::min(options.workers, threadLimit()) : threadLimit(), share = std::max<std::size_t>(1, workers / files);
        // A vertex is valid where given so and finite (as Surface has them); the others are written as -1.
        const auto valid = [&](std::size_t i) { const float* p = xyz + i * 3; return given[i] && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]); };
        const auto value = [&](std::size_t f, std::size_t i, std::uint8_t* to) {
            const bool in = valid(i);
            if (f < 3) { const float v = in || asStored ? xyz[i * 3 + f] : -1.f; std::memcpy(to, &v, sizeof(float)); } else *to = in ? 255 : 0;
        };
        std::vector<std::exception_ptr> errors(files + options.channels.size());
        std::vector<std::thread> threads;
        for (std::size_t f = 0; f < files; ++f) threads.emplace_back([&, f] {
            try {
                const std::size_t size = f < 3 ? sizeof(float) : 1;
                const std::string dtype = f < 3 ? "<f4" : "|u1";
                // Uncompressed and as large as libtiff writes as BigTIFF: the tiles written in place on all the
                // file's workers at once.
                const int edge = options.tile ? std::max(16, *options.tile / 16 * 16) : 0;  // TiffWriter's tile side
                if (edge && tiff.compression == "none" && rows >= edge && cols >= edge && cells * size >= (std::size_t(1) << 31)) {
                    const std::size_t th = std::size_t(edge), tw = std::size_t(edge);
                    const auto fill = [&](std::int64_t r0, std::int64_t c0, std::uint8_t* out) {
                        std::fill(out, out + th * tw * size, std::uint8_t(0));
                        const std::size_t lines = std::min(th, std::size_t(rows - r0)), width = std::min(tw, std::size_t(cols - c0));
                        for (std::size_t y = 0; y < lines; ++y) for (std::size_t x = 0; x < width; ++x) value(f, (std::size_t(r0) + y) * std::size_t(cols) + std::size_t(c0) + x, out + (y * tw + x) * size);
                    };
                    if (sources::writeTiledTiff(temporary / names[f], dtype, rows, cols, {edge, edge}, fill, share, tiff.pixelUm)) return;
                }
                sources::TiffWriter writer(temporary / names[f], dtype, rows, cols, 1, tiff);
                const auto side = writer.tile();
                if (!tiff.tile || rows < side[0] || cols < side[1]) {
                    std::vector<std::uint8_t> image(cells * size);
                    inParts(cells, share, [&](std::size_t first, std::size_t end, std::size_t) { for (std::size_t i = first; i < end; ++i) value(f, i, image.data() + i * size); });
                    writer.writePage(image.data());
                } else {
                    const std::size_t th = std::size_t(side[0]), tw = std::size_t(side[1]), across = (std::size_t(cols) + tw - 1) / tw, tile = th * tw * size;
                    std::vector<std::uint8_t> band(across * tile);
                    for (std::size_t r0 = 0; r0 < std::size_t(rows); r0 += th) {
                        const std::size_t lines = std::min(th, std::size_t(rows) - r0);
                        inParts(across << 20, share, [&](std::size_t first, std::size_t end, std::size_t) {
                            for (std::size_t t = (first + (1 << 20) - 1) >> 20; t < ((end + (1 << 20) - 1) >> 20); ++t) {
                                std::uint8_t* out = band.data() + t * tile;
                                std::fill(out, out + tile, std::uint8_t(0));
                                const std::size_t c0 = t * tw, width = std::min(tw, std::size_t(cols) - c0);
                                for (std::size_t y = 0; y < lines; ++y) for (std::size_t x = 0; x < width; ++x) value(f, (r0 + y) * std::size_t(cols) + c0 + x, out + (y * tw + x) * size);
                            }
                        });
                        for (std::size_t t = 0; t < across; ++t) writer.writeTile(std::int64_t(r0), std::int64_t(t * tw), band.data() + t * tile, std::int64_t(th), std::int64_t(tw));
                    }
                    writer.finish();
                    return;
                }
                writer.finish();
            } catch (...) { errors[f] = std::current_exception(); }
        });
        // Every channel is its own file, encoded beside x, y, z and the mask.
        for (std::size_t c = 0; c < options.channels.size(); ++c) threads.emplace_back([&, c] {
            try {
                const auto& channel = options.channels[c];
                sources::writeTiff(temporary / utf8Path(channel.name + ".tif"), channel.data, channel.dtype,
                    channel.rows, channel.cols, channel.components, channelTiff(tiff, channel));
            } catch (...) { errors[files + c] = std::current_exception(); }
        });
        for (auto& t : threads) t.join();
        for (const auto& e : errors) if (e) std::rethrow_exception(e);
        writeMetadata(temporary, metadata, boundsOf(cells, xyz, valid));
        files::publishDirectory(temporary,path,options.overwrite);
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(temporary, ignored);
        throw;
    }
}
}  // namespace

void write(const std::filesystem::path& path, Surface& surface, const WriteOptions& options)
{
    writeGrid(path, surface.rows(), surface.cols(), surface.xyz().data(), surface.valid().data(), surface.metadata(), options, true);
}

void write(const std::filesystem::path& path, std::int64_t rows, std::int64_t cols, const float* xyz, const std::uint8_t* given, Metadata& metadata, const WriteOptions& options)
{
    writeGrid(path, rows, cols, xyz, given, metadata, options, false);
}

struct BandWriter::State {
    std::filesystem::path path, temporary;
    std::int64_t rows = 0, cols = 0;
    Metadata metadata;
    std::vector<Channel> channels;
    WriteOptions options;
    // x, y, z, the mask when written, then the channels.
    std::vector<std::unique_ptr<sources::TiffWriter>> images;
    std::int64_t tile = 0;
    std::optional<Bounds> bounds;
    bool finished = false;
};

BandWriter::BandWriter(const std::filesystem::path& path, std::int64_t rows, std::int64_t cols, Metadata metadata, std::vector<Channel> channels, const WriteOptions& options)
    : state_(std::make_unique<State>())
{
    namespace fs = std::filesystem;
    auto& s = *state_;
    std::lock_guard<std::recursive_mutex> lock(files::directoryMutex(path));
    files::recoverDirectory(path);
    if (fs::exists(path) && !options.overwrite) throw fs::filesystem_error("tifxyz directory already exists", path, std::make_error_code(std::errc::file_exists));
    if (!options.tile) throw std::invalid_argument("a tifxyz written in bands needs tiles");
    checkChannels(channels, false);
    for (const auto& channel : channels)
        if (channel.rows != rows || channel.cols != cols || channel.components < 1) throw std::invalid_argument("tifxyz band channel " + channel.name + " is not of the grid's shape");
    s.path = path; s.rows = rows; s.cols = cols; s.metadata = std::move(metadata); s.channels = std::move(channels); s.options = options;
    if (s.metadata.uuid.empty()) s.metadata.uuid = newUuid();
    s.temporary = stagingDirectory(path);
    try {
        const auto tiff = tiffOf(options);
        for (const char* name : {"x.tif", "y.tif", "z.tif"}) s.images.push_back(std::make_unique<sources::TiffWriter>(s.temporary / name, "<f4", rows, cols, 1, tiff));
        if (options.mask) s.images.push_back(std::make_unique<sources::TiffWriter>(s.temporary / "mask.tif", "|u1", rows, cols, 1, tiff));
        for (const auto& channel : s.channels)
            s.images.push_back(std::make_unique<sources::TiffWriter>(s.temporary / utf8Path(channel.name + ".tif"), channel.dtype, rows, cols, channel.components, channelTiff(tiff, channel)));
        const auto t = s.images.front()->tile();
        if (t[0] != t[1]) throw std::logic_error("tifxyz band tiles are not square");
        s.tile = t[1];
    } catch (...) {
        s.images.clear();
        std::error_code ignored;
        fs::remove_all(s.temporary, ignored);
        throw;
    }
}

BandWriter::~BandWriter()
{
    if (!state_ || state_->finished) return;
    for (auto& image : state_->images) image->abandon();
    state_->images.clear();
    std::error_code ignored;
    std::filesystem::remove_all(state_->temporary, ignored);
}

std::int64_t BandWriter::tile() const { return state_->tile; }

void BandWriter::writeColumns(std::int64_t col, std::int64_t width, const float* xyz, const std::uint8_t* valid, const std::vector<const void*>& channels, std::int64_t pitch)
{
    auto& s = *state_;
    if (pitch == 0) pitch = width;
    if (pitch < width) throw std::invalid_argument("tifxyz band pitch is below its width");
    if (s.finished) throw std::logic_error("tifxyz BandWriter is finished");
    if (col < 0 || width <= 0 || col + width > s.cols || col % s.tile || (width % s.tile && col + width != s.cols))
        throw std::invalid_argument("tifxyz band columns are outside the grid or not whole tiles");
    if (channels.size() != s.channels.size()) throw std::invalid_argument("tifxyz band needs one buffer per channel");
    for (std::int64_t r = 0; r < s.rows; ++r)
        for (std::int64_t c = 0; c < width; ++c) {
            const auto i = std::size_t(r * pitch + c);
            if (!valid[i]) continue;
            const float* p = xyz + 3 * i;
            if (!s.bounds) s.bounds = Bounds{p[0], p[1], p[2], p[0], p[1], p[2]};
            auto& b = *s.bounds;
            for (int a = 0; a < 3; ++a) { b[std::size_t(a)] = std::min(b[std::size_t(a)], double(p[a])); b[std::size_t(a) + 3] = std::max(b[std::size_t(a) + 3], double(p[a])); }
        }
    const std::int64_t T = s.tile;
    const std::size_t images = s.images.size(), firstChannel = s.options.mask ? 4 : 3;
    ThreadPool pool(images - 1);
    pool.parallel_for(images, [&](std::size_t k) {
        auto& writer = *s.images[k];
        const auto shape = writer.shape();
        const std::size_t item = parseDtype(writer.dtype()).itemsize * std::size_t(shape[2]);
        std::vector<std::uint8_t> tile(std::size_t(T * T) * item);
        for (std::int64_t r0 = 0; r0 < s.rows; r0 += T)
            for (std::int64_t c0 = 0; c0 < width; c0 += T) {
                const std::int64_t tr = std::min(T, s.rows - r0), tc = std::min(T, width - c0);
                for (std::int64_t r = 0; r < tr; ++r)
                    for (std::int64_t c = 0; c < tc; ++c) {
                        const auto i = std::size_t((r0 + r) * pitch + c0 + c);
                        auto* to = tile.data() + std::size_t(r * tc + c) * item;
                        if (k < 3) std::memcpy(to, xyz + 3 * i + k, sizeof(float));
                        else if (k == 3 && s.options.mask) *to = valid[i] ? 255 : 0;
                        else std::memcpy(to, static_cast<const std::uint8_t*>(channels[k - firstChannel]) + i * item, item);
                    }
                writer.writeTile(r0, col + c0, tile.data(), tr, tc);
            }
    });
}

void BandWriter::finish()
{
    auto& s = *state_;
    if (s.finished) throw std::logic_error("tifxyz BandWriter is finished");
    std::lock_guard<std::recursive_mutex> lock(files::directoryMutex(s.path));
    try {
        for (auto& image : s.images) image->finish();
        writeMetadata(s.temporary, s.metadata, s.bounds);
        files::publishDirectory(s.temporary, s.path, s.options.overwrite);
        s.finished = true;
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove_all(s.temporary, ignored);
        s.finished = true;
        throw;
    }
}

}  // namespace vcr::tifxyz
