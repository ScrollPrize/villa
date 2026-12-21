#include "vc_reader/publication.hpp"
#include "vc_reader/image_write.hpp"
#include "../chunk_io.hpp"
#include "../utf8_path.hpp"

#include <tiffio.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace vcr::sources {
namespace {
struct Sample {
    std::uint16_t format;
    std::uint16_t bits;
};
Sample sampleOf(const std::string& dtype)
{
    if (dtype == "|u1") return {SAMPLEFORMAT_UINT, 8};
    if (dtype == "|i1") return {SAMPLEFORMAT_INT, 8};
    if (dtype == "<u2") return {SAMPLEFORMAT_UINT, 16};
    if (dtype == "<i2") return {SAMPLEFORMAT_INT, 16};
    if (dtype == "<u4") return {SAMPLEFORMAT_UINT, 32};
    if (dtype == "<i4") return {SAMPLEFORMAT_INT, 32};
    if (dtype == "<u8") return {SAMPLEFORMAT_UINT, 64};
    if (dtype == "<i8") return {SAMPLEFORMAT_INT, 64};
    if (dtype == "<f4") return {SAMPLEFORMAT_IEEEFP, 32};
    if (dtype == "<f8") return {SAMPLEFORMAT_IEEEFP, 64};
    throw std::invalid_argument("TiffWriter does not support dtype " + dtype);
}
std::uint16_t schemeOf(const std::string& name)
{
    return name == "none" ? COMPRESSION_NONE :
           name == "lzw" ? COMPRESSION_LZW :
           name == "deflate" || name == "deflate-predictor" ? COMPRESSION_ADOBE_DEFLATE :
           name == "packbits" ? COMPRESSION_PACKBITS :
           name == "zstd" || name == "zstd-predictor" ? COMPRESSION_ZSTD : 0;
}
std::uint16_t compressionOf(const std::string& name)
{
    const std::uint16_t scheme = schemeOf(name);
    if (!scheme) throw std::invalid_argument("TiffWriter compression must be none, lzw, deflate, deflate-predictor, packbits, zstd or zstd-predictor, got " + name);
    if (!TIFFIsCODECConfigured(scheme)) throw std::runtime_error("this libtiff cannot write " + name);
    return scheme;
}
int tileSide(int requested, std::int64_t side)
{
    return std::max(16, (std::min<int>(requested, int(std::min<std::int64_t>(side, 1 << 30))) / 16) * 16);
}
constexpr std::size_t kStripBytes = 256 * 1024;

// The 2 x 2 box mean of rows x cols x channels, sides rounded up: a last odd row or column averages
// with itself only. Floats average their finite values (all non-finite: the top-left value); integers
// round half away from zero.
template <typename T>
std::vector<std::uint8_t> halve(const void* data, std::int64_t rows, std::int64_t cols, std::int64_t channels)
{
    const auto* src = static_cast<const T*>(data);
    const std::int64_t outRows = (rows + 1) / 2, outCols = (cols + 1) / 2;
    std::vector<std::uint8_t> bytes(std::size_t(outRows * outCols * channels) * sizeof(T));
    auto* dst = reinterpret_cast<T*>(bytes.data());
    for (std::int64_t y = 0; y < outRows; ++y) {
        const std::int64_t y0 = 2 * y, y1 = std::min(y0 + 1, rows - 1);
        const T* r0 = src + y0 * cols * channels;
        const T* r1 = src + y1 * cols * channels;
        T* out = dst + y * outCols * channels;
        for (std::int64_t x = 0; x < outCols; ++x) {
            const std::int64_t x0 = 2 * x, x1 = std::min(x0 + 1, cols - 1);
            for (std::int64_t c = 0; c < channels; ++c) {
                const std::int64_t a = x0 * channels + c, b = x1 * channels + c;
                if constexpr (std::is_floating_point_v<T>) {
                    double sum = 0.0;
                    int n = 0;
                    const auto add = [&](T v) {
                        if (std::isfinite(double(v))) {
                            sum += double(v);
                            ++n;
                        }
                    };
                    add(r0[a]);
                    if (x1 != x0) add(r0[b]);
                    if (y1 != y0) {
                        add(r1[a]);
                        if (x1 != x0) add(r1[b]);
                    }
                    out[x * channels + c] = n ? T(sum / n) : r0[a];
                } else {
                    double sum = double(r0[a]);
                    int n = 1;
                    if (x1 != x0) { sum += double(r0[b]); ++n; }
                    if (y1 != y0) {
                        sum += double(r1[a]); ++n;
                        if (x1 != x0) { sum += double(r1[b]); ++n; }
                    }
                    out[x * channels + c] = T(std::llround(sum / n));
                }
            }
        }
    }
    return bytes;
}

std::vector<std::uint8_t> halve(const std::string& dtype, const void* data, std::int64_t rows, std::int64_t cols, std::int64_t channels)
{
    if (dtype == "|u1") return halve<std::uint8_t>(data, rows, cols, channels);
    if (dtype == "|i1") return halve<std::int8_t>(data, rows, cols, channels);
    if (dtype == "<u2") return halve<std::uint16_t>(data, rows, cols, channels);
    if (dtype == "<i2") return halve<std::int16_t>(data, rows, cols, channels);
    if (dtype == "<u4") return halve<std::uint32_t>(data, rows, cols, channels);
    if (dtype == "<i4") return halve<std::int32_t>(data, rows, cols, channels);
    if (dtype == "<f4") return halve<float>(data, rows, cols, channels);
    if (dtype == "<f8") return halve<double>(data, rows, cols, channels);
    // A double sum cannot hold every 64-bit integer exactly.
    throw std::invalid_argument("TIFF overviews do not support dtype " + dtype);
}
}  // namespace

struct TiffWriter::State {
    std::filesystem::path path, temporary;
    std::string dtype;
    Sample sample{};
    std::uint16_t compression = COMPRESSION_NONE;
    std::int64_t rows = 0, cols = 0, channels = 1;
    TiffOptions options;
    bool predict = false;
    std::size_t pixel = 0;
    std::array<int, 2> tile{};
    std::int64_t pagesWritten = 0;
    bool tiling = false;
    std::vector<bool> written;  // tiles of the single page
    std::unique_ptr<TIFF, decltype(&TIFFClose)> tif{nullptr, TIFFClose};

    void tags() const { tags(rows, cols, true); }
    // `full`: a page at full resolution, with the resolution tags.
    void tags(std::int64_t height, std::int64_t width, bool full) const
    {
        TIFF* t = tif.get();
        TIFFSetField(t, TIFFTAG_IMAGELENGTH, std::uint32_t(height));
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, std::uint32_t(width));
        TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, std::uint16_t(channels));
        TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, sample.bits);
        TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, sample.format);
        if (!TIFFSetField(t, TIFFTAG_COMPRESSION, compression))
            throw std::runtime_error("cannot set TIFF compression");
        if (predict && !TIFFSetField(t, TIFFTAG_PREDICTOR,
                                     sample.format == SAMPLEFORMAT_IEEEFP ? PREDICTOR_FLOATINGPOINT : PREDICTOR_HORIZONTAL))
            throw std::runtime_error("cannot set TIFF predictor");
        TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(t, TIFFTAG_PHOTOMETRIC, channels >= 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
        if (channels == 2 || channels == 4) {
            const std::uint16_t extra[1]{EXTRASAMPLE_UNSPECIFIED};
            TIFFSetField(t, TIFFTAG_EXTRASAMPLES, std::uint16_t(1), extra);
        }
        if (!full) TIFFSetField(t, TIFFTAG_SUBFILETYPE, std::uint32_t(FILETYPE_REDUCEDIMAGE));
        if (full && options.pixelUm) {
            const float perCentimeter = float(10000. / *options.pixelUm);
            TIFFSetField(t, TIFFTAG_RESOLUTIONUNIT, RESUNIT_CENTIMETER);
            TIFFSetField(t, TIFFTAG_XRESOLUTION, perCentimeter);
            TIFFSetField(t, TIFFTAG_YRESOLUTION, perCentimeter);
        }
    }
    void tileTags() const { tileTags(tile); }
    void tileTags(std::array<int, 2> side) const
    {
        TIFFSetField(tif.get(), TIFFTAG_TILELENGTH, std::uint32_t(side[0]));
        TIFFSetField(tif.get(), TIFFTAG_TILEWIDTH, std::uint32_t(side[1]));
    }
    void encodeTile(std::int64_t row, std::int64_t col, const std::uint8_t* tiled) { encodeTile(row, col, tiled, tile); }
    void encodeTile(std::int64_t row, std::int64_t col, const std::uint8_t* tiled, std::array<int, 2> side)
    {
        if (TIFFWriteEncodedTile(tif.get(), TIFFComputeTile(tif.get(), std::uint32_t(col), std::uint32_t(row), 0, 0), const_cast<std::uint8_t*>(tiled), tmsize_t(std::size_t(side[0]) * std::size_t(side[1]) * pixel)) < 0)
            throw std::runtime_error("writing a TIFF image failed");
    }
    void nextPage()
    {
        if (!tif) throw std::logic_error("TiffWriter is finished");
        if (tiling) throw std::logic_error("TiffWriter cannot mix pages and tiles");
        if (pagesWritten >= options.pages) throw std::logic_error("TiffWriter has written all its pages");
        if (pagesWritten) {
            if (!TIFFWriteDirectory(tif.get())) throw std::runtime_error("writing a TIFF image failed");
            tags();
        }
    }
    // `data` null: zeros.
    void strips(const std::uint8_t* data) const { strips(data, rows, cols); }
    void strips(const std::uint8_t* data, std::int64_t rows, std::int64_t cols) const
    {
        const std::size_t line = std::size_t(cols) * pixel;
        const auto perStrip = std::clamp<std::int64_t>(std::int64_t(kStripBytes / line), 1, rows);
        TIFFSetField(tif.get(), TIFFTAG_ROWSPERSTRIP, std::uint32_t(perStrip));
        // libtiff predictors can difference a caller's buffer in place. Never
        // pass const input directly, even for full strips or explicit tiles.
        std::vector<std::uint8_t> scratch(!data || predict ? std::size_t(perStrip) * line : 0);
        for (std::int64_t r = 0; r < rows; r += perStrip) {
            const auto height = std::min(perStrip, rows - r);
            auto* from = scratch.data();
            if (data) {
                const auto* src = data + std::size_t(r) * line;
                if (predict) std::copy_n(src, std::size_t(height) * line, from);
                else from = const_cast<std::uint8_t*>(src);
            }
            if (TIFFWriteEncodedStrip(tif.get(), std::uint32_t(r / perStrip), from, tmsize_t(std::size_t(height) * line)) < 0)
                throw std::runtime_error("writing a TIFF image failed");
        }
    }
    void copyTile(std::vector<std::uint8_t>& out, const std::uint8_t* data, std::int64_t lines, std::int64_t width, std::size_t stride) const
    {
        copyTile(out, data, lines, width, stride, tile);
    }
    void copyTile(std::vector<std::uint8_t>& out, const std::uint8_t* data, std::int64_t lines, std::int64_t width, std::size_t stride, std::array<int, 2> side) const
    {
        std::fill(out.begin(), out.end(), std::uint8_t(0));
        for (std::int64_t y = 0; y < lines; ++y)
            std::copy_n(data + std::size_t(y) * stride, std::size_t(width) * pixel, out.data() + std::size_t(y) * std::size_t(side[1]) * pixel);
    }
    // A whole image of height x width in tiles of `side` (already capped to it).
    void tiles(const std::uint8_t* bytes, std::int64_t height, std::int64_t width, std::array<int, 2> side)
    {
        const std::size_t line = std::size_t(width) * pixel;
        tileTags(side);
        std::vector<std::uint8_t> buffer(std::size_t(side[0]) * std::size_t(side[1]) * pixel);
        for (std::int64_t r = 0; r < height; r += side[0])
            for (std::int64_t c = 0; c < width; c += side[1]) {
                copyTile(buffer, bytes + std::size_t(r) * line + std::size_t(c) * pixel, std::min<std::int64_t>(side[0], height - r), std::min<std::int64_t>(side[1], width - c), line, side);
                encodeTile(r, c, buffer.data(), side);
            }
    }
};

TiffWriter::TiffWriter(std::filesystem::path path, const std::string& dtype, std::int64_t rows, std::int64_t cols, std::int64_t channels, TiffOptions options)
    : state_(std::make_unique<State>())
{
    auto& s = *state_;
    s.sample = sampleOf(dtype);
    s.dtype = dtype;
    s.compression = compressionOf(options.compression);
    s.predict = options.compression == "zstd-predictor" || options.compression == "deflate-predictor";
    if (rows <= 0 || cols <= 0 || channels <= 0 || rows >= (1LL << 31) || cols >= (1LL << 31) || channels > 4)
        throw std::invalid_argument("TiffWriter needs positive rows and columns and up to 4 channels");
    if (options.pages <= 0) throw std::invalid_argument("TiffWriter needs at least one page");
    if (options.overviews < 0 || options.overviewSide < 0) throw std::invalid_argument("TiffWriter overviews and overviewSide cannot be negative");
    s.rows = rows;
    s.cols = cols;
    s.channels = channels;
    s.pixel = std::size_t(channels) * s.sample.bits / 8;
    const auto requested = options.tile.value_or(std::array<int, 2>{256, 256});
    s.tile = {tileSide(requested[0], 1 << 30), tileSide(requested[1], 1 << 30)};
    s.options = std::move(options);
    s.path = std::move(path);
    if (s.path.has_parent_path()) std::filesystem::create_directories(s.path.parent_path());
    s.temporary = utf8Path(temporary_path(utf8String(s.path)));
    auto bytes = std::size_t(s.options.pages) * std::size_t(rows) * std::size_t(cols) * s.pixel;
    if (s.options.overviews) bytes += bytes / 3 + 1;  // the reduced pages add at most a third
    // Large output, or compressed output that may not shrink, needs 64-bit offsets.
#ifdef _WIN32
    s.tif.reset(TIFFOpenW(s.temporary.c_str(), bytes >= (1ULL << 31) ? "w8" : "w"));
#else
    s.tif.reset(TIFFOpen(s.temporary.c_str(), bytes >= (1ULL << 31) ? "w8" : "w"));
#endif
    if (!s.tif) throw std::runtime_error("cannot create " + utf8String(s.temporary));
    try {
        s.tags();
        if (!s.options.description.empty()) TIFFSetField(s.tif.get(), TIFFTAG_IMAGEDESCRIPTION, s.options.description.c_str());
    } catch (...) {
        abandon();
        throw;
    }
}

TiffWriter::~TiffWriter()
{
    abandon();
}

std::array<int, 2> TiffWriter::tile() const
{
    return state_->tile;
}

const std::string& TiffWriter::dtype() const
{
    return state_->dtype;
}

std::array<std::int64_t, 3> TiffWriter::shape() const
{
    return {state_->rows, state_->cols, state_->channels};
}

void TiffWriter::writePage(const void* data, const std::string& name)
{
    auto& s = *state_;
    s.nextPage();
    if (!name.empty()) TIFFSetField(s.tif.get(), TIFFTAG_PAGENAME, name.c_str());
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    if (s.options.tile && s.rows >= 16 && s.cols >= 16) {
        s.tile = {tileSide(s.tile[0], s.rows), tileSide(s.tile[1], s.cols)};
        s.tiles(bytes, s.rows, s.cols, s.tile);
    } else {
        s.strips(bytes);
    }
    ++s.pagesWritten;
}

void TiffWriter::writeBlankPage()
{
    auto& s = *state_;
    s.nextPage();
    s.strips(nullptr);
    ++s.pagesWritten;
}

void TiffWriter::writeTile(std::int64_t row, std::int64_t col, const void* data, std::int64_t rows, std::int64_t cols)
{
    auto& s = *state_;
    if (!s.tif) throw std::logic_error("TiffWriter is finished");
    if (s.options.pages != 1 || s.pagesWritten) throw std::logic_error("TiffWriter writes tiles of a single page only");
    if (row < 0 || col < 0 || row >= s.rows || col >= s.cols || row % s.tile[0] || col % s.tile[1])
        throw std::invalid_argument("TiffWriter tile position is outside the image or not aligned to the tile grid");
    if (rows <= 0 || cols <= 0 || rows > s.tile[0] || cols > s.tile[1]) throw std::invalid_argument("TiffWriter tile is larger than the tile size");
    if (!s.tiling) {
        s.tileTags();
        s.tiling = true;
        s.written.assign(std::size_t(TIFFNumberOfTiles(s.tif.get())), false);
    }
    const auto index = std::size_t(row / s.tile[0]) * std::size_t((s.cols + s.tile[1] - 1) / s.tile[1]) + std::size_t(col / s.tile[1]);
    if (s.written[index]) throw std::logic_error("TiffWriter tile written twice");
    if (!s.predict && rows == s.tile[0] && cols == s.tile[1]) {
        s.encodeTile(row, col, static_cast<const std::uint8_t*>(data));
    } else {
        std::vector<std::uint8_t> tile(std::size_t(s.tile[0]) * std::size_t(s.tile[1]) * s.pixel);
        s.copyTile(tile, static_cast<const std::uint8_t*>(data), rows, cols, std::size_t(cols) * s.pixel);
        s.encodeTile(row, col, tile.data());
    }
    s.written[index] = true;
}

void TiffWriter::writeReducedPage(const void* data, std::int64_t rows, std::int64_t cols)
{
    auto& s = *state_;
    if (!s.tif) throw std::logic_error("TiffWriter is finished");
    if (s.tiling) throw std::logic_error("TiffWriter writes reduced pages after whole pages only");
    if (s.pagesWritten != s.options.pages) throw std::logic_error("TiffWriter writes reduced pages after all its pages");
    if (rows <= 0 || cols <= 0 || rows >= (1LL << 31) || cols >= (1LL << 31)) throw std::invalid_argument("TiffWriter reduced page needs positive rows and columns");
    if (!TIFFWriteDirectory(s.tif.get())) throw std::runtime_error("writing a TIFF image failed");
    s.tags(rows, cols, false);
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    if (s.options.tile && rows >= 16 && cols >= 16) {
        const auto requested = s.options.overviewTile.value_or(*s.options.tile);
        s.tiles(bytes, rows, cols, {tileSide(requested[0], rows), tileSide(requested[1], cols)});
    } else {
        s.strips(bytes, rows, cols);
    }
}

void TiffWriter::finish()
{
    auto& s = *state_;
    if (!s.tif) throw std::logic_error("TiffWriter is finished");
    if (s.tiling) {
        std::vector<std::uint8_t> zeros(std::size_t(s.tile[0]) * std::size_t(s.tile[1]) * s.pixel);
        const auto across = std::size_t((s.cols + s.tile[1] - 1) / s.tile[1]);
        for (std::size_t i = 0; i < s.written.size(); ++i)
            if (!s.written[i]) s.encodeTile(std::int64_t(i / across) * s.tile[0], std::int64_t(i % across) * s.tile[1], zeros.data());
    } else if (s.pagesWritten != s.options.pages) {
        throw std::logic_error("TiffWriter finished with " + std::to_string(s.pagesWritten) + " of " + std::to_string(s.options.pages) + " pages");
    }
    if (!TIFFFlush(s.tif.get())) throw std::runtime_error("writing a TIFF image failed");
    s.tif.reset();
    vcr::files::replaceFile(s.temporary, s.path);
}

void TiffWriter::abandon()
{
    auto& s = *state_;
    if (!s.tif) return;
    s.tif.reset();
    std::error_code ignored;
    std::filesystem::remove(s.temporary, ignored);
}

bool tiffCanWrite(const std::string& compression)
{
    const auto scheme = schemeOf(compression);
    return scheme && TIFFIsCODECConfigured(scheme);
}

void writeTiff(const std::filesystem::path& path, const void* data, const std::string& dtype, std::int64_t rows, std::int64_t cols, std::int64_t channels, const TiffOptions& options)
{
    if (options.overviews && options.pages != 1) throw std::invalid_argument("TIFF overviews need a single page");
    if (options.overviews && (dtype == "<u8" || dtype == "<i8")) throw std::invalid_argument("TIFF overviews do not support dtype " + dtype);
    TiffWriter writer(path, dtype, rows, cols, channels, options);
    const std::size_t page = std::size_t(rows) * std::size_t(cols) * std::size_t(channels) * sampleOf(dtype).bits / 8;
    for (std::int64_t i = 0; i < options.pages; ++i) writer.writePage(static_cast<const std::uint8_t*>(data) + std::size_t(i) * page);
    std::vector<std::uint8_t> level;
    const void* previous = data;
    for (int k = 0; k < options.overviews; ++k) {
        auto next = halve(dtype, previous, rows, cols, channels);
        rows = (rows + 1) / 2;
        cols = (cols + 1) / 2;
        level = std::move(next);
        previous = level.data();
        writer.writeReducedPage(previous, rows, cols);
        if (std::max(rows, cols) <= options.overviewSide) break;
    }
    writer.finish();
}

}  // namespace vcr::sources
