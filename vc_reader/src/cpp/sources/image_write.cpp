#include "vc_reader/publication.hpp"
#include "vc_reader/image_write.hpp"
#include "../chunk_io.hpp"
#include "../rounding.hpp"
#include "../utf8_path.hpp"
#include "../thread_pool.hpp"

#include <tiffio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <exception>
#include <thread>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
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
std::uint16_t compressionOf(const std::string& name)
{
    const std::uint16_t scheme = name == "none" ? COMPRESSION_NONE : name == "lzw" ? COMPRESSION_LZW : name == "deflate" ? COMPRESSION_ADOBE_DEFLATE : name == "packbits" ? COMPRESSION_PACKBITS : name == "zstd" ? COMPRESSION_ZSTD : 0;
    if (!scheme) throw std::invalid_argument("TiffWriter compression must be none, lzw, deflate, packbits or zstd, got " + name);
    if (!TIFFIsCODECConfigured(scheme)) throw std::runtime_error("this libtiff cannot write " + name);
    return scheme;
}
int tileSide(int requested, std::int64_t side)
{
    return std::max(16, (std::min<int>(requested, int(std::min<std::int64_t>(side, 1 << 30))) / 16) * 16);
}
constexpr std::size_t kStripBytes = 256 * 1024;

// An in-memory TIFF file, to encode tiles side by side.
struct MemoryFile {
    std::vector<std::uint8_t> bytes;
    toff_t at = 0;
};
tmsize_t memoryRead(thandle_t h, void* to, tmsize_t n)
{
    auto& f = *static_cast<MemoryFile*>(h);
    const auto k = std::min<std::size_t>(std::size_t(n), f.at < f.bytes.size() ? f.bytes.size() - std::size_t(f.at) : 0);
    std::memcpy(to, f.bytes.data() + f.at, k);
    f.at += k;
    return tmsize_t(k);
}
tmsize_t memoryWrite(thandle_t h, void* from, tmsize_t n)
{
    auto& f = *static_cast<MemoryFile*>(h);
    if (f.at + std::size_t(n) > f.bytes.size()) f.bytes.resize(std::size_t(f.at) + std::size_t(n));
    std::memcpy(f.bytes.data() + f.at, from, std::size_t(n));
    f.at += std::size_t(n);
    return n;
}
toff_t memorySeek(thandle_t h, toff_t offset, int whence)
{
    auto& f = *static_cast<MemoryFile*>(h);
    f.at = whence == SEEK_SET ? offset : whence == SEEK_CUR ? f.at + offset : f.bytes.size() + offset;
    return f.at;
}
int memoryClose(thandle_t) { return 0; }
toff_t memorySize(thandle_t h) { return static_cast<MemoryFile*>(h)->bytes.size(); }
int memoryMap(thandle_t, void**, toff_t*) { return 0; }
void memoryUnmap(thandle_t, void*, toff_t) {}
}  // namespace

struct TiffWriter::State {
    std::filesystem::path path, temporary;
    std::string dtype;
    Sample sample{};
    std::uint16_t compression = COMPRESSION_NONE;
    std::int64_t rows = 0, cols = 0, channels = 1;
    TiffOptions options;
    std::size_t pixel = 0;
    std::array<int, 2> tile{};
    std::int64_t pagesWritten = 0;
    bool tiling = false;
    std::vector<bool> written;  // tiles of the single page
    std::unique_ptr<TIFF, decltype(&TIFFClose)> tif{nullptr, TIFFClose};

    void tags() const { tagsOf(tif.get(), rows, cols); }
    void tagsOf(TIFF* t, std::int64_t height, std::int64_t width) const
    {
        TIFFSetField(t, TIFFTAG_IMAGELENGTH, std::uint32_t(height));
        TIFFSetField(t, TIFFTAG_IMAGEWIDTH, std::uint32_t(width));
        TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, std::uint16_t(channels));
        TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, sample.bits);
        TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, sample.format);
        TIFFSetField(t, TIFFTAG_COMPRESSION, compression);
        TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(t, TIFFTAG_PHOTOMETRIC, channels >= 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
        if (channels == 2 || channels == 4) {
            const std::uint16_t extra[1]{std::uint16_t(options.alpha ? EXTRASAMPLE_UNASSALPHA : EXTRASAMPLE_UNSPECIFIED)};
            TIFFSetField(t, TIFFTAG_EXTRASAMPLES, std::uint16_t(1), extra);
        }
        if (options.pixelUm) {
            const float perCentimeter = float(10000. / *options.pixelUm);
            TIFFSetField(t, TIFFTAG_RESOLUTIONUNIT, RESUNIT_CENTIMETER);
            TIFFSetField(t, TIFFTAG_XRESOLUTION, perCentimeter);
            TIFFSetField(t, TIFFTAG_YRESOLUTION, perCentimeter);
        }
    }
    void tileTags() const
    {
        TIFFSetField(tif.get(), TIFFTAG_TILELENGTH, std::uint32_t(tile[0]));
        TIFFSetField(tif.get(), TIFFTAG_TILEWIDTH, std::uint32_t(tile[1]));
    }
    // A tile encoded on its own (a one-tile TIFF in memory with these tags): its stored bytes.
    std::vector<std::uint8_t> encodedTile(const std::uint8_t* tiled) const
    {
        MemoryFile file;
        std::unique_ptr<TIFF, decltype(&TIFFClose)> t(TIFFClientOpen("tile", "w", &file, memoryRead, memoryWrite, memorySeek, memoryClose, memorySize, memoryMap, memoryUnmap), TIFFClose);
        if (!t) throw std::runtime_error("cannot encode a TIFF tile");
        tagsOf(t.get(), tile[0], tile[1]);
        TIFFSetField(t.get(), TIFFTAG_TILELENGTH, std::uint32_t(tile[0]));
        TIFFSetField(t.get(), TIFFTAG_TILEWIDTH, std::uint32_t(tile[1]));
        if (TIFFWriteEncodedTile(t.get(), 0, const_cast<std::uint8_t*>(tiled), tmsize_t(std::size_t(tile[0]) * std::size_t(tile[1]) * pixel)) < 0)
            throw std::runtime_error("encoding a TIFF tile failed");
        const auto offset = TIFFGetStrileOffset(t.get(), 0), count = TIFFGetStrileByteCount(t.get(), 0);
        if (!count || offset + count > file.bytes.size()) throw std::runtime_error("encoding a TIFF tile failed");
        return {file.bytes.begin() + std::ptrdiff_t(offset), file.bytes.begin() + std::ptrdiff_t(offset + count)};
    }
    void encodeTile(std::int64_t row, std::int64_t col, const std::uint8_t* tiled)
    {
        if (TIFFWriteEncodedTile(tif.get(), TIFFComputeTile(tif.get(), std::uint32_t(col), std::uint32_t(row), 0, 0), const_cast<std::uint8_t*>(tiled), tmsize_t(std::size_t(tile[0]) * std::size_t(tile[1]) * pixel)) < 0)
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
    void strips(const std::uint8_t* data) const
    {
        const std::size_t line = std::size_t(cols) * pixel;
        const auto perStrip = std::clamp<std::int64_t>(std::int64_t(kStripBytes / line), 1, rows);
        TIFFSetField(tif.get(), TIFFTAG_ROWSPERSTRIP, std::uint32_t(perStrip));
        std::vector<std::uint8_t> zeros(data ? 0 : std::size_t(perStrip) * line);
        for (std::int64_t r = 0; r < rows; r += perStrip) {
            const auto height = std::min(perStrip, rows - r);
            auto* from = data ? const_cast<std::uint8_t*>(data) + std::size_t(r) * line : zeros.data();
            if (TIFFWriteEncodedStrip(tif.get(), std::uint32_t(r / perStrip), from, tmsize_t(std::size_t(height) * line)) < 0)
                throw std::runtime_error("writing a TIFF image failed");
        }
    }
    void copyTile(std::vector<std::uint8_t>& out, const std::uint8_t* data, std::int64_t lines, std::int64_t width, std::size_t stride) const
    {
        std::fill(out.begin(), out.end(), std::uint8_t(0));
        for (std::int64_t y = 0; y < lines; ++y)
            std::copy_n(data + std::size_t(y) * stride, std::size_t(width) * pixel, out.data() + std::size_t(y) * std::size_t(tile[1]) * pixel);
    }
};

TiffWriter::TiffWriter(std::filesystem::path path, const std::string& dtype, std::int64_t rows, std::int64_t cols, std::int64_t channels, TiffOptions options)
    : state_(std::make_unique<State>())
{
    auto& s = *state_;
    s.sample = sampleOf(dtype);
    s.dtype = dtype;
    s.compression = compressionOf(options.compression);
    if (rows <= 0 || cols <= 0 || channels <= 0 || rows >= (1LL << 31) || cols >= (1LL << 31) || channels > 4)
        throw std::invalid_argument("TiffWriter needs positive rows and columns and up to 4 channels");
    if (options.pages <= 0) throw std::invalid_argument("TiffWriter needs at least one page");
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
    const auto bytes = std::size_t(s.options.pages) * std::size_t(rows) * std::size_t(cols) * s.pixel;
    // Large output, or compressed output that may not shrink, needs 64-bit offsets.
#ifdef _WIN32
    s.tif.reset(TIFFOpenW(s.temporary.c_str(), bytes >= (1ULL << 31) ? "w8" : "w"));
#else
    s.tif.reset(TIFFOpen(s.temporary.c_str(), bytes >= (1ULL << 31) ? "w8" : "w"));
#endif
    if (!s.tif) throw std::runtime_error("cannot create " + utf8String(s.temporary));
    s.tags();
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
    const std::size_t line = std::size_t(s.cols) * s.pixel;
    if (s.options.tile && s.rows >= 16 && s.cols >= 16) {
        s.tile = {tileSide(s.tile[0], s.rows), tileSide(s.tile[1], s.cols)};
        s.tileTags();
        const std::int64_t across = (s.cols + s.tile[1] - 1) / s.tile[1], count = across * ((s.rows + s.tile[0] - 1) / s.tile[0]);
        const auto tileAt = [&](std::int64_t k, std::vector<std::uint8_t>& tile) {
            const std::int64_t r = (k / across) * s.tile[0], c = (k % across) * s.tile[1];
            s.copyTile(tile, bytes + std::size_t(r) * line + std::size_t(c) * s.pixel, std::min<std::int64_t>(s.tile[0], s.rows - r), std::min<std::int64_t>(s.tile[1], s.cols - c), line);
        };
        const std::size_t tileBytes = std::size_t(s.tile[0]) * std::size_t(s.tile[1]) * s.pixel;
        if (s.compression != COMPRESSION_NONE && count > 1) {
            // Compressed: batches of tiles encoded side by side, written in order.
            const std::int64_t batch = 4 * std::int64_t(bulkPool().size() + 1);
            std::vector<std::vector<std::uint8_t>> encoded(static_cast<std::size_t>(batch));
            for (std::int64_t first = 0; first < count; first += batch) {
                const std::int64_t here = std::min(batch, count - first);
                bulkPool().parallel_for(std::size_t(here), [&](std::size_t k) {
                    std::vector<std::uint8_t> tile(tileBytes);
                    tileAt(first + std::int64_t(k), tile);
                    encoded[k] = s.encodedTile(tile.data());
                });
                for (std::int64_t k = 0; k < here; ++k)
                    if (TIFFWriteRawTile(s.tif.get(), std::uint32_t(first + k), encoded[std::size_t(k)].data(), tmsize_t(encoded[std::size_t(k)].size())) < 0)
                        throw std::runtime_error("writing a TIFF image failed");
            }
        } else {
            std::vector<std::uint8_t> tile(tileBytes);
            for (std::int64_t k = 0; k < count; ++k) {
                tileAt(k, tile);
                s.encodeTile((k / across) * s.tile[0], (k % across) * s.tile[1], tile.data());
            }
        }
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
    if (rows == s.tile[0] && cols == s.tile[1]) {
        s.encodeTile(row, col, static_cast<const std::uint8_t*>(data));
    } else {
        std::vector<std::uint8_t> tile(std::size_t(s.tile[0]) * std::size_t(s.tile[1]) * s.pixel);
        s.copyTile(tile, static_cast<const std::uint8_t*>(data), rows, cols, std::size_t(cols) * s.pixel);
        s.encodeTile(row, col, tile.data());
    }
    s.written[index] = true;
}

void TiffWriter::finish()
{
    auto& s = *state_;
    if (!s.tif) throw std::logic_error("TiffWriter is finished");
    if (s.tiling) {
        const std::vector<std::uint8_t> zeros(std::size_t(s.tile[0]) * std::size_t(s.tile[1]) * s.pixel);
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

void writeTiff(const std::filesystem::path& path, const void* data, const std::string& dtype, std::int64_t rows, std::int64_t cols, std::int64_t channels, const TiffOptions& options)
{
    TiffWriter writer(path, dtype, rows, cols, channels, options);
    const std::size_t page = std::size_t(rows) * std::size_t(cols) * std::size_t(channels) * sampleOf(dtype).bits / 8;
    for (std::int64_t i = 0; i < options.pages; ++i) writer.writePage(static_cast<const std::uint8_t*>(data) + std::size_t(i) * page);
    writer.finish();
}


bool writeTiledTiff(const std::filesystem::path& path, const std::string& dtype, std::int64_t rows, std::int64_t cols, std::array<int, 2> tile,
                    const std::function<void(std::int64_t, std::int64_t, std::uint8_t*)>& fill, std::size_t workers, std::optional<double> pixelUm)
{
#ifdef _WIN32
    return false;
#else
    if constexpr (std::endian::native != std::endian::little) return false;
    const Sample sample = sampleOf(dtype);
    if (rows <= 0 || cols <= 0 || tile[0] < 16 || tile[1] < 16 || tile[0] % 16 || tile[1] % 16) throw std::invalid_argument("writeTiledTiff needs positive rows and columns and tiles of multiples of 16");
    const std::uint64_t th = std::uint64_t(tile[0]), tw = std::uint64_t(tile[1]), down = (std::uint64_t(rows) + th - 1) / th, across = (std::uint64_t(cols) + tw - 1) / tw, tiles = down * across;
    const std::uint64_t bytes = th * tw * sample.bits / 8, header = 16, data = header, ifd = data + tiles * bytes;
    // BigTIFF: the header, the tiles in order, the directory (its entries sorted by tag), the tiles' offsets and byte counts.
    struct Entry { std::uint16_t tag, type; std::uint64_t count, value; };
    const std::uint16_t SHORT = 3, LONG = 4, RATIONAL = 5, LONG8 = 16;
    // The pixel size as TiffWriter tags it: pixels per centimetre, a rational of the finest power of ten that fits.
    std::uint64_t perCentimeter = 0;
    if (pixelUm) {
        const double value = double(float(10000. / *pixelUm));
        std::uint64_t denominator = 1000000000;
        while (denominator > 1 && value * double(denominator) >= 4294967295.) denominator /= 10;
        if (!(value > 0) || value >= 4294967295.) throw std::invalid_argument("writeTiledTiff: pixel size out of range");
        perCentimeter = std::uint64_t(vcr::round_half_even(value * double(denominator))) | denominator << 32;
    }
    const std::uint64_t entries = pixelUm ? 15 : 12, arrays = ifd + 8 + entries * 20 + 8;
    std::vector<Entry> list = {{256, LONG, 1, std::uint64_t(cols)}, {257, LONG, 1, std::uint64_t(rows)}, {258, SHORT, 1, sample.bits}, {259, SHORT, 1, COMPRESSION_NONE},
                               {262, SHORT, 1, PHOTOMETRIC_MINISBLACK}, {277, SHORT, 1, 1}};
    if (pixelUm) list.insert(list.end(), {{282, RATIONAL, 1, perCentimeter}, {283, RATIONAL, 1, perCentimeter}});
    list.push_back({284, SHORT, 1, PLANARCONFIG_CONTIG});
    if (pixelUm) list.push_back({296, SHORT, 1, RESUNIT_CENTIMETER});
    list.insert(list.end(), {{322, LONG, 1, tw}, {323, LONG, 1, th}, {324, LONG8, tiles, arrays}, {325, LONG8, tiles, arrays + 8 * tiles}, {339, SHORT, 1, sample.format}});
    std::vector<std::uint8_t> tail(std::size_t(arrays - ifd + 16 * tiles), 0);
    std::uint8_t* at = tail.data();
    const auto put = [&](std::uint64_t v, int n) { std::memcpy(at, &v, std::size_t(n)); at += n; };
    put(entries, 8);
    for (const auto& e : list) { put(e.tag, 2); put(e.type, 2); put(e.count, 8); put(e.value, 8); }
    put(0, 8);
    for (std::uint64_t i = 0; i < tiles; ++i) put(data + i * bytes, 8);
    for (std::uint64_t i = 0; i < tiles; ++i) put(bytes, 8);
    const std::uint8_t head[16] = {'I', 'I', 43, 0, 8, 0, 0, 0, std::uint8_t(ifd), std::uint8_t(ifd >> 8), std::uint8_t(ifd >> 16), std::uint8_t(ifd >> 24), std::uint8_t(ifd >> 32), std::uint8_t(ifd >> 40), std::uint8_t(ifd >> 48), std::uint8_t(ifd >> 56)};
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    const auto temporary = utf8Path(temporary_path(utf8String(path)));
    const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("cannot create " + utf8String(temporary));
    const auto place = [&](const void* from, std::uint64_t size, std::uint64_t offset) {
        const auto* p = static_cast<const std::uint8_t*>(from);
        while (size) {
            const ssize_t done = ::pwrite(fd, p, std::size_t(size), off_t(offset));
            if (done <= 0) throw std::runtime_error("writing " + utf8String(temporary) + " failed");
            p += done; size -= std::uint64_t(done); offset += std::uint64_t(done);
        }
    };
    try {
        place(head, header, 0);
        place(tail.data(), tail.size(), ifd);
        std::atomic<std::uint64_t> next{0};
        const std::size_t count = std::max<std::size_t>(1, std::min<std::size_t>(workers, tiles));
        std::vector<std::exception_ptr> errors(count);
        std::vector<std::thread> threads;
        for (std::size_t w = 0; w < count; ++w) threads.emplace_back([&, w] {
            try {
                std::vector<std::uint8_t> buffer(bytes);
                for (std::uint64_t i; (i = next++) < tiles;) {
                    fill(std::int64_t(i / across * th), std::int64_t(i % across * tw), buffer.data());
                    place(buffer.data(), bytes, data + i * bytes);
                }
            } catch (...) { errors[w] = std::current_exception(); next = tiles; }
        });
        for (auto& t : threads) t.join();
        for (const auto& e : errors) if (e) std::rethrow_exception(e);
        if (::close(fd)) throw std::runtime_error("writing " + utf8String(temporary) + " failed");
    } catch (...) {
        ::close(fd);
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
    vcr::files::replaceFile(temporary, path);
    return true;
#endif
}

}  // namespace vcr::sources
