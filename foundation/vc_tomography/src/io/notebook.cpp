#include "vc_tomography/notebook.hpp"
#include "vc_tomography/common.hpp"
#include "vc_reader/image_write.hpp"
#include "vc_reader/source_reader.hpp"
#include <tiffio.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <iomanip>
#include <unistd.h>

namespace vc_tomography::notebook {
namespace {
namespace fs = std::filesystem;
using Paths = std::vector<std::string>;

std::string lower(std::string s) {
    for (auto& c : s)
        if ('A' <= c && c <= 'Z') c += 'a' - 'A';
    return s;
}

enum class Kind { Document, Image, Table, Other };

Kind kind(const fs::path& p) {
    const auto ext = lower(p.extension().string());
    if (ext == ".md" || ext == ".ipynb") return Kind::Document;
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".gif" ||
        ext == ".bmp" || ext == ".avif" || ext == ".heic" || ext == ".jxl" || ext == ".jp2" ||
        ext == ".tif" || ext == ".tiff") return Kind::Image;
    if (ext == ".csv" || ext == ".json") return Kind::Table;
    return Kind::Other;
}

bool visible(const fs::directory_entry& entry) {
    return !entry.path().filename().string().starts_with('.') && !entry.is_symlink();
}

std::int64_t modified(const fs::path& path) {
    const auto t = fs::last_write_time(path);
    // file_clock can have an epoch other than Unix, notably in libstdc++.
    using namespace std::chrono;
    return duration_cast<nanoseconds>(fs::file_time_type::clock::to_sys(t).time_since_epoch()).count();
}

struct Scan {
    fs::path root;

    bool folder(const fs::path& dir) const {
        return fs::is_directory(fs::symlink_status(dir));
    }
    std::string name(const fs::path& p) const {
        return p.lexically_relative(root).generic_string();
    }

    void collect(const fs::path& dir, Kind filter, Paths& paths) const {
        if (!folder(dir)) return;
        for (fs::recursive_directory_iterator it(dir), end; it != end; ++it) {
            if (!visible(*it)) {
                it.disable_recursion_pending();
            } else if (it->is_regular_file()) {
                // Everything published under images/ or previews/ must pass
                // the image check. Ignore vc_reader atomic writes in progress.
                if (filter == Kind::Image) {
                    const auto file = it->path().filename().string();
                    const auto pos = file.rfind(".tmp.");
                    if (pos != std::string::npos && file.find_first_not_of("0123456789.", pos + 5) == std::string::npos)
                        continue;
                } else if (kind(it->path()) != filter) {
                    continue;
                }
                paths.push_back(name(it->path()));
            }
        }
    }

    Experiment read(const fs::path& dir, bool index_only = false) const {
        Experiment e;
        e.directory = name(dir);
        for (const auto& f : fs::directory_iterator(dir)) {
            if (!visible(f) || !f.is_regular_file()) continue;
            if (kind(f.path()) == Kind::Document) e.notes.push_back(name(f.path()));
            if (!index_only && kind(f.path()) == Kind::Image) e.images.push_back(name(f.path()));
        }
        std::sort(e.notes.begin(), e.notes.end());
        const auto priority = [](const std::string& path) {
            const auto file = lower(fs::path(path).filename().string());
            if (file == "notebook.ipynb") return 0;
            if (file == "experiment.ipynb") return 1;
            if (file.ends_with(".ipynb")) return 2;
            if (file == "readme.md") return 3;
            return 4;
        };
        if (!e.notes.empty()) {
            auto page = std::min_element(e.notes.begin(), e.notes.end(), [&](const auto& a, const auto& b) {
                return priority(a) < priority(b);
            });
            e.page = *page;
            e.notes.erase(page);
            e.modified_ns = modified(root / e.page);
        }
        collect(dir / "notes", Kind::Document, e.notes);
        if (!index_only) {
            collect(dir / "images", Kind::Image, e.images);
            collect(dir / "previews", Kind::Image, e.previews);
            collect(dir / "results", Kind::Table, e.results);
        }
        if (e.page.empty())
            for (const auto& path : e.images) e.modified_ns = std::max(e.modified_ns, modified(root / path));
        for (auto* items : {&e.images, &e.previews, &e.notes, &e.results}) std::sort(items->begin(), items->end());
        return e;
    }

    void studies(const fs::path& dir, std::vector<Experiment>& out, const std::string& family = {}) const {
        for (const auto& child : fs::directory_iterator(dir)) {
            if (!visible(child) || !child.is_directory()) continue;
            const auto leaf = child.path().filename().string();
            // An unfinished flat experiment may already have inputs and run logs.
            // Never interpret these directories as studies in their own right.
            if (!family.empty() && (leaf == "data" || leaf == "runs" || leaf == "scripts" ||
                leaf == "images" || leaf == "previews" || leaf == "results" || leaf == "notes")) continue;
            auto e = read(child.path());
            if (!e.page.empty() || !e.images.empty() || !e.previews.empty() || !e.notes.empty()) {
                e.family = family;
                out.push_back(std::move(e));
            } else if (family.empty()) {
                studies(child.path(), out, leaf);
            }
        }
    }
};
}  // namespace

Catalog discover(const std::string& root) {
    const Scan scan{fs::absolute(root).lexically_normal()};
    if (!scan.folder(scan.root)) throw Error("notebook: expected a directory: " + root);
    Catalog out;
    const auto experiments = scan.root / "experiments";
    if (scan.folder(experiments)) {
        scan.studies(experiments, out.experiments);
        std::sort(out.experiments.begin(), out.experiments.end(),
                  [](const Experiment& a, const Experiment& b) { return a.directory < b.directory; });
    }
    auto top = scan.read(scan.root, !out.experiments.empty());
    if (out.experiments.empty()) {
        if (!top.page.empty() || !top.notes.empty() || !top.images.empty() || !top.previews.empty())
            out.experiments.push_back(std::move(top));
    } else {
        out.page = std::move(top.page);
        out.notes = std::move(top.notes);
    }
    return out;
}

struct DtypeInfo {
    std::uint16_t format = 0;
    std::uint16_t bits = 0;
    std::size_t bytes = 0;
    bool is_float = false;
    std::string typestr;
};

DtypeInfo parse_dtype(const std::string& dtype) {
    if (dtype == "|u1" || dtype == "<u1" || dtype == "=u1") return {SAMPLEFORMAT_UINT, 8, 1, false, "|u1"};
    if (dtype == "|i1" || dtype == "<i1" || dtype == "=i1") return {SAMPLEFORMAT_INT, 8, 1, false, "|i1"};
    if (dtype == "<u2" || dtype == "=u2") return {SAMPLEFORMAT_UINT, 16, 2, false, "<u2"};
    if (dtype == "<i2" || dtype == "=i2") return {SAMPLEFORMAT_INT, 16, 2, false, "<i2"};
    if (dtype == "<u4" || dtype == "=u4") return {SAMPLEFORMAT_UINT, 32, 4, false, "<u4"};
    if (dtype == "<i4" || dtype == "=i4") return {SAMPLEFORMAT_INT, 32, 4, false, "<i4"};
    if (dtype == "<f4" || dtype == "=f4") return {SAMPLEFORMAT_IEEEFP, 32, 4, true, "<f4"};
    if (dtype == "<f8" || dtype == "=f8") return {SAMPLEFORMAT_IEEEFP, 64, 8, true, "<f8"};
    throw Error("unsupported TIFF dtype: " + dtype);
}

std::string dtype_from_tiff(std::uint16_t format, std::uint16_t bits) {
    if (format == SAMPLEFORMAT_UINT && bits == 8) return "|u1";
    if (format == SAMPLEFORMAT_INT && bits == 8) return "|i1";
    if (format == SAMPLEFORMAT_UINT && bits == 16) return "<u2";
    if (format == SAMPLEFORMAT_INT && bits == 16) return "<i2";
    if (format == SAMPLEFORMAT_UINT && bits == 32) return "<u4";
    if (format == SAMPLEFORMAT_INT && bits == 32) return "<i4";
    if (format == SAMPLEFORMAT_IEEEFP && bits == 32) return "<f4";
    if (format == SAMPLEFORMAT_IEEEFP && bits == 64) return "<f8";
    throw Error("unsupported TIFF sample format/bits");
}

template <typename T>
std::vector<std::uint8_t> downsample_2x_typed(const void* src_void, std::int64_t h, std::int64_t w) {
    const auto* src = static_cast<const T*>(src_void);
    const std::int64_t oh = (h + 1) / 2;
    const std::int64_t ow = (w + 1) / 2;
    std::vector<std::uint8_t> out_bytes(static_cast<std::size_t>(oh * ow) * sizeof(T));
    auto* dst = reinterpret_cast<T*>(out_bytes.data());
    for (std::int64_t y = 0; y < oh; ++y) {
        const std::int64_t y0 = 2 * y;
        const std::int64_t y1 = std::min(y0 + 1, h - 1);
        const bool two_y = (y1 != y0);
        const T* r0 = src + y0 * w;
        const T* r1 = src + y1 * w;
        T* out = dst + y * ow;
        for (std::int64_t x = 0; x < ow; ++x) {
            const std::int64_t x0 = 2 * x;
            const std::int64_t x1 = std::min(x0 + 1, w - 1);
            const bool two_x = (x1 != x0);
            if constexpr (std::is_floating_point_v<T>) {
                double sum = 0.0;
                int n = 0;
                auto add = [&](T v) {
                    if (std::isfinite(static_cast<double>(v))) {
                        sum += static_cast<double>(v);
                        ++n;
                    }
                };
                add(r0[x0]);
                if (two_x) add(r0[x1]);
                if (two_y) {
                    add(r1[x0]);
                    if (two_x) add(r1[x1]);
                }
                out[x] = n ? static_cast<T>(sum / n) : r0[x0];
            } else {
                double sum = static_cast<double>(r0[x0]);
                int n = 1;
                if (two_x) { sum += static_cast<double>(r0[x1]); ++n; }
                if (two_y) {
                    sum += static_cast<double>(r1[x0]); ++n;
                    if (two_x) { sum += static_cast<double>(r1[x1]); ++n; }
                }
                out[x] = static_cast<T>(std::llround(sum / n));
            }
        }
    }
    return out_bytes;
}

std::vector<std::uint8_t> downsample_2x(const void* src, const DtypeInfo& di, std::int64_t h, std::int64_t w) {
    if (di.typestr == "|u1") return downsample_2x_typed<std::uint8_t>(src, h, w);
    if (di.typestr == "|i1") return downsample_2x_typed<std::int8_t>(src, h, w);
    if (di.typestr == "<u2") return downsample_2x_typed<std::uint16_t>(src, h, w);
    if (di.typestr == "<i2") return downsample_2x_typed<std::int16_t>(src, h, w);
    if (di.typestr == "<u4") return downsample_2x_typed<std::uint32_t>(src, h, w);
    if (di.typestr == "<i4") return downsample_2x_typed<std::int32_t>(src, h, w);
    if (di.typestr == "<f4") return downsample_2x_typed<float>(src, h, w);
    if (di.typestr == "<f8") return downsample_2x_typed<double>(src, h, w);
    throw Error("unsupported dtype for pyramid downsampling: " + di.typestr);
}

void write_tiff_ifd(TIFF* t, const void* data, const DtypeInfo& di, std::int64_t rows, std::int64_t cols,
                    std::uint32_t subfiletype, std::uint32_t tile_pref,
                    std::optional<double> pixel_um, const std::string& description) {
    const std::uint16_t codec = TIFFIsCODECConfigured(COMPRESSION_ZSTD) ? COMPRESSION_ZSTD : COMPRESSION_ADOBE_DEFLATE;
    const std::uint16_t predictor = di.is_float ? PREDICTOR_FLOATINGPOINT : PREDICTOR_HORIZONTAL;
    TIFFSetField(t, TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(cols));
    TIFFSetField(t, TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(rows));
    TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, std::uint16_t{1});
    TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, di.bits);
    TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, di.format);
    TIFFSetField(t, TIFFTAG_PHOTOMETRIC, std::uint16_t{PHOTOMETRIC_MINISBLACK});
    TIFFSetField(t, TIFFTAG_PLANARCONFIG, std::uint16_t{PLANARCONFIG_CONTIG});
    TIFFSetField(t, TIFFTAG_SUBFILETYPE, subfiletype);
    TIFFSetField(t, TIFFTAG_COMPRESSION, codec);
    TIFFSetField(t, TIFFTAG_PREDICTOR, predictor);
    if (pixel_um) {
        const float res = static_cast<float>(10000.0 / *pixel_um);
        TIFFSetField(t, TIFFTAG_XRESOLUTION, res);
        TIFFSetField(t, TIFFTAG_YRESOLUTION, res);
        TIFFSetField(t, TIFFTAG_RESOLUTIONUNIT, std::uint16_t{RESUNIT_CENTIMETER});
    }
    if (!description.empty()) {
        TIFFSetField(t, TIFFTAG_IMAGEDESCRIPTION, description.c_str());
    }

    const auto* base = static_cast<const std::uint8_t*>(data);
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * di.bytes;
    if (std::min(rows, cols) >= 16) {
        std::uint32_t th = static_cast<std::uint32_t>(std::min<std::int64_t>(tile_pref, rows));
        std::uint32_t tw = static_cast<std::uint32_t>(std::min<std::int64_t>(tile_pref, cols));
        th = std::max<std::uint32_t>(16, (th / 16) * 16);
        tw = std::max<std::uint32_t>(16, (tw / 16) * 16);
        TIFFSetField(t, TIFFTAG_TILEWIDTH, tw);
        TIFFSetField(t, TIFFTAG_TILELENGTH, th);
        std::vector<std::uint8_t> tile_buf(static_cast<std::size_t>(th) * tw * di.bytes);
        for (std::int64_t ty = 0; ty < rows; ty += th) {
            const std::int64_t rh = std::min<std::int64_t>(th, rows - ty);
            for (std::int64_t tx = 0; tx < cols; tx += tw) {
                const std::int64_t rw = std::min<std::int64_t>(tw, cols - tx);
                if (rh < th || rw < tw) std::memset(tile_buf.data(), 0, tile_buf.size());
                const std::size_t copy_bytes = static_cast<std::size_t>(rw) * di.bytes;
                for (std::int64_t r = 0; r < rh; ++r) {
                    std::memcpy(tile_buf.data() + static_cast<std::size_t>(r) * tw * di.bytes,
                                base + static_cast<std::size_t>(ty + r) * row_bytes + static_cast<std::size_t>(tx) * di.bytes,
                                copy_bytes);
                }
                if (TIFFWriteTile(t, tile_buf.data(), static_cast<std::uint32_t>(tx),
                                  static_cast<std::uint32_t>(ty), 0, 0) < 0)
                    throw Error("failed to write TIFF tile");
            }
        }
    } else {
        TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, static_cast<std::uint32_t>(rows));
        std::vector<std::uint8_t> line(row_bytes);
        for (std::int64_t r = 0; r < rows; ++r) {
            std::memcpy(line.data(), base + static_cast<std::size_t>(r) * row_bytes, row_bytes);
            if (TIFFWriteScanline(t, line.data(), static_cast<std::uint32_t>(r), 0) < 0)
                throw Error("failed to write TIFF scanline");
        }
    }
    if (!TIFFWriteDirectory(t)) throw Error("failed to finalize TIFF directory");
}

void parse_description_scale_offset(TIFF* t, std::optional<double>& scale, std::optional<double>& offset) {
    char* desc_c = nullptr;
    if (!TIFFGetField(t, TIFFTAG_IMAGEDESCRIPTION, &desc_c) || !desc_c) return;
    const std::string desc(desc_c);
    if (desc.find("vc_tomography") == std::string::npos) return;
    auto extract = [&](const char* key) -> std::optional<double> {
        const auto pos = desc.find(key);
        if (pos == std::string::npos) return std::nullopt;
        const char* p = desc.c_str() + pos + std::strlen(key);
        while (*p == ' ' || *p == '\t' || *p == ':') ++p;
        char* end = nullptr;
        const double val = std::strtod(p, &end);
        if (end != p && std::isfinite(val)) return val;
        return std::nullopt;
    };
    if (auto s = extract("\"scale\""); s && *s > 0) scale = *s;
    if (auto o = extract("\"offset\"")) offset = *o;
}

void validate_tiff_directory(TIFF* t, std::uint16_t& format_out, std::uint16_t& bits_out,
                             std::uint32_t& w_out, std::uint32_t& h_out, std::uint32_t& subfiletype_out) {
    auto tag16 = [&](ttag_t id) {
        std::uint16_t value{};
        if (!TIFFGetFieldDefaulted(t, id, &value)) throw Error("missing TIFF tag");
        return value;
    };
    auto tag32 = [&](ttag_t id) {
        std::uint32_t value{};
        if (!TIFFGetFieldDefaulted(t, id, &value)) throw Error("missing TIFF tag");
        return value;
    };
    if (tag16(TIFFTAG_SAMPLESPERPIXEL) != 1 || tag16(TIFFTAG_PHOTOMETRIC) != PHOTOMETRIC_MINISBLACK)
        throw Error("expected one grayscale slice per TIFF");
    const auto codec = tag16(TIFFTAG_COMPRESSION);
    if (codec != COMPRESSION_ZSTD && codec != COMPRESSION_ADOBE_DEFLATE && codec != COMPRESSION_DEFLATE)
        throw Error("TIFF requires Zstd or Deflate compression with a lossless predictor");
    if (!TIFFIsCODECConfigured(codec)) throw Error("unavailable TIFF codec");
    const auto format = tag16(TIFFTAG_SAMPLEFORMAT);
    const auto bits = tag16(TIFFTAG_BITSPERSAMPLE);
    const bool floating = format == SAMPLEFORMAT_IEEEFP;
    const bool integer = format == SAMPLEFORMAT_UINT || format == SAMPLEFORMAT_INT;
    if (!(floating && (bits == 32 || bits == 64)) &&
        !(integer && (bits == 8 || bits == 16 || bits == 32 || bits == 64)))
        throw Error("expected integer or floating-point TIFF samples");
    if (tag16(TIFFTAG_PREDICTOR) != (floating ? PREDICTOR_FLOATINGPOINT : PREDICTOR_HORIZONTAL))
        throw Error("TIFF requires the lossless predictor for its sample type");
    format_out = format;
    bits_out = bits;
    w_out = tag32(TIFFTAG_IMAGEWIDTH);
    h_out = tag32(TIFFTAG_IMAGELENGTH);
    subfiletype_out = tag32(TIFFTAG_SUBFILETYPE);
}

void write_image(const std::string& path, const void* data, const std::string& dtype,
                 std::int64_t rows, std::int64_t cols, int channels,
                 std::optional<double> pixel_um, bool pyramid,
                 std::optional<double> scale, std::optional<double> offset) {
    const auto ext = lower(fs::path(path).extension().string());
    if (!data || rows <= 0 || cols <= 0) throw Error("expected a nonempty image");
    const vcr::sources::ImageView image{data, dtype, rows, cols, channels};
    if (ext == ".png") {
        if (dtype != "|u1" || pixel_um || pyramid || scale || offset)
            throw Error("PNG previews require uint8 without pixel size or pyramid/quantization metadata. Save quantitative data as TIFF.");
        vcr::sources::writeImage(path, image);
        return;
    }
    if (ext != ".tif" && ext != ".tiff") throw Error("use .tif for measurements or .png for previews");
    if (channels != 1) throw Error("expected a single-channel TIFF slice");
    if (pixel_um && (!std::isfinite(*pixel_um) || *pixel_um <= 0)) throw Error("expected a positive pixel size");
    if (scale && (!std::isfinite(*scale) || *scale <= 0)) throw Error("expected a positive linear scale");
    if (offset && !std::isfinite(*offset)) throw Error("expected a finite linear offset");

    if (!pyramid && !scale && !offset) {
        vcr::sources::TiffOptions options;
        options.compression = TIFFIsCODECConfigured(COMPRESSION_ZSTD) ? "zstd-predictor" : "deflate-predictor";
        options.tile = {512, 512};
        options.pixelUm = pixel_um;
        vcr::sources::writeTiff(path, image, options);
        return;
    }

    const DtypeInfo di = parse_dtype(dtype);
    std::string desc;
    if (scale || offset) {
        std::ostringstream oss;
        oss << std::setprecision(17) << "{\"vc_tomography\":{";
        bool first = true;
        if (scale) { oss << "\"scale\":" << *scale; first = false; }
        if (offset) { if (!first) oss << ","; oss << "\"offset\":" << *offset; }
        oss << "}}";
        desc = oss.str();
    }

    const fs::path dst(path);
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path());
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp = dst.parent_path() / (".tmp." + dst.filename().string() + "." +
                                              std::to_string(getpid()) + "." + std::to_string(stamp));
    struct Cleanup {
        fs::path p;
        bool active = true;
        ~Cleanup() { if (active) { std::error_code ec; fs::remove(p, ec); } }
    } cleanup{tmp};

    const std::uint64_t est_bytes = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(cols) * di.bytes * (pyramid ? 2 : 1);
    const char* mode = est_bytes > (std::uint64_t{3} << 30) ? "w8" : "w";
    {
        std::unique_ptr<TIFF, decltype(&TIFFClose)> t(TIFFOpen(tmp.c_str(), mode), TIFFClose);
        if (!t) throw Error("cannot open temporary TIFF for writing: " + tmp.string());
        write_tiff_ifd(t.get(), data, di, rows, cols, 0, 512, pixel_um, desc);
        if (pyramid && std::max(rows, cols) >= 32) {
            std::int64_t cur_h = rows, cur_w = cols;
            int cur_step = 1;
            const void* cur_ptr = data;
            std::vector<std::uint8_t> cur_buf;
            while (cur_step < 16 && (cur_step == 1 || std::max(cur_h, cur_w) > 2048)) {
                auto next_buf = downsample_2x(cur_ptr, di, cur_h, cur_w);
                cur_h = (cur_h + 1) / 2;
                cur_w = (cur_w + 1) / 2;
                cur_step *= 2;
                cur_buf = std::move(next_buf);
                cur_ptr = cur_buf.data();
                write_tiff_ifd(t.get(), cur_ptr, di, cur_h, cur_w, FILETYPE_REDUCEDIMAGE, 256, std::nullopt, "");
            }
        }
    }
    fs::rename(tmp, dst);
    cleanup.active = false;
}

Raster read_pyramid_raster(const std::string& path, int step, std::int64_t x, std::int64_t y) {
    std::unique_ptr<TIFF, decltype(&TIFFClose)> t(TIFFOpen(path.c_str(), "r"), TIFFClose);
    if (!t) throw Error("cannot open TIFF: " + path);
    std::uint16_t fmt0 = 0, bits0 = 0;
    std::uint32_t w0 = 0, h0 = 0, sub0 = 0;
    validate_tiff_directory(t.get(), fmt0, bits0, w0, h0, sub0);
    Raster out;
    out.width = w0;
    out.height = h0;
    out.dtype = dtype_from_tiff(fmt0, bits0);
    parse_description_scale_offset(t.get(), out.scale, out.offset);

    struct Level { tdir_t dir; int step; std::int64_t w; std::int64_t h; };
    std::vector<Level> levels;
    levels.push_back({0, 1, static_cast<std::int64_t>(w0), static_cast<std::int64_t>(h0)});
    tdir_t dir = 0;
    int expected_step = 1;
    std::int64_t prev_w = w0, prev_h = h0;
    while (TIFFReadDirectory(t.get())) {
        ++dir;
        std::uint32_t sub = 0, w = 0, h = 0;
        TIFFGetFieldDefaulted(t.get(), TIFFTAG_SUBFILETYPE, &sub);
        TIFFGetFieldDefaulted(t.get(), TIFFTAG_IMAGEWIDTH, &w);
        TIFFGetFieldDefaulted(t.get(), TIFFTAG_IMAGELENGTH, &h);
        if ((sub & FILETYPE_REDUCEDIMAGE) == 0) break;
        const bool ok_ceil = (static_cast<std::int64_t>(w) == (prev_w + 1) / 2 && static_cast<std::int64_t>(h) == (prev_h + 1) / 2);
        const bool ok_floor = (prev_w >= 2 && prev_h >= 2 && static_cast<std::int64_t>(w) == prev_w / 2 && static_cast<std::int64_t>(h) == prev_h / 2);
        if (!ok_ceil && !ok_floor) break;
        expected_step *= 2;
        levels.push_back({dir, expected_step, static_cast<std::int64_t>(w), static_cast<std::int64_t>(h)});
        prev_w = w;
        prev_h = h;
    }

    if (levels.size() <= 1) {
        out.used_pyramid = false;
        return out;
    }

    int req_step = step;
    std::int64_t ext_h = 0, ext_w = 0;
    if (req_step == 0) {
        req_step = 1;
        while (std::max<std::int64_t>(w0, h0) > 2048LL * req_step) req_step *= 2;
        x = 0;
        y = 0;
        ext_h = h0;
        ext_w = w0;
    } else {
        if (req_step != 1 && req_step != 2 && req_step != 4 && req_step != 8 && req_step != 16)
            throw Error("invalid tile step");
        if (x < 0 || x >= static_cast<std::int64_t>(w0) || y < 0 || y >= static_cast<std::int64_t>(h0))
            throw Error("invalid tile");
        ext_h = std::min<std::int64_t>(512LL * req_step, static_cast<std::int64_t>(h0) - y);
        ext_w = std::min<std::int64_t>(512LL * req_step, static_cast<std::int64_t>(w0) - x);
    }

    // Pick coarsest pyramid level <= req_step
    Level chosen = levels[0];
    for (const auto& lv : levels) {
        if (lv.step <= req_step && lv.step > chosen.step) chosen = lv;
    }
    if (!TIFFSetDirectory(t.get(), chosen.dir)) throw Error("failed to select pyramid TIFF directory");

    const std::size_t elem = bits0 / 8;
    const int sub_step = req_step / chosen.step;
    const std::int64_t ly0 = y / chosen.step;
    const std::int64_t lx0 = x / chosen.step;
    const std::int64_t out_rows = (ext_h + req_step - 1) / req_step;
    const std::int64_t out_cols = (ext_w + req_step - 1) / req_step;
    const std::int64_t ly1 = std::min(chosen.h, ly0 + (out_rows - 1) * sub_step + 1);
    const std::int64_t lx1 = std::min(chosen.w, lx0 + (out_cols - 1) * sub_step + 1);

    out.rows = out_rows;
    out.cols = out_cols;
    out.step = req_step;
    out.used_pyramid = true;
    out.bytes.assign(static_cast<std::size_t>(out_rows * out_cols) * elem, 0);

    if (TIFFIsTiled(t.get())) {
        std::uint32_t tw = 0, th = 0;
        TIFFGetField(t.get(), TIFFTAG_TILEWIDTH, &tw);
        TIFFGetField(t.get(), TIFFTAG_TILELENGTH, &th);
        std::vector<std::uint8_t> tbuf(static_cast<std::size_t>(TIFFTileSize(t.get())));
        const std::int64_t ty_start = (ly0 / th) * th;
        const std::int64_t tx_start = (lx0 / tw) * tw;
        for (std::int64_t ty = ty_start; ty < ly1; ty += th) {
            for (std::int64_t tx = tx_start; tx < lx1; tx += tw) {
                if (TIFFReadTile(t.get(), tbuf.data(), static_cast<std::uint32_t>(tx),
                                 static_cast<std::uint32_t>(ty), 0, 0) < 0)
                    throw Error("failed to read pyramid TIFF tile");
                const std::int64_t r_begin = std::max(ly0, ty);
                const std::int64_t r_end = std::min(ly1, ty + static_cast<std::int64_t>(th));
                const std::int64_t c_begin = std::max(lx0, tx);
                const std::int64_t c_end = std::min(lx1, tx + static_cast<std::int64_t>(tw));
                if (sub_step == 1) {
                    const std::size_t copy_bytes = static_cast<std::size_t>(c_end - c_begin) * elem;
                    for (std::int64_t r = r_begin; r < r_end; ++r) {
                        const std::size_t src_off = (static_cast<std::size_t>(r - ty) * tw + static_cast<std::size_t>(c_begin - tx)) * elem;
                        const std::size_t dst_off = (static_cast<std::size_t>(r - ly0) * out_cols + static_cast<std::size_t>(c_begin - lx0)) * elem;
                        std::memcpy(out.bytes.data() + dst_off, tbuf.data() + src_off, copy_bytes);
                    }
                } else {
                    const std::int64_t r_first = r_begin + ((sub_step - (r_begin - ly0) % sub_step) % sub_step);
                    const std::int64_t c_first = c_begin + ((sub_step - (c_begin - lx0) % sub_step) % sub_step);
                    for (std::int64_t r = r_first; r < r_end; r += sub_step) {
                        const std::int64_t orow = (r - ly0) / sub_step;
                        for (std::int64_t c = c_first; c < c_end; c += sub_step) {
                            const std::int64_t ocol = (c - lx0) / sub_step;
                            const std::size_t src_off = (static_cast<std::size_t>(r - ty) * tw + static_cast<std::size_t>(c - tx)) * elem;
                            const std::size_t dst_off = (static_cast<std::size_t>(orow) * out_cols + static_cast<std::size_t>(ocol)) * elem;
                            std::memcpy(out.bytes.data() + dst_off, tbuf.data() + src_off, elem);
                        }
                    }
                }
            }
        }
    } else {
        std::vector<std::uint8_t> sbuf(static_cast<std::size_t>(TIFFScanlineSize(t.get())));
        for (std::int64_t r = ly0; r < ly1; r += sub_step) {
            if (TIFFReadScanline(t.get(), sbuf.data(), static_cast<std::uint32_t>(r), 0) < 0)
                throw Error("failed to read pyramid TIFF scanline");
            const std::int64_t orow = (r - ly0) / sub_step;
            if (sub_step == 1) {
                std::memcpy(out.bytes.data() + static_cast<std::size_t>(orow * out_cols) * elem,
                            sbuf.data() + static_cast<std::size_t>(lx0) * elem,
                            static_cast<std::size_t>(lx1 - lx0) * elem);
            } else {
                for (std::int64_t c = lx0; c < lx1; c += sub_step) {
                    const std::int64_t ocol = (c - lx0) / sub_step;
                    std::memcpy(out.bytes.data() + static_cast<std::size_t>(orow * out_cols + ocol) * elem,
                                sbuf.data() + static_cast<std::size_t>(c) * elem, elem);
                }
            }
        }
    }
    return out;
}

void check_image(const std::string& path) {
    const auto ext = lower(fs::path(path).extension().string());
    if (ext == ".png") {
        using namespace vcr::sources;
        ImageFile png(path, "png", {}, {}, std::make_shared<EncodedFiles>(OptionsFor{}));
        if (png.info().dtype != "|u1") throw Error("PNG previews must be uint8");
        return;
    }
    if (ext != ".tif" && ext != ".tiff") throw Error("expected a lossless TIFF slice or PNG preview");
    std::unique_ptr<TIFF, decltype(&TIFFClose)> t(TIFFOpen(path.c_str(), "r"), TIFFClose);
    if (!t) throw Error("cannot read TIFF header");
    std::uint16_t fmt0 = 0, bits0 = 0;
    std::uint32_t prev_w = 0, prev_h = 0, sub0 = 0;
    validate_tiff_directory(t.get(), fmt0, bits0, prev_w, prev_h, sub0);
    if ((sub0 & FILETYPE_REDUCEDIMAGE) != 0) throw Error("TIFF level 0 must be full resolution");
    while (TIFFReadDirectory(t.get())) {
        std::uint16_t fmt = 0, bits = 0;
        std::uint32_t w = 0, h = 0, sub = 0;
        validate_tiff_directory(t.get(), fmt, bits, w, h, sub);
        if ((sub & FILETYPE_REDUCEDIMAGE) == 0)
            throw Error("expected one grayscale slice per TIFF");
        if (fmt != fmt0 || bits != bits0)
            throw Error("TIFF pyramid overview must match level-0 sample format");
        const bool ok_ceil = (w == (prev_w + 1) / 2 && h == (prev_h + 1) / 2);
        const bool ok_floor = (prev_w >= 2 && prev_h >= 2 && w == prev_w / 2 && h == prev_h / 2);
        if (!ok_ceil && !ok_floor)
            throw Error("TIFF pyramid overview dimensions must halve the previous level");
        prev_w = w;
        prev_h = h;
    }
}
}  // namespace vc_tomography::notebook
