#include "vc_tomography/notebook.hpp"
#include "vc_tomography/common.hpp"
#include "vc_reader/image_write.hpp"
#include "vc_reader/source_reader.hpp"
#include <tiffio.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <memory>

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
};
}  // namespace

Catalog discover(const std::string& root) {
    const Scan scan{fs::absolute(root).lexically_normal()};
    if (!scan.folder(scan.root)) throw Error("notebook: expected a directory: " + root);
    Catalog out;
    const auto experiments = scan.root / "experiments";
    if (scan.folder(experiments)) {
        for (const auto& entry : fs::directory_iterator(experiments)) {
            if (!visible(entry) || !entry.is_directory()) continue;
            auto e = scan.read(entry.path());
            if (!e.page.empty() || !e.images.empty() || !e.previews.empty() || !e.notes.empty())
                out.experiments.push_back(std::move(e));
        }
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

void write_image(const std::string& path, const void* data, const std::string& dtype,
                 std::int64_t rows, std::int64_t cols, int channels, std::optional<double> pixel_um) {
    const auto ext = lower(fs::path(path).extension().string());
    if (!data || rows <= 0 || cols <= 0) throw Error("expected a nonempty image");
    const vcr::sources::ImageView image{data, dtype, rows, cols, channels};
    if (ext == ".png") {
        if (dtype != "|u1" || pixel_um)
            throw Error("PNG previews require uint8 without pixel size. Save quantitative data as TIFF.");
        vcr::sources::writeImage(path, image);
        return;
    }
    if (ext != ".tif" && ext != ".tiff") throw Error("use .tif for measurements or .png for previews");
    if (channels != 1) throw Error("expected a single-channel TIFF slice");
    if (pixel_um && (!std::isfinite(*pixel_um) || *pixel_um <= 0)) throw Error("expected a positive pixel size");
    vcr::sources::TiffOptions options;
    options.compression = TIFFIsCODECConfigured(COMPRESSION_ZSTD) ? "zstd-predictor" : "deflate-predictor";
    options.tile = {512, 512};
    options.pixelUm = pixel_um;
    vcr::sources::writeTiff(path, image, options);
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
    // ImageFile does not expose the TIFF codec and predictor tags.
    std::unique_ptr<TIFF, decltype(&TIFFClose)> t(TIFFOpen(path.c_str(), "r"), TIFFClose);
    if (!t) throw Error("cannot read TIFF header");
    auto tag = [&](ttag_t id) {
        std::uint16_t value{};
        if (!TIFFGetFieldDefaulted(t.get(), id, &value)) throw Error("missing TIFF tag");
        return value;
    };
    if (!TIFFLastDirectory(t.get()) || tag(TIFFTAG_SAMPLESPERPIXEL) != 1 ||
        tag(TIFFTAG_PHOTOMETRIC) != PHOTOMETRIC_MINISBLACK)
        throw Error("expected one grayscale slice per TIFF");
    const auto codec = tag(TIFFTAG_COMPRESSION);
    if (codec != COMPRESSION_ZSTD && codec != COMPRESSION_ADOBE_DEFLATE && codec != COMPRESSION_DEFLATE)
        throw Error("TIFF requires Zstd or Deflate compression with a lossless predictor");
    if (!TIFFIsCODECConfigured(codec)) throw Error("unavailable TIFF codec");
    const auto format = tag(TIFFTAG_SAMPLEFORMAT);
    const auto bits = tag(TIFFTAG_BITSPERSAMPLE);
    const bool floating = format == SAMPLEFORMAT_IEEEFP;
    const bool integer = format == SAMPLEFORMAT_UINT || format == SAMPLEFORMAT_INT;
    if (!(floating && (bits == 32 || bits == 64)) &&
        !(integer && (bits == 8 || bits == 16 || bits == 32 || bits == 64)))
        throw Error("expected integer or floating-point TIFF samples");
    if (tag(TIFFTAG_PREDICTOR) != (floating ? PREDICTOR_FLOATINGPOINT : PREDICTOR_HORIZONTAL))
        throw Error("TIFF requires the lossless predictor for its sample type");
}
}  // namespace vc_tomography::notebook
