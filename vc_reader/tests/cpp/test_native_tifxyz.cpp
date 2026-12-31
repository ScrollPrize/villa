// vcr::tifxyz: a surface written and read back, listing, retargeting, points between vertices.
#include "vc_reader/image_write.hpp"
#include "vc_reader/source_reader.hpp"
#include "vc_reader/tifxyz.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace vcr;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

static tifxyz::Surface plane(int rows, int cols, double scale, const std::string& uuid)
{
    std::vector<float> xyz(std::size_t(rows) * std::size_t(cols) * 3);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            float* p = &xyz[(std::size_t(r) * std::size_t(cols) + std::size_t(c)) * 3];
            p[0] = float(c) * 2 + 10, p[1] = float(r) * 3 + 20, p[2] = 30;
        }
    tifxyz::Metadata metadata;
    metadata.uuid = uuid;
    metadata.scale = {scale, scale};
    metadata.extra = {{"name", "a plane"}};
    return tifxyz::Surface(rows, cols, std::move(xyz), {}, std::move(metadata));
}

// measureSpacing / checkScale: the plane's vertices are 3 voxels apart along rows and 2 along columns.
static void scaleCheck()
{
    auto surface = plane(40, 50, 0.05, "");
    const float* xyz = surface.xyz().data();
    const auto exact = tifxyz::checkScale(xyz, 40, 50, {1.0 / 3, 0.5});
    CHECK(exact.measured.rows && std::abs(*exact.measured.rows - 3) < 1e-9);
    CHECK(exact.measured.cols && std::abs(*exact.measured.cols - 2) < 1e-9);
    CHECK(std::abs(*exact.deviation[0]) < 1e-9 && std::abs(*exact.deviation[1]) < 1e-9);
    // 39 x 50 pairs of 3 and 40 x 49 of 2: the median of both is 2.
    CHECK(exact.measured.both && std::abs(*exact.measured.both - 2) < 1e-9);
    const auto off = tifxyz::checkScale(xyz, 40, 50, {0.25, 0.25});
    CHECK(std::abs(*off.deviation[0] + 0.25) < 1e-9 && std::abs(*off.deviation[1] + 0.5) < 1e-9);

    // Invalid vertices (negative marker, NaN) and zero distances (collapsed vertices) are left out.
    std::vector<float> holes(surface.xyz());
    for (int c = 0; c < 50; c += 2) holes[(std::size_t(7) * 50 + std::size_t(c)) * 3] = -1;
    holes[(std::size_t(8) * 50 + 3) * 3 + 2] = std::nanf("");
    for (int r = 20; r < 40; ++r)
        for (int c = 0; c < 50; ++c) {
            float* p = &holes[(std::size_t(r) * 50 + std::size_t(c)) * 3];
            p[0] = 10, p[1] = 20, p[2] = 30;  // the lower half collapsed onto one point
        }
    const auto collapsed = tifxyz::measureSpacing(holes.data(), 40, 50);
    CHECK(std::abs(*collapsed.rows - 3) < 1e-9 && std::abs(*collapsed.cols - 2) < 1e-9);

    // A row stride (a padded buffer) gives the same result.
    std::vector<float> padded(std::size_t(40) * 52 * 3, 7.0f);
    for (int r = 0; r < 40; ++r) std::copy_n(&xyz[std::size_t(r) * 150], 150, &padded[std::size_t(r) * 156]);
    tifxyz::SpacingOptions options;
    options.rowStride = 52 * 3;
    const auto strided = tifxyz::measureSpacing(padded.data(), 40, 50, options);
    CHECK(std::abs(*strided.rows - 3) < 1e-9 && std::abs(*strided.cols - 2) < 1e-9);

    // The -1 marker rule (QuadSurface): only x == -1 is invalid, so a grid lying at y < 0 still counts, where
    // vertexValid finds no valid vertex. requireFinite changes nothing here because nonfinite distances are skipped
    // either way.
    std::vector<float> marked(surface.xyz());
    for (std::size_t i = 1; i < marked.size(); i += 3) marked[i] -= 1000;
    marked[(std::size_t(9) * 50 + 4) * 3] = -1;
    marked[(std::size_t(11) * 50 + 6) * 3 + 2] = std::nanf("");
    tifxyz::SpacingOptions marker;
    marker.invalidMarker = -1.0f;
    const auto byMarker = tifxyz::measureSpacing(marked.data(), 40, 50, marker);
    CHECK(std::abs(*byMarker.rows - 3) < 1e-9 && std::abs(*byMarker.cols - 2) < 1e-9);
    marker.requireFinite = false;
    const auto byMarkerOnly = tifxyz::measureSpacing(marked.data(), 40, 50, marker);
    CHECK(*byMarker.rows == *byMarkerOnly.rows && *byMarker.cols == *byMarkerOnly.cols && *byMarker.both == *byMarkerOnly.both);
    const auto byDefault = tifxyz::measureSpacing(marked.data(), 40, 50);
    CHECK(!byDefault.rows && !byDefault.cols && !byDefault.both);
    marker.medians = tifxyz::kSpacingRows;
    const auto rowsOnly = tifxyz::measureSpacing(marked.data(), 40, 50, marker);
    CHECK(rowsOnly.rows && *rowsOnly.rows == *byMarker.rows && !rowsOnly.cols && !rowsOnly.both);

    // Only the median over both axes, as vc_grow_seg_from_segments asks: the same value as with all three.
    tifxyz::SpacingOptions bothOnly;
    bothOnly.medians = tifxyz::kSpacingBoth;
    const auto onlyBoth = tifxyz::measureSpacing(holes.data(), 40, 50, bothOnly);
    const auto all = tifxyz::measureSpacing(holes.data(), 40, 50);
    CHECK(!onlyBoth.rows && !onlyBoth.cols && onlyBoth.both && *onlyBoth.both == *all.both);

    // A lattice subsample of a large grid still covers it: the right half is twice as far apart along columns,
    // so a subsample that aliased onto the left columns would report 2.
    const int rows = 300, cols = 4000;
    std::vector<float> wide(std::size_t(rows) * cols * 3);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            float* p = &wide[(std::size_t(r) * cols + std::size_t(c)) * 3];
            p[0] = c < cols / 4 ? float(c) * 2 : float(cols / 4) * 2 + float(c - cols / 4) * 4, p[1] = float(r) * 3, p[2] = 5;
        }
    tifxyz::SpacingOptions lattice;
    lattice.maxPairs = 10000;
    const auto sampled = tifxyz::measureSpacing(wide.data(), rows, cols, lattice);
    CHECK(std::abs(*sampled.cols - 4) < 1e-9 && std::abs(*sampled.rows - 3) < 1e-9);

    // An even number of distances gives the upper of the two middle ones (element n / 2), as
    // vc_grow_seg_from_segments' median did before: one row with column gaps 1 and 3 reports 3.
    const float two[9] = {0, 0, 0, 1, 0, 0, 4, 0, 0};
    const auto even = tifxyz::measureSpacing(two, 1, 3);
    CHECK(even.cols && *even.cols == 3);

    // A large grid that is mostly invalid: only rows 100-109 are valid. The lattice from the grid size (step 11)
    // would step over all of them (rows 99 and 110) and find nothing; the lattice from the valid pairs finds them.
    std::vector<float> sparse(wide.size(), -1.0f);
    for (int r = 100; r < 110; ++r)
        for (int c = 0; c < cols; ++c) {
            float* p = &sparse[(std::size_t(r) * cols + std::size_t(c)) * 3];
            p[0] = float(c) * 2, p[1] = float(r) * 3, p[2] = 5;
        }
    const auto band = tifxyz::measureSpacing(sparse.data(), rows, cols, lattice);
    CHECK(band.rows && std::abs(*band.rows - 3) < 1e-9 && band.cols && std::abs(*band.cols - 2) < 1e-9);

    // Regularly gappy rows: only rows 1 and 2 of every four are valid, so every row pair starts on an odd row.
    // With the default 2^20 pairs the lattice step is 2; visiting only even start rows would measure no rows
    // at all. Rows are 3 apart but the scale claims 2 (+50 %), which must be reported.
    {
        const int gr = 2048, gc = 3072;
        std::vector<float> gappy(std::size_t(gr) * gc * 3, -1.0f);
        for (int r = 0; r < gr; ++r) {
            if (r % 4 != 1 && r % 4 != 2) continue;
            for (int c = 0; c < gc; ++c) {
                float* p = &gappy[(std::size_t(r) * gc + std::size_t(c)) * 3];
                p[0] = float(c) * 2, p[1] = float(r) * 3, p[2] = 5;
            }
        }
        tifxyz::SpacingOptions o;
        o.invalidMarker = -1.0f;
        o.maxPairs = std::int64_t(1) << 20;
        const auto gap = tifxyz::checkScale(gappy.data(), gr, gc, {0.5, 0.5}, o);
        CHECK(gap.measured.rows && std::abs(*gap.measured.rows - 3) < 1e-9);
        CHECK(gap.deviation[0] && std::abs(*gap.deviation[0] - 0.5) < 1e-9);
        CHECK(gap.measured.cols && std::abs(*gap.measured.cols - 2) < 1e-9 && std::abs(*gap.deviation[1]) < 1e-9);
    }

    // Periodic gaps against every lattice step: rows 3 apart and columns 2 apart, the scale claims 2 along both,
    // so rows are +50 % off. Valid rows repeat with period 4 (rows 1-2, or shifted to 2-3) or 3 (rows 2 and 3,
    // so row pairs start only on rows = 2 mod 3), each alone and with every 2nd, 3rd or 4th column removed at
    // every phase. The budget is varied so the lattice step runs from 1 to about 6. Whatever the step, a lattice
    // with a fixed start offset steps over all valid row pairs for some of these masks; every one must still
    // report the row deviation, and columns where column pairs exist.
    {
        const int gr = 240, gc = 360;
        struct RowMask { const char* name; int period; int first, second; };
        const RowMask rowMasks[] = {{"rows 1-2 of 4", 4, 1, 2}, {"rows 2-3 of 4", 4, 2, 3}, {"rows 2-3 of 3", 3, 2, 0}};
        struct ColGap { int period, removed; };  // period 0: no columns removed
        std::vector<ColGap> colGaps{{0, 0}};
        for (const int period : {2, 3, 4})
            for (int removed = 0; removed < period; ++removed) colGaps.push_back({period, removed});
        int cases = 0;
        for (const auto& mask : rowMasks)
            for (const auto& gap : colGaps) {
                std::vector<float> grid(std::size_t(gr) * gc * 3, -1.0f);
                for (int r = 0; r < gr; ++r) {
                    if (r % mask.period != mask.first && r % mask.period != mask.second) continue;
                    for (int c = 0; c < gc; ++c) {
                        if (gap.period && c % gap.period == gap.removed) continue;
                        float* p = &grid[(std::size_t(r) * gc + std::size_t(c)) * 3];
                        p[0] = float(c) * 2, p[1] = float(r) * 3, p[2] = 5;
                    }
                }
                const bool colPairs = gap.period != 2;  // removing every 2nd column leaves no neighbouring columns
                for (const std::int64_t divisor : {1, 3, 5, 8, 12, 18, 26, 36}) {
                    tifxyz::SpacingOptions o;
                    o.invalidMarker = -1.0f;
                    o.maxPairs = std::max<std::int64_t>(1, std::int64_t(gr) * gc / 4 / divisor);
                    const auto check = tifxyz::checkScale(grid.data(), gr, gc, {0.5, 0.5}, o);
                    const bool rowsOk = check.measured.rows && std::abs(*check.measured.rows - 3) < 1e-9 &&
                                        check.deviation[0] && std::abs(*check.deviation[0] - 0.5) < 1e-9;
                    const bool colsOk = colPairs ? check.measured.cols && std::abs(*check.measured.cols - 2) < 1e-9
                                                 : !check.measured.cols;
                    if (!rowsOk || !colsOk)
                        std::fprintf(stderr, "periodic gaps: %s, column gap %d/%d, maxPairs %lld: rows %s, columns %s\n",
                                     mask.name, gap.removed, gap.period, static_cast<long long>(o.maxPairs),
                                     check.measured.rows ? std::to_string(*check.measured.rows).c_str() : "unmeasured",
                                     check.measured.cols ? std::to_string(*check.measured.cols).c_str() : "unmeasured");
                    CHECK(rowsOk);
                    CHECK(colsOk);
                    ++cases;
                }
            }
        CHECK(cases == 3 * 10 * 8);
    }

    // A lattice that meets no valid pair falls back to every q-th valid pair: one valid row pair (rows r0 and
    // r0 + 1) in a 400 x 1000 grid, budget 10, so the lattice step is 10 and misses some of the r0 tried here.
    // Every axis with valid pairs is measured, on no more pairs than the lattice reserves.
    {
        const int fr = 400, fc = 1000;
        for (int r0 = 0; r0 + 1 < 60; ++r0) {
            std::vector<float> one(std::size_t(fr) * fc * 3, -1.0f);
            for (const int r : {r0, r0 + 1})
                for (int c = 0; c < fc; ++c) {
                    float* p = &one[(std::size_t(r) * fc + std::size_t(c)) * 3];
                    p[0] = float(c) * 2, p[1] = float(r) * 3, p[2] = 5;
                }
            tifxyz::SpacingOptions o;
            o.invalidMarker = -1.0f;
            o.maxPairs = 10;
            const auto fallback = tifxyz::measureSpacing(one.data(), fr, fc, o);
            if (!fallback.rows) std::fprintf(stderr, "fallback: rows %d-%d unmeasured\n", r0, r0 + 1);
            CHECK(fallback.rows && std::abs(*fallback.rows - 3) < 1e-9 && fallback.rowPairs > 0 && fallback.rowPairs <= 1000);
            CHECK(fallback.cols && std::abs(*fallback.cols - 2) < 1e-9);
            // Coincident pairs measure nothing, whether the lattice or the fallback (every 3rd pair) meets them; the
            // only measurable pair, at column 1, must still be found.
            for (int c = 0; c < fc; ++c)
                if (c != 1) one[(std::size_t(r0 + 1) * fc + std::size_t(c)) * 3 + 1] = float(r0) * 3;
            o.maxPairs = 1;
            const auto coincident = tifxyz::measureSpacing(one.data(), fr, fc, o);
            CHECK(coincident.rows && std::abs(*coincident.rows - 3) < 1e-9);
        }
    }

    // The sampling budget: a fully valid grid larger than maxPairs is measured on about maxPairs pairs per axis
    // (one per lattice cell), not a multiple of it.
    {
        const int br = 1000, bc = 1500;
        std::vector<float> full(std::size_t(br) * bc * 3);
        for (int r = 0; r < br; ++r)
            for (int c = 0; c < bc; ++c) {
                float* p = &full[(std::size_t(r) * bc + std::size_t(c)) * 3];
                p[0] = float(c) * 2, p[1] = float(r) * 3, p[2] = 5;
            }
        tifxyz::SpacingOptions o;
        o.maxPairs = 50000;
        const auto budget = tifxyz::measureSpacing(full.data(), br, bc, o);
        CHECK(budget.rowPairs > 0 && budget.rowPairs <= o.maxPairs && budget.colPairs > 0 && budget.colPairs <= o.maxPairs);
        CHECK(budget.rowPairs * 2 > o.maxPairs && budget.colPairs * 2 > o.maxPairs);
        CHECK(std::abs(*budget.rows - 3) < 1e-9 && std::abs(*budget.cols - 2) < 1e-9);
    }

    // A single row has no spacing along rows; an empty grid has none at all.
    const auto row = tifxyz::checkScale(xyz, 1, 50, {1.0 / 3, 0.5});
    CHECK(!row.measured.rows && !row.deviation[0] && row.measured.cols);
    std::vector<float> none(std::size_t(4) * 5 * 3, -1.0f);
    const auto empty = tifxyz::checkScale(none.data(), 4, 5, {1, 1});
    CHECK(!empty.deviation[0] && !empty.deviation[1] && !empty.measured.both);
}

int main()
{
    const auto root = fs::temp_directory_path() / ("vc_reader_tifxyz_" + std::to_string(::getpid()));
    fs::create_directories(root);
    for (const auto& compression : {std::string("none"), std::string("lzw"), std::string("deflate")})
        for (const auto tile : {std::optional<int>(32), std::optional<int>()}) {
            auto surface = plane(40, 50, 0.05, "");
            tifxyz::WriteOptions options;
            options.compression = compression;
            options.tile = tile;
            const auto path = root / ("s_" + compression + (tile ? "_tiled" : "_strip"));
            tifxyz::write(path, surface, options);
            CHECK(!surface.metadata().uuid.empty());
            const auto back = tifxyz::read(path.string());
            CHECK(back.xyz() == surface.xyz());
            CHECK(back.valid() == surface.valid());
            CHECK(back.metadata().uuid == surface.metadata().uuid);
            CHECK(back.metadata().extra["name"] == "a plane");
            CHECK(back.metadata().extra["format"] == "tifxyz");
            CHECK(back.metadata().bbox);
            CHECK((*back.metadata().bbox)[3] == 108.0);
            CHECK((back.fullShape() == std::array<std::int64_t, 2>{800, 1000}));
            // The resolution tags: written when asked, so the pixel size survives a rewrite.
            {
                auto withDpi = plane(4, 5, 0.5, "");
                tifxyz::WriteOptions dpi = options;
                dpi.pixelUm = 12.7;  // 2000 dpi
                tifxyz::write(path.string() + "_dpi", withDpi, dpi);
                const auto files = std::make_shared<sources::EncodedFiles>(sources::defaultOptions());
                sources::ImageFile tagged(path.string() + "_dpi/x.tif", std::nullopt, {}, std::nullopt, files);
                CHECK(tagged.storageUnits() == std::optional<std::string>("micrometer"));
                CHECK(tagged.storageFromArray().has_value());
                CHECK(tagged.storageFromArray() && std::abs(tagged.storageFromArray()->forward(0, 0) - 12.7) < 1e-6);
                sources::ImageFile untagged(path.string() + "/x.tif", std::nullopt, {}, std::nullopt, files);
                CHECK(!untagged.storageFromArray().has_value());
                // The in-place writer of the large uncompressed files tags the pixel size the same.
                const auto zeros = [](std::int64_t, std::int64_t, std::uint8_t* out) { std::memset(out, 0, 16 * 16 * 4); };
                if (sources::writeTiledTiff(path.string() + "_fast.tif", "<f4", 40, 50, {16, 16}, zeros, 2, 12.7)) {
                    sources::ImageFile fast(path.string() + "_fast.tif", std::nullopt, {}, std::nullopt, files);
                    CHECK(fast.storageUnits() == std::optional<std::string>("micrometer"));
                    CHECK(fast.storageFromArray() && std::abs(fast.storageFromArray()->forward(0, 0) - tagged.storageFromArray()->forward(0, 0)) < 1e-6);
                    sources::writeTiledTiff(path.string() + "_plain.tif", "<f4", 40, 50, {16, 16}, zeros, 2);
                    CHECK(!sources::ImageFile(path.string() + "_plain.tif", std::nullopt, {}, std::nullopt, files).storageFromArray().has_value());
                }
            }
        }
    // Existing directories need overwrite, which replaces them.
    {
        auto surface = plane(4, 5, 1, "u");
        const auto path = root / "exists";
        fs::create_directories(path);
        std::ofstream(path / "old.txt") << "old";
        bool raised = false;
        try {
            tifxyz::write(path, surface);
        } catch (const fs::filesystem_error& e) {
            raised = e.code() == std::errc::file_exists;
        }
        CHECK(raised);
        tifxyz::WriteOptions options;
        options.overwrite = true;
        tifxyz::write(path, surface, options);
        CHECK(fs::exists(path / "old.txt"));
        fs::create_directories(path / "zz.tif");
        std::vector<float> values(20, 7.f);
        options.channels.push_back({"zz",values.data(),"<f4",4,5,1});
        raised = false;
        try { tifxyz::write(path, surface, options); } catch (const std::exception&) { raised = true; }
        CHECK(raised);
        CHECK(fs::exists(path / "old.txt"));
        CHECK(fs::is_directory(path / "zz.tif"));
        CHECK(tifxyz::read(path.string()).xyz() == surface.xyz());
        CHECK(fs::exists(path / "x.tif"));
    }
    // Validity: mask, negative and non-finite coordinates; all three coordinates of a missing vertex are -1.
    {
        std::vector<float> xyz(4 * 3, 5.f);
        xyz[3] = -2.f;
        xyz[7] = NAN;
        std::vector<std::uint8_t> mask{1, 1, 1, 0};
        tifxyz::Surface surface(2, 2, std::move(xyz), std::move(mask), {});
        CHECK((surface.valid() == std::vector<std::uint8_t>{1, 1, 0, 0}));
        CHECK(surface.xyz()[3] == -2.f);
        for (int a = 0; a < 3; ++a) CHECK(surface.xyz()[std::size_t(6 + a)] == -1.f);
        // Asked to, it keeps stored placeholders as they are; valid() still says what counts.
        std::vector<float> stored(4 * 3, 5.f);
        stored[7] = NAN;
        tifxyz::Surface kept(2, 2, std::move(stored), {1, 1, 1, 0}, {}, {}, true);
        CHECK((kept.valid() == std::vector<std::uint8_t>{1, 1, 0, 0}));
        CHECK(std::isnan(kept.xyz()[7]));
        CHECK(kept.xyz()[6] == 5.f);
    }
    // A -1 in a stored box is replaced by the real extent.
    {
        auto surface = plane(4, 5, 1, "marker");
        const auto path = root / "tree" / "marker";
        tifxyz::write(path, surface);
        auto document = nlohmann::json::parse(std::ifstream(path / "meta.json"));
        document["bbox"] = {{-1, -1, -1}, {-1, -1, -1}};
        std::ofstream(path / "meta.json") << document.dump();
        CHECK(tifxyz::hasMissingMarker(*tifxyz::readMetadata(path.string()).bbox));
        const auto box = *tifxyz::read(path.string()).metadata().bbox;
        CHECK(box[2] == 30.0 && box[5] == 30.0);
        // Listing: marker resolved only to filter on it; nested; a box outside the range is left out.
        auto far = plane(4, 5, 1, "nested");
        tifxyz::write(root / "tree" / "deeper" / "nested", far);
        CHECK(tifxyz::list((root / "tree").string()).size() == 2);
        CHECK(tifxyz::list((root / "tree").string(), false).size() == 1);
        CHECK(tifxyz::list((root / "tree").string(), true, std::array<double, 2>{0, 29}).empty());
        CHECK(tifxyz::list((root / "tree").string(), true, std::array<double, 2>{29, 31}).size() == 2);
    }
    // Retarget.
    {
        const auto half = plane(4, 5, 0.5, "r").retargeted(2);
        CHECK(half.xyz()[0] == 5.f && half.xyz()[1] == 10.f && half.xyz()[2] == 15.f);
        CHECK(half.metadata().scale[0] == 1.0);
        CHECK(half.metadata().bbox);
        CHECK(!half.metadata().area);
    }
    // Points between vertices on a plane, in both modes; none outside the grid; normals are unit, column x row.
    {
        const auto surface = plane(6, 8, 1, "p");
        const std::vector<float> xy{2.5f, 3.25f, 7.f, 5.f, 8.5f, 1.f};
        for (const auto mode : {grid::Interpolation::Linear, grid::Interpolation::Bicubic}) {
            std::vector<float> p(9), n(9);
            surface.pointsAt(xy.data(), 3, mode, p.data(), n.data());
            CHECK(std::fabs(p[0] - 15.f) < 1e-5f && std::fabs(p[1] - 29.75f) < 1e-5f && std::fabs(p[2] - 30.f) < 1e-5f);
            CHECK(std::fabs(p[3] - 24.f) < 1e-5f && std::fabs(p[4] - 35.f) < 1e-5f);
            CHECK(std::isnan(p[6]));
            CHECK(std::fabs(n[2] - 1.f) < 1e-5f);
            std::vector<float> r(3);
            surface.resample(grid::Raster{2.5, 3.25, 1, 1, 1, 1}, mode, r.data());
            CHECK(r[0] == p[0] && r[1] == p[1]);
        }
    }
    // Windows of the stored grid with their validity: the mask (here at twice the grid)
    // and the coordinate rule both count.
    {
        auto surface = plane(40, 50, 1, "w");
        surface.metadata().extra = {};
        const auto path = root / "window";
        tifxyz::WriteOptions options;
        options.mask = false;
        tifxyz::write(path, surface, options);
        std::vector<std::uint8_t> mask(80 * 100, 255);
        mask[std::size_t(2 * 7 + 1) * 100 + 2 * 9] = 0;  // one pixel of vertex (7, 9)
        sources::writeTiff(path / "mask.tif", mask.data(), "|u1", 80, 100, 1, {});
        tifxyz::Reader reader(path.string());
        CHECK(reader.shape() == (std::array<std::int64_t, 2>{40, 50}) && reader.metadata().uuid == "w");
        const auto whole = reader.whole();
        CHECK(whole.rows == 40 && whole.cols == 50 && whole.xyz == surface.xyz() && whole.storedBytes == 40 * 50 * 12);
        CHECK(!whole.valid[7 * 50 + 9] && std::count(whole.valid.begin(), whole.valid.end(), 1) == 40 * 50 - 1);
        const auto part = reader.window({3, 4, 5, 6});
        CHECK(part.rows == 5 && part.cols == 6 && part.whole[0] == 40);
        for (int r = 0; r < 5; ++r)
            for (int c = 0; c < 6; ++c)
                for (int a = 0; a < 3; ++a) CHECK(part.xyz[std::size_t(r * 6 + c) * 3 + a] == whole.xyz[std::size_t((r + 3) * 50 + c + 4) * 3 + a]);
        CHECK(!part.valid[(7 - 3) * 6 + (9 - 4)]);
        CHECK(tifxyz::Reader(path.string(), false).whole().valid == std::vector<std::uint8_t>(40 * 50, 1));
        CHECK(tifxyz::readMask(path.string(), 40, 50) == whole.valid);
        bool outside = false;
        try {
            (void)reader.window({38, 0, 5, 6});
        } catch (const std::exception&) {
            outside = true;
        }
        CHECK(outside);
    }
    // Plain images: strips, tiles in any order, page stacks, zero pages, first page, mappable or not.
    {
        namespace src = vcr::sources;
        const auto path = (root / "image.tif").string();
        std::vector<std::uint16_t> image(3 * 40 * 50);
        for (std::size_t i = 0; i < image.size(); ++i) image[i] = std::uint16_t(i);
        src::TiffOptions pages;
        pages.pages = 3;
        pages.compression = "lzw";
        src::writeTiff(path, image.data(), "<u2", 40, 50, 1, pages);
        auto whole = src::readImage(path);
        CHECK(whole.shape == (std::vector<std::int64_t>{3, 40, 50}) && whole.dtype == "<u2");
        CHECK(std::memcmp(whole.data.get(), image.data(), whole.nbytes) == 0);
        auto second = src::readImagePage(path, 1);
        CHECK(second.shape == (std::vector<std::int64_t>{40, 50}));
        CHECK(reinterpret_cast<const std::uint16_t*>(second.data.get())[0] == image[2000]);
        CHECK(src::imageSource(path).axes == (std::vector<std::string>{"z", "y", "x"}));
        bool refused = false;
        try {
            (void)src::tiffMapping(path);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        CHECK(refused);

        const auto tiled = (root / "tiled.tif").string();
        src::TiffOptions tiles;
        tiles.tile = std::array<int, 2>{32, 32};
        tiles.compression = "zstd";
        {
            src::TiffWriter writer(tiled, "<u2", 40, 50, 1, tiles);
            std::vector<std::uint16_t> tile(8 * 18, 7);
            writer.writeTile(32, 32, tile.data(), 8, 18);
            writer.finish();
        }
        auto back = src::readImage(tiled);
        const auto* values = reinterpret_cast<const std::uint16_t*>(back.data.get());
        CHECK(values[0] == 0 && values[39 * 50 + 49] == 7);
        CHECK(!fs::exists(tiled + "." + std::to_string(::getpid()) + ".tmp"));

        const auto blank = (root / "blank.tif").string();
        {
            src::TiffWriter writer(blank, "|u1", 3000, 200);
            writer.writeBlankPage();
            writer.finish();
        }
        const auto mapping = src::tiffMapping(blank);
        CHECK(mapping.shape == (std::vector<std::int64_t>{3000, 200}) && mapping.dtype == "|u1" && mapping.offset > 0);
    }
    fs::remove_all(root);
    scaleCheck();
    return 0;
}
