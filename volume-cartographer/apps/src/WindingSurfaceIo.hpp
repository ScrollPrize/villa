#pragma once
// Winding surfaces as tifxyz, their edge statistics and their CT render (shared by the winding apps).

#include <type_traits>
#include <vc_object_store/ParallelFor.hpp>
#include <vc_object_store/geometry/WindingSlab.hpp>
#include <vc_reader/grid.hpp>
#include <vc_reader/image_write.hpp>
#include <vc_reader/tifxyz.hpp>
#include <vc_reader/zarr.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <vector>

template<class T> vc::geometry::Point pointOf(const std::vector<T>& xyz, std::size_t i) { return {double(xyz[3 * i]), double(xyz[3 * i + 1]), double(xyz[3 * i + 2])}; }

// A surface (WindingSurface, WindingSection) as tifxyz at `step` voxels per point, not compressed (points in single
// precision shrink by a seventh at most and take many times as long to write).
template<class S> void writeSurface(const std::filesystem::path& path, const S& s, double step, std::size_t workers = 16)
{
    vcr::tifxyz::Metadata metadata;
    metadata.scale = {1 / step, 1 / step};
    vcr::tifxyz::WriteOptions options;
    options.overwrite = true;
    options.compression = "none";
    options.workers = workers;
    // Points in single precision already: written as they are (invalid ones as -1), without a copy.
    if constexpr (std::is_same_v<typename decltype(s.xyz)::value_type, float>) {
        vcr::tifxyz::write(path, s.rows, s.columns, s.xyz.data(), s.valid.data(), metadata, options);
        return;
    }
    std::vector<float> xyz(s.xyz.size());
    const std::size_t rows = std::size_t(s.rows), columns = std::size_t(s.columns);
    vc::objects::parallelFor(rows, workers, [&](std::size_t r) {
        for (std::size_t i = r * columns; i < (r + 1) * columns; ++i)
            for (int a = 0; a < 3; ++a) xyz[3 * i + a] = s.valid[i] ? float(s.xyz[3 * i + a]) : -1.f;
    });
    vcr::tifxyz::Surface grid(s.rows, s.columns, std::move(xyz), std::vector<std::uint8_t>(s.valid.begin(), s.valid.end()), metadata);
    vcr::tifxyz::write(path, grid, options);
}

// Edge lengths of the valid points' grid: p1, median, p99 (each to 1/1024 voxel: from a histogram; over 256 voxels:
// 256), max, voxels.
template<class S> nlohmann::json edgeStats(const S& s, std::size_t workers = 16)
{
    constexpr std::size_t bins = std::size_t(256) * 1024, block = 64;
    std::vector<std::uint64_t> all(bins + 1, 0);
    double longest = 0;
    std::mutex merge;
    const std::size_t rows = std::size_t(s.rows), columns = std::size_t(s.columns);
    vc::objects::parallelFor((rows + block - 1) / block, workers, [&](std::size_t part) {
        std::vector<std::uint64_t> here(bins + 1, 0);
        double most = 0;
        for (std::size_t r = part * block; r < std::min(rows, (part + 1) * block); ++r) for (std::size_t c = 0; c < columns; ++c) {
            const std::size_t i = r * columns + c;
            if (!s.valid[i]) continue;
            for (const std::size_t j : {c + 1 < columns ? i + 1 : i, r + 1 < rows ? i + columns : i}) {
                if (j == i || !s.valid[j]) continue;
                double square = 0;
                for (int a = 0; a < 3; ++a) { const double d = double(s.xyz[3 * i + a]) - double(s.xyz[3 * j + a]); square += d * d; }
                const double length = std::sqrt(square);
                ++here[std::min(bins, std::size_t(length * 1024))];
                most = std::max(most, length);
            }
        }
        const std::lock_guard<std::mutex> lock(merge);
        for (std::size_t n = 0; n <= bins; ++n) all[n] += here[n];
        longest = std::max(longest, most);
    });
    std::uint64_t edges = 0;
    for (const auto n : all) edges += n;
    if (!edges) return nullptr;
    // The length the `rank`-th shortest edge's bin starts at.
    const auto at = [&](std::uint64_t rank) {
        std::uint64_t before = 0;
        for (std::size_t n = 0; n <= bins; ++n) { before += all[n]; if (before > rank) return double(n) / 1024; }
        return double(bins) / 1024;
    };
    return nlohmann::json::array({at(edges / 100), at(edges / 2), at(edges / 100 * 99), longest});
}

// The CT on the surface as a JPEG: one pixel per `stride` points (the least stride that keeps it within `widest`
// pixels), or with `height` that many pixels high (the surface's points between its own taken linearly, the width as
// the surface's; wider than `widest`: several files, <name>_<n>.jpg, left to right). From pyramid level `level`
// (default: the one nearest the pixel size), grey levels stretched from the 0.5th to the 99.5th percentile; no
// value: black. Returns the image's width, height, the points a pixel, the level and the files.
template<class S> nlohmann::json render(const S& s, double step, const nlohmann::json& cfg, const std::filesystem::path& path)
{
    const int64_t widest = cfg.value("widest", int64_t{65000});
    const bool scaled = cfg.contains("height");
    const double per = scaled ? double(s.rows - 1) / double(std::max<int64_t>(2, cfg.at("height").get<int64_t>()) - 1) : double(std::max<int64_t>(1, (s.columns + widest - 1) / widest));
    const int width = int(double(s.columns - 1) / per) + 1, height = int(double(s.rows - 1) / per) + 1;
    const int level = cfg.value("level", std::clamp(int(std::lround(std::log2(step * per))), 0, 5));
    vcr::zarr::OpenOptions open;
    if (cfg.contains("cache_dir")) open.cacheDirs = {cfg.at("cache_dir").get<std::string>()};
    auto ct = vcr::zarr::openPyramidLevel(cfg.at("volume").get<std::string>(), level, open);
    vcr::grid::Request request;
    request.levels = {vcr::zarr::gridLevel(ct)};
    std::vector<float> xyz(std::size_t(3) * std::size_t(width) * std::size_t(height), NAN);
    for (int r = 0; r < height; ++r) for (int c = 0; c < width; ++c) {
        // The pixel's place among the surface's points, and the four around it: a point where all that count are.
        const double u = double(r) * per, v = double(c) * per;
        const int64_t i0 = std::clamp<int64_t>(int64_t(u), 0, std::max<int64_t>(0, s.rows - 2)), j0 = std::clamp<int64_t>(int64_t(v), 0, std::max<int64_t>(0, s.columns - 2));
        const double fu = u - double(i0), fv = v - double(j0), weights[4] = {(1 - fu) * (1 - fv), (1 - fu) * fv, fu * (1 - fv), fu * fv};
        double at[3] = {0, 0, 0};
        bool has = true;
        for (int k = 0; k < 4 && has; ++k) {
            if (!(weights[k] > 0)) continue;
            const auto i = std::size_t((i0 + k / 2) * s.columns + j0 + k % 2);
            has = s.valid[i];
            for (int a = 0; a < 3; ++a) at[a] += weights[k] * double(s.xyz[3 * i + std::size_t(a)]);
        }
        if (has) for (int a = 0; a < 3; ++a) xyz[3 * (std::size_t(r) * std::size_t(width) + std::size_t(c)) + std::size_t(a)] = float(at[a]);
    }
    vcr::grid::Points points;
    points.xyz = xyz.data(); points.width = width; points.height = height;
    const auto sampled = vcr::grid::sample(points, request);
    std::vector<float> finite;
    for (const float v : sampled.values) if (std::isfinite(v)) finite.push_back(v);
    float low = 0, high = 1;
    if (!finite.empty()) {
        std::nth_element(finite.begin(), finite.begin() + std::ptrdiff_t(finite.size() / 200), finite.end());
        low = finite[finite.size() / 200];
        std::nth_element(finite.begin(), finite.begin() + std::ptrdiff_t(finite.size() - 1 - finite.size() / 200), finite.end());
        high = std::max(low + 1e-6f, finite[finite.size() - 1 - finite.size() / 200]);
    }
    std::vector<uint8_t> image(std::size_t(width) * std::size_t(height), 0);
    for (std::size_t p = 0; p < image.size(); ++p)
        if (std::isfinite(sampled.values[p])) image[p] = uint8_t(std::clamp(255.f * (sampled.values[p] - low) / (high - low), 0.f, 255.f));
    nlohmann::json files = nlohmann::json::array();
    const int pieces = int((int64_t(width) + widest - 1) / widest);
    for (int k = 0; k < pieces; ++k) {
        const int from = int(int64_t(k) * width / pieces), to = int(int64_t(k + 1) * width / pieces);
        std::filesystem::path file = path;
        if (pieces > 1) file.replace_filename(path.stem().string() + "_" + std::to_string(k) + path.extension().string());
        std::vector<uint8_t> piece(std::size_t(to - from) * std::size_t(height));
        for (int r = 0; r < height; ++r) std::copy_n(image.data() + std::size_t(r) * std::size_t(width) + std::size_t(from), std::size_t(to - from), piece.data() + std::size_t(r) * std::size_t(to - from));
        vcr::sources::writeImage(file, {piece.data(), "|u1", height, to - from, 1}, 90);
        files.push_back(file);
    }
    return {{"width", width}, {"height", height}, {"points_per_pixel", per}, {"level", level}, {"files", files}};
}

