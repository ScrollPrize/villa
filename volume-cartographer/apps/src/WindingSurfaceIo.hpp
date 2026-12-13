#pragma once
// Winding surfaces as tifxyz, their edge statistics and their CT render (shared by the winding apps).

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
#include <vector>

inline vc::geometry::Point pointOf(const std::vector<double>& xyz, std::size_t i) { return {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}; }

// A surface as tifxyz at `step` voxels per point, and back (its placed points: the mask's).
inline void writeSurface(const std::filesystem::path& path, const vc::geometry::WindingSurface& s, double step)
{
    vcr::tifxyz::Metadata metadata;
    metadata.scale = {1 / step, 1 / step};
    std::vector<float> xyz(s.xyz.size());
    for (std::size_t i = 0; i < s.valid.size(); ++i)
        for (int a = 0; a < 3; ++a) xyz[3 * i + a] = s.valid[i] ? float(s.xyz[3 * i + a]) : -1.f;
    vcr::tifxyz::Surface grid(s.rows, s.columns, std::move(xyz), s.valid, metadata);
    vcr::tifxyz::WriteOptions options;
    options.overwrite = true;
    vcr::tifxyz::write(path, grid, options);
}

// Edge lengths of the valid points' grid: p1, median, p99, max, voxels.
inline nlohmann::json edgeStats(const vc::geometry::WindingSurface& s)
{
    std::vector<double> edges;
    for (int64_t r = 0; r < s.rows; ++r) for (int64_t c = 0; c < s.columns; ++c) {
        const auto i = std::size_t(r * s.columns + c);
        if (!s.valid[i]) continue;
        const auto at = pointOf(s.xyz, i);
        for (const auto j : {c + 1 < s.columns ? i + 1 : i, r + 1 < s.rows ? i + std::size_t(s.columns) : i}) {
            if (j == i || !s.valid[j]) continue;
            const auto b = pointOf(s.xyz, j);
            edges.push_back(std::sqrt((at[0] - b[0]) * (at[0] - b[0]) + (at[1] - b[1]) * (at[1] - b[1]) + (at[2] - b[2]) * (at[2] - b[2])));
        }
    }
    if (edges.empty()) return nullptr;
    std::sort(edges.begin(), edges.end());
    return nlohmann::json::array({edges[edges.size() / 100], edges[edges.size() / 2], edges[edges.size() * 99 / 100], edges.back()});
}

// The CT on the surface as a JPEG, one pixel per `stride` points (the least stride that keeps it within `widest`
// pixels), from pyramid level `level` (default: the one nearest the pixel size), grey levels stretched from the
// 0.5th to the 99.5th percentile; no value: black. Returns the image's width, height, stride and level.
inline nlohmann::json render(const vc::geometry::WindingSurface& s, double step, const nlohmann::json& cfg, const std::filesystem::path& path)
{
    const int64_t widest = cfg.value("widest", int64_t{65000});
    const int64_t stride = std::max<int64_t>(1, (s.columns + widest - 1) / widest);
    const int width = int((s.columns + stride - 1) / stride), height = int((s.rows + stride - 1) / stride);
    const int level = cfg.value("level", std::clamp(int(std::lround(std::log2(step * double(stride)))), 0, 5));
    vcr::zarr::OpenOptions open;
    if (cfg.contains("cache_dir")) open.cacheDirs = {cfg.at("cache_dir").get<std::string>()};
    auto ct = vcr::zarr::openPyramidLevel(cfg.at("volume").get<std::string>(), level, open);
    vcr::grid::Request request;
    request.levels = {vcr::zarr::gridLevel(ct)};
    std::vector<float> xyz(std::size_t(3) * std::size_t(width) * std::size_t(height), NAN);
    for (int r = 0; r < height; ++r) for (int c = 0; c < width; ++c) {
        const auto i = std::size_t(int64_t(r) * stride * s.columns + int64_t(c) * stride);
        if (!s.valid[i]) continue;
        for (int a = 0; a < 3; ++a) xyz[3 * (std::size_t(r) * std::size_t(width) + std::size_t(c)) + std::size_t(a)] = float(s.xyz[3 * i + std::size_t(a)]);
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
    vcr::sources::writeImage(path, {image.data(), "|u1", height, width, 1}, 90);
    return {{"width", width}, {"height", height}, {"stride", stride}, {"level", level}, {"path", path}};
}

inline vc::geometry::WindingSurface readSurface(const std::filesystem::path& path)
{
    const auto grid = vcr::tifxyz::read(path.string());
    vc::geometry::WindingSurface s;
    s.rows = grid.rows(); s.columns = grid.cols();
    s.xyz.assign(grid.xyz().begin(), grid.xyz().end());
    s.valid = grid.valid();
    return s;
}
