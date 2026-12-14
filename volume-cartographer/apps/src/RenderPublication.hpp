#pragma once

#include <vc_object_store/Uuid.hpp>
#include <vc_object_store/objects/TransactionJson.hpp>
#include <vc_reader/grid.hpp>
#include <vc_reader/publication.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// One VC3D Zarr publication. Only the last accepted export at this destination
// can be a parent. A revision UUID identifies a saved edit, but doesn't prove
// which pixels changed (and undo can create another revision). Fingerprint
// the actual sampler inputs, including the halo, from the same pinned read.
namespace render {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Hash = vc::objects::PayloadHasher;
using Manifest = std::map<std::string, std::string>;

inline std::string digest(const std::string& bytes)
{
    Hash hash;
    hash.update(bytes.data(), bytes.size());
    return hash.finish();
}

inline std::string fileDigest(const fs::path& file)
{
    std::ifstream in(file, std::ios::binary);
    Hash hash;
    std::array<char, 65536> buffer;
    while (in.read(buffer.data(), buffer.size()) || in.gcount())
        hash.update(buffer.data(), in.gcount());
    if (!in.eof() || in.bad()) throw std::runtime_error("Cannot hash " + file.string());
    return hash.finish();
}

inline Manifest manifest(const fs::path& root)
{
    Manifest result;
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        const auto status = entry.symlink_status();
        if (fs::is_directory(status)) continue;
        if (!fs::is_regular_file(status) || !entry.file_size())
            throw std::runtime_error("Invalid Zarr file " + entry.path().string());
        result.emplace(entry.path().lexically_relative(root).generic_string(), fileDigest(entry.path()));
    }
    return result;
}

// resampleRect narrows to float before selecting a cell. Include both corners,
// their derivative neighbours (also diagonals) and a guard cell for rounding.
inline std::pair<int, int> support(double start, double step, int count, int nodes)
{
    const double end = start + (count - 1) * step;
    if (!std::isfinite(start) || !std::isfinite(end) || step <= 0) return {0, nodes};
    const auto cell = [nodes](double x) {
        return int(std::clamp(double(float(x)), 0., double(std::max(0, nodes - 2))));
    };
    return {std::max(0, cell(start) - 2), std::min(nodes, cell(end) + 4)};
}

inline std::string tileDigest(const vcr::grid::Raster& raster, const cv::Mat_<cv::Vec3f>& points,
                              const std::vector<uint8_t>& valid)
{
    const auto [left, right] = support(raster.x0, raster.sx, raster.width, points.cols);
    const auto [top, bottom] = support(raster.y0, raster.sy, raster.height, points.rows);
    Hash hash;
    const double axes[] = {raster.x0, raster.y0, raster.sx, raster.sy, double(raster.width), double(raster.height)};
    hash.update(axes, sizeof axes);
    for (int row = top; row < bottom; ++row) {
        hash.update(points[row] + left, (right - left) * sizeof(cv::Vec3f));
        hash.update(valid.data() + std::size_t(row) * points.cols + left, right - left);
    }
    return hash.finish();
}

class Publication {
    struct Tile {
        std::string key, fingerprint;
        bool copied = false;
    };
    fs::path output, stage;
    std::string attempt, recipe, revision, surface;
    Manifest priorFiles, priorTiles;
    Json parent = nullptr;
    std::vector<Tile> tiles;

    void readParent()
    {
        if (!fs::exists(output)) return;
        if (!fs::is_directory(fs::symlink_status(output)) ||
            (!fs::is_empty(output) && !fs::is_regular_file(output / "0/.zarray") &&
             !(fs::is_regular_file(output / ".zgroup") && fs::is_regular_file(output / ".zattrs"))))
            throw std::runtime_error("Choose a fresh Zarr output directory");
        try {
            const auto receipt = output.string() + ".publication.json";
            if (fs::file_size(receipt) > (64u << 20) ||
                fs::file_size(output.string() + ".accepted.sha256") != 65) return;
            std::ifstream in(receipt, std::ios::binary);
            const std::string bytes{std::istreambuf_iterator<char>(in), {}};
            std::ifstream marker(output.string() + ".accepted.sha256", std::ios::binary);
            if (!marker || std::string(std::istreambuf_iterator<char>(marker), {}) != digest(bytes) + "\n")
                return;
            const auto record = Json::parse(bytes);
            if (record.at("output") != output.string() ||
                !vc::objects::util::isUuid(record.at("attempt").get<std::string>()) ||
                !vc::objects::util::isUuid(record.at("geometry_revision").get<std::string>())) return;
            auto files = record.at("native_sha256").get<Manifest>();
            if (files.empty() || files != manifest(output)) return;
            priorFiles = std::move(files);
            if (record.at("recipe_sha256") != recipe || record.at("surface") != surface) return;
            auto inputs = record.at("tile_sha256").get<Manifest>();
            if (inputs.size() != tiles.size()) return;
            parent = record.at("attempt");
            priorTiles = std::move(inputs);
        } catch (const std::exception&) {
            // Missing, stale, incomplete or unreadable history means a full render.
            parent = nullptr;
            priorTiles.clear();
        }
    }

public:
    Publication(fs::path destination, std::string id, const Json& settings, std::string geometry,
                std::string uuid, std::size_t count)
        : output(fs::absolute(destination).lexically_normal()), attempt(std::move(id)),
          recipe(digest(settings.dump())), revision(std::move(geometry)), surface(std::move(uuid)), tiles(count)
    {
        readParent();
        stage = output.string() + ".stage-" + vc::objects::util::newUuid();
        if (!fs::create_directory(stage)) throw std::runtime_error("Cannot stage Zarr render");
    }

    ~Publication()
    {
        std::error_code ignored;
        if (!stage.empty()) fs::remove_all(stage, ignored);
    }
    const fs::path& directory() const { return stage; }

    // Each worker owns one slot. No key or path is taken from a receipt.
    bool inherit(std::size_t index, int y, int x, const vcr::grid::Raster& raster,
                 const cv::Mat_<cv::Vec3f>& points, const std::vector<uint8_t>& valid)
    {
        auto& tile = tiles.at(index);
        tile.key = "0/0/" + std::to_string(y) + "/" + std::to_string(x);
        tile.fingerprint = tileDigest(raster, points, valid);
        const auto old = priorTiles.find(tile.key);
        if (old == priorTiles.end() || old->second != tile.fingerprint || !priorFiles.contains(tile.key))
            return false; // Includes sparse, unwritten chunks.
        const auto target = stage / tile.key;
        fs::create_directories(target.parent_path());
        fs::copy_file(output / tile.key, target);
        tile.copied = true;
        return true;
    }

    void publish(int levels)
    {
        const auto files = manifest(stage);
        for (int i = 0; i < levels; ++i)
            if (!files.contains(std::to_string(i) + "/.zarray"))
                throw std::runtime_error("Missing Zarr array metadata");
        if (!files.contains(".zgroup") || !files.contains(".zattrs"))
            throw std::runtime_error("Missing Zarr group metadata");
        Manifest inputs;
        std::vector<std::string> inherited;
        for (const auto& tile : tiles) {
            if (tile.key.empty()) throw std::runtime_error("Incomplete render");
            inputs.emplace(tile.key, tile.fingerprint);
            if (!tile.copied) continue;
            if (files.at(tile.key) != priorFiles.at(tile.key))
                throw std::runtime_error("Inherited chunk changed during render");
            inherited.push_back(tile.key);
        }
        const Json receipt = {{"attempt", attempt}, {"output", output.string()}, {"surface", surface},
                              {"geometry_revision", revision}, {"recipe_sha256", recipe},
                              {"parent", parent}, {"inherited", inherited}, {"tile_sha256", inputs},
                              {"native_sha256", files}};
        const auto bytes = receipt.dump();
        if (bytes.size() > (64u << 20)) throw std::runtime_error("Render receipt too large");
        const auto temp = stage.string() + ".json";
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(temp, std::ios::binary);
        out << bytes;
        out.close();
        // Atomic exchange leaves the old directory in stage. Keep anything we
        // cannot prove was the accepted render (including unrelated user files).
        vcr::files::publishPath(stage, output, true);
        const auto previous = std::exchange(stage, {});
        vcr::files::replaceFile(temp, output.string() + ".publication.json");
        // Cleanup is best effort. A concurrent change to the previous directory
        // must neither delete unverified files nor invalidate the new output.
        try {
            if (!fs::exists(previous)) return;
            if (fs::is_empty(previous) || (!priorFiles.empty() && manifest(previous) == priorFiles)) {
                fs::remove_all(previous);
                return;
            }
        } catch (const std::exception&) {}
        std::cerr << "Retained previous Zarr directory at " << previous << '\n';
    }
};
} // namespace render
