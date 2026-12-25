#include "linking/StoredGeometry.hpp"
#include "vc_object_store/geometry/Geometry.hpp"
// Shared strip construction and surface-contact tests for stored fibers and tracks.
#include "linking/LineSurface.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <thread>
#include <unordered_map>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <vc_object_store/geometry/SurfaceGrid.hpp>
#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include "vc_object_store/Uuid.hpp"
#include "vc_object_store/CtSheetNormal.hpp"
#include "vc_object_store/ParallelFor.hpp"

namespace vc::object_links::detail {
namespace {

// Selects CT, lasagna, packed lasagna or no normals. Profiles queries,
// including cache hits, used by strip marching and surface-link gates.
class SheetNormalSource {
public:
    SheetNormalSource(const std::filesystem::path& ctVolume, const LineSurfaceParams& params)
        : ctVolume_(ctVolume), normalX_(params.normalXVolume), normalY_(params.normalYVolume),
          pool_(params.normalPool), level_(params.ctLevel) {
        checkNormalSourceChoice(ctVolume, params);
        const double scale = params.workingToBaseScale / params.ctToBaseScale;
        if (!ctVolume.empty())
            ct_ = std::make_unique<vc::CtSheetNormalSampler>(ctVolume, params.ctLevel, scale);
        else if (!params.normalXVolume.empty())
            lasagna_ = std::make_unique<vc::LasagnaSheetNormalSampler>(
                params.normalXVolume, params.normalYVolume, params.ctLevel, scale);
        else if (!params.normalPool.empty())
            pooled_ = std::make_unique<vc::PooledLasagnaSheetNormalSampler>(params.normalPool, scale);
    }
    ~SheetNormalSource() {
        if (profile_) printProfile("total");
    }
    // At most one source may be named; both lasagna volumes go together.
    static void checkNormalSourceChoice(const std::filesystem::path& ctVolume, const LineSurfaceParams& params) {
        if (params.normalXVolume.empty() != params.normalYVolume.empty())
            throw std::invalid_argument("graph links: lasagna normals need both normal_x_volume and normal_y_volume");
        if (int(!ctVolume.empty()) + int(!params.normalXVolume.empty()) + int(!params.normalPool.empty()) > 1)
            throw std::invalid_argument("graph links: choose one normal source: ct_volume, normal_x_volume/normal_y_volume or normal_pool");
    }
    bool available() const { return ct_ || lasagna_ || pooled_; }
    const char* method() const {
        if (ct_) return vc::CtSheetNormalSampler::method;
        if (lasagna_) return vc::LasagnaSheetNormalSampler::method;
        if (pooled_) return vc::PooledLasagnaSheetNormalSampler::method;
        return "centerline";
    }
    // The source as named, for edge metadata: a CT location, the two lasagna
    // locations, the pack, or null without normals.
    nlohmann::json location() const {
        if (ct_) return ctVolume_.string();
        if (lasagna_) return {{"normal_x", normalX_.string()}, {"normal_y", normalY_.string()}};
        if (pooled_) return {{"normal_pool", pool_.string()}};
        return nullptr;
    }
    // Threads worth sampling from. A CT normal takes milliseconds; a lasagna
    // normal is one voxel read under the sampler's lock.
    size_t workers() const {
        return ct_ ? std::min<size_t>(8, std::max(1u, std::thread::hardware_concurrency())) : 1;
    }
    // Strip-cache identity for the selected volume(s); none without normals.
    std::optional<nlohmann::json> identity() const;
    vc::CtSheetNormal sampleNormal(const cv::Vec3d& point, const std::atomic_bool* cancel) const {
        if (cancel && cancel->load()) throw std::runtime_error("graph links: line-surface linking cancelled");
        if (!available()) throw std::logic_error("graph links: no sheet-normal source");
        const auto start = profile_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        vc::CtSheetNormal result;
        try {
            result = ct_ ? ct_->sampleNormal(point, cancel)
                   : lasagna_ ? lasagna_->sampleNormal(point, cancel)
                              : pooled_->sampleNormal(point, cancel);
        } catch (const std::invalid_argument&) {
            throw; // a bad query point: this line's problem
        } catch (const vc::SheetNormalSourceError&) {
            throw;
        } catch (const std::exception& e) {
            // Anything else the samplers throw is the source failing to read
            // (vc_reader I/O), not a property of the line being linked.
            if (cancel && cancel->load()) throw;
            throw vc::SheetNormalSourceError(std::string("normal source ") + location().dump() + ": " + e.what());
        }
        if (profile_) {
            std::lock_guard lock(profileMutex_);
            seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            ++queries_;
            invalid_ += !result.valid;
            if (queries_ % 100 == 0) printProfile("progress");
        }
        return result;
    }
private:
    void printProfile(const char* phase) const {
        std::fprintf(stderr, "FIBER_SURFACE_PROFILE %s queries %zu normal_seconds %.9f invalid %zu\n",
                     phase, queries_, seconds_, invalid_);
    }
    std::filesystem::path ctVolume_, normalX_, normalY_, pool_;
    int level_ = 0;
    std::unique_ptr<vc::CtSheetNormalSampler> ct_;
    std::unique_ptr<vc::LasagnaSheetNormalSampler> lasagna_;
    std::unique_ptr<vc::PooledLasagnaSheetNormalSampler> pooled_;
    bool profile_ = std::getenv("VC_FIBER_SURFACE_PROFILE") != nullptr;
    mutable std::mutex profileMutex_;
    mutable size_t queries_ = 0, invalid_ = 0;
    mutable double seconds_ = 0;
};

cv::Vec3d unit(const cv::Vec3d& v)
{
    const double n = cv::norm(v);
    return n > 1e-12 ? v / n : cv::Vec3d{0, 0, 0};
}

void checkCancelled(const std::atomic_bool* cancel)
{
    if (cancel && cancel->load())
        throw std::runtime_error("graph links: line-surface linking cancelled");
}

// Interpolate entries flagged bad from nearest good neighbours.
void interpolateBad(std::vector<cv::Vec3d>& values, std::vector<char>& bad, bool unitize)
{
    const int n = int(values.size());
    int firstGood = -1;
    for (int i = 0; i < n; ++i)
        if (!bad[i]) { firstGood = i; break; }
    if (firstGood < 0) return;
    for (int i = 0; i < firstGood; ++i) values[i] = values[firstGood];
    int lastGood = firstGood;
    for (int i = firstGood + 1; i < n; ++i) {
        if (bad[i]) continue;
        for (int j = lastGood + 1; j < i; ++j) {
            const double f = double(j - lastGood) / (i - lastGood);
            values[j] = values[lastGood] * (1 - f) + values[i] * f;
            if (unitize) values[j] = unit(values[j]);
        }
        lastGood = i;
    }
    for (int i = lastGood + 1; i < n; ++i) values[i] = values[lastGood];
    std::fill(bad.begin(), bad.end(), 0);
}

std::vector<cv::Vec3d> gaussianAlong(const std::vector<cv::Vec3d>& values, double sigma)
{
    const int n = int(values.size());
    std::vector<cv::Vec3d> out(n);
    const int radius = int(std::ceil(3 * sigma));
    for (int i = 0; i < n; ++i) {
        cv::Vec3d sum{0, 0, 0};
        double weight = 0;
        for (int k = -radius; k <= radius; ++k) {
            const int j = i + k;
            if (j < 0 || j >= n) continue;
            const double w = std::exp(-0.5 * k * k / (sigma * sigma));
            sum += values[j] * w;
            weight += w;
        }
        out[i] = sum / weight;
    }
    return out;
}

// Runs work(column) for every column on the sampler's workers. Progress is
// reported between blocks, from the calling thread.
template<class F>
void forEachColumn(int cols, const SheetNormalSource& sampler, const LineSurfaceParams& params,
                   const char* stage, const std::atomic_bool* cancel, const F& work)
{
    const size_t workers = sampler.workers();
    const int block = workers == 1 ? 1 : int(8 * workers);
    for (int first = 0; first < cols; first += block) {
        objects::util::reportProgress(params.progress, stage, first, cols);
        objects::parallelFor(size_t(std::min(block, cols - first)), workers, [&](size_t i) {
            checkCancelled(cancel);
            work(first + int(i));
        });
    }
    objects::util::reportProgress(params.progress, stage, cols, cols);
}

// The reduced fast strip: centerline resampled every stripSpacing,
// marched stripRowsEachSide rows out along the in-sheet cross direction
// while following the selected sheet normals (CT structure tensor or lasagna).
std::shared_ptr<SurfaceGrid> buildStrip(const LineData& fiber, const SheetNormalSource& sampler,
                                        const LineSurfaceParams& params, const std::atomic_bool* cancel)
{
    const double spacing = params.stripSpacing;
    const int rowsEachSide = std::max(0, params.stripRowsEachSide);
    const int rows = 2 * rowsEachSide + 1;
    const int middle = rowsEachSide;
    const auto& arc = fiber.arclength;

    std::vector<double> columns;
    for (double a = arc[fiber.firstLine]; a < arc[fiber.lastLine]; a += spacing) columns.push_back(a);
    if (columns.size() < 2 || arc[fiber.lastLine] - columns.back() > spacing * 0.25)
        columns.push_back(arc[fiber.lastLine]);
    else
        columns.back() = arc[fiber.lastLine];
    const int cols = int(columns.size());
    auto atArc = [&](double a) {
        auto it = std::lower_bound(arc.begin(), arc.end(), a);
        if (it == arc.begin()) return fiber.line.front();
        if (it == arc.end()) return fiber.line.back();
        const size_t hi = size_t(it - arc.begin());
        const double span = arc[hi] - arc[hi - 1];
        const double t = span > 0 ? (a - arc[hi - 1]) / span : 0;
        return fiber.line[hi - 1] * (1 - t) + fiber.line[hi] * t;
    };

    std::vector<cv::Vec3d> center(cols), tangent(cols), normal(cols);
    std::vector<char> badNormal(cols, 0);
    for (int c = 0; c < cols; ++c) center[c] = atArc(columns[c]);
    for (int c = 0; c < cols; ++c)
        tangent[c] = unit(center[std::min(c + 1, cols - 1)] - center[std::max(c - 1, 0)]);
    forEachColumn(cols, sampler, params, "sampling centerline normals", cancel, [&](int c) {
        const auto sample = sampler.sampleNormal(center[c], cancel);
        badNormal[c] = !sample.valid || cv::norm(sample.normal) < 1e-6;
        normal[c] = badNormal[c] ? cv::Vec3d{0, 0, 0} : unit(sample.normal);
    });
    if (std::all_of(badNormal.begin(), badNormal.end(), [](char b) { return b; }))
        throw std::runtime_error("no valid sheet normals along fiber " + fiber.uuid);
    int previous = -1;
    for (int c = 0; c < cols; ++c) {
        if (badNormal[c]) continue;
        if (previous >= 0 && normal[c].dot(normal[previous]) < 0) normal[c] = -normal[c];
        previous = c;
    }
    interpolateBad(normal, badNormal, true);
    {
        auto smoothed = gaussianAlong(normal, 2.0);
        for (auto& n : smoothed) n = unit(n);
        for (int c = 0; c < cols; ++c)
            if (normal[c].dot(smoothed[c]) < std::cos(35.0 * CV_PI / 180.0)) badNormal[c] = 1;
        interpolateBad(normal, badNormal, true);
        for (int c = 0; c < cols; ++c)
            if (std::abs(normal[c].dot(tangent[c])) > std::cos(20.0 * CV_PI / 180.0)) badNormal[c] = 1;
        interpolateBad(normal, badNormal, true);
    }
    std::vector<cv::Vec3d> cross(cols);
    std::vector<char> badCross(cols, 0);
    for (int c = 0; c < cols; ++c) {
        cross[c] = unit(normal[c].cross(tangent[c]));
        badCross[c] = cv::norm(cross[c]) < 0.5;
    }
    if (std::all_of(badCross.begin(), badCross.end(), [](char b) { return b; }))
        throw std::runtime_error("no usable in-sheet cross direction for fiber " + fiber.uuid);
    interpolateBad(cross, badCross, true);

    const int stepsPerRow = std::max(1, int(std::lround(spacing / params.stripMarchStep)));
    const double step = spacing / stepsPerRow;
    std::vector<cv::Vec3d> xyz(size_t(rows) * cols);
    for (int c = 0; c < cols; ++c) xyz[size_t(middle) * cols + c] = center[c];
    // Columns march independently. Start where the centerline pass finished
    // so its most recent CT normals can be reused before eviction.
    forEachColumn(cols, sampler, params, "marching normal strips", cancel, [&](int marched) {
        const int c = cols - 1 - marched;
        for (int side : {-1, 1}) {
            if (rowsEachSide == 0) break;
            cv::Vec3d p = center[c], direction = cross[c] * double(side), n = normal[c];
            for (int r = 1; r <= rowsEachSide; ++r) {
                for (int k = 0; k < stepsPerRow; ++k) {
                    const auto sample = sampler.sampleNormal(p, cancel);
                    if (sample.valid && cv::norm(sample.normal) > 1e-6) {
                        auto local = unit(sample.normal);
                        if (local.dot(n) < 0) local = -local;
                        if (local.dot(n) > std::cos(35.0 * CV_PI / 180.0)) n = local;
                    }
                    auto d = unit(direction - n * direction.dot(n));
                    if (cv::norm(d) < 0.5 || d.dot(direction) < 0.5) d = direction;
                    direction = d;
                    p += direction * step;

                }
                xyz[size_t(middle + side * r) * cols + c] = p;
            }
        }
    });
    // Contract inner-bend rows before they can fold across the centerline.
    std::vector<double> radius(cols, std::numeric_limits<double>::infinity());
    std::vector<cv::Vec3d> curvatureDir(cols, cv::Vec3d{0, 0, 0});
    for (int c = 1; c + 1 < cols; ++c) {
        const auto dt = tangent[c + 1] - tangent[c - 1];
        const double angle = std::asin(std::clamp(cv::norm(tangent[c + 1].cross(tangent[c - 1])), 0.0, 1.0));
        if (angle > 1e-6) {
            radius[c] = (columns[c + 1] - columns[c - 1]) / angle;
            curvatureDir[c] = unit(dt);
        }
    }
    // Repair offsets that swing, run backwards, or collapse. Smooth more
    // widely near folds, retaining the contraction on the inside of bends.
    for (int r = 0; r < rows; ++r) {
        if (r == middle) continue;
        std::vector<cv::Vec3d> offset(cols);
        std::vector<char> bad(cols, 0);
        for (int c = 0; c < cols; ++c) offset[c] = xyz[size_t(r) * cols + c] - center[c];
        const double length = std::abs(r - middle) * spacing;
        std::vector<double> cap(cols, length);
        std::vector<cv::Vec3d> capValues(cols);
        for (int c = 0; c < cols; ++c) {
            if (curvatureDir[c].dot(unit(offset[c])) > 0.3 && std::isfinite(radius[c]))
                cap[c] = std::clamp(0.8 * radius[c], 0.35 * length, length);
            capValues[c] = {cap[c], 0, 0};
        }
        capValues = gaussianAlong(capValues, 2.0);
        for (int c = 0; c < cols; ++c) cap[c] = std::min(cap[c], capValues[c][0]);
        for (int c = 0; c < cols; ++c) {
            const auto o = unit(offset[c]);
            const auto prev = unit(offset[std::max(c - 1, 0)]);
            const auto next = unit(offset[std::min(c + 1, cols - 1)]);
            const bool swings = (c > 0 && o.dot(prev) < std::cos(45.0 * CV_PI / 180.0)) &&
                (c + 1 < cols && o.dot(next) < std::cos(45.0 * CV_PI / 180.0));
            const bool backwards = c + 1 < cols &&
                (xyz[size_t(r) * cols + c + 1] - xyz[size_t(r) * cols + c]).dot(tangent[c]) <= 0;
            bad[c] = swings || backwards || cv::norm(offset[c]) < 0.5 * length;
        }
        std::vector<char> folded = bad;
        if (std::count(bad.begin(), bad.end(), char(1)) == cols)
            for (int c = 0; c < cols; ++c) {
                offset[c] = cross[c] * double(r - middle) * spacing;
                bad[c] = folded[c] = 0;
            }
        interpolateBad(offset, bad, false);
        const auto narrow = gaussianAlong(offset, 1.0), wide = gaussianAlong(offset, 3.0);
        std::vector<char> nearFold(cols, 0);
        for (int c = 0; c < cols; ++c)
            if (folded[c])
                for (int k = std::max(0, c - 4); k <= std::min(cols - 1, c + 4); ++k) nearFold[k] = 1;
        for (int c = 0; c < cols; ++c) {
            const auto& smoothed = nearFold[c] ? wide[c] : narrow[c];
            const double target = cap[c] < length - 1e-9 ? std::clamp(cv::norm(smoothed), 0.35 * length, cap[c]) : length;
            xyz[size_t(r) * cols + c] = center[c] + unit(smoothed) * target;
        }
    }

    cv::Mat_<cv::Vec3f> points(rows, cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            points(r, c) = cv::Vec3f(xyz[size_t(r) * cols + c]);
    return std::make_shared<SurfaceGrid>(points, cv::Vec2f(1.0f, 1.0f));
}

// Cache source identity without traversing a potentially enormous chunk tree.
// Volume chunks are treated as immutable; rebuildStrips explicitly refreshes
// entries after in-place voxel edits. Read metadata once per detector run.
nlohmann::json volumeIdentity(const std::filesystem::path& volume, int level)
{
    namespace fs = std::filesystem;
    const auto location = volume.string();
    nlohmann::json identity{{"location", location}};
    if (location.find("://") != std::string::npos) return identity;
    std::error_code ec;
    const auto path = fs::weakly_canonical(location, ec);
    if (!ec) identity["location"] = path.string();
    auto metadata = [&](const fs::path& file) {
        if (!fs::is_regular_file(file)) return;
        std::ifstream in(file, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read normal-source metadata: " + file.string());
        std::ostringstream content;
        content << in.rdbuf();
        if (in.bad()) throw std::runtime_error("cannot read normal-source metadata: " + file.string());
        identity["metadata"][file.string()] = content.str();
    };
    if (fs::is_regular_file(path)) metadata(path);
    else {
        for (const auto& dir : {path, path / std::to_string(level)})
            for (const char* name : {".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json", "meta.json"})
                metadata(dir / name);
    }
    return identity;
}

std::optional<nlohmann::json> SheetNormalSource::identity() const
{
    if (ct_) return volumeIdentity(ctVolume_, level_);
    if (lasagna_) return nlohmann::json{{"normal_x", volumeIdentity(normalX_, level_)},
                                        {"normal_y", volumeIdentity(normalY_, level_)}};
    if (pooled_) {
        // The pack's dataset and how it was packed, wherever it is; a pack
        // that records no dataset is its location.
        const auto meta = nlohmann::json::parse(pooled_->metadata());
        nlohmann::json identity{{"array_shape", meta.at("array_shape")},
                                {"ct_mask", meta.value("ct_mask", nlohmann::json())}};
        if (const auto dataset = meta.find("lasagna_identity"); dataset != meta.end() && !dataset->is_null())
            identity["lasagna_identity"] = *dataset;
        else
            identity["location"] = volumeIdentity(pool_, 0).at("location");
        return nlohmann::json{{"normal_pool", identity}};
    }
    return std::nullopt;
}

nlohmann::json stripCacheKey(const LineData& fiber, const LineSurfaceParams& p,
                            double sourceScale, const SheetNormalSource& sampler,
                            const nlohmann::json& source)
{
    // Store exact inputs, avoiding hash collisions and ignoring unrelated
    // fiber JSON edits (names, annotations) and surface-link acceptance gates.
    // Bump version whenever buildStrip's geometry algorithm changes.
    nlohmann::json key{{"format", "vc-fiber-strip"}, {"version", 2}, {"uuid", fiber.uuid},
        {"source", source}, {"normal_method", sampler.method()}, {"source_scale", sourceScale},
        {"working_to_base_scale", p.workingToBaseScale}, {"ct_to_base_scale", p.ctToBaseScale},
        {"ct_level", p.ctLevel}, {"spacing", p.stripSpacing}, {"rows_each_side", p.stripRowsEachSide},
        {"march_step", p.stripMarchStep}, {"first_line", fiber.firstLine}, {"last_line", fiber.lastLine}};
    for (const auto& point : fiber.line) key["line"].push_back({point[0], point[1], point[2]});
    for (const auto& point : fiber.controls) key["controls"].push_back({point[0], point[1], point[2]});
    return key;
}

std::shared_ptr<SurfaceGrid> cachedStrip(const LineData& fiber, const SheetNormalSource& sampler,
    const LineSurfaceParams& p, double sourceScale, const std::optional<nlohmann::json>& source,
    DetectorReport& report, const std::atomic_bool* cancel)
{
    if (fiber.stripCacheFile.empty() || !source) return buildStrip(fiber, sampler, p, cancel);
    checkCancelled(cancel);
    const auto key = stripCacheKey(fiber, p, sourceScale, sampler, *source);
    if (!fiber.rebuildStrip) {
        objects::util::reportProgress(p.progress, "checking cached fiber strip");
        try {
            std::ifstream in(fiber.stripCacheFile, std::ios::binary);
            if (in) {
                const auto cached = nlohmann::json::from_cbor(in);
                if (cached.at("key") == key) {
                    const int rows = cached.at("rows").get<int>();
                    const int cols = cached.at("cols").get<int>();
                    const auto& xyz = cached.at("points");
                    const double maxCols = std::ceil((fiber.arclength[fiber.lastLine] -
                        fiber.arclength[fiber.firstLine]) / p.stripSpacing) + 1;
                    if (rows != 2 * p.stripRowsEachSide + 1 || cols < 2 || cols > maxCols ||
                        !xyz.is_array() || xyz.size() != size_t(rows) * size_t(cols))
                        throw std::runtime_error("invalid strip dimensions");
                    cv::Mat_<cv::Vec3f> points(rows, cols);
                    for (size_t i = 0; i < xyz.size(); ++i) {
                        const auto v = xyz[i].get<std::array<float, 3>>();
                        for (float value : v)
                            if (!std::isfinite(value)) throw std::runtime_error("non-finite strip point");
                        points(int(i / cols), int(i % cols)) = {v[0], v[1], v[2]};
                    }
                    checkCancelled(cancel);
                    objects::util::reportProgress(p.progress, "using cached fiber strip");
                    return std::make_shared<SurfaceGrid>(points, cv::Vec2f(1.f, 1.f));
                }
            }
        } catch (const std::exception&) {
            checkCancelled(cancel);
            // Truncated, malformed or obsolete caches are disposable. Rebuild
            // them using the normal path instead of skipping this fiber.
            objects::util::reportProgress(p.progress, "rebuilding invalid fiber strip cache");
        }
    }
    const auto strip = buildStrip(fiber, sampler, p, cancel);
    checkCancelled(cancel);
    // Publish one complete file atomically. Concurrent runs can safely read
    // the old entry until rename, and failed/cancelled builds never replace it.
    const auto temporary = std::filesystem::path(fiber.stripCacheFile.string() + "." + vc::objects::util::newUuid() + ".tmp");
    try {
        const auto& points = *strip->rawPointsPtr();
        nlohmann::json cached{{"key", key}, {"rows", points.rows}, {"cols", points.cols},
                              {"points", nlohmann::json::array()}};
        for (const auto& point : points) {
            for (float value : {point[0], point[1], point[2]})
                if (!std::isfinite(value)) throw std::runtime_error("non-finite strip point");
            cached["points"].push_back({point[0], point[1], point[2]});
        }
        const auto bytes = nlohmann::json::to_cbor(cached);
        std::filesystem::create_directories(fiber.stripCacheFile.parent_path());
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(temporary, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        out.close();
        checkCancelled(cancel);
        std::filesystem::rename(temporary, fiber.stripCacheFile);
        objects::util::reportProgress(p.progress, "saved fiber strip cache");
    } catch (const std::exception& e) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        checkCancelled(cancel);
        report.problems.push_back(fiber.uuid + ": could not save strip cache: " + e.what());
    }
    return strip;
}

// Indexed surface and area-weighted vertex normals, using the same
// diagonal as SurfaceIndex: (00,10,01) and (10,11,01).
struct Mesh {
    std::shared_ptr<SurfaceGrid> quad;
    SurfaceIndex index;
    std::vector<cv::Vec3d> vertices, normals;
    cv::Vec3d low = cv::Vec3d::all(std::numeric_limits<double>::infinity());
    cv::Vec3d high = -low;

    explicit Mesh(std::shared_ptr<SurfaceGrid> q) : quad(std::move(q))
    {

        const auto& points = *quad->rawPointsPtr();
        if (points.rows < 2 || points.cols < 2)
            throw std::runtime_error("surface needs at least two rows and columns");
        std::vector<cv::Vec3d> gridNormals(points.total(), cv::Vec3d{0, 0, 0});
        for (int r = 0; r + 1 < points.rows; ++r)
            for (int c = 0; c + 1 < points.cols; ++c) {
                if (!validQuad(r, c)) continue;
                const size_t a = size_t(r) * points.cols + c, b = a + 1;
                const size_t d = a + points.cols, e = d + 1;
                const cv::Vec3d n0 = (cv::Vec3d(points(r, c + 1)) - cv::Vec3d(points(r, c))).cross(
                    cv::Vec3d(points(r + 1, c)) - cv::Vec3d(points(r, c)));
                const cv::Vec3d n1 = (cv::Vec3d(points(r + 1, c + 1)) - cv::Vec3d(points(r, c + 1))).cross(
                    cv::Vec3d(points(r + 1, c)) - cv::Vec3d(points(r, c + 1)));
                for (size_t i : {a, b, d}) gridNormals[i] += n0;
                for (size_t i : {b, e, d}) gridNormals[i] += n1;
            }
        for (int r = 0; r < points.rows; ++r)
            for (int c = 0; c < points.cols; ++c) {
                if (!vc::geometry::validSurfacePoint(points(r, c))) continue;
                const cv::Vec3d p(points(r, c));
                vertices.push_back(p);
                normals.push_back(unit(gridNormals[size_t(r) * points.cols + c]));
                for (int d = 0; d < 3; ++d) {
                    low[d] = std::min(low[d], p[d]);
                    high[d] = std::max(high[d], p[d]);
                }
            }
        if (vertices.empty() || std::none_of(normals.begin(), normals.end(),
                                            [](const auto& n) { return cv::norm(n) > 0.5; }))
            throw std::runtime_error("surface has no usable triangles");

        index.rebuild({quad});
    }

    bool validQuad(int r, int c) const
    {
        const auto& p = *quad->rawPointsPtr();
        return vc::geometry::validSurfacePoint(p(r, c)) && vc::geometry::validSurfacePoint(p(r, c + 1)) && vc::geometry::validSurfacePoint(p(r + 1, c)) && vc::geometry::validSurfacePoint(p(r + 1, c + 1));
    }
    bool inBox(const cv::Vec3d& p, double margin) const
    {
        for (int d = 0; d < 3; ++d)
            if (p[d] < low[d] - margin || p[d] > high[d] + margin) return false;
        return true;
    }
    struct Hit { double distance, normalDot; cv::Vec2d grid; };
    std::optional<Hit> nearest(const cv::Vec3d& p, const cv::Vec3d& normal, double tolerance) const
    {
        if (!inBox(p, tolerance)) return {};
        SurfaceIndex::PointQuery query;
        query.worldPoint = cv::Vec3f(p);
        query.tolerance = float(tolerance);
        const auto hit = index.locate(query);
        if (!hit) return {};
        const cv::Vec2d grid(hit->grid);
        const auto& points = *quad->rawPointsPtr();
        const int col = std::clamp(int(std::floor(grid[0])), 0, points.cols - 2);
        const int row = std::clamp(int(std::floor(grid[1])), 0, points.rows - 2);
        // A hit on an edge of a hole can round into the empty cell. Try
        // neighbouring cells that also contain that boundary point.
        for (int r = row; r >= std::max(0, row - 1); --r)
            for (int c = col; c >= std::max(0, col - 1); --c) {
                const double u = grid[0] - c, v = grid[1] - r;
                if (u < -1e-5 || v < -1e-5 || u > 1 + 1e-5 || v > 1 + 1e-5 || !validQuad(r, c)) continue;
                const cv::Vec3d a(points(r, c)), b(points(r, c + 1));
                const cv::Vec3d d(points(r + 1, c)), e(points(r + 1, c + 1));
                const auto n = unit(u + v <= 1 ? (b - a).cross(d - a) : (e - b).cross(d - b));
                return Hit{hit->distance, std::abs(n.dot(normal)), grid};
            }
        return {};
    }
};

struct Surface {
    std::string uuid;
    std::unique_ptr<Mesh> mesh;
};

struct Proposal {
    size_t surface = 0;
    std::vector<size_t> contacts;
    double contact = 0, stripSame = 0, stripAdjacent = 0, linkedSame = 0, linkedAdjacent = 0;
    bool anchor = false;
    int round = -1;
};

// Median sample spacing gives isolated contacts their own sample length.
double contactLength(const LineData& fiber, const std::vector<size_t>& contacts, double gap)
{
    std::vector<double> steps;
    for (size_t i = fiber.firstLine + 1; i <= fiber.lastLine; ++i)
        steps.push_back(fiber.arclength[i] - fiber.arclength[i - 1]);
    std::nth_element(steps.begin(), steps.begin() + steps.size() / 2, steps.end());
    const double step = steps[steps.size() / 2];
    double total = 0;
    size_t start = 0;
    for (size_t i = 1; i <= contacts.size(); ++i)
        if (i == contacts.size() || fiber.arclength[contacts[i]] - fiber.arclength[contacts[i - 1]] > gap) {
            total += fiber.arclength[contacts[i - 1]] - fiber.arclength[contacts[start]] + step;
            start = i;
        }
    return total;
}

bool sameSheet(double distance, double dot, const LineSurfaceParams& p)
{
    return distance <= p.sameSheet && dot > p.sameNormal;
}
bool adjacentSheet(double distance, double dot, const LineSurfaceParams& p)
{
    return distance >= p.adjacentLow && distance <= p.adjacentHigh && dot > p.adjacentNormal;
}

std::pair<double, double> stripAgreement(const Mesh& strip, const Mesh& surface,
                                        const LineSurfaceParams& p, const std::atomic_bool* cancel)
{
    const int rows = strip.quad->rawPointsPtr()->rows;
    double weight = 0, same = 0, adjacent = 0;
    size_t selected = 0;
    for (size_t i = 0; i < surface.vertices.size(); ++i) {
        if ((i & 1023) == 0) checkCancelled(cancel);
        if (!strip.inBox(surface.vertices[i], p.stripMargin)) continue;
        ++selected;
        const auto hit = strip.nearest(surface.vertices[i], surface.normals[i], p.adjacentHigh);
        const int rowDistance = hit ? std::abs(std::clamp(int(std::lround(hit->grid[1])), 0, rows - 1) - rows / 2)
                                    : int(p.stripWeights.size());
        const double w = rowDistance < int(p.stripWeights.size()) ? p.stripWeights[rowDistance] : 0.05;
        weight += w;
        if (!hit) continue;
        if (sameSheet(hit->distance, hit->normalDot, p)) same += w;
        else if (adjacentSheet(hit->distance, hit->normalDot, p)) adjacent += w;
    }
    if (selected < 5 || weight <= 0) return {0, 0};
    return {same / weight, adjacent / weight};
}

// Without a normal field there is no strip: measure the eligible centerline
// points themselves against the surface, by distance alone. Points farther than
// adjacentHigh from the surface bounds cannot be on either sheet; skip them.
std::pair<double, double> lineAgreement(const LineData& line, const Mesh& surface,
                                        const LineSurfaceParams& p, const std::atomic_bool* cancel)
{
    size_t selected = 0, same = 0, adjacent = 0;
    for (size_t i = line.firstLine; i <= line.lastLine; ++i) {
        if (((i - line.firstLine) & 1023) == 0) checkCancelled(cancel);
        if (!surface.inBox(line.line[i], p.adjacentHigh)) continue;
        ++selected;
        const auto hit = surface.nearest(line.line[i], cv::Vec3d{0, 0, 0}, p.adjacentHigh);
        if (!hit) continue;
        if (hit->distance <= p.sameSheet) ++same;
        else if (hit->distance >= p.adjacentLow) ++adjacent;
    }
    if (selected < 5) return {0, 0};
    return {double(same) / selected, double(adjacent) / selected};
}

struct Relation {
    std::vector<double> distance, normalDot;
    explicit Relation(size_t n) : distance(n, std::numeric_limits<double>::infinity()), normalDot(n, 0) {}
    void update(const Mesh& self, const Mesh& other, const LineSurfaceParams& p,
                const std::atomic_bool* cancel)
    {
        for (int d = 0; d < 3; ++d)
            if (self.high[d] + p.stripMargin < other.low[d] || other.high[d] + p.stripMargin < self.low[d]) return;
        for (size_t i = 0; i < self.vertices.size(); ++i) {
            if ((i & 1023) == 0) checkCancelled(cancel);
            if (!other.inBox(self.vertices[i], p.stripMargin)) continue;
            const auto hit = other.nearest(self.vertices[i], self.normals[i], p.adjacentHigh);
            if (hit && hit->distance < distance[i]) {
                distance[i] = hit->distance;
                normalDot[i] = hit->normalDot;
            }
        }
    }
    std::pair<double, double> fractions(const LineSurfaceParams& p) const
    {
        size_t same = 0, adjacent = 0;
        for (size_t i = 0; i < distance.size(); ++i) {
            if (sameSheet(distance[i], normalDot[i], p)) ++same;
            else if (adjacentSheet(distance[i], normalDot[i], p)) ++adjacent;
        }
        if (distance.empty()) return {0, 0};
        return {double(same) / distance.size(), double(adjacent) / distance.size()};
    }
};

void autoLink(const LineData& fiber, std::vector<Proposal>& proposals, const std::vector<Surface>& surfaces,
              const SheetNormalSource& sampler, const LineSurfaceParams& p, double sourceScale,
              const std::optional<nlohmann::json>& source, DetectorReport& report, const std::atomic_bool* cancel)
{
    if (proposals.empty()) return;
    std::optional<Mesh> strip;
    if (sampler.available()) {
        const auto stripGeometry = cachedStrip(fiber, sampler, p, sourceScale, source, report, cancel);
        objects::util::reportProgress(p.progress, "indexing normal strip");
        strip.emplace(stripGeometry);
    }
    std::vector<size_t> fresh;
    std::vector<std::unique_ptr<Relation>> relations(proposals.size());
    for (size_t i = 0; i < proposals.size(); ++i) {
        objects::util::reportProgress(p.progress, "checking contact anchors", i, proposals.size());
        auto& c = proposals[i];
        const auto& surface = *surfaces[c.surface].mesh;
        c.contact = contactLength(fiber, c.contacts, p.contactGap);
        if (c.contact >= p.anchorContact) {
            std::tie(c.stripSame, c.stripAdjacent) = strip ? stripAgreement(*strip, surface, p, cancel)
                                                           : lineAgreement(fiber, surface, p, cancel);
            c.anchor = c.stripSame > 0 && c.stripSame > p.stripGateRatio * c.stripAdjacent + p.stripGateMargin;
        }
        if (c.anchor) {
            c.round = 0;
            fresh.push_back(i);
        } else relations[i] = std::make_unique<Relation>(surface.vertices.size());
    }
    for (int round = 1; round <= p.maxRounds && !fresh.empty(); ++round) {
        checkCancelled(cancel);
        std::vector<size_t> pending;
        for (size_t i = 0; i < proposals.size(); ++i)
            if (proposals[i].round < 0) pending.push_back(i);
        const size_t width = std::min<size_t>(8, std::max(1u, std::thread::hardware_concurrency()));
        for (size_t first = 0; first < pending.size(); first += width) {
            objects::util::reportProgress(p.progress, "growing linked surfaces", first, pending.size());
            std::vector<std::future<void>> jobs;
            for (size_t j = first; j < std::min(first + width, pending.size()); ++j)
                jobs.push_back(std::async(std::launch::async, [&, i = pending[j]] {
                    for (size_t f : fresh)
                        relations[i]->update(*surfaces[proposals[i].surface].mesh,
                                             *surfaces[proposals[f].surface].mesh, p, cancel);
                }));
            for (auto& job : jobs) job.get();
        }
        objects::util::reportProgress(p.progress, "growing linked surfaces", pending.size(), pending.size());
        fresh.clear();
        for (size_t i : pending) {
            auto& c = proposals[i];
            std::tie(c.linkedSame, c.linkedAdjacent) = relations[i]->fractions(p);
            if (c.linkedSame >= p.growSame && c.linkedSame > p.growRatio * c.linkedAdjacent) {
                c.round = round;
                fresh.push_back(i);
            }
        }
    }
}

nlohmann::json settingsJson(const LineSurfaceParams& p)
{
    return {{"surface_scale", p.surfaceScale},
            {"working_to_base_scale", p.workingToBaseScale},
            {"ct_to_base_scale", p.ctToBaseScale}, {"ct_level", p.ctLevel},
            {"proximity", p.proximity}, {"min_contacts", p.minContacts},
            {"strip_spacing", p.stripSpacing}, {"strip_rows_each_side", p.stripRowsEachSide},
            {"strip_march_step", p.stripMarchStep}, {"contact_gap", p.contactGap}, {"anchor_contact", p.anchorContact},
            {"same_sheet", p.sameSheet}, {"adjacent_low", p.adjacentLow}, {"adjacent_high", p.adjacentHigh},
            {"same_normal", p.sameNormal}, {"adjacent_normal", p.adjacentNormal},
            {"grow_same", p.growSame}, {"grow_ratio", p.growRatio}, {"strip_weights", p.stripWeights},
            {"strip_gate_ratio", p.stripGateRatio}, {"strip_gate_margin", p.stripGateMargin},
            {"strip_margin", p.stripMargin}, {"max_rounds", p.maxRounds}};
}

void validateParams(const LineSurfaceParams& p)
{
    const auto settings = settingsJson(p);
    for (const auto& [name, value] : settings.items())
        if (value.is_number() && (!std::isfinite(value.get<double>()) || value.get<double>() < 0))
            throw std::invalid_argument("graph links: invalid " + name);
    if (p.surfaceScale <= 0 || p.workingToBaseScale <= 0 || p.ctToBaseScale <= 0 || p.ctLevel < 0 ||
        !std::isfinite(p.workingToBaseScale / p.ctToBaseScale) ||
        p.workingToBaseScale / p.ctToBaseScale <= 0 ||
        p.proximity <= 0 || p.minContacts < 2 || p.stripSpacing <= 0 || p.stripMarchStep <= 0 ||
        p.stripRowsEachSide < 1 || p.stripRowsEachSide > (std::numeric_limits<int>::max() - 1) / 2 ||
        p.stripSpacing / p.stripMarchStep > std::numeric_limits<int>::max() ||
        p.sameSheet <= 0 || p.adjacentLow <= p.sameSheet || p.adjacentHigh <= p.adjacentLow ||
        p.sameNormal > 1 || p.adjacentNormal > 1 || p.growSame > 1 || p.stripGateRatio <= 0 ||
        p.maxRounds < 1 || p.edgeKind.empty())
        throw std::invalid_argument("graph links: invalid fiber-surface parameters");
    for (double w : p.stripWeights)
        if (!std::isfinite(w) || w < 0) throw std::invalid_argument("graph links: invalid strip weight");
}

}  // namespace

void validateLineSurfaceParams(const LineSurfaceParams& params, double sourceScale)
{
    validateParams(params);
    validateCoordinateParams(params, sourceScale);
    validateCoordinateParams(params, params.surfaceScale);
    if (params.volumeUuid && params.workingToBaseScale != 1.0)
        throw std::invalid_argument("volume_uuid requires working_to_base_scale=1 (volume voxels)");
    if (!std::isfinite(sourceScale) || sourceScale <= 0)
        throw std::invalid_argument("graph links: invalid source coordinate scale");
}

Detection detectLinesToSurfaces(StoredGeometry& inputs, size_t lineCount, const LineLoader& load,
    const std::filesystem::path& ctVolume,
    const LineSurfaceParams& params, double sourceScale, const char* detector, int version,
    const std::atomic_bool* cancel, const LineIncremental* incremental)
{
    validateLineSurfaceParams(params, sourceScale);
    SheetNormalSource::checkNormalSourceChoice(ctVolume, params);
    const bool tracks = std::string(detector) == kTrackSurfaceDetector;
    Detection detection;
    detection.detector = detector; detection.version = version;
    detection.replaceStalePending = params.replaceStalePending;
    DetectorReport& report = detection.report;
    std::set<std::string> failed; // objects that could not be loaded or linked
    try {
        checkCancelled(cancel);
        const auto objects = incremental ? incremental->surfaces : inputs.select("surface", params.surfaceUuids);
        const auto surfaceScales = coordinateScales(objects, params, params.surfaceScale);
        std::map<std::string, nlohmann::json> surfaceFrames;
        for (const auto& object : objects) surfaceFrames[object.uuid] = coordinateProvenance(object, params);
        objects::util::reportProgress(params.progress, "opening normal source");
        const SheetNormalSource sampler(ctVolume, params);
        std::optional<nlohmann::json> stripSource;
        if (!tracks && sampler.available()) {
            try {
                stripSource = sampler.identity();
            } catch (const std::exception& e) {
                report.problems.push_back(std::string("fiber strip cache unavailable: ") + e.what());
            }
        }
        std::set<std::string> identities;
        auto unique = [&](const std::string& uuid) {
            if (!identities.insert(uuid).second)
                throw std::runtime_error("graph links: duplicate input UUID " + uuid);
        };
        std::vector<Surface> surfaces;
        size_t surfaceNumber = 0;
        for (const auto& object : objects) {
            objects::util::reportProgress(params.progress, "loading surfaces", surfaceNumber++, objects.size(), object.uuid);
            checkCancelled(cancel);
            std::shared_ptr<SurfaceGrid> quad;
            std::unique_ptr<Mesh> mesh;
            std::string uuid;
            try {
                quad = surfaceGrid(inputs.load(object));
                uuid = object.uuid;
                const auto scale = quad->scale();
                if (!(scale[0] > 0) || !(scale[1] > 0) || !std::isfinite(scale[0]) || !std::isfinite(scale[1]))
                    throw std::runtime_error("invalid surface scale");
                quad = scaledSurfaceGrid(quad, surfaceScales.at(object.uuid), params.volumeUuid.has_value());
                mesh = std::make_unique<Mesh>(quad);
            } catch (const std::exception& e) {
                report.problems.push_back(object.uuid + ": " + e.what() + ", skipped");
                failed.insert(object.uuid);
                continue;
            }
            unique(uuid);
            surfaces.push_back({uuid, std::move(mesh)});
        }
        objects::util::reportProgress(params.progress, "loading surfaces", objects.size(), objects.size());
        report.objectsConsidered = int64_t(surfaces.size());
        // One discovery index finds every surface touched by each dense line
        // point. locateAll returns one nearest hit per surface.
        SurfaceIndex discovery;

        std::vector<SurfaceIndex::SurfacePtr> grids;
        std::unordered_map<SurfaceGrid*, size_t> surfaceIndex;
        for (size_t i = 0; i < surfaces.size(); ++i) {
            grids.push_back(surfaces[i].mesh->quad);
            surfaceIndex.emplace(grids.back().get(), i);
        }
        objects::util::reportProgress(params.progress, "building surface discovery index");
        discovery.rebuild(grids);
        std::vector<LinkCandidate> candidates;
        StaleEdgeScope scope{{params.edgeKind}, {}};
        if (!incremental)
            for (const auto& surface : surfaces) scope.objectUuids.push_back(surface.uuid);
        auto settings = settingsJson(params);
        settings[tracks ? "track_scale" : "fiber_scale"] = sourceScale;
        const auto linkingStage = tracks ? "linking tracks" : "linking fibers";
        for (size_t input = 0; input < lineCount; ++input) {
            checkCancelled(cancel);
            objects::util::reportProgress(params.progress, linkingStage, input, lineCount, "loading line");
            auto loaded = load(input, report);
            if (!loaded) {
                if (incremental) failed.insert(incremental->lines.at(input));
                continue;
            }
            const auto& fiber = *loaded;
            const double lineScale = fiber.sourceScale;
            unique(fiber.uuid);
            ++report.objectsConsidered;
            const auto item = std::string(tracks ? "track " : "fiber ") +
                std::to_string(input + 1) + "/" + std::to_string(lineCount);
            auto lineParams = params;
            lineParams.progress = objects::util::subtaskProgress(params.progress, linkingStage, input, lineCount, item);
            std::map<size_t, std::vector<size_t>> contacts;
            // An existing line is linked to the new surfaces alone.
            const bool existing = incremental && !incremental->fresh.contains(fiber.uuid);
            for (size_t i = fiber.firstLine; i <= fiber.lastLine; ++i) {
                if ((i & 255) == 0 || i == fiber.firstLine) {
                    checkCancelled(cancel);
                    objects::util::reportProgress(lineParams.progress, "finding surface contacts", i - fiber.firstLine, fiber.lastLine - fiber.firstLine + 1);
                }
                SurfaceIndex::PointQuery q;
                q.worldPoint = cv::Vec3f(fiber.line[i]);
                q.tolerance = float(params.proximity);
                for (const auto& hit : discovery.locateAll(q)) {
                    const auto surface = surfaceIndex.at(hit.surface.get());
                    if (existing && !incremental->fresh.contains(surfaces[surface].uuid)) continue;
                    contacts[surface].push_back(i);
                }
            }
            objects::util::reportProgress(lineParams.progress, "finding surface contacts",
                fiber.lastLine - fiber.firstLine + 1, fiber.lastLine - fiber.firstLine + 1);
            std::vector<Proposal> proposals;
            for (auto& [surface, lines] : contacts)
                if (lines.size() >= params.minContacts) {
                    Proposal proposal;
                    proposal.surface = surface;
                    proposal.contacts = std::move(lines);
                    proposals.push_back(std::move(proposal));
                }
            try {
                autoLink(fiber, proposals, surfaces, sampler, lineParams, lineScale, stripSource, report, cancel);
            } catch (const vc::SheetNormalSourceError&) {
                throw; // the source, not this line, failed: the whole run fails
            } catch (const std::exception& e) {
                checkCancelled(cancel);
                report.problems.push_back(fiber.uuid + ": " + e.what() + ", skipped");
                failed.insert(fiber.uuid);
                continue;
            }
            if (std::getenv("VC_FIBER_SURFACE_PROFILE")) {
                size_t eligible = 0, anchors = 0, linked = 0;
                double maxContact = 0, maxSame = 0, maxAdjacent = 0;
                for (const auto& proposal : proposals) {
                    eligible += proposal.contact >= params.anchorContact;
                    anchors += proposal.anchor;
                    linked += proposal.round >= 0;
                    maxContact = std::max(maxContact, proposal.contact);
                    maxSame = std::max(maxSame, proposal.stripSame);
                    maxAdjacent = std::max(maxAdjacent, proposal.stripAdjacent);
                }
                const nlohmann::json profile{{"fiber", fiber.uuid},
                    {"proposals", proposals.size()}, {"eligible", eligible}, {"anchors", anchors},
                    {"linked", linked}, {"max_contact", maxContact},
                    {"max_strip_same", maxSame}, {"max_strip_adjacent", maxAdjacent}};
                std::fprintf(stderr, "FIBER_SURFACE_FIBER %s\n", profile.dump().c_str());
            }
            if (!incremental) scope.objectUuids.push_back(fiber.uuid);
            for (const auto& p : proposals) {
                if (p.round < 0) continue;
                const auto& surface = surfaces[p.surface];
                const size_t median = p.contacts[p.contacts.size() / 2];
                const auto& contact = fiber.line[median];
                LinkCandidate c;
                c.aUuid = fiber.uuid;
                c.bUuid = surface.uuid;
                c.kind = params.edgeKind;
                c.aAnchor.points.push_back({tracks ? "points" : "line_points", {int64_t(median)}});
                c.aAnchor.position = std::array<double, 3>{contact[0] / lineScale,
                    contact[1] / lineScale, contact[2] / lineScale};
                SurfaceIndex::PointQuery q;
                q.worldPoint = cv::Vec3f(contact);
                q.tolerance = float(params.proximity);
                const auto hit = surface.mesh->index.locate(q);
                if (!hit) continue;
                nlohmann::json evidence{{"contacts", p.contacts.size()}, {"contact_length", p.contact},
                    {"anchor", p.anchor}, {"round", p.round}, {"strip_same", p.stripSame},
                    {"strip_adjacent", p.stripAdjacent}, {"linked_same", p.linkedSame},
                    {"linked_adjacent", p.linkedAdjacent}, {"median_line_index", median}};
                if (hit) {
                    const auto grid = hit->grid;
                    evidence["surface_grid"] = {grid[0], grid[1]};
                    const int row = hit->cell[1], col = hit->cell[0];
                    c.bAnchor.points = {{"points", {row, col}}, {"points", {row, col+1}},
                                        {"points", {row+1, col}}, {"points", {row+1, col+1}}};
                }
                c.score = p.anchor ? p.stripSame : p.linkedSame;
                auto metadata = nlohmann::json{{tracks ? "track_surface" : "fiber_surface", evidence}, {"settings", settings},
                    {"normal_source", sampler.location()},
                    {"normal_method", sampler.method()},
                    {"pred_dt_snap", false},
                    {"anchor_index_space", "line_points"}, {"anchor_position_space", "source"}, {"measurement_space", "working_voxels"}};
                if (tracks && fiber.object.track) {
                    metadata["track_dataset_ref"] = fiber.object.track->datasetRef;
                    metadata["track_source_id"] = fiber.object.track->externalKey;
                }
                metadata["settings"][tracks ? "track_scale" : "fiber_scale"] = lineScale;
                metadata["settings"]["surface_scale"] = surfaceScales.at(surface.uuid);
                metadata["coordinate_frame"] = nullptr; // clear a previous metadata-mode declaration
                if (params.volumeUuid)
                    metadata["coordinate_frame"] = {{"volume_uuid", *params.volumeUuid},
                        {"objects", {{fiber.uuid, coordinateProvenance(fiber.object, params)},
                                     {surface.uuid, surfaceFrames.at(surface.uuid)}}}};
                metadata["ct_volume"] = ctVolume.string();
                c.meta = metadata.dump();
                candidates.push_back(std::move(c));
            }
        }
        checkCancelled(cancel);
        objects::util::reportProgress(params.progress, linkingStage, lineCount, lineCount);
        if (incremental) scope = incrementalScope(params.edgeKind, incremental->selected, incremental->fresh, failed);
        detection.candidates = std::move(candidates);
        detection.scope = scope;
    } catch (const std::exception&) {
        if (!cancel || !cancel->load()) throw;
        report.problems.push_back(std::string(detector) + ": cancelled; no edges committed");
        detection.publish = false;
    }
    return detection;
}

DetectorReport linkLinesToSurfaces(objects::ObjectStore& db, StoredGeometry& inputs, size_t lineCount, const LineLoader& load,
    const std::filesystem::path& ctVolume,
    const LineSurfaceParams& params, double sourceScale, const char* detector, int version,
    const std::atomic_bool* cancel, const LineIncremental* incremental)
{
    const auto detection = detectLinesToSurfaces(inputs, lineCount, load, ctVolume, params, sourceScale, detector, version, cancel, incremental);
    try {
        return publishDetection(db, inputs, detection, params.progress, cancel);
    } catch (const std::exception&) {
        if (!cancel || !cancel->load()) throw;
        auto report = detection.report;
        report.problems.push_back(std::string(detector) + ": cancelled; no edges committed");
        return report;
    }
}

}  // namespace vc::object_links::detail
