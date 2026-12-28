#include <atomic>
#include <stdexcept>
#include <utility>
#include "vc/tracer/SheetGrowth.hpp"
#include "GrowPatchDirectionLoss.hpp"
#include "GrowPatchStraightLoss.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>


#include "vc/core/util/CudaSampling.hpp"
#include "vc/core/util/Geometry.hpp"
#include "vc/core/util/OpenCvCompat.hpp"
#include "vc/core/util/GrowthMask.hpp"
#include "vc/core/util/Surface.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/tracer/SurfaceModeling.hpp"
#include "vc/core/util/SurfaceArea.hpp"
#include "vc/core/util/OMPThreadPointCollection.hpp"
#include "vc/core/util/LifeTime.hpp"
#include <nlohmann/json.hpp>

#include "vc/core/util/NormalGridVolume.hpp"
#include "vc/core/util/GridStore.hpp"
#include "vc/tracer/CostFunctions.hpp"
#include "vc/core/util/HashFunctions.hpp"



#include <iostream>
#include <fstream>
#include <cctype>
#include <random>
#include <optional>
#include <cstdlib>
#include <limits>
#include <memory>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <queue>
#include <unordered_map>
#include <mutex>
#include <array>
#include <omp.h>  // ensure omp_get_max_threads() is declared

#include "vc/tracer/Tracer.hpp"
#include "vc/tracer/SeedAnchor.hpp"
#include "vc/core/PointCollections.hpp"
#include "vc/tracer/NeuralTracerConnection.h"
#include "vc_reader/array.hpp"

#define LOSS_STRAIGHT 1
#define LOSS_DIST 2
#define LOSS_NORMALSNAP 4
#define LOSS_SDIR 8

namespace { // Anonymous namespace for local helpers



std::optional<uint32_t> environment_seed()
{
    const char* env = std::getenv("VC_GROWPATCH_RNG_SEED");
    if (!env || *env == '\0') {
        return std::nullopt;
    }

    char* end = nullptr;
    const unsigned long long value = std::strtoull(env, &end, 10);
    if (!end || *end != '\0' || value > std::numeric_limits<uint32_t>::max()) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(value);
}

std::atomic<uint64_t> g_rng_epoch{0};
std::atomic<uint32_t> g_rng_seed_value{0};
std::atomic<bool> g_rng_seed_active{false};

std::mt19937& thread_rng()
{
    static thread_local uint64_t local_epoch = 0;
    static thread_local std::mt19937 rng = [] {
        if (const auto seed = environment_seed()) {
            return std::mt19937(*seed);
        }
        return std::mt19937(std::random_device{}());
    }();
    const uint64_t current_epoch = g_rng_epoch.load(std::memory_order_acquire);
    if (local_epoch != current_epoch) {
        local_epoch = current_epoch;
        if (g_rng_seed_active.load(std::memory_order_acquire)) {
            rng.seed(g_rng_seed_value.load(std::memory_order_relaxed));
        }
    }
    return rng;
}

[[maybe_unused]] void set_random_perturbation_seed(uint32_t seed)
{
    g_rng_seed_value.store(seed, std::memory_order_relaxed);
    g_rng_seed_active.store(true, std::memory_order_relaxed);
    g_rng_epoch.fetch_add(1, std::memory_order_release);
    thread_rng();
}

cv::Vec3d random_perturbation(double max_abs_offset = 0.05) {
    std::uniform_real_distribution<double> dist(-max_abs_offset, max_abs_offset);
    auto& rng = thread_rng();
    return {dist(rng), dist(rng), dist(rng)};
}

struct Vec2iLess {
    bool operator()(const cv::Vec2i& a, const cv::Vec2i& b) const {
        if (a[0] != b[0]) {
            return a[0] < b[0];
        }
        return a[1] < b[1];
    }
};

template <typename T>
static bool point_in_bounds(const cv::Mat_<T>& mat, const cv::Vec2i& p)
{
    return p[0] >= 0 && p[0] < mat.rows && p[1] >= 0 && p[1] < mat.cols;
}

static cv::Size growth_source_size_from_meta(const nlohmann::json& meta)
{
    if (!meta.contains("_growth_source_width") ||
        !meta.contains("_growth_source_height") ||
        !meta["_growth_source_width"].is_number() ||
        !meta["_growth_source_height"].is_number()) {
        return {};
    }

    const int width = meta["_growth_source_width"].get<int>();
    const int height = meta["_growth_source_height"].get<int>();
    if (width <= 0 || height <= 0) {
        return {};
    }
    return cv::Size(width, height);
}

static cv::Size exact_growth_output_size(const QuadSurface* coarse,
                                         int factor,
                                         bool preserve_source_extent)
{
    if (!coarse || factor <= 1) {
        return {};
    }

    const cv::Size source_size = growth_source_size_from_meta(coarse->meta);
    if (source_size.width <= 0 || source_size.height <= 0) {
        return {};
    }
    if (preserve_source_extent) {
        return source_size;
    }

    const cv::Mat_<cv::Vec3f>* coarse_points = coarse->rawPointsPtr();
    if (!coarse_points || coarse_points->empty()) {
        return source_size;
    }

    cv::Point source_offset(0, 0);
    if (coarse->meta.contains("grid_offset") &&
        coarse->meta["grid_offset"].is_array() &&
        coarse->meta["grid_offset"].size() >= 2 &&
        coarse->meta["grid_offset"][0].is_number() &&
        coarse->meta["grid_offset"][1].is_number()) {
        source_offset.x = coarse->meta["grid_offset"][0].get<int>();
        source_offset.y = coarse->meta["grid_offset"][1].get<int>();
    }

    const cv::Size coarse_source_size = vc::core::util::scaledGridSize(source_size, factor);
    const int extra_left = std::max(0, source_offset.x);
    const int extra_top = std::max(0, source_offset.y);
    const int extra_right = std::max(
        0, coarse_points->cols - source_offset.x - coarse_source_size.width);
    const int extra_bottom = std::max(
        0, coarse_points->rows - source_offset.y - coarse_source_size.height);

    return cv::Size(
        source_size.width + (extra_left + extra_right) * factor,
        source_size.height + (extra_top + extra_bottom) * factor);
}

template<class Pixel>
static cv::Mat_<Pixel> sample_growth_grid(const cv::Mat_<Pixel>& grid, int factor)
{
    if (grid.empty()) return {};
    cv::Mat_<Pixel> result(vc::core::util::scaledGridSize(grid.size(), factor));
    for (int r = 0; r < result.rows; ++r) {
        const int src_r = std::min(grid.rows - 1, r * factor);
        for (int c = 0; c < result.cols; ++c) {
            const int src_c = std::min(grid.cols - 1, c * factor);
            result(r, c) = grid(src_r, src_c);
        }
    }
    return result;
}

static cv::Mat upsample_channel_from_growth(const cv::Mat& channel, const cv::Size& dst_size, const std::string& name)
{
    if (channel.empty()) {
        return {};
    }
    cv::Mat result;
    const int interpolation = (name == "generations" || name == "mask")
        ? cv::INTER_NEAREST
        : cv::INTER_LINEAR;
    cv::resize(channel, result, dst_size, 0.0, 0.0, interpolation);
    return result;
}

static std::unique_ptr<QuadSurface> make_growth_scale_resume_surface(QuadSurface& source, int factor)
{
    auto source_points = source.rawPoints();
    auto scaled_points = sample_growth_grid(source_points, factor);
    const cv::Vec2f source_scale = source.scale();
    auto scaled = std::make_unique<QuadSurface>(
        scaled_points,
        cv::Vec2f(source_scale[0] / static_cast<float>(factor),
                  source_scale[1] / static_cast<float>(factor)));
    scaled->id = source.id;
    scaled->path = source.path;
    scaled->meta = source.meta;
    scaled->setDpi(source.dpi());
    const cv::Size dst_size = scaled_points.size();
    for (const std::string& name : source.channelNames()) {
        if (name == "growth_exclusions") continue;
        // Support flags describe the vertices of one inpaint; a resampled grid
        // has other vertices.
        if (name == INPAINT_SUPPORT_CHANNEL) continue;
        cv::Mat downsampled;
        if (name == "mask") {
            downsampled = sample_growth_grid(source.vertexMask(), factor);
        } else if (name == "generations") {
            const cv::Mat_<uint16_t> generations = source.channel(name);
            downsampled = sample_growth_grid(generations, factor);
        } else if (const auto channel = source.channel(name, SURF_CHANNEL_NORESIZE); !channel.empty()) {
            cv::resize(channel, downsampled, dst_size, 0.0, 0.0, cv::INTER_AREA);
        }
        if (!downsampled.empty()) scaled->setChannel(name, downsampled);
    }
    return scaled;
}

static QuadSurface* make_output_scale_surface(QuadSurface* coarse,
                                              const cv::Vec2f& output_scale,
                                              int factor,
                                              cv::Size exact_output_size = {})
{
    if (!coarse || factor <= 1) {
        return coarse;
    }

    auto coarse_points = coarse->rawPoints();
    cv::Size output_size(
        std::max(1, coarse_points.cols * factor),
        std::max(1, coarse_points.rows * factor));
    if (exact_output_size.width > 0 && exact_output_size.height > 0) {
        output_size = exact_output_size;
    }
    cv::Mat_<cv::Vec3f> output_points(output_size, cv::Vec3f(-1, -1, -1));
    const auto surface = coarse->pointSurface();
    std::vector<float> xy(std::size_t(output_size.width) * 2);
    cv::Mat_<cv::Vec3f> row(1, output_size.width);
    std::vector<int> retry(output_size.width);
    for (int r = 0; r < output_size.height; ++r) {
        for (int c = 0; c < output_size.width; ++c) {
            xy[2*c] = std::min(float(c) / factor, float(coarse_points.cols-1));
            xy[2*c+1] = std::min(float(r) / factor, float(coarse_points.rows-1));
        }
        surface->pointsAt(xy.data(), output_size.width, row.ptr<float>(), nullptr);
        // pointsAt takes the quad right of and below a grid line; retry a failed
        // sample on a grid line in the quad on its other side.
        std::size_t retries = 0;
        for (int c = 0; c < output_size.width; ++c) {
            if (std::isfinite(row(0,c)[0])) {
                output_points(r,c) = row(0,c);
                continue;
            }
            const float x = xy[2*c], y = xy[2*c+1];
            const bool on_column = x > 0 && x == std::floor(x), on_row = y > 0 && y == std::floor(y);
            if (!on_column && !on_row) continue;
            xy[2*retries] = on_column ? std::nextafter(x, 0.f) : x;
            xy[2*retries+1] = on_row ? std::nextafter(y, 0.f) : y;
            retry[retries++] = c;
        }
        surface->pointsAt(xy.data(), retries, row.ptr<float>(), nullptr);
        for (std::size_t i = 0; i < retries; ++i)
            if (std::isfinite(row(0,i)[0])) output_points(r, retry[i]) = row(0,i);
        // At a vertex the retry tries only the diagonal quad; keep the vertex itself.
        if (r % factor != 0 || r / factor >= coarse_points.rows) continue;
        for (int c = 0; c < output_size.width && c / factor < coarse_points.cols; c += factor) {
            const auto& vertex = coarse_points(r / factor, c / factor);
            if (vc::geometry::validSurfacePoint(vertex)) output_points(r, c) = vertex;
        }
    }

    auto* output = new QuadSurface(output_points, output_scale);
    output->id = coarse->id;
    output->path = coarse->path;
    output->meta = coarse->meta;
    output->setDpi(coarse->dpi());
    output->meta["growth_scale_factor"] = factor;

    if (output->meta.contains("grid_offset") && output->meta["grid_offset"].is_array() &&
        output->meta["grid_offset"].size() >= 2) {
        output->meta["grid_offset"][0] = output->meta["grid_offset"][0].get<int>() * factor;
        output->meta["grid_offset"][1] = output->meta["grid_offset"][1].get<int>() * factor;
    }

    for (const std::string& name : coarse->channelNames()) {
        if (name == INPAINT_SUPPORT_CHANNEL) continue; // scored vertices only, never interpolated
        cv::Mat channel = coarse->channel(name, SURF_CHANNEL_NORESIZE);
        if (!channel.empty()) {
            output->setChannel(name, upsample_channel_from_growth(channel, output_size, name));
        }
    }

    delete coarse;
    return output;
}

struct GrowthExclusion {
    cv::Point cell;
    cv::Vec3f coords;
    uint16_t generation;
};

static std::vector<GrowthExclusion> read_growth_exclusions(QuadSurface& source)
{
    const auto mask = source.vertexMask();
    const auto marker = source.channel("growth_exclusions", SURF_CHANNEL_NORESIZE);
    if (mask.empty() && marker.empty()) return {};

    const auto points = source.pointsForStorage();
    if (!marker.empty() && (marker.size() != points.size() || marker.type() != CV_8UC1))
        throw std::runtime_error("growth_exclusions must be an 8-bit channel at the surface grid resolution");
    const cv::Mat_<uint16_t> generations = source.channel("generations");
    std::vector<GrowthExclusion> exclusions;
    for (int r = 0; r < points.rows; ++r) {
        for (int c = 0; c < points.cols; ++c) {
            if (!mask.empty() && mask(r, c) != 0) continue;
            const bool marked = !marker.empty() && marker.at<uint8_t>(r, c) != 0;
            const auto point = points(r, c);
            if (marked || (!mask.empty() && vc::geometry::validSurfacePoint(point)))
                exclusions.push_back({{c, r}, point, generations.empty() ? uint16_t(0) : generations(r, c)});
        }
    }
    return exclusions;
}

static int visible_resume_generation(QuadSurface& source)
{
    const auto& points = *std::as_const(source).rawPointsPtr();
    const auto mask = source.vertexMask();
    const cv::Mat_<uint8_t> marker = mask.empty() ? source.channel("growth_exclusions", SURF_CHANNEL_NORESIZE) : cv::Mat{};
    const cv::Mat_<uint16_t> generations = source.channel("generations");
    int latest = 0;
    for (int r = 0; r < points.rows; ++r) {
        for (int c = 0; c < points.cols; ++c) {
            if (!vc::geometry::validSurfacePoint(points(r, c))) continue;
            if (mask.empty() ? (!marker.empty() && marker(r, c) != 0) : mask(r, c) == 0) continue;
            latest = std::max(latest, generations.empty() ? 1 : std::max(1, int(generations(r, c))));
        }
    }
    return latest;
}

static bool sampled_at_growth_scale(const cv::Point& cell, int factor)
{
    return cell.x % factor == 0 && cell.y % factor == 0;
}

static QuadSurface* finish_resume_surface(QuadSurface* working, const cv::Vec2f& scale, int factor,
                                          const cv::Size& size, const cv::Point& offset,
                                          const std::vector<GrowthExclusion>& input_exclusions,
                                          bool corrected, const cv::Mat& repair_cells,
                                          const cv::Mat& working_repair_cells)
{
    auto exclusions = input_exclusions;
    if (factor > 1 && !exclusions.empty()) {
        auto& working_points = *working->rawPointsPtr();
        const cv::Rect bounds(cv::Point{}, working_points.size());
        for (auto& exclusion : exclusions) {
            if (!sampled_at_growth_scale(exclusion.cell, factor)) continue;
            const cv::Point input_cell(exclusion.cell.x / factor, exclusion.cell.y / factor);
            // A selected full-resolution repair may share this coarse cell
            // with an unselected exclusion. Keep the solver's support point
            // for interpolation; restore exclusions separately after scaling.
            if (!working_repair_cells.empty() && working_repair_cells.at<uint8_t>(input_cell) != 0)
                continue;
            const cv::Point cell(exclusion.cell.x / factor + offset.x, exclusion.cell.y / factor + offset.y);
            if (!bounds.contains(cell)) continue;
            auto& point = working_points(cell);
            if (corrected && vc::geometry::validSurfacePoint(point)) exclusion.coords = point;
            point = {-1, -1, -1};
        }
    }

    auto* output = make_output_scale_surface(working, scale, factor, size);
    auto& points = *output->rawPointsPtr();
    const cv::Rect bounds(cv::Point{}, points.size());
    cv::Mat_<uint8_t> mask(points.size());
    std::transform(points.begin(), points.end(), mask.begin(),
                   [](const auto& p) { return vc::geometry::validSurfacePoint(p) ? 255 : 0; });
    cv::Mat_<uint8_t> marker(points.size(), uint8_t(0));
    cv::Mat_<uint16_t> generations = output->channel("generations", SURF_CHANNEL_NORESIZE);
    for (const auto& exclusion : exclusions) {
        const cv::Point cell = exclusion.cell + factor * offset;
        if (!bounds.contains(cell)) continue;
        auto& point = points(cell);
        if (!repair_cells.empty() && repair_cells.at<uint8_t>(exclusion.cell) != 0 &&
            vc::geometry::validSurfacePoint(point))
            continue;
        const bool keep_solved = factor == 1 && corrected && vc::geometry::validSurfacePoint(point);
        const auto coords = keep_solved ? point : exclusion.coords;
        if (vc::geometry::validSurfacePoint(coords))
            output->maskedVertices.set(cell, coords);
        // Corrections may move the hidden XYZ without changing when it was traced.
        generations(cell) = exclusion.generation;
        point = {-1, -1, -1};
        mask(cell) = 0;
        marker(cell) = 255;
    }
    output->setChannel("mask", mask);
    output->setChannel("growth_exclusions", marker);
    return output;
}

// Tracer inpaint's support flags on the surface it returns: for each vertex a
// fill wrote (`filled`, on the working grid) and that is valid in `output`, how
// close it lies to a sheet the normal grids predict. Written only when they
// can be trusted to describe `output`'s own vertices; otherwise the meta says
// why they were withheld and no channel is set (the fill itself is kept).
static void score_inpaint_support(QuadSurface& output, const cv::Mat_<uint8_t>& filled,
                                  const vc::core::util::NormalGridVolume& normal_grids, int growth_factor)
{
    auto withhold = [&](const std::string& reason) {
        output.meta[INPAINT_SUPPORT_CHANNEL] = {{"status", "not_scored"}, {"reason", reason}};
        std::cout << "inpaint support: not scored (" << reason << ")" << std::endl;
    };
    const auto& points = *output.rawPointsPtr();
    if (growth_factor > 1) {
        withhold("growth_scale resamples the fill from a coarser grid; flags would not sit on scored vertices");
        return;
    }
    if (filled.size() != points.size()) {
        withhold("the output grid differs from the filled grid");
        return;
    }
    // Between two stored slices a cell is up to half their spacing from the
    // nearest one, which must stay below the "supported" distance.
    const double half_spacing_vx = 0.5 * normal_grids.sliceSpacing() / normal_grids.coordinateScale();
    if (half_spacing_vx > INPAINT_SUPPORTED_DIST) {
        withhold("normal-grid slices are " + std::to_string(2 * half_spacing_vx) +
                 " voxels apart at this level, too coarse for the support distances");
        return;
    }
    cv::Mat_<uchar> measured(points.size(), uchar(0));
    for (int y = 0; y < points.rows; ++y)
        for (int x = 0; x < points.cols; ++x)
            if (filled(y, x) && vc::geometry::validSurfacePoint(points(y, x))) measured(y, x) = 1;
    std::string error;
    // Only slices within the inclusive weak distance can change a class.
    const cv::Mat_<float> dist = vc::core::util::sheetSupportDistance(
        points, normal_grids, std::nextafter(INPAINT_WEAK_DIST, INFINITY), measured, &error);
    if (!error.empty()) {
        withhold("normal grids could not be read: " + error);
        return;
    }
    cv::Mat_<uint8_t> support(points.size(), uint8_t{INPAINT_SUPPORT_NONE});
    int counts[4] = {0, 0, 0, 0};
    for (int y = 0; y < points.rows; ++y) {
        for (int x = 0; x < points.cols; ++x) {
            if (!measured(y, x)) continue;
            const float d = dist(y, x);
            const uint8_t cls = d <= INPAINT_SUPPORTED_DIST ? INPAINT_SUPPORTED
                              : d <= INPAINT_WEAK_DIST ? INPAINT_WEAK
                              : INPAINT_UNSUPPORTED;
            support(y, x) = cls;
            ++counts[cls];
        }
    }
    const int total = counts[INPAINT_SUPPORTED] + counts[INPAINT_WEAK] + counts[INPAINT_UNSUPPORTED];
    output.setChannel(INPAINT_SUPPORT_CHANNEL, support);
    output.meta[INPAINT_SUPPORT_CHANNEL] = {{"status", "scored"},
                                            {"filled_cells", total},
                                            {"supported_cells", counts[INPAINT_SUPPORTED]},
                                            {"weak_cells", counts[INPAINT_WEAK]},
                                            {"unsupported_cells", counts[INPAINT_UNSUPPORTED]},
                                            {"supported_dist_vx", INPAINT_SUPPORTED_DIST},
                                            {"weak_dist_vx", INPAINT_WEAK_DIST}};
    std::cout << "inpaint support: " << total << " filled cells, "
              << counts[INPAINT_SUPPORTED] << " supported, "
              << counts[INPAINT_WEAK] << " weak, "
              << counts[INPAINT_UNSUPPORTED] << " unsupported" << std::endl;
}

// The tracing volume's elements as numbers; the tracer reads uint8 CT.
const vcr::ElementType kVolumeType{'u', 1, false};

class PointCorrection {
public:
    struct CorrectionCollection {
        std::vector<cv::Vec3f> tgts_;
        std::vector<cv::Vec2f> grid_locs_;
        std::optional<cv::Vec2f> anchor2d_;  // If set, use this as the 2D grid anchor instead of searching from first point
    };

    PointCorrection() = default;
    explicit PointCorrection(const PointCollections& corrections, const cv::Size& anchor_bounds, float anchor_grid_scale = 1.0f) {
        const auto& collections = corrections.getAllCollections();
        if (collections.empty()) return;

        for (const auto& pair : collections) {
            const auto& collection = pair.second;
            // Allow collections with anchor2d set even if they have no points (drag-and-drop case)
            if (collection.points.empty() && !collection.anchor2d.has_value()) continue;
            // Stay valid when every anchor is rejected, so resume still drops masked points.
            is_valid_ = true;

            if (collection.anchor2d.has_value()) {
                const cv::Vec2f anchor = *collection.anchor2d;
                if (!(anchor[0] >= 0 && anchor[0] < anchor_bounds.width &&
                      anchor[1] >= 0 && anchor[1] < anchor_bounds.height)) {
                    std::cout << "Warning: skipping correction with out-of-bounds anchor2d: "
                              << anchor << " (resume surface size: "
                              << anchor_bounds.width << "x" << anchor_bounds.height << ")" << std::endl;
                    continue;
                }
            }

            CorrectionCollection new_collection;
            new_collection.anchor2d_ = collection.anchor2d;
            if (new_collection.anchor2d_.has_value() && anchor_grid_scale != 1.0f) {
                new_collection.anchor2d_ = new_collection.anchor2d_.value() * anchor_grid_scale;
            }

            std::vector<ColPoint> sorted_points;
            sorted_points.reserve(collection.points.size());
            for (const auto& point_pair : collection.points) {
                sorted_points.push_back(point_pair.second);
            }
            std::sort(sorted_points.begin(), sorted_points.end(), [](const auto& a, const auto& b) {
                return a.id < b.id;
            });

            new_collection.tgts_.reserve(sorted_points.size());
            for (const auto& col_point : sorted_points) {
                new_collection.tgts_.push_back(col_point.p);
            }
            collections_.push_back(new_collection);
        }
    }

    void init(const cv::Mat_<cv::Vec3f>& points, const cv::Rect& resume_area) {
        if (!is_valid_ || points.empty()) {
            is_valid_ = false;
            return;
        }

        QuadSurface tmp(points, {1.0f, 1.0f});

        for (auto& collection : collections_) {
            if (collection.anchor2d_.has_value()) {
                const cv::Vec2f source_anchor = *collection.anchor2d_;
                // Anchors are stored in resume-surface coordinates, while points
                // and the local solver use the padded work grid.
                const cv::Vec2f anchor = source_anchor + cv::Vec2f(
                    static_cast<float>(resume_area.x), static_cast<float>(resume_area.y));
                std::cout << "using provided anchor2d: " << source_anchor
                          << " (work grid: " << anchor << ")" << std::endl;

                // Convert 2D grid location to pointer coordinates
                // pointer coords are relative to center: ptr = grid_loc - center
                // With scale {1,1}, center is {cols/2, rows/2, 0}
                cv::Vec3f ptr = {
                    anchor[0] - points.cols / 2.0f,
                    anchor[1] - points.rows / 2.0f,
                    0.0f
                };

                // Search for all correction points from the anchor position
                for (size_t i = 0; i < collection.tgts_.size(); ++i) {
                    float d = tmp.pointTo(ptr, collection.tgts_[i], 100.0f, 0);
                    cv::Vec3f loc_3d = tmp.loc_raw(ptr);
                    std::cout << "point diff: " << d << loc_3d << std::endl;
                    cv::Vec2f loc = {loc_3d[0], loc_3d[1]};
                    collection.grid_locs_.push_back(loc);
                }
            } else {
                // Original behavior: use first point as anchor
                if (collection.tgts_.empty()) continue;

                cv::Vec3f ptr(0, 0, 0);

                // Initialize anchor point (lowest ID)
                float d = tmp.pointTo(ptr, collection.tgts_[0], 1.0f);
                cv::Vec3f loc_3d = tmp.loc_raw(ptr);
                std::cout << "base diff: " << d << loc_3d << std::endl;
                cv::Vec2f loc(loc_3d[0], loc_3d[1]);
                collection.grid_locs_.push_back({loc[0], loc[1]});

                // Initialize other points
                for (size_t i = 1; i < collection.tgts_.size(); ++i) {
                    d = tmp.pointTo(ptr, collection.tgts_[i], 100.0f, 0);
                    loc_3d = tmp.loc_raw(ptr);
                    std::cout << "point diff: " << d << loc_3d << std::endl;
                    loc = {loc_3d[0], loc_3d[1]};
                    collection.grid_locs_.push_back({loc[0], loc[1]});
                }
            }
        }
    }

    bool isValid() const { return is_valid_; }
    
    const std::vector<CorrectionCollection>& collections() const { return collections_; }

    std::vector<cv::Vec3f> all_tgts() const {
        std::vector<cv::Vec3f> flat_tgts;
        for (const auto& collection : collections_) {
            flat_tgts.insert(flat_tgts.end(), collection.tgts_.begin(), collection.tgts_.end());
        }
        return flat_tgts;
    }

    std::vector<cv::Vec2f> all_grid_locs() const {
        std::vector<cv::Vec2f> flat_locs;
        for (const auto& collection : collections_) {
            flat_locs.insert(flat_locs.end(), collection.grid_locs_.begin(), collection.grid_locs_.end());
        }
        return flat_locs;
    }

private:
    bool is_valid_ = false;
    std::vector<CorrectionCollection> collections_;
};

struct TraceData {
    explicit TraceData(const std::vector<vc::DirectionField>& fields) : direction_fields(fields) {}

    const std::vector<vc::DirectionField>& direction_fields;
    PointCorrection point_correction;
    vc::tracer::SeedAnchor seed_anchor;
    const vc::core::util::NormalGridVolume *ngv = nullptr;
    cv::Mat_<uchar> allowed_growth_mask;

    vcr::Array* raw_volume = nullptr;
};

class ReferenceClearanceCost {
public:
    ReferenceClearanceCost(const cv::Vec3d& target,
                           double min_clearance,
                           double weight)
        : target_(target),
          min_clearance_(min_clearance),
          weight_(weight) {}

    bool operator()(const double* candidate, double* residual) const {
        if (weight_ <= 0.0 || min_clearance_ <= 0.0) {
            residual[0] = 0.0;
            return true;
        }

        const cv::Vec3d diff{candidate[0] - target_[0],
                             candidate[1] - target_[1],
                             candidate[2] - target_[2]};
        const double dist = cv::norm(diff);
        if (dist >= min_clearance_) {
            residual[0] = 0.0;
        } else {
            residual[0] = weight_ * (min_clearance_ - dist);
        }
        return true;
    }

private:
    cv::Vec3d target_;
    double min_clearance_;
    double weight_;
};

class ReferenceRayOcclusionCost {
public:
    ReferenceRayOcclusionCost(vcr::Array* volume,
                              const cv::Vec3d& target,
                              double threshold,
                              double weight,
                              double step,
                              double max_distance) :
        volume_(volume),
        target_(target),
        threshold_(threshold),
        weight_(weight),
        step_(step > 0.0 ? step : 1.0),
        max_distance_(max_distance)
    {}

    bool operator()(const double* candidate, double* residual) const {
        if (!volume_ || weight_ <= 0.0) {
            residual[0] = 0.0;
            return true;
        }

        const cv::Vec3d start{candidate[0], candidate[1], candidate[2]};
        const double distance = cv::norm(target_ - start);
        if (distance <= 1e-6) {
            residual[0] = 0.0;
            return true;
        }

        if (max_distance_ > 0.0 && distance > max_distance_) {
            residual[0] = 0.0;
            return true;
        }

        const int steps = std::max(1, static_cast<int>(std::ceil(distance / step_)));
        const cv::Vec3d delta = (target_ - start) / static_cast<double>(steps + 1);

        double max_value = std::numeric_limits<double>::lowest();
        bool hit_threshold = false;
        cv::Vec3d current = start;

        const double start_value = sample(start);
        int begin_step = 1;
        if (std::isfinite(start_value) && start_value >= threshold_) {
            bool exited_material = false;
            for (; begin_step <= steps; ++begin_step) {
                current += delta;
                const double value = sample(current);
                if (!std::isfinite(value)) {
                    continue;
                }
                if (value < threshold_) {
                    exited_material = true;
                    ++begin_step;  // start checking one step beyond the exit.
                    break;
                }
            }
            if (!exited_material) {
                residual[0] = 0.0;
                return true;
            }
        } else {
            current = start;
        }

        for (int i = begin_step; i <= steps; ++i) {
            current += delta;
            const double value = sample(current);
            if (!std::isfinite(value)) {
                continue;
            }

            max_value = std::max(max_value, value);
            if (value >= threshold_) {
                hit_threshold = true;
                break;
            }
        }

        if (!hit_threshold) {
            residual[0] = 0.0;
            return true;
        }

        if (!std::isfinite(max_value) || max_value < 0.0) {
            max_value = 0.0;
        }

        const double diff = std::max(0.0, threshold_ - max_value);
        residual[0] = weight_ * diff;
        return true;
    }

private:
    double sample(const cv::Vec3d& xyz) const {
        const double zyx[3] = {xyz[2], xyz[1], xyz[0]};
        float value = 0.0f;
        vc::cuda::sampleLinear(*volume_, kVolumeType, vc::cuda::toolReaderOf(*volume_), zyx, 1, &value);
        return value;
    }

    vcr::Array* volume_;
    cv::Vec3d target_;
    double threshold_;
    double weight_;
    double step_;
    double max_distance_;
};

struct TraceParameters {
    cv::Mat_<uint8_t> state;
    cv::Mat_<cv::Vec3d> dpoints;
    float unit;
};

enum LossType {
    DIST,
    STRAIGHT,
    SNAP,
    NORMAL,
    SDIR,
    CORRECTION,
    REFERENCE_RAY,
    DIRECTION,
    COUNT
};

struct LossSettings {
    std::vector<float> w = std::vector<float>(LossType::COUNT, 0.0f);
    std::vector<cv::Mat_<float>> w_mats = std::vector<cv::Mat_<float>>(LossType::COUNT);

    LossSettings() {
        w[LossType::SNAP] = 0.1f;
        w[LossType::NORMAL] = 10.0f;
        w[LossType::STRAIGHT] = 0.2;
        w[LossType::DIST] = 1.0f;
        w[LossType::SDIR] = 1.0f;
        w[LossType::CORRECTION] = 1.0f;
        w[LossType::REFERENCE_RAY] = 0.0f;
        w[LossType::DIRECTION] = 1.0f;
    }

    struct ReferenceRaycastSettings {
        QuadSurface* surface = nullptr;
        double voxel_threshold = 1.0;
        double sample_step = 1.0;
        double max_distance = 250.0;
        double min_clearance = 4.0;
        double clearance_weight = 1.0;
    } reference_raycast;

    struct MergerLockSettings {
        bool enable = false;
        double max_snap_dist = 4.0;
        double max_seg_turn_deg = 22.0;
        double max_bend_deg = 12.0;
        double max_normal_jump_vx = 4.2;
        double extrap_deadzone_vx = 1.5;
        double extrap_weight = 0.5;
        bool ct_gap_enable = false;
        double ct_sheet_min = 65.0;
        double ct_gap_drop = 35.0;
        int warmup_gens = 4;

        double straight_cos_th() const {
            return enable ? std::cos(max_bend_deg * 3.14159265358979323846 / 180.0)
                          : StraightLoss::kStraightAngleCosThreshold;
        }
        double snap_seg_turn_cos() const {
            return enable ? std::cos(max_seg_turn_deg * 3.14159265358979323846 / 180.0) : -1.0;
        }
        double effective_snap_range() const {
            return enable ? max_snap_dist : 16.0;
        }
    } merger_lock;

    bool reference_raycast_enabled() const {
        return reference_raycast.surface && w[LossType::REFERENCE_RAY] > 0.0f;
    }

    void applyJsonWeights(const nlohmann::json& params, bool is_resume = false) {
        const auto set_weight = [&](const char* key, LossType type) {
            if (!params.contains(key) || params[key].is_null()) {
                return;
            }
            if (params[key].is_number()) {
                w[type] = static_cast<float>(params[key].get<double>());
            } else {
                std::cerr << key << " must be numeric" << std::endl;
            }
        };

        set_weight("snap_weight", LossType::SNAP);
        set_weight("normal_weight", LossType::NORMAL);
        set_weight("straight_weight", LossType::STRAIGHT);
        set_weight("dist_weight", LossType::DIST);
        set_weight("sdir_weight", LossType::SDIR);
        set_weight("correction_weight", LossType::CORRECTION);
        set_weight("reference_ray_weight", LossType::REFERENCE_RAY);

        merger_lock.enable = params.value("merger_lock_enable", false);
        merger_lock.max_snap_dist = std::max(0.5, params.value("merger_max_snap_dist", 4.0));
        merger_lock.max_seg_turn_deg = std::clamp(params.value("merger_max_seg_turn_deg", 22.0), 5.0, 89.0);
        merger_lock.max_bend_deg = std::clamp(params.value("merger_max_bend_deg", 12.0), 3.0, 45.0);
        merger_lock.max_normal_jump_vx = std::max(0.5, params.value("merger_max_normal_jump_vx", 4.2));
        merger_lock.extrap_deadzone_vx = std::max(0.0, params.value("merger_extrap_deadzone_vx", 1.5));
        merger_lock.extrap_weight = std::max(0.0, params.value("merger_extrap_weight", 0.5));
        merger_lock.ct_gap_enable = params.value("merger_ct_gap_enable", false);
        merger_lock.ct_sheet_min = params.value("merger_ct_sheet_min", 65.0);
        merger_lock.ct_gap_drop = params.value("merger_ct_gap_drop", 35.0);

        const int default_warmup = is_resume ? 0 : 4;
        merger_lock.warmup_gens = default_warmup;
        if (params.contains("merger_warmup_gens") && !params["merger_warmup_gens"].is_null()) {
            if (params["merger_warmup_gens"].is_number_integer()) {
                merger_lock.warmup_gens = std::max(0, params["merger_warmup_gens"].get<int>());
            } else {
                std::cerr << "merger_warmup_gens must be an integer; using default " << default_warmup << std::endl;
            }
        }
    }

    float operator()(LossType type, const cv::Vec2i& p) const {
        if (!w_mats[type].empty()) {
            return w_mats[type](p);
        }
        return w[type];
    }

    float& operator[](LossType type) {
        return w[type];
    }

    int z_min = -1;
    int z_max = std::numeric_limits<int>::max();
    int y_min = -1;
    int y_max = std::numeric_limits<int>::max();
    int x_min = -1;
    int x_max = std::numeric_limits<int>::max();

};

static std::vector<cv::Vec2i> parse_growth_directions(const nlohmann::json& params)
{
    static const std::vector<cv::Vec2i> kDefaultDirections = {
        {1, 0},    // down / +row
        {0, 1},    // right / +col
        {-1, 0},   // up / -row
        {0, -1},   // left / -col
        {1, 1},    // down-right
        {1, -1},   // down-left
        {-1, 1},   // up-right
        {-1, -1}   // up-left
    };

    if (!params.contains("growth_directions")) {
        return kDefaultDirections;
    }

    const nlohmann::json& directions = params["growth_directions"];
    if (!directions.is_array()) {
        std::cerr << "growth_directions parameter must be an array of strings" << std::endl;
        return kDefaultDirections;
    }

    std::vector<cv::Vec2i> custom;
    custom.reserve(kDefaultDirections.size());
    bool any_valid = false;

    auto append_unique = [&custom](const cv::Vec2i& dir) {
        for (const auto& existing : custom) {
            if (existing[0] == dir[0] && existing[1] == dir[1]) {
                return;
            }
        }
        custom.push_back(dir);
    };

    for (const auto& entry : directions) {
        if (!entry.is_string()) {
            std::cerr << "Ignoring non-string entry in growth_directions" << std::endl;
            continue;
        }

        const std::string value = entry.get<std::string>();
        std::string normalized;
        normalized.reserve(value.size());
        for (char ch : value) {
            const unsigned char uch = static_cast<unsigned char>(ch);
            char lower = static_cast<char>(std::tolower(uch));
            if (lower == '-' || lower == '_' || lower == ' ') {
                continue;
            }
            normalized.push_back(lower);
        }

        if (normalized.empty()) {
            std::cerr << "Empty growth direction entry ignored" << std::endl;
            continue;
        }

        if (normalized == "all" || normalized == "default") {
            return kDefaultDirections;
        }

        auto mark_valid = [&](const cv::Vec2i& dir) {
            append_unique(dir);
            any_valid = true;
        };

        if (normalized == "down") {
            mark_valid({1, 0});
            continue;
        }
        if (normalized == "right") {
            mark_valid({0, 1});
            continue;
        }
        if (normalized == "up") {
            mark_valid({-1, 0});
            continue;
        }
        if (normalized == "left") {
            mark_valid({0, -1});
            continue;
        }
        if (normalized == "downright") {
            mark_valid({1, 1});
            continue;
        }
        if (normalized == "downleft") {
            mark_valid({1, -1});
            continue;
        }
        if (normalized == "upright") {
            mark_valid({-1, 1});
            continue;
        }
        if (normalized == "upleft") {
            mark_valid({-1, -1});
            continue;
        }

        std::cerr << "Unknown growth direction '" << value << "' ignored" << std::endl;
    }

    if (!any_valid) {
        return kDefaultDirections;
    }

    return custom;
}

} // namespace

struct NeuralTracerPointInfo {
    cv::Vec2i best_dir;
    std::optional<cv::Vec2i> best_ortho_pos;
    std::optional<cv::Vec2i> best_diag_pos;
    int max_score;
};

static NeuralTracerPointInfo compute_neural_tracer_point_info(
    const cv::Vec2i& p,
    TraceParameters& trace_params)
{
    auto is_valid = [&](const cv::Vec2i& pt) {
        return point_in_bounds(trace_params.state, pt) && (trace_params.state(pt) & STATE_LOC_VALID);
    };

    NeuralTracerPointInfo result;
    result.max_score = -1;

    const cv::Vec2i dirs[] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    for (const auto& dir : dirs) {
        if (!is_valid(p - dir) || !is_valid(p - 2 * dir)) {  // check if center and prev_u (where u is dir-direction) are valid
            continue;
        }

        const cv::Vec2i center_pos = p - dir;

        const cv::Vec2i ortho_dirs[] = {{-dir[1], dir[0]}, {dir[1], -dir[0]}};

        for (const auto& ortho_dir : ortho_dirs) {

            auto current_ortho_pos = is_valid(center_pos - ortho_dir) ? std::optional{center_pos - ortho_dir} : std::nullopt;
            cv::Vec2i diag_dir;  // vector from prev_diag to center
            if (current_ortho_pos) {
                // if prev_u and prev_v both given, then prev_diag should be adjacent to the gap p (not to center)
                diag_dir = dir - ortho_dir;
            } else {
                // if only prev_u not prev_v given, then prev_diag should be opposite to the gap p along ortho_dir
                diag_dir = dir + ortho_dir;
            }
            auto current_diag_pos = is_valid(center_pos - diag_dir) ? std::optional{center_pos - diag_dir} : std::nullopt;

            int current_score =
                current_ortho_pos && current_diag_pos ? 3 :
                current_ortho_pos ? 2 :
                current_diag_pos ? 1 :
                0;  // only prev_u & center valid

            if (current_score > result.max_score) {
                result.max_score = current_score;
                result.best_dir = dir;
                result.best_ortho_pos = current_ortho_pos;
                result.best_diag_pos = current_diag_pos;
            }
        }
    }

    return result;
}

static std::vector<cv::Vec2i> call_neural_tracer_for_points(
    const std::vector<cv::Vec2i>& points,
    TraceParameters& trace_params,
    NeuralTracerConnection* neural_tracer)
{
    if (!neural_tracer)
        throw std::logic_error("Neural tracer connection is null");

    std::vector<cv::Vec3f> center_xyzs;
    std::vector<std::optional<cv::Vec3f>> prev_u_xyzs, prev_v_xyzs, prev_diag_xyzs;
    std::vector<cv::Vec2i> points_with_valid_dirs;

    for (auto const &p : points) {

        auto const point_info = compute_neural_tracer_point_info(p, trace_params);

        if (point_info.max_score < 1) {
            // we disallow score = -1 since this implies no neighbors found, and score = 0 since this is likely to create long, poorly-supported tendrils
            std::cout << "warning: max_score = " << point_info.max_score << std::endl;
            continue;
        }

        auto get_point = [&](const cv::Vec2i& pos) {
            assert(point_in_bounds(trace_params.state, pos) && (trace_params.state(pos) & STATE_LOC_VALID));
            const auto& p_double_neighbor = trace_params.dpoints(pos);
            return cv::Vec3f(p_double_neighbor[0], p_double_neighbor[1], p_double_neighbor[2]);
        };

        center_xyzs.push_back(get_point(p - point_info.best_dir));
        prev_u_xyzs.push_back(get_point(p - 2 * point_info.best_dir));
        prev_v_xyzs.push_back(point_info.best_ortho_pos.transform(get_point));
        prev_diag_xyzs.push_back(point_info.best_diag_pos.transform(get_point));
        points_with_valid_dirs.push_back(p);
    }

    if (points_with_valid_dirs.empty()) {
        return {};
    }

    auto next_uvs = neural_tracer->get_next_points(center_xyzs, prev_u_xyzs, prev_v_xyzs, prev_diag_xyzs);

    std::vector<cv::Vec2i> successful_points;
    for (int point_idx = 0; point_idx < points_with_valid_dirs.size(); point_idx++) {
        auto const p = points_with_valid_dirs[point_idx];
        const auto& candidates = next_uvs[point_idx].next_u_xyzs;
        if (!candidates.empty() && cv::norm(candidates[0]) > 1e-6) {
            trace_params.dpoints(p) = {candidates[0][0], candidates[0][1], candidates[0][2]};
            trace_params.state(p) = STATE_LOC_VALID | STATE_COORD_VALID;
            successful_points.push_back(p);
        } else {
            std::cout << "warning: no valid next point found at " << p << std::endl;
        }
    }

    return successful_points;
}

static int gen_straight_loss(ceres::Problem &problem, const cv::Vec2i &p, const cv::Vec2i &o1, const cv::Vec2i &o2, const cv::Vec2i &o3, TraceParameters &params, const LossSettings &settings);
static int gen_normal_loss(ceres::Problem &problem, const cv::Vec2i &p, TraceParameters &params, const TraceData &trace_data, const LossSettings &settings);
static int conditional_normal_loss(int bit, const cv::Vec2i &p, cv::Mat_<uint16_t> &loss_status, ceres::Problem &problem, TraceParameters &params, const TraceData &trace_data, const LossSettings &settings);
static int gen_dist_loss(ceres::Problem &problem, const cv::Vec2i &p, const cv::Vec2i &off, TraceParameters &params, const LossSettings &settings);
static int gen_sdirichlet_loss(ceres::Problem &problem, const cv::Vec2i &p,
                               TraceParameters &params, const LossSettings &settings,
                               double sdir_eps_abs, double sdir_eps_rel);
static int conditional_sdirichlet_loss(int bit, const cv::Vec2i &p, cv::Mat_<uint16_t> &loss_status,
                                        ceres::Problem &problem, TraceParameters &params,
                                        const LossSettings &settings, double sdir_eps_abs, double sdir_eps_rel);
static int gen_reference_ray_loss(ceres::Problem &problem, const cv::Vec2i &p,
                                  TraceParameters &params, const TraceData &trace_data, const LossSettings &settings);
static int conditional_reference_ray_loss(int bit, const cv::Vec2i &p, cv::Mat_<uint16_t> &loss_status,
                                          ceres::Problem &problem, TraceParameters &params,
                                          const TraceData &trace_data, const LossSettings &settings);

// Used by conditional losses.
static bool loss_mask(int bit, const cv::Vec2i &p, const cv::Vec2i &off, cv::Mat_<uint16_t> &loss_status);
static int set_loss_mask(int bit, const cv::Vec2i &p, const cv::Vec2i &off, cv::Mat_<uint16_t> &loss_status, int set);
static bool loc_valid(int state)
{
    return state & STATE_LOC_VALID;
}

static bool coord_valid(int state)
{
    return (state & STATE_COORD_VALID) || (state & STATE_LOC_VALID);
}

static bool dpoint_valid(const cv::Vec3d& p)
{
    return p[0] != -1.0;
}

//gen straigt loss given point and 3 offsets
static int gen_straight_loss(ceres::Problem &problem, const cv::Vec2i &p, const cv::Vec2i &o1, const cv::Vec2i &o2,
    const cv::Vec2i &o3, TraceParameters &params, const LossSettings &settings)
{
    if (!coord_valid(params.state(p+o1)))
        return 0;
    if (!coord_valid(params.state(p+o2)))
        return 0;
    if (!coord_valid(params.state(p+o3)))
        return 0;

    const cv::Vec3d& a = params.dpoints(p+o1);
    const cv::Vec3d& b = params.dpoints(p+o2);
    const cv::Vec3d& c = params.dpoints(p+o3);
    if (!dpoint_valid(a) || !dpoint_valid(b) || !dpoint_valid(c)) {
        return 0;
    }
    if (cv::norm(b - a) < 1e-6 || cv::norm(c - b) < 1e-6) {
        return 0;
    }

    problem.AddResidualBlock(StraightLoss::Create(settings(LossType::STRAIGHT, p), settings.merger_lock.straight_cos_th()), nullptr, &params.dpoints(p+o1)[0], &params.dpoints(p+o2)[0], &params.dpoints(p+o3)[0]);

    return 1;
}

static int gen_dist_loss(ceres::Problem &problem, const cv::Vec2i &p, const cv::Vec2i &off, TraceParameters &params,
    const LossSettings &settings)
{
    // Add a loss saying that dpoints(p) and dpoints(p+off) should themselves be distance |off| apart
    // Here dpoints is a 2D grid mapping surface-space points to 3D volume space
    // So this says that distances should be preserved from volume to surface

    if (!coord_valid(params.state(p)))
        return 0;
    if (!coord_valid(params.state(p+off)))
        return 0;

    if (params.dpoints(p)[0] == -1 || params.dpoints(p+off)[0] == -1)
        return 0;

    problem.AddResidualBlock(DistLoss::Create(params.unit*cv::norm(off),settings(LossType::DIST, p)), nullptr, &params.dpoints(p)[0], &params.dpoints(p+off)[0]);

    return 1;
}

static int gen_reference_ray_loss(ceres::Problem &problem, const cv::Vec2i &p,
                                  TraceParameters &params, const TraceData &trace_data, const LossSettings &settings)
{
    if (!settings.reference_raycast_enabled())
        return 0;
    if (!trace_data.raw_volume)
        return 0;
    if (!(params.state(p) & STATE_LOC_VALID))
        return 0;

    const float w = settings(LossType::REFERENCE_RAY, p);
    if (w <= 0.0f)
        return 0;

    const cv::Vec3d& candidate = params.dpoints(p);
    if (candidate[0] == -1.0 && candidate[1] == -1.0 && candidate[2] == -1.0)
        return 0;

    cv::Vec3f ptr(0, 0, 0);
    const cv::Vec3f candidate_f(static_cast<float>(candidate[0]),
                                static_cast<float>(candidate[1]),
                                static_cast<float>(candidate[2]));

    float dist = settings.reference_raycast.surface->pointTo(
        ptr,
        candidate_f,
        std::numeric_limits<float>::max(),
        1000);
    if (dist < 0.0f)
        return 0;
    if (settings.reference_raycast.max_distance > 0.0 && dist > settings.reference_raycast.max_distance)
        return 0;

    const cv::Vec3f nearest = settings.reference_raycast.surface->coord(ptr);
    const cv::Vec3d target{nearest[0], nearest[1], nearest[2]};

    {
        auto* functor = new ReferenceRayOcclusionCost(trace_data.raw_volume,
                                                      target,
                                                      settings.reference_raycast.voxel_threshold,
                                                      static_cast<double>(w),
                                                      settings.reference_raycast.sample_step,
                                                      settings.reference_raycast.max_distance);

        auto* cost = new ceres::NumericDiffCostFunction<ReferenceRayOcclusionCost, ceres::CENTRAL, 1, 3>(functor);
        problem.AddResidualBlock(cost, nullptr, &params.dpoints(p)[0]);
    }

    if (settings.reference_raycast.clearance_weight > 0.0 &&
        settings.reference_raycast.min_clearance > 0.0) {
        auto* clearance_functor = new ReferenceClearanceCost(target,
                                                             settings.reference_raycast.min_clearance,
                                                             settings.reference_raycast.clearance_weight * static_cast<double>(w));
        auto* clearance_cost = new ceres::NumericDiffCostFunction<ReferenceClearanceCost, ceres::CENTRAL, 1, 3>(clearance_functor);
        problem.AddResidualBlock(clearance_cost, nullptr, &params.dpoints(p)[0]);
    }

    return 1;
}

static int conditional_reference_ray_loss(int bit,
                                          const cv::Vec2i &p,
                                          cv::Mat_<uint16_t> &loss_status,
                                          ceres::Problem &problem,
                                          TraceParameters &params,
                                          const TraceData &trace_data,
                                          const LossSettings &settings)
{
    int set = 0;
    if (!loss_mask(bit, p, {0, 0}, loss_status)) {
        set = set_loss_mask(bit, p, {0, 0}, loss_status, gen_reference_ray_loss(problem, p, params, trace_data, settings));
    }
    return set;
}

// -------------------------
// helpers used by conditionals (must be before they’re used)
// -------------------------
static cv::Vec2i lower_p(const cv::Vec2i &point, const cv::Vec2i &offset)
{
    if (offset[0] == 0) {
        if (offset[1] < 0)
            return point+offset;
        else
            return point;
    }
    if (offset[0] < 0)
        return point+offset;
    else
        return point;
}

static bool loss_mask(int bit, const cv::Vec2i &p, const cv::Vec2i &off, cv::Mat_<uint16_t> &loss_status)
{
    return loss_status(lower_p(p, off)) & (1 << bit);
}

static int set_loss_mask(int bit, const cv::Vec2i &p, const cv::Vec2i &off, cv::Mat_<uint16_t> &loss_status, int set)
{
    if (set)
        loss_status(lower_p(p, off)) |= (1 << bit);
    return set;
}

// -------------------------
// Symmetric Dirichlet losses (definitions)
// -------------------------
static int gen_sdirichlet_loss(ceres::Problem &problem,
                               const cv::Vec2i &p,
                               TraceParameters &params,
                               const LossSettings &settings,
                               double sdir_eps_abs,
                               double sdir_eps_rel)
{
    // Need p, p+u, p+v inside the image; treat (p) as the lower-left of a cell
    const int rows = params.state.rows;
    const int cols = params.state.cols;
    if (p[0] < 0 || p[1] < 0 || p[0] >= rows - 1 || p[1] >= cols - 1) {
        return 0;
    }

    const cv::Vec2i pu = p + cv::Vec2i(0, 1);  // (i, j+1)  u-direction
    const cv::Vec2i pv = p + cv::Vec2i(1, 0);  // (i+1, j)  v-direction

    // All three parameter blocks must be present/valid
    if (!coord_valid(params.state(p)) ||
        !coord_valid(params.state(pu)) ||
        !coord_valid(params.state(pv))) {
        return 0;
    }

    if (!dpoint_valid(params.dpoints(p)) ||
        !dpoint_valid(params.dpoints(pu)) ||
        !dpoint_valid(params.dpoints(pv))) {
        return 0;
    }
    if (cv::norm(params.dpoints(pu) - params.dpoints(p)) < 1e-6 ||
        cv::norm(params.dpoints(pv) - params.dpoints(p)) < 1e-6) {
        return 0;
    }

    const float w = settings(LossType::SDIR, p);
    if (w <= 0.0f) {
        return 0;
    }

    ceres::LossFunction* robust = nullptr;
    robust = new ceres::CauchyLoss(1.0); // cauchy scale = 1.0

    problem.AddResidualBlock(
        SymmetricDirichletLoss::Create(/*unit*/ params.unit,
                                       /*w       */ w,
                                       /*eps_abs */ sdir_eps_abs,
                                       /*eps_rel */ sdir_eps_rel),
        /*loss*/ robust, // Cauchy Loss
        &params.dpoints(p)[0],
        &params.dpoints(pu)[0],
        &params.dpoints(pv)[0]);

    return 1;
}

static int conditional_sdirichlet_loss(int bit,
                                       const cv::Vec2i &p,
                                       cv::Mat_<uint16_t> &loss_status,
                                       ceres::Problem &problem,
                                       TraceParameters &params,
                                       const LossSettings &settings,
                                       double sdir_eps_abs,
                                       double sdir_eps_rel)
{
    int set = 0;
    // One SD term per cell (keyed at p itself)
    if (!loss_mask(bit, p, {0, 0}, loss_status)) {
        set = set_loss_mask(bit, p, {0, 0}, loss_status,
                            gen_sdirichlet_loss(problem, p, params, settings, sdir_eps_abs, sdir_eps_rel));
    }
    return set;
}

static int conditional_dist_loss(int bit, const cv::Vec2i &p, const cv::Vec2i &off, cv::Mat_<uint16_t> &loss_status,
    ceres::Problem &problem, TraceParameters &params, const LossSettings &settings)
{
    int set = 0;
    if (!loss_mask(bit, p, off, loss_status))
        set = set_loss_mask(bit, p, off, loss_status, gen_dist_loss(problem, p, off, params, settings));
    return set;
};

static int conditional_straight_loss(int bit, const cv::Vec2i &p, const cv::Vec2i &o1, const cv::Vec2i &o2, const cv::Vec2i &o3,
    cv::Mat_<uint16_t> &loss_status, ceres::Problem &problem, TraceParameters &params, const LossSettings &settings)
{
    int set = 0;
    const cv::Vec2i key = straight_loss_key(p, o2);
    if (!loss_mask(bit, key, {0,0}, loss_status))
        set += set_loss_mask(bit, key, {0,0}, loss_status, gen_straight_loss(problem, p, o1, o2, o3, params, settings));
    return set;
};

static int gen_normal_loss(ceres::Problem &problem, const cv::Vec2i &p, TraceParameters &params, const TraceData &trace_data, const LossSettings &settings)
{
    if (!trace_data.ngv) return 0;

    cv::Vec2i p_br = p + cv::Vec2i(1,1);
    if (!coord_valid(params.state(p)) || !coord_valid(params.state(p[0], p_br[1])) || !coord_valid(params.state(p_br[0], p[1])) || !coord_valid(params.state(p_br))) {
        return 0;
    }

    cv::Vec2i p_tr = {p[0], p[1] + 1};
    cv::Vec2i p_bl = {p[0] + 1, p[1]};

    // Points for the quad: A, B1, B2, C
    double* pA = &params.dpoints(p)[0];
    double* pB1 = &params.dpoints(p_tr)[0];
    double* pB2 = &params.dpoints(p_bl)[0];
    double* pC = &params.dpoints(p_br)[0];
    if (!dpoint_valid(params.dpoints(p)) ||
        !dpoint_valid(params.dpoints(p_tr)) ||
        !dpoint_valid(params.dpoints(p_bl)) ||
        !dpoint_valid(params.dpoints(p_br))) {
        return 0;
    }

    int count = 0;
    if (trace_data.ngv) {
        // int i = 1;
        for (int i = 0; i < 3; ++i) { // For each plane
            // bool direction_aware = (i == 0); // XY plane

            bool direction_aware = false; // this is not that simple ...
            const double ml_snap_range = settings.merger_lock.effective_snap_range();
            const double ml_turn_cos = settings.merger_lock.snap_seg_turn_cos();
            const bool ml_coast = settings.merger_lock.enable;
            const double ml_snap_trig = ml_coast ? std::min(4.0, 0.5 * ml_snap_range) : 4.0;
            // Loss with p as base point A
            problem.AddResidualBlock(NormalConstraintPlane::Create(*trace_data.ngv, i, settings(LossType::NORMAL, p), settings(LossType::SNAP, p), direction_aware, settings.z_min, settings.z_max, false, ml_snap_range, ml_turn_cos, ml_coast, ml_snap_trig), nullptr, pA, pB1, pB2, pC);
            // Loss with p_br as base point A
            problem.AddResidualBlock(NormalConstraintPlane::Create(*trace_data.ngv, i, settings(LossType::NORMAL, p), settings(LossType::SNAP, p), direction_aware, settings.z_min, settings.z_max, false, ml_snap_range, ml_turn_cos, ml_coast, ml_snap_trig), nullptr, pC, pB2, pB1, pA);
            // Loss with p_tr as base point A
            problem.AddResidualBlock(NormalConstraintPlane::Create(*trace_data.ngv, i, settings(LossType::NORMAL, p), settings(LossType::SNAP, p), direction_aware, settings.z_min, settings.z_max, false, ml_snap_range, ml_turn_cos, ml_coast, ml_snap_trig), nullptr, pB1, pC, pA, pB2);
            // Loss with p_bl as base point A
            problem.AddResidualBlock(NormalConstraintPlane::Create(*trace_data.ngv, i, settings(LossType::NORMAL, p), settings(LossType::SNAP, p), direction_aware, settings.z_min, settings.z_max, false, ml_snap_range, ml_turn_cos, ml_coast, ml_snap_trig), nullptr, pB2, pA, pC, pB1);
            count += 4;
        }
    }

    //FIXME make params constant if not optimize-all is set

    return count;
}

static int conditional_normal_loss(int bit, const cv::Vec2i &p, cv::Mat_<uint16_t> &loss_status,
    ceres::Problem &problem, TraceParameters &params, const TraceData &trace_data, const LossSettings &settings)
{
    if (!trace_data.ngv) return 0;
    int set = 0;
    if (!loss_mask(bit, p, {0,0}, loss_status))
        set = set_loss_mask(bit, p, {0,0}, loss_status, gen_normal_loss(problem, p, params, trace_data, settings));
    return set;
};

// static void freeze_inner_params(ceres::Problem &problem, int edge_dist, const cv::Mat_<uint8_t> &state, cv::Mat_<cv::Vec3d> &out,
//     cv::Mat_<cv::Vec2d> &loc, cv::Mat_<uint16_t> &loss_status, int inner_flags)
// {
//     cv::Mat_<float> dist(state.size());
//
//     edge_dist = std::min(edge_dist,254);
//
//
//     cv::Mat_<uint8_t> masked;
//     bitwise_and(state, cv::Scalar(inner_flags), masked);
//
//
//     cv::distanceTransform(masked, dist, cv::DIST_L1, cv::DIST_MASK_3);
//
//     for(int j=0;j<dist.rows;j++)
//         for(int i=0;i<dist.cols;i++) {
//             if (dist(j,i) >= edge_dist && !loss_mask(7, {j,i}, {0,0}, loss_status)) {
//                 if (problem.HasParameterBlock(&out(j,i)[0]))
//                     problem.SetParameterBlockConstant(&out(j,i)[0]);
//                 if (!loc.empty() && problem.HasParameterBlock(&loc(j,i)[0]))
//                     problem.SetParameterBlockConstant(&loc(j,i)[0]);
//                 // set_loss_mask(7, {j,i}, {0,0}, loss_status, 1);
//             }
//             if (dist(j,i) >= edge_dist+2 && !loss_mask(8, {j,i}, {0,0}, loss_status)) {
//                 if (problem.HasParameterBlock(&out(j,i)[0]))
//                     problem.RemoveParameterBlock(&out(j,i)[0]);
//                 if (!loc.empty() && problem.HasParameterBlock(&loc(j,i)[0]))
//                     problem.RemoveParameterBlock(&loc(j,i)[0]);
//                 // set_loss_mask(8, {j,i}, {0,0}, loss_status, 1);
//             }
//         }
// }





//create all valid losses for this point
// Forward declarations
static int gen_corr_loss(ceres::Problem &problem, const cv::Vec2i &p, cv::Mat_<uint8_t> &state, cv::Mat_<cv::Vec3d> &loc, TraceData& trace_data, const LossSettings &settings);
static int conditional_corr_loss(int bit, const cv::Vec2i &p, cv::Mat_<uint16_t> &loss_status,
                                 ceres::Problem &problem, cv::Mat_<uint8_t> &state, cv::Mat_<cv::Vec3d> &loc, TraceData& trace_data, const LossSettings &settings);

using DirectionKind = vc::DirectionField::Kind;

class DirectionLosses final : public ceres::IterationCallback {
public:
    explicit DirectionLosses(ceres::Problem& problem) : problem_(problem) {}

    bool add(const vc::DirectionField& field, double weight, double* base,
             double* first, double* second)
    {
        auto& loss = losses_.emplace_back(Loss{field, weight, base, first, second});
        if (loss.supported())
            loss.addTo(problem_);
        return loss.block != nullptr;
    }

    template <typename FixParameters>
    void solve(const ceres::Solver::Options& options, const vc::tracer::SeedAnchor& anchor,
               const FixParameters& fixParameters, ceres::Solver::Summary& summary)
    {
        anchor.apply(problem_);
        if (losses_.empty()) {
            ceres::Solve(options, &problem_, &summary);
            return;
        }

        // Ceres requires a fixed residual graph during a solve. Observe moving
        // bases at accepted iterates and update support between solves. A
        // dormant field never contributes a row, a cost or a parameter block.
        auto pass = options;
        for (;;) {
            moving_.clear();
            for (auto& loss : losses_)
                if (problem_.HasParameterBlock(loss.base) && !problem_.IsParameterBlockConstant(loss.base))
                    moving_.push_back(&loss);

            pass.callbacks = options.callbacks;
            pass.update_state_every_iteration = options.update_state_every_iteration;
            if (!moving_.empty()) {
                pass.callbacks.push_back(this);
                pass.update_state_every_iteration = true;
            }
            supportChanged_ = false;
            iterationLimit_ = pass.max_num_iterations;
            ceres::Solve(pass, &problem_, &summary);
            if (!supportChanged_ || summary.termination_type != ceres::USER_SUCCESS)
                return;

            for (auto* loss : moving_) {
                const bool supported = loss->supported();
                if (supported && !loss->block) {
                    loss->addTo(problem_);
                } else if (!supported && loss->block) {
                    problem_.RemoveResidualBlock(loss->block);
                    loss->block = nullptr;
                }
            }
            fixParameters();
            anchor.apply(problem_);

            // Each restart follows a successful step and spends part of the
            // original iteration budget, even if support keeps changing.
            const auto& last = summary.iterations.back();
            pass.max_num_iterations -= last.iteration;
            pass.initial_trust_region_radius = std::min(options.initial_trust_region_radius,
                                                        last.trust_region_radius);
        }
    }

private:
    struct Loss {
        const vc::DirectionField& field;
        double weight;
        double* base;
        double* first;
        double* second;
        ceres::ResidualBlockId block = nullptr;

        bool supported() const
        {
            cv::Vec3d direction;
            double confidence;
            return field.sample({base[0], base[1], base[2]}, direction, confidence);
        }

        void addTo(ceres::Problem& problem)
        {
            using namespace vc::tracer::detail;
            if (second) {
                block = problem.AddResidualBlock(NormalDirectionLoss::Create(field, weight),
                                                 nullptr, base, first, second);
            } else {
                block = problem.AddResidualBlock(TangentDirectionLoss::Create(field, weight),
                                                 nullptr, base, first);
            }
        }
    };

    ceres::CallbackReturnType operator()(const ceres::IterationSummary& step) override
    {
        if (step.iteration == 0 || !step.step_is_successful || step.iteration >= iterationLimit_)
            return ceres::SOLVER_CONTINUE;
        for (const auto* loss : moving_) {
            if (loss->supported() != (loss->block != nullptr)) {
                supportChanged_ = true;
                return ceres::SOLVER_TERMINATE_SUCCESSFULLY;
            }
        }
        return ceres::SOLVER_CONTINUE;
    }

    ceres::Problem& problem_;
    std::vector<Loss> losses_;
    std::vector<Loss*> moving_;
    int iterationLimit_ = 0;
    bool supportChanged_ = false;
};

struct DirectionLossSpec {
    DirectionKind kind;
    cv::Vec2i first;
    cv::Vec2i second;
    int bit;
};

// Anchor each edge once. Sample the two opposing corner triangles of each
// quad for normals, with separate status bits for those distinct triangles.
static const std::array<DirectionLossSpec, 4> kDirectionLosses{{
    {DirectionKind::Horizontal, {0, 1}, {0, 0}, 7},
    {DirectionKind::Vertical, {1, 0}, {0, 0}, 8},
    {DirectionKind::Normal, {0, 1}, {1, 0}, 9},
    {DirectionKind::Normal, {0, -1}, {-1, 0}, 14},
}};

static int gen_direction_loss(DirectionLosses& directions, const cv::Vec2i& base,
                              const DirectionLossSpec& spec, TraceParameters& params,
                              const TraceData& trace_data, const LossSettings& settings,
                              cv::Mat_<uint16_t>* loss_status = nullptr)
{
    const auto valid = [&](const cv::Vec2i& p) {
        return point_in_bounds(params.state, p) && loc_valid(params.state(p));
    };
    if (!valid(base) || (loss_status && loss_mask(spec.bit, base, {0, 0}, *loss_status)))
        return 0;

    const cv::Vec2i first = base + spec.first;
    const cv::Vec2i second = base + spec.second;
    const bool normal = spec.kind == DirectionKind::Normal;
    if (!valid(first) || (normal && !valid(second)))
        return 0;

    const double baseWeight = settings(LossType::DIRECTION, base);
    int count = 0;
    bool registered = false;
    for (const auto& field : trace_data.direction_fields) {
        const double weight = baseWeight * field.weight;
        if (field.kind != spec.kind || !(weight > 0.0) || !std::isfinite(weight))
            continue;

        count += directions.add(field, weight, params.dpoints(base).val, params.dpoints(first).val,
                                normal ? params.dpoints(second).val : nullptr);
        registered = true;
    }
    if (loss_status)
        set_loss_mask(spec.bit, base, {0, 0}, *loss_status, registered);
    return count;
}

static int add_direction_losses(DirectionLosses& directions, const cv::Vec2i& p, TraceParameters& params,
                               const TraceData& trace_data, const LossSettings& settings,
                               cv::Mat_<uint16_t>* loss_status = nullptr)
{
    if (trace_data.direction_fields.empty() || !(settings.w[DIRECTION] > 0.0f))
        return 0;

    // Include every stencil touching p, including ones whose field is sampled
    // at a fixed neighbour during single-vertex placement.
    int count = 0;
    for (const auto& spec : kDirectionLosses) {
        count += gen_direction_loss(directions, p, spec, params, trace_data, settings, loss_status);
        count += gen_direction_loss(directions, p - spec.first, spec, params, trace_data, settings, loss_status);
        if (spec.kind == DirectionKind::Normal)
            count += gen_direction_loss(directions, p - spec.second, spec, params, trace_data, settings, loss_status);
    }
    return count;
}

static int add_losses(ceres::Problem &problem, const cv::Vec2i &p, TraceParameters &params,
    const TraceData &trace_data, const LossSettings &settings, int flags = LOSS_STRAIGHT | LOSS_DIST)
{
    //generate losses for point p
    int count = 0;

    if (p[0] < 2 || p[1] < 2 || p[1] >= params.state.cols-2 || p[0] >= params.state.rows-2)
        throw std::runtime_error("point too close to problem border!");

    if (flags & LOSS_STRAIGHT) {
        //horizontal
        count += gen_straight_loss(problem, p, {0,-2},{0,-1},{0,0}, params, settings);
        count += gen_straight_loss(problem, p, {0,-1},{0,0},{0,1}, params, settings);
        count += gen_straight_loss(problem, p, {0,0},{0,1},{0,2}, params, settings);

        //vertical
        count += gen_straight_loss(problem, p, {-2,0},{-1,0},{0,0}, params, settings);
        count += gen_straight_loss(problem, p, {-1,0},{0,0},{1,0}, params, settings);
        count += gen_straight_loss(problem, p, {0,0},{1,0},{2,0}, params, settings);

        //diag1
        count += gen_straight_loss(problem, p, {-2,-2},{-1,-1},{0,0}, params, settings);
        count += gen_straight_loss(problem, p, {-1,-1},{0,0},{1,1}, params, settings);
        count += gen_straight_loss(problem, p, {0,0},{1,1},{2,2}, params, settings);

        //diag2
        count += gen_straight_loss(problem, p, {-2,2},{-1,1},{0,0}, params, settings);
        count += gen_straight_loss(problem, p, {-1,1},{0,0},{1,-1}, params, settings);
        count += gen_straight_loss(problem, p, {0,0},{1,-1},{2,-2}, params, settings);
    }

    if (flags & LOSS_DIST) {
        //direct neighboars
        count += gen_dist_loss(problem, p, {0,-1}, params, settings);
        count += gen_dist_loss(problem, p, {0,1}, params, settings);
        count += gen_dist_loss(problem, p, {-1,0}, params, settings);
        count += gen_dist_loss(problem, p, {1,0}, params, settings);

        //diagonal neighbors
        count += gen_dist_loss(problem, p, {1,-1}, params, settings);
        count += gen_dist_loss(problem, p, {-1,1}, params, settings);
        count += gen_dist_loss(problem, p, {1,1}, params, settings);
        count += gen_dist_loss(problem, p, {-1,-1}, params, settings);
    }

    if (flags & LOSS_NORMALSNAP) {
        //gridstore normals
        count += gen_normal_loss(problem, p                   , params, trace_data, settings);
        count += gen_normal_loss(problem, p + cv::Vec2i(-1,-1), params, trace_data, settings);
        count += gen_normal_loss(problem, p + cv::Vec2i( 0,-1), params, trace_data, settings);
        count += gen_normal_loss(problem, p + cv::Vec2i(-1, 0), params, trace_data, settings);
    }

    if (flags & LOSS_SDIR) {
        //symmetric dirichlet
        count += gen_sdirichlet_loss(problem, p, params, settings, /*eps_abs=*/1e-8, /*eps_rel=*/1e-2);
        count += gen_sdirichlet_loss(problem, p + cv::Vec2i(-1, 0), params, settings, 1e-8, 1e-2);
        count += gen_sdirichlet_loss(problem, p + cv::Vec2i( 0,-1), params, settings, 1e-8, 1e-2);
    }

    count += gen_reference_ray_loss(problem, p, params, trace_data, settings);

    return count;
}

//create only missing losses so we can optimize the whole problem
static int gen_corr_loss(ceres::Problem &problem, const cv::Vec2i &p, cv::Mat_<uint8_t> &state, cv::Mat_<cv::Vec3d> &dpoints, TraceData& trace_data, const LossSettings &settings)
{
    const float weight = settings(LossType::CORRECTION, p);
    if (!trace_data.point_correction.isValid() || weight <= 0.0f) {
        return 0;
    }

    const auto& pc = trace_data.point_correction;

    const auto& all_grid_locs = pc.all_grid_locs();
    if (all_grid_locs.empty()) {
        return 0;
    }

    cv::Vec2i p_br = p + cv::Vec2i(1,1);
    if (!coord_valid(state(p)) || !coord_valid(state(p[0], p_br[1])) || !coord_valid(state(p_br[0], p[1])) || !coord_valid(state(p_br))) {
        return 0;
    }

    std::vector<cv::Vec3f> filtered_tgts;
    std::vector<cv::Vec2f> filtered_grid_locs;

    const auto& all_tgts = pc.all_tgts();
    cv::Vec2i quad_loc_int = {p[1], p[0]};

    for (size_t i = 0; i < all_tgts.size(); ++i) {
        const auto& grid_loc = all_grid_locs[i];
        float dx = grid_loc[0] - quad_loc_int[0];
        float dy = grid_loc[1] - quad_loc_int[1];
        if (dx * dx + dy * dy <= 4.0 * 4.0) {
            filtered_tgts.push_back(all_tgts[i]);
            filtered_grid_locs.push_back(all_grid_locs[i]);
        }
    }

    if (filtered_tgts.empty()) {
        return 0;
    }

    auto points_correction_loss = new PointsCorrectionLoss(filtered_tgts, filtered_grid_locs, quad_loc_int, weight);
    auto cost_function = new ceres::DynamicAutoDiffCostFunction<PointsCorrectionLoss>(
        points_correction_loss
    );

    std::vector<double*> parameter_blocks;
    cost_function->AddParameterBlock(3);
    parameter_blocks.push_back(&dpoints(p)[0]);
    cost_function->AddParameterBlock(3);
    parameter_blocks.push_back(&dpoints(p + cv::Vec2i(0, 1))[0]);
    cost_function->AddParameterBlock(3);
    parameter_blocks.push_back(&dpoints(p + cv::Vec2i(1, 0))[0]);
    cost_function->AddParameterBlock(3);
    parameter_blocks.push_back(&dpoints(p + cv::Vec2i(1, 1))[0]);

    cost_function->SetNumResiduals(1);

    problem.AddResidualBlock(cost_function, nullptr, parameter_blocks);

    return 1;
}

static int conditional_corr_loss(int bit, const cv::Vec2i &p, cv::Mat_<uint16_t> &loss_status,
    ceres::Problem &problem, cv::Mat_<uint8_t> &state, cv::Mat_<cv::Vec3d> &out, TraceData& trace_data, const LossSettings &settings)
{
    if (!trace_data.point_correction.isValid()) return 0;
    int set = 0;
    if (!loss_mask(bit, p, {0,0}, loss_status))
        set = set_loss_mask(bit, p, {0,0}, loss_status, gen_corr_loss(problem, p, state, out, trace_data, settings));
    return set;
};

// Compute local surface normal from neighboring 3D points using cross product of tangent vectors.
// Returns normalized normal vector, or zero vector if insufficient neighbors.
// If surface_normals is provided and has valid neighbors, orients the result to be consistent.
static cv::Vec3d compute_surface_normal_at(
    const cv::Vec2i& p,
    const cv::Mat_<cv::Vec3d>& dpoints,
    const cv::Mat_<uchar>& state,
    const cv::Mat_<cv::Vec3d>* surface_normals = nullptr)
{
    auto is_valid = [&](const cv::Vec2i& pt) {
        return pt[0] >= 0 && pt[0] < dpoints.rows &&
               pt[1] >= 0 && pt[1] < dpoints.cols &&
               (state(pt) & STATE_LOC_VALID);
    };

    // Try to get horizontal and vertical tangents
    cv::Vec3d tangent_h(0,0,0), tangent_v(0,0,0);
    bool has_h = false, has_v = false;

    // Horizontal tangent (central diff preferred; 1-sided fallback for frontier vertices)
    cv::Vec2i left = {p[0], p[1] - 1};
    cv::Vec2i right = {p[0], p[1] + 1};
    if (is_valid(left) && is_valid(right)) {
        tangent_h = dpoints(right) - dpoints(left);
        has_h = true;
    } else if (is_valid(p) && is_valid(left)) {
        tangent_h = dpoints(p) - dpoints(left);
        has_h = true;
    } else if (is_valid(p) && is_valid(right)) {
        tangent_h = dpoints(right) - dpoints(p);
        has_h = true;
    }

    // Vertical tangent (central diff preferred; 1-sided fallback for frontier vertices)
    cv::Vec2i up = {p[0] - 1, p[1]};
    cv::Vec2i down = {p[0] + 1, p[1]};
    if (is_valid(up) && is_valid(down)) {
        tangent_v = dpoints(down) - dpoints(up);
        has_v = true;
    } else if (is_valid(p) && is_valid(up)) {
        tangent_v = dpoints(p) - dpoints(up);
        has_v = true;
    } else if (is_valid(p) && is_valid(down)) {
        tangent_v = dpoints(down) - dpoints(p);
        has_v = true;
    }

    if (!has_h || !has_v) {
        return cv::Vec3d(0,0,0);
    }

    cv::Vec3d normal = tangent_h.cross(tangent_v);
    double len = cv::norm(normal);
    if (len < 1e-9) {
        return cv::Vec3d(0,0,0);
    }
    normal /= len;

    // Orient consistently with neighbors if surface_normals provided
    if (surface_normals) {
        static const cv::Vec2i neighbor_offsets[] = {{-1,0}, {1,0}, {0,-1}, {0,1}};
        for (const auto& off : neighbor_offsets) {
            cv::Vec2i neighbor = p + off;
            if (is_valid(neighbor)) {
                cv::Vec3d neighbor_normal = (*surface_normals)(neighbor);
                if (cv::norm(neighbor_normal) > 0.5) {
                    // Flip if pointing opposite to neighbor
                    if (normal.dot(neighbor_normal) < 0) {
                        normal = -normal;
                    }
                    break;  // Use first valid neighbor for orientation
                }
            }
        }
    }

    return normal;
}

// Compute and store oriented surface normal for a point
// Uses existing neighbor normals for consistent orientation
static void update_surface_normal(
    const cv::Vec2i& p,
    const cv::Mat_<cv::Vec3d>& dpoints,
    const cv::Mat_<uchar>& state,
    cv::Mat_<cv::Vec3d>& surface_normals)
{
    cv::Vec3d normal = compute_surface_normal_at(p, dpoints, state, &surface_normals);
    if (cv::norm(normal) > 0.5) {
        surface_normals(p) = normal;
    }
}

static int add_missing_losses(ceres::Problem &problem, DirectionLosses& directions,
    cv::Mat_<uint16_t> &loss_status, const cv::Vec2i &p,
    TraceParameters &params, TraceData& trace_data,
    const LossSettings &settings)
{
    //generate losses for point p
    int count = 0;

    for (const StraightLossSpec &t : kStraightLosses)
        count += conditional_straight_loss(t.bit, p, t.o1, t.o2, t.o3, loss_status, problem, params, settings);

    //direct neighboars h
    count += conditional_dist_loss(2, p, {0,-1}, loss_status, problem, params, settings);
    count += conditional_dist_loss(2, p, {0,1}, loss_status, problem, params, settings);

    //direct neighbors v
    count += conditional_dist_loss(3, p, {-1,0}, loss_status, problem, params, settings);
    count += conditional_dist_loss(3, p, {1,0}, loss_status, problem, params, settings);

    //diagonal neighbors
    count += conditional_dist_loss(4, p, {1,-1}, loss_status, problem, params, settings);
    count += conditional_dist_loss(4, p, {-1,1}, loss_status, problem, params, settings);

    count += conditional_dist_loss(5, p, {1,1}, loss_status, problem, params, settings);
    count += conditional_dist_loss(5, p, {-1,-1}, loss_status, problem, params, settings);

    //symmetric dirichlet
    count += conditional_sdirichlet_loss(6, p,                    loss_status, problem, params, settings, /*eps_abs=*/1e-8, /*eps_rel=*/1e-2);
    count += conditional_sdirichlet_loss(6, p + cv::Vec2i(-1, 0), loss_status, problem, params, settings, 1e-8, 1e-2);
    count += conditional_sdirichlet_loss(6, p + cv::Vec2i( 0,-1), loss_status, problem, params, settings, 1e-8, 1e-2);

    count += add_direction_losses(directions, p, params, trace_data, settings, &loss_status);

    //gridstore normals
    count += conditional_normal_loss(10, p                   , loss_status, problem, params, trace_data, settings);
    count += conditional_normal_loss(10, p + cv::Vec2i(-1,-1), loss_status, problem, params, trace_data, settings);
    count += conditional_normal_loss(10, p + cv::Vec2i( 0,-1), loss_status, problem, params, trace_data, settings);
    count += conditional_normal_loss(10, p + cv::Vec2i(-1, 0), loss_status, problem, params, trace_data, settings);

    //snapping
    count += conditional_corr_loss(11, p,                    loss_status, problem, params.state, params.dpoints, trace_data, settings);
    count += conditional_corr_loss(11, p + cv::Vec2i(-1,-1), loss_status, problem, params.state, params.dpoints, trace_data, settings);
    count += conditional_corr_loss(11, p + cv::Vec2i( 0,-1), loss_status, problem, params.state, params.dpoints, trace_data, settings);
    count += conditional_corr_loss(11, p + cv::Vec2i(-1, 0), loss_status, problem, params.state, params.dpoints, trace_data, settings);

    count += conditional_reference_ray_loss(15, p, loss_status, problem, params, trace_data, settings);

    return count;
}


template <typename T>
void masked_blur(cv::Mat_<T>& img, const cv::Mat_<uchar>& mask) {
    cv::Mat_<T> fw_pass = img.clone();
    cv::Mat_<T> bw_pass = img.clone();

    // Initial forward pass (top-left neighbors)
    for (int y = 1; y < img.rows; ++y) {
        for (int x = 1; x < img.cols - 1; ++x) {
            if (mask(y, x) == 0) {
                T val = (fw_pass(y - 1, x) + fw_pass(y, x - 1) + fw_pass(y - 1, x - 1) + fw_pass(y - 1, x + 1)) * 0.25;
                fw_pass(y, x) = val;
            }
        }
    }

    // Initial backward pass (bottom-right neighbors)
    for (int y = img.rows - 2; y >= 0; --y) {
        for (int x = img.cols - 2; x >= 1; --x) {
            if (mask(y, x) == 0) {
                T val = (bw_pass(y + 1, x) + bw_pass(y, x + 1) + bw_pass(y + 1, x + 1) + bw_pass(y + 1, x - 1)) * 0.25;
                bw_pass(y, x) = val;
            }
        }
    }

    // Average initial passes
    for (int y = 0; y < img.rows; ++y) {
        for (int x = 0; x < img.cols; ++x) {
            if (mask(y, x) == 0) {
                img(y, x) = (fw_pass(y, x) + bw_pass(y, x)) * 0.5;
            }
        }
    }

    // 4 additional passes
    for (int i = 0; i < 4; ++i) {
        // Forward pass
        for (int y = 1; y < img.rows; ++y) {
            for (int x = 1; x < img.cols - 1; ++x) {
                if (mask(y, x) == 0) {
                    T val = (img(y, x) + img(y - 1, x) + img(y, x - 1) + img(y - 1, x - 1) + img(y - 1, x + 1)) * 0.2;
                    img(y, x) = val;
                }
            }
        }
        // Backward pass
        for (int y = img.rows - 2; y >= 0; --y) {
            for (int x = img.cols - 2; x >= 1; --x) {
                if (mask(y, x) == 0) {
                    T val = (img(y, x) + img(y + 1, x) + img(y, x + 1) + img(y + 1, x + 1) + img(y + 1, x - 1)) * 0.2;
                    img(y, x) = val;
                }
            }
        }
    }
}

static void local_optimization(const cv::Rect &roi, const cv::Mat_<uchar> &mask, TraceParameters &params, const TraceData &trace_data, LossSettings &settings, int flags);

//optimize within a radius, setting edge points to constant
static bool inpaint(const cv::Rect &roi, const cv::Mat_<uchar> &mask, TraceParameters &params,
                   const TraceData &trace_data, const LossSettings& trace_settings)
{
    // check that a two pixel border is 1
    for (int y = 0; y < roi.height; ++y) {
        for (int x = 0; x < roi.width; ++x) {
            if (y < 2 || y >= roi.height - 2 || x < 2 || x >= roi.width - 2) {
                if (mask(y, x) == 0) {
                    return false;
                }
            }
        }
    }

    cv::Mat_<cv::Vec3d> dpoints_roi = params.dpoints(roi);
    masked_blur(dpoints_roi, mask);

    ceres::Problem problem;
    LossSettings settings;
    settings[DIST] = 1.0;
    settings[STRAIGHT] = 1.0;

    for (int y = 0; y < roi.height; ++y) {
        for (int x = 0; x < roi.width; ++x) {
            if (!mask(y, x)) {
                params.state(roi.y + y, roi.x + x) = STATE_LOC_VALID | STATE_COORD_VALID;
            }
        }
    }

    LossSettings base;
    base.merger_lock = trace_settings.merger_lock;
    base[NORMAL] = 10.0;
    base[DIRECTION] = trace_settings.w[DIRECTION];
    LossSettings nosnap = base;
    nosnap[SNAP] = 0;
    local_optimization(roi, mask, params, trace_data, nosnap, LOSS_DIST | LOSS_STRAIGHT);
    local_optimization(roi, mask, params, trace_data, nosnap, LOSS_DIST | LOSS_STRAIGHT | LOSS_NORMALSNAP);

    LossSettings lowsnap = base;
    lowsnap[SNAP] = 0.01*base[SNAP];
    local_optimization(roi, mask, params, trace_data, lowsnap, LOSS_DIST | LOSS_STRAIGHT | LOSS_NORMALSNAP);
    lowsnap[SNAP] = 0.1*base[SNAP];
    local_optimization(roi, mask, params, trace_data, lowsnap, LOSS_DIST | LOSS_STRAIGHT | LOSS_NORMALSNAP);
    lowsnap[SNAP] = base[SNAP];
    local_optimization(roi, mask, params, trace_data, lowsnap, LOSS_DIST | LOSS_STRAIGHT | LOSS_NORMALSNAP);
    LossSettings default_settings;
    default_settings[DIRECTION] = base.w[DIRECTION];
    default_settings.merger_lock = base.merger_lock;
    local_optimization(roi, mask, params, trace_data, default_settings, LOSS_DIST | LOSS_STRAIGHT | LOSS_NORMALSNAP);

    return true;
}


//optimize within a radius, setting edge points to constant
static void local_optimization(const cv::Rect &roi, const cv::Mat_<uchar> &mask, TraceParameters &params, const TraceData &trace_data, LossSettings &settings, int flags)
{
    ceres::Problem problem;
    DirectionLosses directions(problem);

    for (int y = 2; y < roi.height - 2; ++y) {
        for (int x = 2; x < roi.width - 2; ++x) {
            // if (!mask(y, x)) {
                add_losses(problem, {roi.y + y, roi.x + x}, params, trace_data, settings, flags);
            // }
        }
    }

    if (!trace_data.direction_fields.empty() && settings.w[DIRECTION] > 0.0f) {
        // The views keep stencils and status within the ROI and point to the
        // same parameter blocks as the other losses in this solve.
        TraceParameters local{params.state(roi), params.dpoints(roi), params.unit};
        cv::Mat_<uint16_t> direction_status(roi.size(), uint16_t(0));
        for (int y = 2; y < roi.height - 2; ++y)
            for (int x = 2; x < roi.width - 2; ++x)
                if (!mask(y, x))
                    add_direction_losses(directions, {y, x}, local, trace_data, settings, &direction_status);
    }

    const auto fixParameters = [&] {
        for (int y = 0; y < roi.height; ++y) {
            for (int x = 0; x < roi.width; ++x) {
                double* block = params.dpoints(roi.y + y, roi.x + x).val;
                if (mask(y, x) != 0 && problem.HasParameterBlock(block))
                    problem.SetParameterBlockConstant(block);
            }
        }
    };
    fixParameters();

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.max_num_iterations = 10000;
    // options.minimizer_progress_to_stdout = true;
    ceres::Solver::Summary summary;
    directions.solve(options, trace_data.seed_anchor, fixParameters, summary);

    // std::cout << "inpaint solve " << summary.BriefReport() << std::endl;

}

struct LocalOptimizationConfig {
    int max_iterations = 1000;
    bool use_dense_qr = false;
};

struct LocalOptTimingAccumulator {
    std::atomic<double> problem_setup{0.0};
    std::atomic<double> param_fixup{0.0};
    std::atomic<double> ceres_solve{0.0};
    std::atomic<int> total_solves{0};

    static void atomic_add(std::atomic<double>& target, double value) {
        double old_val = target.load(std::memory_order_relaxed);
        while (!target.compare_exchange_weak(old_val, old_val + value,
               std::memory_order_relaxed, std::memory_order_relaxed)) {}
    }

    void accumulate(double ps, double pf, double cs) {
        atomic_add(problem_setup, ps);
        atomic_add(param_fixup, pf);
        atomic_add(ceres_solve, cs);
        total_solves.fetch_add(1, std::memory_order_relaxed);
    }

    void print(double wall_time) const {
        int n = total_solves.load();
        double ps = problem_setup.load();
        double pf = param_fixup.load();
        double cs = ceres_solve.load();
        double total_cpu = ps + pf + cs;
        printf("\nresume opt local timing breakdown:\n");
        printf("  problem setup:          %8.3fs  (%5.1f%%)\n", ps, 100.0*ps/total_cpu);
        printf("  param block fixup:      %8.3fs  (%5.1f%%)\n", pf, 100.0*pf/total_cpu);
        printf("  ceres solve:            %8.3fs  (%5.1f%%)\n", cs, 100.0*cs/total_cpu);
        printf("  total cpu time:         %8.3fs\n", total_cpu);
        printf("  total wall time:        %8.3fs\n", wall_time);
        printf("  total solves:           %d\n", n);
        if (n > 0)
            printf("  avg solve time:         %8.6fs\n", total_cpu / n);
    }
};

static float local_optimization(int radius, const cv::Vec2i &p, TraceParameters &params,
    TraceData& trace_data, LossSettings &settings, bool quiet = false, bool parallel = false,
    const LocalOptimizationConfig* solver_config = nullptr,
    LocalOptTimingAccumulator* timing = nullptr)
{
    // This Ceres problem is parameterised by locs; residuals are progressively added as the patch grows enforcing that
    // all points in the patch are correct distance in 2D vs 3D space, not too high curvature, near surface prediction, etc.
    auto t0 = timing ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};

    ceres::Problem problem;
    DirectionLosses directions(problem);
    static thread_local cv::Mat_<uint16_t> thread_loss_status;
    if (thread_loss_status.size() != params.state.size()) {
        thread_loss_status.create(params.state.size());
    }
    cv::Mat_<uint16_t>& loss_status = thread_loss_status;

    int r_outer = radius+3;

    for(int oy=std::max(p[0]-r_outer,0);oy<=std::min(p[0]+r_outer,params.dpoints.rows-1);oy++)
        for(int ox=std::max(p[1]-r_outer,0);ox<=std::min(p[1]+r_outer,params.dpoints.cols-1);ox++)
            loss_status(oy,ox) = 0;

    // add_missing_losses() reads neighbours up to two cells away, so skip the outer two rows and
    // columns of the grid (growth never places points there).
    for(int oy=std::max(p[0]-radius,2);oy<=std::min(p[0]+radius,params.dpoints.rows-3);oy++)
        for(int ox=std::max(p[1]-radius,2);ox<=std::min(p[1]+radius,params.dpoints.cols-3);ox++) {
            cv::Vec2i op = {oy, ox};
            if (cv::norm(p-op) <= radius) {
                add_missing_losses(problem, directions, loss_status, op, params, trace_data, settings);
            }
        }

    auto t1 = timing ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};

    const auto fixParameters = [&] {
        for(int oy=std::max(p[0]-r_outer,0);oy<=std::min(p[0]+r_outer,params.dpoints.rows-1);oy++)
            for(int ox=std::max(p[1]-r_outer,0);ox<=std::min(p[1]+r_outer,params.dpoints.cols-1);ox++) {
                cv::Vec2i op = {oy, ox};
                if (!problem.HasParameterBlock(&params.dpoints(op)[0])) {
                    continue;
                }
                if (cv::norm(p-op) > radius) {
                    problem.SetParameterBlockConstant(&params.dpoints(op)[0]);
                }
            }
    };
    fixParameters();

    auto t4 = timing ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};

    ceres::Solver::Options options;
    if (solver_config && solver_config->use_dense_qr) {
        options.linear_solver_type = ceres::DENSE_QR;
    } else {
        options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    }
    options.minimizer_progress_to_stdout = false;
    options.max_num_iterations = solver_config ? solver_config->max_iterations : 1000;

    // options.function_tolerance = 1e-4;
    // options.use_nonmonotonic_steps = true;
    // options.use_mixed_precision_solves = true;
    // options.max_num_refinement_iterations = 3;
    // options.use_inner_iterations = true;

    if (parallel)
        options.num_threads = omp_get_max_threads();

    ceres::Solver::Summary summary;

    directions.solve(options, trace_data.seed_anchor, fixParameters, summary);

    if (timing) {
        auto t5 = std::chrono::high_resolution_clock::now();
        auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        timing->accumulate(secs(t0, t1), secs(t1, t4), secs(t4, t5));
    }

    if (!quiet)
        std::cout << "local solve radius " << radius << " " << summary.BriefReport() << std::endl;

    return sqrt(summary.final_cost/summary.num_residual_blocks);
}

static QuadSurface *tracer_body(vcr::Array& volume, float scale, cv::Vec3f origin, const nlohmann::json &params,
                                float voxelsize, QuadSurface* resume_surf, const std::filesystem::path& tgt_path,
                                const nlohmann::json& meta_params, const PointCollections& corrections,
                                const cv::Mat* allowed_growth_mask, uint64_t& normal_read_failures,
                                const vcr::zarr::LevelPlacement& ctPlacement, TracerControl* control)
{
    if (volume.itemsize() != 1)
        throw std::runtime_error("the tracer reads uint8 volumes");
    {
        std::optional<uint32_t> run_seed;
        if (params.contains("rng_seed") && params["rng_seed"].is_number_integer()) {
            const auto raw = params["rng_seed"].get<int64_t>();
            if (raw >= 0 && raw <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                run_seed = static_cast<uint32_t>(raw);
            }
        }
        if (!run_seed) {
            run_seed = environment_seed();
        }
        if (run_seed) {
            set_random_perturbation_seed(*run_seed);
        } else {
            g_rng_seed_active.store(false, std::memory_order_release);
        }
    }
    const auto growthMethod = params.value("growth_method", std::string("default"));
    auto fields = vc::loadDirectionFields(params, ctPlacement);
    // Field reads can run in OpenMP or Ceres workers. Report any read failure
    // from the calling thread before the result can be saved.
    const auto checkDirectionReads = [&fields] {
        for (const auto& field : fields)
            field.rethrowReadError();
    };
    if (growthMethod != "default") {
        if (growthMethod != "projection" && growthMethod != "streamline")
            throw std::invalid_argument("growth_method must be default, projection or streamline");
        if (!fields.empty())
            throw std::invalid_argument("direction_fields require default Ceres GrowPatch mode");
        if (params.value("merger_lock_enable", false))
            throw std::invalid_argument(
                "merger_lock_enable is not supported with growth_method=" + growthMethod +
                " (projection/streamline bypasses sheet-lock gates)");
        if (resume_surf || scale != 1.0f || allowed_growth_mask ||
            params.value("growth_scale", 0) != 0 || params.contains("neural_socket") ||
            params.contains("seed_anchor_xyz") || params.value("cell_reopt_mode", false) ||
            params.value("inpaint", false) || !corrections.getAllCollections().empty())
            throw std::invalid_argument("Projection and streamline GrowPatch modes support new level-0 CT seeds only");
        return growSheetPatch(volume, origin, params, voxelsize, meta_params);
    }
    // Opt-in only. Existing jobs and unsupported editing/scaling modes retain
    // their old behavior unless an anchor is explicitly requested.
    const bool anchor_requested = params.contains("seed_anchor_xyz");
    const nlohmann::json* saved_anchor = nullptr;
    if (resume_surf) {
        const auto& metadata = resume_surf->meta;
        if (const auto anchor = metadata.find("seed_anchor"); anchor != metadata.end()) {
            if (!anchor_requested)
                throw std::runtime_error("anchored resume requires seed_anchor_xyz");
            saved_anchor = &*anchor;
        } else if (anchor_requested) {
            // An import records the original anchor as provenance. Use it only on request.
            if (const auto source = metadata.find("source"); source != metadata.end() && source->is_object()) {
                if (const auto imported_anchor = source->find("seed_anchor"); imported_anchor != source->end())
                    saved_anchor = &*imported_anchor;
            }
        }
    }
    if (anchor_requested && (scale != 1.0f ||
            params.value("growth_scale", 0) != 0 || params.contains("neural_socket") ||
            params.value("cell_reopt_mode", false) || params.value("rewind_gen", -1) != -1 ||
            params.value("inpaint", false) || !corrections.getAllCollections().empty()))
        throw std::runtime_error("seed anchor supports level-0 explicit seed/resume without inpaint or corrections only");

    const int growth_scale_level = std::clamp(params.value("growth_scale", 0), 0, 5);
    const int growth_scale_factor = 1 << growth_scale_level;
    const bool use_growth_scale = resume_surf && growth_scale_factor > 1;
    const cv::Vec2f output_surface_scale = resume_surf ? resume_surf->scale() : cv::Vec2f(1.0f, 1.0f);
    const cv::Size input_surface_size = resume_surf ? resume_surf->rawPoints().size() : cv::Size{};
    const auto input_exclusions = resume_surf ? read_growth_exclusions(*resume_surf) : std::vector<GrowthExclusion>{};
    const bool corrected_resume = !corrections.getAllCollections().empty();
    const int rewind_gen = params.value("rewind_gen", -1);
    // Read the visible frontier before resampling or loading correction support.
    const int start_gen = resume_surf ? (rewind_gen == -1 ? visible_resume_generation(*resume_surf) : rewind_gen) : 0;
    const bool relative_growth = resume_surf && params.contains("grow_steps");
    cv::Mat repair_cells;
    cv::Mat working_repair_cells;
    if (resume_surf && params.value("repair_selected_exclusions", false)) {
        if (!allowed_growth_mask || allowed_growth_mask->empty())
            throw std::runtime_error("repair_selected_exclusions requires an allowed growth mask");
        if (allowed_growth_mask->size() != resume_surf->rawPoints().size() || allowed_growth_mask->channels() != 1)
            throw std::runtime_error("repair selection must match the resume surface grid");
        cv::compare(*allowed_growth_mask, 0, repair_cells, cv::CMP_NE);
    }
    if (!repair_cells.empty())
        working_repair_cells = vc::core::util::downsampleAllowedGrowthMaskCovering(repair_cells, growth_scale_factor);
    std::unique_ptr<QuadSurface> growth_scale_resume_surf;
    cv::Mat growth_scale_allowed_mask;
    const cv::Mat* effective_allowed_growth_mask = allowed_growth_mask;
    if (use_growth_scale) {
        const cv::Size source_resume_size = resume_surf->rawPoints().size();
        growth_scale_resume_surf = make_growth_scale_resume_surface(*resume_surf, growth_scale_factor);
        resume_surf = growth_scale_resume_surf.get();
        resume_surf->meta["_growth_source_width"] = source_resume_size.width;
        resume_surf->meta["_growth_source_height"] = source_resume_size.height;
        if (allowed_growth_mask && !allowed_growth_mask->empty()) {
            growth_scale_allowed_mask =
                vc::core::util::downsampleAllowedGrowthMaskCovering(*allowed_growth_mask, growth_scale_factor);
            effective_allowed_growth_mask = &growth_scale_allowed_mask;
        }
        std::cout << "GrowPatch growth scale level " << growth_scale_level
                  << " (factor=" << growth_scale_factor
                  << ", working surface scale=" << resume_surf->scale()
                  << ", output surface scale=" << output_surface_scale
                  << ")" << std::endl;
        if (effective_allowed_growth_mask && !effective_allowed_growth_mask->empty()) {
            std::cout << "Allowed growth mask downsampled with covering blocks: "
                      << allowed_growth_mask->cols << "x" << allowed_growth_mask->rows
                      << " -> " << effective_allowed_growth_mask->cols << "x"
                      << effective_allowed_growth_mask->rows
                      << ", cells=" << cv::countNonZero(*effective_allowed_growth_mask)
                      << std::endl;
        }
    }

    cv::Mat_<uint8_t> working_exclusions;
    if (!corrected_resume && !input_exclusions.empty()) {
        working_exclusions = cv::Mat_<uint8_t>(resume_surf->rawPoints().size(), uint8_t(0));
        for (const auto& exclusion : input_exclusions) {
            if (sampled_at_growth_scale(exclusion.cell, growth_scale_factor)) {
                const cv::Point cell(exclusion.cell.x / growth_scale_factor, exclusion.cell.y / growth_scale_factor);
                if (working_repair_cells.empty() || working_repair_cells.at<uint8_t>(cell) == 0)
                    working_exclusions(cell) = 1;
            }
        }
    }

    auto exact_growth_output_size_for_fill = [&](const QuadSurface* coarse) -> cv::Size {
        return exact_growth_output_size(
            coarse,
            use_growth_scale ? growth_scale_factor : 1,
            params.value("disable_grid_expansion", false));
    };

    LossSettings loss_settings;
    loss_settings.applyJsonWeights(params, resume_surf != nullptr);
    if (!fields.empty())
        loss_settings[DIRECTION] = params.value("direction_weight", 1.0f);
    const bool guided = loss_settings.w[DIRECTION] > 0.0f &&
        std::any_of(fields.begin(), fields.end(), [](const auto& field) { return field.weight > 0.0; });
    if (loss_settings.merger_lock.enable && params.contains("neural_socket") &&
        params["neural_socket"].is_string() && !params["neural_socket"].get<std::string>().empty()) {
        throw std::invalid_argument(
            "merger_lock_enable is not supported with neural_socket (neural placement bypasses sheet-lock gates)");
    }

    std::unique_ptr<NeuralTracerConnection> neural_tracer;
    int pre_neural_gens = 0, neural_batch_size = 1;
    if (params.contains("neural_socket")) {
        std::string socket_path = params["neural_socket"].get<std::string>();
        if (!socket_path.empty()) {
            if (guided)
                throw std::invalid_argument("active direction_fields cannot be used with neural_socket");
            try {
                neural_tracer = std::make_unique<NeuralTracerConnection>(socket_path);
                std::cout << "Neural tracer connection enabled on " << socket_path << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "Failed to connect neural tracer: " << e.what() << std::endl;
                throw;
            }
        }
        pre_neural_gens = params.value("pre_neural_generations", 0);
        neural_batch_size = params.value("neural_batch_size", 1);
        if (!neural_tracer) {
            std::cout << "Neural tracer not active" << std::endl;
        }
    }
    TraceData trace_data(fields);
    if (anchor_requested) {
        const auto xyz = params.at("seed_anchor_xyz").get<std::vector<double>>();
        if (xyz.size() != 3) throw std::runtime_error("seed_anchor_xyz needs three coordinates");
        trace_data.seed_anchor.configure({xyz[0], xyz[1], xyz[2]});
        if (!resume_surf) {
            double seed[3] = {origin[0], origin[1], origin[2]};
            if (!trace_data.seed_anchor.matches(seed))
                throw std::runtime_error("explicit seed differs from seed_anchor_xyz");
        } else {
            if (!saved_anchor)
                throw std::runtime_error("resume has no seed anchor provenance");
            const auto& saved = *saved_anchor;
            if (saved.value("version", 0) != 1 || saved.value("mode", std::string()) != "fixed-vertex")
                throw std::runtime_error("unsupported seed anchor provenance");
            const auto old = saved.at("xyz").get<std::vector<double>>();
            if (old.size() != 3 || !trace_data.seed_anchor.matches(old.data()))
                throw std::runtime_error("resume seed anchor identity changed");
        }
    }
    std::unique_ptr<QuadSurface> reference_surface;
    if (params.contains("reference_surface")) {
        const nlohmann::json& ref_cfg = params["reference_surface"];
        std::string ref_path;
        if (ref_cfg.is_string()) {
            ref_path = ref_cfg.get<std::string>();
        } else if (ref_cfg.is_object()) {
            if (ref_cfg.contains("path")) {
                if (ref_cfg["path"].is_string()) {
                    ref_path = ref_cfg["path"].get<std::string>();
                } else if (!ref_cfg["path"].is_null()) {
                    std::cerr << "reference_surface.path must be a string" << std::endl;
                }
            }
        }

        if (!ref_path.empty()) {
            try {
                reference_surface = load_quad_from_tifxyz(ref_path);
                loss_settings.reference_raycast.surface = reference_surface.get();
                std::cout << "Loaded reference surface from " << ref_path << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "Failed to load reference surface '" << ref_path << "': " << e.what() << std::endl;
            }
        } else {
            std::cerr << "reference_surface parameter provided without a valid path" << std::endl;
        }

        if (loss_settings.reference_raycast.surface && ref_cfg.is_object()) {
            auto read_double = [&](const char* key, double current) {
                if (!ref_cfg.contains(key) || ref_cfg[key].is_null()) {
                    return current;
                }
                if (ref_cfg[key].is_number()) {
                    return ref_cfg[key].get<double>();
                }
                std::cerr << "reference_surface." << key << " must be numeric" << std::endl;
                return current;
            };
            loss_settings.reference_raycast.voxel_threshold = read_double("voxel_threshold", loss_settings.reference_raycast.voxel_threshold);
            // Keep JSON key the same, but store it into the REFERENCE_RAY loss weight exclusively.
            // (This is effectively the same knob as reference_ray_weight.)
            loss_settings.w[LossType::REFERENCE_RAY] = static_cast<float>(read_double("penalty_weight", static_cast<double>(loss_settings.w[LossType::REFERENCE_RAY])));
            loss_settings.reference_raycast.sample_step     = read_double("sample_step",     loss_settings.reference_raycast.sample_step);
            loss_settings.reference_raycast.max_distance    = read_double("max_distance",    loss_settings.reference_raycast.max_distance);
            loss_settings.reference_raycast.min_clearance   = read_double("min_clearance",   loss_settings.reference_raycast.min_clearance);
            loss_settings.reference_raycast.clearance_weight = read_double("clearance_weight", loss_settings.reference_raycast.clearance_weight);
            loss_settings.reference_raycast.voxel_threshold = std::clamp(loss_settings.reference_raycast.voxel_threshold, 0.0, 255.0);
            if (loss_settings.w[LossType::REFERENCE_RAY] < 0.0f)
                loss_settings.w[LossType::REFERENCE_RAY] = 0.0f;
            if (loss_settings.reference_raycast.sample_step <= 0.0)
                loss_settings.reference_raycast.sample_step = 1.0;
            if (loss_settings.reference_raycast.min_clearance < 0.0)
                loss_settings.reference_raycast.min_clearance = 0.0;
            if (loss_settings.reference_raycast.clearance_weight < 0.0)
                loss_settings.reference_raycast.clearance_weight = 0.0;
        }

        if (loss_settings.reference_raycast_enabled()) {
            std::cout << "Reference raycast penalty enabled (threshold="
                      << loss_settings.reference_raycast.voxel_threshold
                      << ", weight=" << loss_settings.w[LossType::REFERENCE_RAY]
                      << ", step=" << loss_settings.reference_raycast.sample_step
                      << ", min_clearance=" << loss_settings.reference_raycast.min_clearance
                      << " (clear_w=" << loss_settings.reference_raycast.clearance_weight << ")";
            if (loss_settings.reference_raycast.max_distance > 0.0) {
                std::cout << ", max_distance=" << loss_settings.reference_raycast.max_distance;
            }
            std::cout << ")" << std::endl;
        }
    }
    TraceParameters trace_params;
    int snapshot_interval = params.value("snapshot-interval", 0);
    // Absolute CLI limits are exclusive. A relative request counts only new
    // generations beyond the same frontier used to allocate the work grid.
    const int stop_gen = relative_growth
        ? int(std::min<int64_t>(int64_t(start_gen) + std::max(0, params.at("grow_steps").get<int>()) + 1,
                               int64_t(std::numeric_limits<uint16_t>::max()) + 1))
        : params.value("generations", 100);
    // Optional budget for growth, in seconds of this function's growth timer (0: none). It is checked between
    // generations, so a trace stops at a generation boundary and its surface is returned and saved as usual.
    const double time_limit_s = std::max(0.0, params.value("time_limit_s", 0.0));
    // Why growth ended, written to meta.json: "running" in a snapshot, else "generations", "time_limit" or
    // "fringe_empty", "read_failures" or "stopped" (TracerControl::requestStop).
    std::string stop_reason = "running";

    // Load normal grid first if provided, so we can use its spiral-step
    std::unique_ptr<vc::core::util::NormalGridVolume> ngv;
    if (params.contains("normal_grid_path")) {
        const int normal_grid_level = std::clamp(
            params.value("normal_grid_level", params.value("normal_grid_scale", growth_scale_level)),
            0,
            5);
        ngv = std::make_unique<vc::core::util::NormalGridVolume>(
            params["normal_grid_path"].get<std::string>(),
            normal_grid_level);
        std::cout << "Loaded normal grid level " << ngv->level()
                  << " (coordinate_scale=" << ngv->coordinateScale()
                  << ", output_spiral_step=" << ngv->outputSpiralStep()
                  << ")" << std::endl;
    }
    // A slice read a part at a time whose region could not be read, nor the
    // slice read whole, answers with no paths: its normals are missing, not
    // absent. A patch grown on that is not saved: snapshots stop and the
    // trace fails at the end instead of returning it.
    auto normal_grid_read_failures = [&]() -> uint64_t { return ngv ? ngv->readFailures() : 0; };
    // However this returns (a grown patch, --inpaint, any later path), the
    // count is reported to tracer(), which refuses the patch.
    // Failures `excused` are not counted: reads after the patch's geometry is
    // final (inpaint's support scoring) that cannot change it.
    struct ReportReadFailures {
        const vc::core::util::NormalGridVolume* volume;
        uint64_t& out;
        uint64_t excused = 0;
        ~ReportReadFailures()
        {
            const uint64_t all = volume ? volume->readFailures() : 0;
            out = all > excused ? all - excused : 0;
        }
    } report_read_failures{ngv.get(), normal_read_failures};
    std::atomic<bool> skipped_snapshot_reported{false};
    auto snapshot_allowed = [&]() {
        const uint64_t failures = normal_grid_read_failures();
        if (failures == 0) return true;
        if (!skipped_snapshot_reported.exchange(true))
            std::cerr << "normal grid reads failed " << failures
                      << " time(s): not saving snapshots of a patch missing normal constraints" << std::endl;
        return false;
    };

    // Determine step size with priority: explicit param > normal_grid > resume_surf > default
    float step;
    if (params.contains("step_size")) {
        step = params.value("step_size", 20.0f);
    } else if (resume_surf) {
        step = 1.0f / resume_surf->scale()[0];
    } else if (ngv) {
        step = static_cast<float>(ngv->outputSpiralStep());
    } else {
        step = 20.0f;
    }
    trace_params.unit = step*scale;

    // Validate step matches normal grid if explicit step_size was provided
    if (ngv && params.contains("step_size")) {
        float ngv_step = static_cast<float>(ngv->outputSpiralStep());
        if (std::abs(ngv_step - step) > 1e-6) {
            throw std::runtime_error("step_size parameter mismatch between normal grid volume and tracer.");
        }
    }
    trace_data.ngv = ngv.get();

    std::cout << "GrowPatch loss weights:\n"
              << "  DIST: " << loss_settings.w[LossType::DIST]
              << " STRAIGHT: " << loss_settings.w[LossType::STRAIGHT]
              << " SNAP: " << loss_settings.w[LossType::SNAP]
              << " NORMAL: " << loss_settings.w[LossType::NORMAL]
              << " REFERENCE_RAY: " << loss_settings.w[LossType::REFERENCE_RAY]
              << " SDIR: " << loss_settings.w[LossType::SDIR]
              << std::endl;
    if (!fields.empty()) {
        std::cout << "GrowPatch direction fields: " << fields.size()
                  << ", direction weight: " << loss_settings.w[LossType::DIRECTION] << std::endl;
    }
    if (loss_settings.merger_lock.enable) {
        std::cout << "Merger-Safe Sheet Lock ENABLED (max_snap=" << loss_settings.merger_lock.max_snap_dist
                  << ", max_turn_deg=" << loss_settings.merger_lock.max_seg_turn_deg
                  << ", max_bend_deg=" << loss_settings.merger_lock.max_bend_deg
                  << ", max_normal_jump=" << loss_settings.merger_lock.max_normal_jump_vx
                  << ", warmup_gens=" << loss_settings.merger_lock.warmup_gens
                  << ", ct_gap=" << (loss_settings.merger_lock.ct_gap_enable ? "on" : "off")
                  << " [min=" << loss_settings.merger_lock.ct_sheet_min
                  << ", drop=" << loss_settings.merger_lock.ct_gap_drop << "])" << std::endl;
    }
    std::atomic<uint64_t> ml_extrap_inits{0};
    std::atomic<uint64_t> ml_rejected_normal_jump{0};
    std::atomic<uint64_t> ml_rejected_ct_gap{0};
    loss_settings.z_min = params.value("z_min", -1);
    loss_settings.z_max = params.value("z_max", std::numeric_limits<int>::max());
    loss_settings.y_min = params.value("y_min", -1);
    loss_settings.y_max = params.value("y_max", std::numeric_limits<int>::max());
    loss_settings.x_min = params.value("x_min", -1);
    loss_settings.x_max = params.value("x_max", std::numeric_limits<int>::max());
    const int warmup_until_gen = start_gen + loss_settings.merger_lock.warmup_gens;
    LossSettings warmup_loss_settings = loss_settings;
    warmup_loss_settings.merger_lock.enable = false;
    auto active_loss_for_gen = [&](int gen) -> LossSettings& {
        const bool in_warmup = loss_settings.merger_lock.enable &&
                               (loss_settings.merger_lock.warmup_gens > 0) &&
                               (gen <= warmup_until_gen);
        return in_warmup ? warmup_loss_settings : loss_settings;
    };
    ALifeTime f_timer("empty space tracing\n");



    int w, h;
    int resume_extra_cols = 0;
    int resume_extra_rows = 0;
    if (resume_surf) {
        cv::Mat_<uint16_t> resume_generations = resume_surf->channel("generations");
        if (resume_generations.empty()) {
            cv::Mat_<cv::Vec3f> resume_points = resume_surf->rawPoints();
            resume_generations = cv::Mat_<uint16_t>(resume_points.size(), (uint16_t)0);

            for (int j = 0; j < resume_points.rows; ++j) {
                for (int i = 0; i < resume_points.cols; ++i) {
                    if (resume_points(j,i)[0] != -1) {
                        resume_generations(j,i) = 1;
                    }
                }
            }
            resume_surf->setChannel("generations", resume_generations);
        }
        const int gen_diff = std::max(0, stop_gen - start_gen - (relative_growth ? 1 : 0));
        const bool disable_grid_expansion = params.value("disable_grid_expansion", false);
        const int grow_extra_cols = std::max(0, params.value("grow_extra_cols", 0));
        const int grow_extra_rows = std::max(0, params.value("grow_extra_rows", 0));
        const int grow_max_extra_cols = std::max(grow_extra_cols, params.value("grow_max_extra_cols", gen_diff));
        const int grow_max_extra_rows = std::max(grow_extra_rows, params.value("grow_max_extra_rows", gen_diff));
        const int extra_cols = disable_grid_expansion ? grow_extra_cols : grow_max_extra_cols;
        const int extra_rows = disable_grid_expansion ? grow_extra_rows : grow_max_extra_rows;
        resume_extra_cols = extra_cols;
        resume_extra_rows = extra_rows;
        constexpr int grid_margin_each_side = 25;
        w = resume_generations.cols + 2 * extra_cols + 2 * grid_margin_each_side;
        h = resume_generations.rows + 2 * extra_rows + 2 * grid_margin_each_side;
        std::cout << "GrowPatch work grid " << w << "x" << h
                  << " (resume=" << resume_generations.cols << "x" << resume_generations.rows
                  << ", extra_cols=" << extra_cols
                  << ", extra_rows=" << extra_rows
                  << ", disable_grid_expansion=" << disable_grid_expansion
                  << ")" << std::endl;
    } else {
        // Calculate the maximum possible size the patch might grow to
        //FIXME show and handle area edge!
        w = 2*stop_gen+50;
        h = w;
    }
    cv::Size size = {w,h};
    cv::Rect bounds(0,0,w,h);

    int x0 = w/2;
    int y0 = h/2;

    trace_data.raw_volume = &volume;
    {
        std::uint8_t seed_value = 0;
        const std::int64_t seed_zyx[3] = {std::int64_t(origin[2]), std::int64_t(origin[1]), std::int64_t(origin[0])};
        volume.read_points(seed_zyx, 1, &seed_value);
        std::cout << "seed val " << origin << " " << int(seed_value) << std::endl;
    }

    auto timer = std::make_unique<ALifeTime>("search & optimization ...");

    // fringe contains all 2D points around the edge of the patch where we might expand it
    // cands will contain new points adjacent to the fringe that are candidates to expand into
    std::vector<cv::Vec2i> fringe;
    std::vector<cv::Vec2i> cands;
    
    float T = step;
    // float Ts = step*scale;

    if (resume_surf && params.value("inpaint", false)) {
        cv::Mat_<cv::Vec3f>* resume_points_ptr = resume_surf->rawPointsPtr();
        if (!resume_points_ptr || resume_points_ptr->empty()) {
            throw std::runtime_error("Missing resume surface points for inpaint.");
        }

        cv::Mat_<uint16_t> resume_generations = resume_surf->channel("generations");
        if (resume_generations.empty()) {
            resume_generations = cv::Mat_<uint16_t>(resume_points_ptr->size(), static_cast<uint16_t>(0));
            for (int y = 0; y < resume_points_ptr->rows; ++y) {
                for (int x = 0; x < resume_points_ptr->cols; ++x) {
                    if ((*resume_points_ptr)(y, x)[0] != -1.0f) {
                        resume_generations(y, x) = 1;
                    }
                }
            }
            resume_surf->setChannel("generations", resume_generations);
        }

        auto result_points_storage = std::make_unique<cv::Mat_<cv::Vec3f>>(resume_points_ptr->clone());
        cv::Mat_<cv::Vec3f>& result_points = *result_points_storage;
        cv::Mat_<uint8_t> inpaint_repairs(result_points.size(), uint8_t(0));

        cv::Mat active_area_mask(result_points.size(), CV_8U, cv::Scalar(0));
        for (int y = 0; y < result_points.rows; ++y) {
            for (int x = 0; x < result_points.cols; ++x) {
                if (result_points(y, x)[0] != -1.0f) {
                    active_area_mask.at<uchar>(y, x) = 255;
                }
            }
        }

        cv::Mat mask = resume_surf->channel("mask", SURF_CHANNEL_NORESIZE);
        cv::Mat hole_mask;
        if (!mask.empty()) {
            if (mask.size() != result_points.size()) {
                throw std::runtime_error("inpaint mask size does not match resume surface size.");
            }
            cv::bitwise_and(active_area_mask, mask, hole_mask);
        } else {
            hole_mask = active_area_mask;
        }

        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(hole_mask, contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
        std::cout << "performing ROI inpaint on " << contours.size() << " potential holes" << std::endl;

        int inpaint_count = 0;
        int inpaint_skip = 0;
        constexpr int margin = 4;

        // Holes are solved independently and in parallel. Every hole reads the
        // surface as it was before inpainting (a hole's ROI never sees another
        // hole's fill), and the results are written back in contour order, so
        // the output does not depend on thread count or scheduling.
        const cv::Mat_<cv::Vec3f> source_points = result_points.clone();
        struct HoleResult {
            cv::Rect roi;
            cv::Mat_<uchar> mask;
            TraceParameters params;
            bool filled = false;
            bool skipped = false;
            std::string message;
        };
        std::vector<HoleResult> hole_results(contours.size());

#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < static_cast<int>(contours.size()); ++i) {
            HoleResult& out = hole_results[i];
            // Once a normal-grid read has failed for good the patch is not saved
            // (see tracer()), so the holes not yet solved are not solved.
            if (normal_grid_read_failures()) {
                out.skipped = true;
                continue;
            }
            if (hierarchy[i][3] == -1) {
                out.skipped = true;
                continue;
            }

            cv::Rect roi = cv::boundingRect(contours[i]);
            roi.x = std::max(0, roi.x - margin);
            roi.y = std::max(0, roi.y - margin);
            roi.width = std::min(source_points.cols - roi.x, roi.width + 2 * margin);
            roi.height = std::min(source_points.rows - roi.y, roi.height + 2 * margin);
            out.roi = roi;

            if (roi.width <= 4 || roi.height <= 4 ||
                roi.x < 2 || roi.y < 2 ||
                roi.x + roi.width > source_points.cols - 2 ||
                roi.y + roi.height > source_points.rows - 2) {
                out.skipped = true;
                std::ostringstream msg;
                msg << "skip ROI inpaint: insufficient margin around roi " << roi;
                out.message = msg.str();
                continue;
            }

            cv::Mat_<uchar> inpaint_mask(roi.size(), static_cast<uchar>(1));
            std::vector<cv::Point> hole_contour_roi;
            hole_contour_roi.reserve(contours[i].size());
            for (const auto& p : contours[i]) {
                hole_contour_roi.push_back({p.x - roi.x, p.y - roi.y});
            }
            cv::fillPoly(inpaint_mask, std::vector<std::vector<cv::Point>>{hole_contour_roi}, cv::Scalar(0));
            // The contour runs through the valid cells on the hole's rim (and the
            // polygon may enclose valid islands), so fillPoly also marked those
            // unknown and the solve would re-place them. Only invalid cells are
            // the hole: keep every valid cell fixed.
            for (int y = 0; y < roi.height; ++y) {
                for (int x = 0; x < roi.width; ++x) {
                    if (source_points(roi.y + y, roi.x + x)[0] != -1.0f) {
                        inpaint_mask(y, x) = 1;
                    }
                }
            }

            TraceParameters local_params;
            local_params.unit = trace_params.unit;
            local_params.dpoints = cv::Mat_<cv::Vec3d>(roi.size(), cv::Vec3d(-1.0, -1.0, -1.0));
            local_params.state = cv::Mat_<uint8_t>(roi.size(), static_cast<uint8_t>(0));
            for (int y = 0; y < roi.height; ++y) {
                for (int x = 0; x < roi.width; ++x) {
                    const cv::Vec3f& p = source_points(roi.y + y, roi.x + x);
                    if (p[0] != -1.0f) {
                        local_params.dpoints(y, x) = cv::Vec3d(p[0], p[1], p[2]);
                        local_params.state(y, x) = STATE_LOC_VALID | STATE_COORD_VALID;
                    }
                }
            }

            bool did_inpaint = false;
            std::ostringstream msg;
            try {
                did_inpaint = inpaint(cv::Rect(0, 0, roi.width, roi.height),
                                      inpaint_mask,
                                      local_params,
                                      trace_data,
                                      loss_settings);
                if (!did_inpaint) {
                    msg << "skip ROI inpaint: mask border check failed for roi " << roi;
                }
            } catch (const cv::Exception& ex) {
                msg << "skip ROI inpaint: OpenCV exception for roi " << roi << " => " << ex.what();
            } catch (const std::exception& ex) {
                msg << "skip ROI inpaint: exception for roi " << roi << " => " << ex.what();
            } catch (...) {
                msg << "skip ROI inpaint: unknown exception for roi " << roi;
            }
            out.message = msg.str();
            out.skipped = !did_inpaint;
            out.filled = did_inpaint;
            if (did_inpaint) {
                out.mask = std::move(inpaint_mask);
                out.params = std::move(local_params);
            }
        }

        checkDirectionReads();
        for (const HoleResult& res : hole_results) {
            if (!res.message.empty()) {
                std::cout << res.message << std::endl;
            }
            if (res.skipped) {
                ++inpaint_skip;
                continue;
            }
            const cv::Rect& roi = res.roi;
            for (int y = 0; y < roi.height; ++y) {
                for (int x = 0; x < roi.width; ++x) {
                    if (res.mask(y, x) != 0 || !(res.params.state(y, x) & STATE_LOC_VALID)) {
                        continue;
                    }
                    const cv::Vec3d& p = res.params.dpoints(y, x);
                    if (p[0] != -1.0) {
                        result_points(roi.y + y, roi.x + x) =
                            cv::Vec3f(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
                        if (vc::geometry::validSurfacePoint(result_points(roi.y + y, roi.x + x)))
                            inpaint_repairs(roi.y + y, roi.x + x) = 255;
                    }
                }
            }
            ++inpaint_count;
        }

        std::cout << "ROI inpaint completed: " << inpaint_count
                  << " holes, " << inpaint_skip << " skipped" << std::endl;

        auto surf = new QuadSurface(result_points_storage.release(), {1/T, 1/T});
        surf->setDpi(voxelsize > 0 ? float(25400.0 / voxelsize) : 0.f);
        surf->setChannel("generations", resume_generations.clone());

        if (!mask.empty()) {
            surf->setChannel("mask", mask);
        }

        const double area_est_vx2 = ([&] { const auto& points = *std::as_const(*surf).rawPointsPtr(); return vc::geometry::surfaceGridArea(points.rows, points.cols,
            [&](int64_t r, int64_t c) -> const cv::Vec3f& { return points(int(r), int(c)); },
            [&](int64_t r, int64_t c) { return vc::geometry::validSurfacePoint(points(int(r), int(c))); }); }());
        surf->meta = meta_params;
        if (resume_surf && !resume_surf->id.empty()) {
            surf->meta["seed_surface_id"] = resume_surf->objectUuid().empty()
                ? resume_surf->id : resume_surf->objectUuid();
        }
        vc::surface::storeAreaMeta(surf->meta, area_est_vx2,
                                   static_cast<double>(voxelsize));
        surf->meta["max_gen"] = stop_gen;
        // ROI-only inpainting runs no growth generations, so time_limit_s does not apply.
        surf->meta["stop_reason"] = "roi_inpaint";
        surf->meta["elapsed_time_s"] = f_timer.seconds();
        if (loss_settings.merger_lock.enable) {
            surf->meta["merger_lock_stats"] = {
                {"extrap_inits", ml_extrap_inits.load()},
                {"rejected_normal_jump", ml_rejected_normal_jump.load()},
                {"rejected_ct_gap", ml_rejected_ct_gap.load()},
                {"max_snap_dist", loss_settings.merger_lock.max_snap_dist},
                {"max_seg_turn_deg", loss_settings.merger_lock.max_seg_turn_deg},
                {"max_bend_deg", loss_settings.merger_lock.max_bend_deg},
                {"max_normal_jump_vx", loss_settings.merger_lock.max_normal_jump_vx},
                {"ct_gap_enable", loss_settings.merger_lock.ct_gap_enable},
                {"warmup_gens", loss_settings.merger_lock.warmup_gens}
            };
        }

        timer.reset();
        const cv::Size exact_output_size = exact_growth_output_size(
            surf,
            use_growth_scale ? growth_scale_factor : 1,
            true);
        cv::Mat_<uint8_t> repaired_input_cells(input_surface_size, uint8_t(0));
        for (const auto& exclusion : input_exclusions) {
            // The same covering block used for growth-scale selections maps
            // the reconstructed coarse vertex back to its input holes. An
            // off-lattice hole whose coarse vertex was not solved stays masked.
            const cv::Point coarse_cell(exclusion.cell.x / growth_scale_factor,
                                        exclusion.cell.y / growth_scale_factor);
            if (inpaint_repairs(coarse_cell) != 0)
                repaired_input_cells(exclusion.cell) = 255;
        }
        QuadSurface* output = finish_resume_surface(
            surf,
            output_surface_scale,
            use_growth_scale ? growth_scale_factor : 1,
            exact_output_size, {}, input_exclusions, corrected_resume, repaired_input_cells, inpaint_repairs);
        if (trace_data.ngv) {
            // The fill is final: a read that fails while scoring its support
            // cannot change it. Scoring withholds the flags then (not_scored, as
            // main does for a slice it cannot read), and the fill is kept.
            const uint64_t before_scoring = normal_grid_read_failures();
            score_inpaint_support(*output, inpaint_repairs, *trace_data.ngv,
                                  use_growth_scale ? growth_scale_factor : 1);
            report_read_failures.excused += normal_grid_read_failures() - before_scoring;
        }
        return output;
    }

    
    // The following track the state of the patch; they are each as big as the largest possible patch but initially empty
    // - locs defines the patch! It says for each 2D position, which 3D position it corresponds to
    // - state tracks whether each 2D position is part of the patch yet, and whether its 3D position has been found
    trace_params.dpoints = cv::Mat_<cv::Vec3d>(size,cv::Vec3f(-1,-1,-1));
    trace_params.state = cv::Mat_<uint8_t>(size,0);
    cv::Mat_<uint16_t> generations(size, (uint16_t)0);
    cv::Mat_<cv::Vec3d> surface_normals(size, cv::Vec3d(0,0,0));  // Consistently oriented surface normals
    cv::Mat_<uint8_t> phys_fail(size,0);
    // cv::Mat_<float> init_dist(size,0);
    cv::Mat_<uint16_t> loss_status(cv::Size(w,h),0);
    cv::Rect used_area;
    // Resume only: where outward growth from the imported grid may place points.
    cv::Rect resume_growth_limit;
    int generation = 1;

    int succ = 0;  // number of quads successfully added to the patch (each of size approx. step**2)

    int resume_pad_y = 0;
    int resume_pad_x = 0;

    auto create_surface_from_state = [&, &f_timer = *timer]() {
        trace_data.seed_anchor.verify();
        cv::Rect used_area_safe = used_area;
        used_area_safe.x -= 2;
        used_area_safe.y -= 2;
        used_area_safe.width += 4;
        used_area_safe.height += 4;
        cv::Mat_<cv::Vec3d> points_crop = trace_params.dpoints(used_area_safe);
        cv::Mat_<uint16_t> generations_crop = generations(used_area_safe);

        auto surf = new QuadSurface(points_crop, {1/T, 1/T});
        surf->setDpi(voxelsize > 0 ? float(25400.0 / voxelsize) : 0.f);
        surf->setChannel("generations", generations_crop.clone());

        if (params.value("vis_losses", false)) {
            cv::Mat_<float> loss_dist(generations_crop.size(), 0.0f);
            cv::Mat_<float> loss_straight(generations_crop.size(), 0.0f);
            cv::Mat_<float> loss_normal(generations_crop.size(), 0.0f);
            cv::Mat_<float> loss_snap(generations_crop.size(), 0.0f);
            cv::Mat_<float> loss_sdir(generations_crop.size(), 0.0f);

#pragma omp parallel for schedule(dynamic)
            for (int y = 0; y < generations_crop.rows; ++y) {
                for (int x = 0; x < generations_crop.cols; ++x) {
                    cv::Vec2i p = {used_area_safe.y + y, used_area_safe.x + x};
                    if (generations(p) > 0) {
                        ceres::Problem problem_dist, problem_straight, problem_normal, problem_snap, problem_sdir;
                        
                        LossSettings settings_dist, settings_straight, settings_normal, settings_snap, settings_sdir;
                        
                        settings_dist[DIST] = 1.0;
                        add_losses(problem_dist, p, trace_params, trace_data, settings_dist, LOSS_DIST);
                        
                        settings_straight[STRAIGHT] = 1.0;
                        add_losses(problem_straight, p, trace_params, trace_data, settings_straight, LOSS_STRAIGHT);
                        
                        settings_normal[NORMAL] = 1.0;
                        add_losses(problem_normal, p, trace_params, trace_data, settings_normal, LOSS_NORMALSNAP);

                        settings_snap[SNAP] = 1.0;
                        add_losses(problem_snap, p, trace_params, trace_data, settings_snap, LOSS_NORMALSNAP);

                        settings_sdir[SDIR] = 1.0;
                        add_losses(problem_sdir, p, trace_params, trace_data, settings_sdir, LOSS_SDIR);

                        double cost_dist = 0, cost_straight = 0, cost_normal = 0, cost_snap = 0, cost_sdir = 0;
                        problem_dist.Evaluate(ceres::Problem::EvaluateOptions(), &cost_dist, nullptr, nullptr, nullptr);
                        problem_straight.Evaluate(ceres::Problem::EvaluateOptions(), &cost_straight, nullptr, nullptr, nullptr);
                        problem_normal.Evaluate(ceres::Problem::EvaluateOptions(), &cost_normal, nullptr, nullptr, nullptr);
                        problem_snap.Evaluate(ceres::Problem::EvaluateOptions(), &cost_snap, nullptr, nullptr, nullptr);
                        problem_sdir.Evaluate(ceres::Problem::EvaluateOptions(), &cost_sdir, nullptr, nullptr, nullptr);

                        loss_dist(y, x) = sqrt(cost_dist);
                        loss_straight(y, x) = sqrt(cost_straight);
                        loss_normal(y, x) = sqrt(cost_normal);
                        loss_snap(y, x) = sqrt(cost_snap);
                        loss_sdir(y, x) = sqrt(cost_sdir);
                    }
                }
            }
            surf->setChannel("loss_dist", loss_dist);
            surf->setChannel("loss_straight", loss_straight);
            surf->setChannel("loss_normal", loss_normal);
            surf->setChannel("loss_snap", loss_snap);
            surf->setChannel("loss_sdir", loss_sdir);
        }

        const double area_est_vx2 = ([&] { const auto& points = *std::as_const(*surf).rawPointsPtr(); return vc::geometry::surfaceGridArea(points.rows, points.cols,
            [&](int64_t r, int64_t c) -> const cv::Vec3f& { return points(int(r), int(c)); },
            [&](int64_t r, int64_t c) { return vc::geometry::validSurfacePoint(points(int(r), int(c))); }); }());

        surf->meta = meta_params;
        vc::surface::storeAreaMeta(surf->meta, area_est_vx2,
                                   static_cast<double>(voxelsize));
        surf->meta["max_gen"] = generation;
        surf->meta["stop_reason"] = stop_reason;
        if (anchor_requested) {
            auto a = nlohmann::json::object();
            a["version"] = 1; a["mode"] = "fixed-vertex";
            auto xyz = nlohmann::json::array();
            for (double v : trace_data.seed_anchor.xyz()) xyz.push_back(v);
            a["xyz"] = xyz;
            surf->meta["seed_anchor"] = a;
        }
        {
            auto seed_arr = nlohmann::json::array();
            seed_arr.push_back(origin[0]); seed_arr.push_back(origin[1]); seed_arr.push_back(origin[2]);
            surf->meta["seed"] = std::move(seed_arr);
        }
        surf->meta["elapsed_time_s"] = f_timer.seconds();
        if (loss_settings.merger_lock.enable) {
            surf->meta["merger_lock_stats"] = {
                {"extrap_inits", ml_extrap_inits.load()},
                {"rejected_normal_jump", ml_rejected_normal_jump.load()},
                {"rejected_ct_gap", ml_rejected_ct_gap.load()},
                {"max_snap_dist", loss_settings.merger_lock.max_snap_dist},
                {"max_seg_turn_deg", loss_settings.merger_lock.max_seg_turn_deg},
                {"max_bend_deg", loss_settings.merger_lock.max_bend_deg},
                {"max_normal_jump_vx", loss_settings.merger_lock.max_normal_jump_vx},
                {"ct_gap_enable", loss_settings.merger_lock.ct_gap_enable},
                {"warmup_gens", loss_settings.merger_lock.warmup_gens}
            };
        }
        if (resume_surf && !resume_surf->id.empty()) {
            surf->meta["seed_surface_id"] = resume_surf->objectUuid().empty()
                ? resume_surf->id : resume_surf->objectUuid();
            // Store grid offset for correction point remapping
            // new_coord = old_coord + offset
            const int offset_row = resume_pad_y - used_area_safe.y;
            const int offset_col = resume_pad_x - used_area_safe.x;
            auto off_arr = nlohmann::json::array();
            off_arr.push_back(offset_col); off_arr.push_back(offset_row);
            surf->meta["grid_offset"] = std::move(off_arr);
        }

        if (!resume_surf) return surf;

        const cv::Point offset(resume_pad_x - used_area_safe.x, resume_pad_y - used_area_safe.y);
        return finish_resume_surface(surf, output_surface_scale, growth_scale_factor,
                                     exact_growth_output_size_for_fill(surf), offset,
                                     input_exclusions, corrected_resume, repair_cells, working_repair_cells);
    };

    cv::Vec3f vx = {1,0,0};
    cv::Vec3f vy = {0,1,0};

    // ceres::Problem big_problem;
    int loss_count = 0;
    double last_elapsed_seconds = 0.0;
    int last_succ = 0;
    // Wall time of the last four generations. Late generations solve locally around new points on every
    // fourth row and column, so one generation in four can take ten times as long as the others.
    std::array<double, 4> recent_gen_seconds{};

    std::cout << "lets go! " << std::endl;

    if (resume_surf) {
        std::cout << "resuime! " << std::endl;
        float resume_step = 1.0 / resume_surf->scale()[0];
        // Only validate step match if not using normal_grid (which is authoritative for legacy surfaces)
        if (!ngv && std::abs(resume_step - step) > 1e-6) {
            throw std::runtime_error("Step size parameter mismatch between new trace and resume surface.");
        }

        cv::Mat_<cv::Vec3f> resume_points = resume_surf->rawPoints();
        cv::Mat_<uint16_t> resume_generations = resume_surf->channel("generations");

        resume_pad_x = (w - resume_points.cols) / 2;
        resume_pad_y = (h - resume_points.rows) / 2;

        const cv::Rect resume_area(resume_pad_x, resume_pad_y, resume_points.cols, resume_points.rows);
        used_area = resume_area;
        // Stay within the requested expansion (none with disable_grid_expansion, as in
        // VC3D Fill) and two cells from the work grid edge, which add_losses requires.
        resume_growth_limit = cv::Rect(resume_pad_x - resume_extra_cols, resume_pad_y - resume_extra_rows,
                                       resume_points.cols + 2 * resume_extra_cols,
                                       resume_points.rows + 2 * resume_extra_rows) &
                              cv::Rect(2, 2, w - 4, h - 4);

        if (effective_allowed_growth_mask && !effective_allowed_growth_mask->empty()) {
            if (effective_allowed_growth_mask->rows != resume_points.rows || effective_allowed_growth_mask->cols != resume_points.cols) {
                throw std::runtime_error("allowed growth mask size does not match resume surface size.");
            }
            if (effective_allowed_growth_mask->channels() != 1) {
                throw std::runtime_error("allowed growth mask must be single-channel.");
            }
            trace_data.allowed_growth_mask = cv::Mat_<uchar>(trace_params.state.size(), static_cast<uchar>(0));
            cv::Mat normalized_mask;
            if (effective_allowed_growth_mask->type() == CV_8UC1) {
                normalized_mask = *effective_allowed_growth_mask;
            } else {
                effective_allowed_growth_mask->convertTo(normalized_mask, CV_8U);
            }

            cv::Mat nonzero_mask;
            cv::compare(normalized_mask, 0, nonzero_mask, cv::CMP_NE);
            trace_data.allowed_growth_mask(used_area).setTo(1, nonzero_mask);
        }
 
        generation = start_gen;

        const bool preserve_all_resume_points = rewind_gen == -1;
        const uint16_t fallback_resume_gen = static_cast<uint16_t>(std::max(1, start_gen));
        int imported_zero_generation_points = 0;
        int skipped_rewind_points = 0;

        int min_gen = std::numeric_limits<int>::max();
        x0 = -1;
        y0 = -1;
        for (int j = 0; j < resume_points.rows; ++j) {
            for (int i = 0; i < resume_points.cols; ++i) {
                int target_y = resume_pad_y + j;
                int target_x = resume_pad_x + i;
                uint16_t gen = resume_generations.at<uint16_t>(j, i);
                if (resume_points(j,i)[0] == -1 || (!working_exclusions.empty() && working_exclusions(j, i))) {
                    continue;
                }

                if (gen == 0) {
                    if (!preserve_all_resume_points) {
                        continue;
                    }
                    gen = fallback_resume_gen;
                    ++imported_zero_generation_points;
                } else if (gen > start_gen) {
                    if (!preserve_all_resume_points) {
                        ++skipped_rewind_points;
                        continue;
                    }
                    gen = fallback_resume_gen;
                }

                trace_params.dpoints(target_y, target_x) = resume_points(j, i);
                generations(target_y, target_x) = gen;
                succ++;
                trace_params.state(target_y, target_x) = STATE_LOC_VALID | STATE_COORD_VALID;
                if (gen < min_gen) {
                    min_gen = gen;
                    x0 = target_x;
                    y0 = target_y;
                }
            }
        }

        if (anchor_requested) {
            for (int r = 0; r < trace_params.dpoints.rows; ++r)
                for (int c = 0; c < trace_params.dpoints.cols; ++c)
                    if ((trace_params.state(r,c) & STATE_LOC_VALID) && generations(r,c) == 1 &&
                            trace_data.seed_anchor.matches(&trace_params.dpoints(r,c)[0]))
                        trace_data.seed_anchor.bind(&trace_params.dpoints(r,c)[0]);
            trace_data.seed_anchor.verify();
        }
        if (imported_zero_generation_points > 0) {
            std::cout << "Resume import preserved " << imported_zero_generation_points
                      << " valid points with zero generation metadata." << std::endl;
        }
        if (skipped_rewind_points > 0) {
            std::cout << "Resume import skipped " << skipped_rewind_points
                      << " points newer than rewind generation " << start_gen << "." << std::endl;
        }

        trace_data.point_correction = PointCorrection(
            corrections,
            use_growth_scale ? growth_source_size_from_meta(resume_surf->meta) : resume_points.size(),
            use_growth_scale ? (1.0f / static_cast<float>(growth_scale_factor)) : 1.0f);

        if (trace_data.point_correction.isValid()) {
            trace_data.point_correction.init(trace_params.dpoints, resume_area);

            std::cout << "Resuming with " << trace_data.point_correction.all_grid_locs().size() << " correction points." << std::endl;
            const auto mask = resume_surf->vertexMask();
            if (!mask.empty()) {
                std::vector<std::vector<cv::Point2f>> all_hulls;
                // For single-point collections (e.g., drag-and-drop), store center and radius
                std::vector<std::pair<cv::Point2f, float>> single_point_regions;

                for (const auto& collection : trace_data.point_correction.collections()) {
                    if (collection.grid_locs_.empty()) continue;

                    if (collection.grid_locs_.size() == 1) {
                        // Single point - use a radius-based region instead of convex hull
                        // This handles the drag-and-drop case where only one correction point is set
                        cv::Point2f center(collection.grid_locs_[0][0], collection.grid_locs_[0][1]);
                        float radius = 8.0f;  // Default radius for single-point corrections
                        single_point_regions.emplace_back(center, radius);
                        std::cout << "single-point correction region at " << center << " with radius " << radius << std::endl;
                    } else {
                        std::vector<cv::Point2f> points_for_hull;
                        points_for_hull.reserve(collection.grid_locs_.size());
                        for (const auto& loc : collection.grid_locs_) {
                            points_for_hull.emplace_back(loc[0], loc[1]);
                        }

                        std::vector<cv::Point2f> hull_points;
                        cv::convexHull(points_for_hull, hull_points);
                        if (!hull_points.empty()) {
                            all_hulls.push_back(hull_points);
                        }
                    }
                }

                for (int j = 0; j < mask.rows; ++j) {
                    for (int i = 0; i < mask.cols; ++i) {
                        if (mask.at<uint8_t>(j, i) == 0 && trace_params.state(resume_pad_y + j, resume_pad_x + i)) {
                            int target_y = resume_pad_y + j;
                            int target_x = resume_pad_x + i;
                            cv::Point2f p(target_x, target_y);
                            bool keep = false;

                            // Check convex hull regions
                            for (const auto& hull : all_hulls) {
                                if (cv::pointPolygonTest(hull, p, false) >= 0) {
                                    keep = true;
                                    break;
                                }
                            }

                            // Check single-point circular regions
                            if (!keep) {
                                for (const auto& [center, radius] : single_point_regions) {
                                    float dx = p.x - center.x;
                                    float dy = p.y - center.y;
                                    if (dx * dx + dy * dy <= radius * radius) {
                                        keep = true;
                                        break;
                                    }
                                }
                            }

                            if (!keep) {
                                trace_params.state(target_y, target_x) = 0;
                                trace_params.dpoints(target_y, target_x) = cv::Vec3d(-1,-1,-1);
                                generations(target_y, target_x) = 0;
                                succ--;
                            }
                        }
                    }
                }
            }

            struct OptCenter {
                cv::Vec2i center;
                int radius;
            };
            std::vector<OptCenter> opt_centers;

            for (const auto& collection : trace_data.point_correction.collections()) {
                if (collection.grid_locs_.empty()) continue;

                cv::Vec2f avg_loc(0,0);
                for (const auto& loc : collection.grid_locs_) {
                    avg_loc += loc;
                }
                avg_loc *= (1.0f / collection.grid_locs_.size());

                float max_dist = 0.0f;
                for (const auto& loc : collection.grid_locs_) {
                    max_dist = std::max(max_dist, (float)cv::norm(loc - avg_loc));
                }

                int radius = 8 + static_cast<int>(std::ceil(max_dist));
                cv::Vec2i corr_center_i = { (int)std::round(avg_loc[1]), (int)std::round(avg_loc[0]) };
                opt_centers.push_back({corr_center_i, radius});

                std::cout << "correction opt centered at " << avg_loc << " with radius " << radius << std::endl;
                LossSettings loss_inpaint = loss_settings;
                loss_inpaint[SNAP] *= 0.0;
                loss_inpaint[DIST] *= 0.3;
                loss_inpaint[STRAIGHT] *= 0.1;
                local_optimization(radius, corr_center_i, trace_params, trace_data, loss_inpaint, false, true);
            }

            // if (!tgt_path.empty() && snapshot_interval > 0) {
            //     QuadSurface* surf = create_surface_from_state();
            //     surf->save(tgt_path.string()+"_corr_stage1", true);
            //     delete surf;
            // }

            for (const auto& opt_params : opt_centers) {
                LossSettings loss_inpaint = loss_settings;
                loss_inpaint[DIST] *= 0.3;
                loss_inpaint[STRAIGHT] *= 0.1;
                local_optimization(opt_params.radius, opt_params.center, trace_params, trace_data, loss_inpaint, false, true);
            }

            // if (!tgt_path.empty() && snapshot_interval > 0) {
            //     QuadSurface* surf = create_surface_from_state();
            //     surf->save(tgt_path.string()+"_corr_stage4", true);
            //     delete surf;
            // }

            for (const auto& opt_params : opt_centers) {
                local_optimization(opt_params.radius, opt_params.center, trace_params, trace_data, loss_settings, false, true);
            }
            checkDirectionReads();

            // if (!tgt_path.empty() && snapshot_interval > 0) {
            //     QuadSurface* surf = create_surface_from_state();
            //     surf->save(tgt_path.string()+"_corr_stage5", true);
            //     delete surf;
            // }

            if (!tgt_path.empty() && snapshot_interval > 0 && snapshot_allowed()) {
                QuadSurface* surf = create_surface_from_state();
                surf->save(tgt_path, true);
                delete surf;
                std::cout << "saved snapshot in " << tgt_path << std::endl;
            }
        }

        // Populate surface_normals for imported resume points (only when merger lock is enabled) and rebuild fringe
        for (int j = used_area.y; j < used_area.br().y; ++j) {
            for (int i = used_area.x; i < used_area.br().x; ++i) {
                if (trace_params.state(j, i) & STATE_LOC_VALID) {
                    if (loss_settings.merger_lock.enable) {
                        update_surface_normal({j, i}, trace_params.dpoints, trace_params.state, surface_normals);
                    }
                    fringe.push_back({j, i});
                }
            }
        }

        last_succ = succ;
        last_elapsed_seconds = f_timer.seconds();
        std::cout << "Resuming from generation " << generation << " with " << fringe.size() << " points. Initial loss count: " << loss_count << std::endl;

    } else {
        // Initialize seed normals with consistent orientation (vx cross vy = +Z direction)
        cv::Vec3d seed_normal = cv::Vec3d(vx).cross(cv::Vec3d(vy));
        seed_normal /= cv::norm(seed_normal);

        if (neural_tracer && pre_neural_gens == 0) {
            std::cout << "Initializing with neural tracer..." << std::endl;

            // Bootstrap the first quad with the neural tracer -- we already have the
            // top-left point; we construct top-right, bottom-left and bottom-right

            trace_params.dpoints(y0, x0) = origin;

            // Get hopefully-4 adjacent points; take the one with min or max z-displacement depending on required direction
            auto coordinates = neural_tracer->get_next_points({origin}, {{}}, {{}}, {{}})[0].next_u_xyzs;
            if (coordinates.empty() || cv::norm(coordinates[0]) < 1e-6) {
                std::cout << "no blobs found while bootstrapping (vertex #1, top-right)" << std::endl;
                throw std::runtime_error("Neural tracer bootstrap failed at vertex #1");
            }
            // use minimum delta-z; this choice orients the patch
            auto min_delta_z_it = std::min_element(coordinates.begin(), coordinates.end(), [&origin](const cv::Vec3f& a, const cv::Vec3f& b) {
                return std::abs(a[2] - origin[2]) < std::abs(b[2] - origin[2]);
            });
            trace_params.dpoints(y0, x0 + 1) = *min_delta_z_it;

            // Conditioned on center and right, predict below & above (choosing one arbitrarily)
            cv::Vec3f prev_v = trace_params.dpoints(y0, x0 + 1);
            coordinates = neural_tracer->get_next_points({origin}, {{}}, {prev_v}, {{}})[0].next_u_xyzs;
            if (coordinates.empty() || cv::norm(coordinates[0]) < 1e-6) {
                std::cout << "no blobs found while bootstrapping (vertex #2, bottom-left)" << std::endl;
                throw std::runtime_error("Neural tracer bootstrap failed at vertex #2");
            }
            trace_params.dpoints(y0 + 1, x0) = coordinates[0];

            // Conditioned on center (top-right of the quad!) and left and below-left, predict below
            cv::Vec3f center_xyz = trace_params.dpoints(y0, x0 + 1);
            prev_v = trace_params.dpoints(y0, x0);
            cv::Vec3f prev_diag = trace_params.dpoints(y0 + 1, x0);
            coordinates = neural_tracer->get_next_points({center_xyz}, {{}}, {prev_v}, {prev_diag})[0].next_u_xyzs;
            if (coordinates.empty() || cv::norm(coordinates[0]) < 1e-6) {
                std::cout << "no blobs found while bootstrapping (vertex #3, bottom-right)" << std::endl;
                throw std::runtime_error("Neural tracer bootstrap failed at vertex #3");
            }
            trace_params.dpoints(y0 + 1, x0 + 1) = coordinates[0];

        } else {
            // Initialise the trace at the center of the available area, as a tiny single-quad patch at the seed point
            //these are locations in the local volume!
            trace_params.dpoints(y0,x0) = origin;
            trace_params.dpoints(y0,x0+1) = origin+vx*0.1;
            trace_params.dpoints(y0+1,x0) = origin+vy*0.1;
            trace_params.dpoints(y0+1,x0+1) = origin+vx*0.1 + vy*0.1;
        }

        used_area = cv::Rect(x0,y0,2,2);

        trace_params.state(y0,x0) = STATE_LOC_VALID | STATE_COORD_VALID;
        trace_params.state(y0+1,x0) = STATE_LOC_VALID | STATE_COORD_VALID;
        trace_params.state(y0,x0+1) = STATE_LOC_VALID | STATE_COORD_VALID;
        trace_params.state(y0+1,x0+1) = STATE_LOC_VALID | STATE_COORD_VALID;

        generations(y0,x0) = 1;
        generations(y0,x0+1) = 1;
        generations(y0+1,x0) = 1;
        generations(y0+1,x0+1) = 1;

        surface_normals(y0,x0) = seed_normal;
        surface_normals(y0,x0+1) = seed_normal;
        surface_normals(y0+1,x0) = seed_normal;
        surface_normals(y0+1,x0+1) = seed_normal;

        fringe.push_back({y0,x0});
        fringe.push_back({y0+1,x0});
        fringe.push_back({y0,x0+1});
        fringe.push_back({y0+1,x0+1});
    }

    if (anchor_requested && !resume_surf)
        trace_data.seed_anchor.bind(&trace_params.dpoints(y0,x0)[0]);
    auto log_seed_anchor = [&](const char* event) {
        if (!anchor_requested) return;
        trace_data.seed_anchor.verify();
        std::cout << "seed_anchor event=" << event << " generation=" << generation
                  << " displacement_vox=0 mode=fixed-vertex" << std::endl;
    };
    log_seed_anchor("before-initial-optimization");
    int succ_start = succ;

    // Solve the initial optimisation problem, just placing the first four vertices around the seed
    ceres::Solver::Summary big_summary;
    //just continue on resume no additional global opt
    if (!resume_surf) {
        if (!neural_tracer) {
            local_optimization(8, {y0,x0}, trace_params, trace_data, active_loss_for_gen(generation), true);
        }
    }
    else
    {
        if (params.value("resume_opt", std::string("skip")) == "global") {
            std::cout << "global opt" << std::endl;
            local_optimization(100, {y0,x0}, trace_params, trace_data, active_loss_for_gen(generation), false, true);
        }
        else if (params.value("resume_opt", std::string("skip")) == "local") {
            int opt_step = params.value("resume_local_opt_step", 16);
            if (opt_step <= 0) {
                std::cerr << "WARNING: resume_local_opt_step must be > 0; defaulting to 16" << std::endl;
                opt_step = 16;
            }

            int default_radius = opt_step * 2;
            int opt_radius = params.value("resume_local_opt_radius", default_radius);
            if (opt_radius <= 0) {
                std::cerr << "WARNING: resume_local_opt_radius must be > 0; defaulting to " << default_radius << std::endl;
                opt_radius = default_radius;
            }

            LocalOptimizationConfig resume_local_config;
            resume_local_config.max_iterations = params.value("resume_local_max_iters", 1000);
            if (resume_local_config.max_iterations <= 0) {
                std::cerr << "WARNING: resume_local_max_iters must be > 0; defaulting to 1000" << std::endl;
                resume_local_config.max_iterations = 1000;
            }
            resume_local_config.use_dense_qr = params.value("resume_local_dense_qr", false);

            std::cout << "local opt (step=" << opt_step
                      << ", radius=" << opt_radius
                      << ", max_iters=" << resume_local_config.max_iterations
                      << ", dense_qr=" << std::boolalpha << resume_local_config.use_dense_qr
                      << std::noboolalpha << ")" << std::endl;
            std::vector<cv::Vec2i> opt_local;
            for (int j = used_area.y; j < used_area.br().y; ++j) {
                for (int i = used_area.x; i < used_area.br().x; ++i) {
                    if ((trace_params.state(j, i) & STATE_LOC_VALID) && (i % opt_step == 0 && j % opt_step == 0)) {
                        opt_local.push_back({j, i});
                    }
                }
            }

            std::atomic<int> done = 0;
            LocalOptTimingAccumulator timing_accum;
            if (!opt_local.empty()) {
                OmpThreadPointCol opt_local_threadcol(LocalSolveConflicts(opt_radius), opt_local);
                int total = opt_local.size();
                auto start_time = std::chrono::high_resolution_clock::now();

                #pragma omp parallel
                while (true)
                {
                    cv::Vec2i p = opt_local_threadcol.next();
                    if (p[0] == -1)
                        break;

                    local_optimization(opt_radius, p, trace_params, trace_data, active_loss_for_gen(generation), true, false, &resume_local_config, &timing_accum);
                    done++;
#pragma omp critical
                    {
                        auto now = std::chrono::high_resolution_clock::now();
                        double elapsed_seconds = std::chrono::duration<double>(now - start_time).count();
                        double eta_seconds = (elapsed_seconds / done.load()) * (total - done.load());

                        printf("  optimizing... %d/%d (%.2f%%) | elapsed: %.1fs | eta: %.1fs\r",
                               done.load(), total, (100.0 * done.load() / total), elapsed_seconds, eta_seconds);
                        fflush(stdout);
                    }
                }
                printf("\n");
                auto end_time = std::chrono::high_resolution_clock::now();
                double wall_time = std::chrono::duration<double>(end_time - start_time).count();
                timing_accum.print(wall_time);
            }
        }
        else if (params.value("inpaint", false)) {
            cv::Mat mask = resume_surf->channel("mask", SURF_CHANNEL_NORESIZE);
            cv::Mat_<uchar> hole_mask(trace_params.state.size(), (uchar)0);

            cv::Mat active_area_mask(trace_params.state.size(), (uchar)0);
            for (int y = 0; y < trace_params.state.rows; ++y) {
                for (int x = 0; x < trace_params.state.cols; ++x) {
                    if (trace_params.state(y, x) & STATE_LOC_VALID) {
                        active_area_mask.at<uchar>(y, x) = 255;
                    }
                }
            }

            if (!mask.empty()) {
                cv::Mat padded_mask = cv::Mat::zeros(trace_params.state.size(), CV_8U);
                mask.copyTo(padded_mask(used_area));
                cv::bitwise_and(active_area_mask, padded_mask, hole_mask);
            } else {
                active_area_mask.copyTo(hole_mask);
            }

            std::vector<std::vector<cv::Point>> contours;
            std::vector<cv::Vec4i> hierarchy;
            cv::findContours(hole_mask, contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);

            std::cout << "performing inpaint on " << contours.size() << " potential holes" << std::endl;

            int inpaint_count = 0;
            int inpaint_skip = 0;

            // cv::Mat_<cv::Vec3b> vis(hole_mask.size());

    #pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < contours.size(); i++) {
                if (normal_grid_read_failures()) continue;  // not saved anyway (see tracer())
                if (hierarchy[i][3] != -1) { // It's a hole
                    cv::Rect roi = cv::boundingRect(contours[i]);

                    int margin = 4;
                    roi.x = std::max(0, roi.x - margin);
                    roi.y = std::max(0, roi.y - margin);
                    roi.width = std::min(hole_mask.cols - roi.x, roi.width + 2 * margin);
                    roi.height = std::min(hole_mask.rows - roi.y, roi.height + 2 * margin);

                    bool insufficient_border =
                        roi.width <= 4 || roi.height <= 4 ||
                        roi.x <= 1 || roi.y <= 1 ||
                        (roi.x + roi.width) > hole_mask.cols - 2 ||
                        (roi.y + roi.height) > hole_mask.rows - 2;
                    if (insufficient_border) {
    #pragma omp atomic
                        inpaint_skip++;
    #pragma omp critical
                        {
                            std::cout << "skip inpaint: insufficient margin around roi " << roi << std::endl;
                        }
                        continue;
                    }

                    // std::cout << hole_mask.size() << trace_params.state.size() << resume_pad_x << "x" << resume_pad_y << std::endl;

                    // cv::Point testp(2492+resume_pad_x, 508+resume_pad_y);
                    // cv::Point testp(2500+resume_pad_x, 566+resume_pad_y);
                    // cv::Point testp(2340+resume_pad_x, 577+resume_pad_y);

                    // cv::rectangle(vis, roi, cv::Scalar(255,255,255));

                    // if (!roi.contains(testp)) {
                    //     // std::cout << "skip " << roi << std::endl;
                    //     continue;
                    // }

                    cv::Mat_<uchar> inpaint_mask(roi.size(), (uchar)1);

                    std::vector<cv::Point> hole_contour_roi;
                    for(const auto& p : contours[i]) {
                        hole_contour_roi.push_back({p.x - roi.x, p.y - roi.y});
                    }
                    std::vector<std::vector<cv::Point>> contours_to_fill = {hole_contour_roi};
                    cv::fillPoly(inpaint_mask, contours_to_fill, cv::Scalar(0));

                    // std::cout << "Inpainting hole at " << roi << " - " << inpaint_count << "+" << inpaint_skip << "/" << contours.size() << std::endl;
                    bool did_inpaint = false;
                    try {
                        did_inpaint = inpaint(roi, inpaint_mask, trace_params, trace_data, loss_settings);
                    } catch (const cv::Exception& ex) {
    #pragma omp atomic
                        inpaint_skip++;
    #pragma omp critical
                        {
                            std::cout << "skip inpaint: OpenCV exception for roi " << roi << " => " << ex.what() << std::endl;
                        }
                        continue;
                    } catch (const std::exception& ex) {
    #pragma omp atomic
                        inpaint_skip++;
    #pragma omp critical
                        {
                            std::cout << "skip inpaint: exception for roi " << roi << " => " << ex.what() << std::endl;
                        }
                        continue;
                    } catch (...) {
    #pragma omp atomic
                        inpaint_skip++;
    #pragma omp critical
                        {
                            std::cout << "skip inpaint: unknown exception for roi " << roi << std::endl;
                        }
                        continue;
                    }

                    if (!did_inpaint) {
    #pragma omp atomic
                        inpaint_skip++;
    #pragma omp critical
                        {
                            std::cout << "skip inpaint: mask border check failed for roi " << roi << std::endl;
                        }
                        continue;
                    }

    #pragma omp critical
                    {
                        if (!guided && snapshot_interval > 0 && !tgt_path.empty() && inpaint_count % snapshot_interval == 0 && snapshot_allowed()) {
                            QuadSurface* surf = create_surface_from_state();
                            surf->save(tgt_path, true);
                            delete surf;
                            std::cout << "saved snapshot in " << tgt_path << " (" << inpaint_count << "+" << inpaint_skip << "/" << contours.size() << ")" << std::endl;
                        }
                    }

    #pragma omp atomic
                    inpaint_count++;
                }
                else
    #pragma omp atomic
                    inpaint_skip++;
            }
            checkDirectionReads();
            // A guided inpaint snapshot waits for the worker wave and its read
            // checks to complete.
            if (guided && snapshot_interval > 0 && !tgt_path.empty() && inpaint_count > 0 && snapshot_allowed()) {
                std::unique_ptr<QuadSurface> surf(create_surface_from_state());
                surf->save(tgt_path, true);
                std::cout << "saved snapshot in " << tgt_path << " (" << inpaint_count << "+" << inpaint_skip << "/" << contours.size() << ")" << std::endl;
            }
        }
    }

    // Prepare a new set of Ceres options used later during local solves
    checkDirectionReads();
    log_seed_anchor("after-initial-optimization");
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    options.minimizer_progress_to_stdout = false;
    options.max_num_iterations = 200;
    options.function_tolerance = 1e-3;

    auto neighs = parse_growth_directions(params);

    int local_opt_r = 3;

    // add_losses() needs two cells of neighbours on every side of a point. A candidate closer
    // than that to the work-grid edge used to throw "point too close to problem border!" inside
    // the parallel candidate loop, which std::terminate()s the run before anything is saved.
    // Growth now stops at this inner rectangle and the surface is saved as usual.
    const cv::Rect growth_bounds(2, 2, w - 4, h - 4);
    bool reported_grid_edge = false;

    std::cout << "lets start fringe: " << fringe.size() << std::endl;

    while (!fringe.empty()) {
        bool global_opt = generation <= 10 && !resume_surf;

        ALifeTime timer_gen;
        timer_gen.del_msg = "time per generation ";

        int phys_fail_count_gen = 0;
        generation++;
        if (stop_gen && generation >= stop_gen) {
            if (relative_growth) --generation;
            stop_reason = "generations";
            break;
        }
        if (const uint64_t failures = normal_grid_read_failures()) {
            std::cerr << "normal grid reads failed " << failures << " time(s): stopping at generation " << generation
                      << "; the patch will not be saved" << std::endl;
            stop_reason = "read_failures";
            break;
        }
        if (control && control->stopping()) {
            std::cout << "stopping before generation " << generation << ": stop requested" << std::endl;
            if (relative_growth) --generation;
            stop_reason = "stopped";
            break;
        }
        if (time_limit_s > 0.0) {
            // Generations get slower as the patch grows, so the slowest of the last four is a cheap estimate
            // of the next one: stop before a generation that would not end within the budget.
            const double used_s = f_timer.seconds();
            const double next_s = *std::max_element(recent_gen_seconds.begin(), recent_gen_seconds.end());
            if (used_s + next_s >= time_limit_s) {
                std::cout << "stopping before generation " << generation << ": " << used_s << " s used, the next "
                          << "generation would take about " << next_s << " s, time_limit_s " << time_limit_s
                          << std::endl;
                if (relative_growth) --generation;
                stop_reason = "time_limit";
                break;
            }
        }

        auto is_loc_valid = [&](const cv::Vec2i& p) {
            return bounds.contains(cv::Point(p[1], p[0])) &&
                   (trace_params.state(p) & STATE_LOC_VALID) != 0;
        };

        auto is_inside_used_area = [&](const cv::Vec2i& p) {
            return used_area.contains(cv::Point(p[1], p[0]));
        };

        auto append_candidate = [&](const cv::Vec2i& p) {
            if (!growth_bounds.contains(cv::Point(p[1], p[0]))) {
                if (!reported_grid_edge && bounds.contains(cv::Point(p[1], p[0]))) {
                    reported_grid_edge = true;
                    std::cout << "growth reached the edge of the " << w << "x" << h
                              << " work grid and stops there; the grid is sized from 'generations'"
                              << " (and grow_extra_* / grow_max_extra_* when resuming)" << std::endl;
                }
                return;
            }
            // Enforce resume limits for both hole-filling and rectangular-frontier growth.
            if ((resume_surf && !resume_growth_limit.contains(cv::Point(p[1], p[0]))) ||
                (trace_params.state(p) & STATE_PROCESSING) != 0 ||
                (trace_params.state(p) & STATE_LOC_VALID) != 0) {
                return;
            }
            if (!trace_data.allowed_growth_mask.empty() &&
                (!point_in_bounds(trace_data.allowed_growth_mask, p) ||
                 trace_data.allowed_growth_mask(p) == 0)) {
                return;
            }
            const cv::Vec2i input_cell(p[0] - resume_pad_y, p[1] - resume_pad_x);
            if (point_in_bounds(working_exclusions, input_cell) && working_exclusions(input_cell)) {
                return;
            }

            trace_params.state(p) |= STATE_PROCESSING;
            cands.push_back(p);
        };

        bool used_area_fully_valid = true;
        for (int j = used_area.y; j < used_area.br().y && used_area_fully_valid; ++j) {
            for (int i = used_area.x; i < used_area.br().x; ++i) {
                if ((trace_params.state(j, i) & STATE_LOC_VALID) == 0) {
                    used_area_fully_valid = false;
                    break;
                }
            }
        }

        if (!used_area_fully_valid) {
            // Offer interior candidates first, then outward neighbours on resume. Collect
            // both in one traversal while preserving the interior-before-outward order.
            std::vector<cv::Vec2i> outward_candidates;
            for (int j = used_area.y; j < used_area.br().y; ++j) {
                for (int i = used_area.x; i < used_area.br().x; ++i) {
                    const cv::Vec2i p{j, i};
                    if (!is_loc_valid(p)) {
                        continue;
                    }

                    for (const auto& n : neighs) {
                        const cv::Vec2i candidate = p + n;
                        if (is_inside_used_area(candidate)) {
                            append_candidate(candidate);
                        } else if (resume_surf || loss_settings.merger_lock.enable) {
                            outward_candidates.push_back(candidate);
                        }
                    }
                }
            }
            for (const auto& candidate : outward_candidates) {
                append_candidate(candidate);
            }
        } else {
            // For a rectangular patch, keep the existing fast frontier behavior.
            for (const auto& p : fringe) {
                for (const auto& n : neighs) {
                    append_candidate(p + n);
                }
            }
        }

        if (resume_surf && cands.empty()) {
            break;
        }

        std::cout << "gen " << generation << " processing " << cands.size() << " fringe cands (total done " << succ << " fringe: " << fringe.size() << ")" << std::endl;
        fringe.resize(0);

        std::cout << "cands " << cands.size() << std::endl;

        int succ_gen = 0;
        std::vector<cv::Vec2i> succ_gen_ps;
        LossSettings& gen_loss = active_loss_for_gen(generation);

        if (neural_tracer && generation > pre_neural_gens) {
            std::unordered_set<cv::Vec2i> cands_processed;  // subset of cands we've already passed to the neural tracer in this gen
            while (true) {

                float const min_pair_distance = 4.f;  // points closer than this in uv-space aren't processed together

                std::vector<cv::Vec2i> batch_cands;
                batch_cands.reserve(neural_batch_size);
                for (auto const& p : cands) {
                    if (trace_params.state(p) & (STATE_LOC_VALID | STATE_COORD_VALID))
                        continue;
                    if (cands_processed.contains(p))
                        continue;
                    if (min_dist(p, batch_cands) < min_pair_distance)
                        continue;
                    // TODO: also skip if its neighbors are outside the z-range (c.f. ceres case checking avg)
                    batch_cands.push_back(p);
                    cands_processed.insert(p);
                    if (batch_cands.size() == neural_batch_size)
                        break;
                }

                if (control && control->stopping())
                    break;
                auto const points_placed = call_neural_tracer_for_points(batch_cands, trace_params, neural_tracer.get());

                for (cv::Vec2i const &p : points_placed) {
                    generations(p) = generation;
                    if (!used_area.contains(cv::Point(p[1],p[0]))) {
                        used_area = used_area | cv::Rect(p[1],p[0],1,1);
                    }
                    fringe.push_back(p);
                    succ_gen_ps.push_back(p);
                }
                succ += points_placed.size();
                succ_gen += points_placed.size();

                if (cands_processed.size() == cands.size())
                    break;

            }  // end loop over batches

        } else {

            // Build a structure that allows parallel iteration over cands, while avoiding any two threads simultaneously
            // considering two points that are too close to each other...
            // Two solves run together only when neither reads a vertex the other moves (a loss reads up to two cells away).
            const LocalSolveConflicts solve_conflicts(local_opt_r);
            OmpThreadPointCol cands_threadcol([&solve_conflicts](const cv::Vec2i &a, const cv::Vec2i &b) { return solve_conflicts(a, b); }, cands);
            std::exception_ptr ct_read_error;
            std::atomic<bool> ct_read_failed{false};

            // ...then start iterating over candidates in parallel using the above to yield points
            #pragma omp parallel
            {
                //             int idx = rand() % cands.size();
                while (true) {
                    int r = 1;
                    double phys_fail_th = 0.1;
                    if (ct_read_failed.load(std::memory_order_relaxed))
                        break;
                    if (control && control->stopping())
                        break;
                    cv::Vec2i p = cands_threadcol.next();
                    if (p[0] == -1)
                        break;

                    if (trace_params.state(p) & (STATE_LOC_VALID | STATE_COORD_VALID))
                        continue;

                    // p is now a 2D point we consider adding to the patch; find the best 3D point to map it to

                    // Iterate all adjacent points that are in the patch, and find their 3D locations
                    int ref_count = 0;
                    cv::Vec3d avg = {0,0,0};
                    std::vector<cv::Vec2i> srcs;
                    for(int oy=std::max(p[0]-r,0);oy<=std::min(p[0]+r,trace_params.dpoints.rows-1);oy++)
                        for(int ox=std::max(p[1]-r,0);ox<=std::min(p[1]+r,trace_params.dpoints.cols-1);ox++)
                            if (trace_params.state(oy,ox) & STATE_LOC_VALID) {
                                ref_count++;
                                avg += trace_params.dpoints(oy,ox);
                                srcs.push_back({oy,ox});
                            }

                    // Of those adjacent points, find the one that itself has most adjacent in-patch points
                    cv::Vec2i best_l = srcs[0];
                    int best_ref_l = -1;
                    int rec_ref_sum = 0;
                    for(cv::Vec2i l : srcs) {
                        int ref_l = 0;
                        for(int oy=std::max(l[0]-r,0);oy<=std::min(l[0]+r,trace_params.dpoints.rows-1);oy++)
                            for(int ox=std::max(l[1]-r,0);ox<=std::min(l[1]+r,trace_params.dpoints.cols-1);ox++)
                                if (trace_params.state(oy,ox) & STATE_LOC_VALID)
                                    ref_l++;

                        rec_ref_sum += ref_l;

                        if (ref_l > best_ref_l) {
                            best_l = l;
                            best_ref_l = ref_l;
                        }
                    }

                    avg /= ref_count;

                    //"fast" skip based on avg xyz value out of limits
                    if (avg[2] < loss_settings.z_min || avg[2] > loss_settings.z_max ||
                        avg[1] < loss_settings.y_min || avg[1] > loss_settings.y_max ||
                        avg[0] < loss_settings.x_min || avg[0] > loss_settings.x_max)
                        continue;



                    const bool use_ml = gen_loss.merger_lock.enable;
                    // Snapshot local patch around p so a rejected candidate leaves neighbors untouched
                    const int snap_r = use_ml ? std::max(local_opt_r, 2) : 0;
                    const int snap_y0 = std::max(0, p[0] - snap_r);
                    const int snap_y1 = std::min(trace_params.dpoints.rows - 1, p[0] + snap_r);
                    const int snap_x0 = std::max(0, p[1] - snap_r);
                    const int snap_x1 = std::min(trace_params.dpoints.cols - 1, p[1] + snap_r);
                    cv::Rect snap_rect(snap_x0, snap_y0, snap_x1 - snap_x0 + 1, snap_y1 - snap_y0 + 1);
                    cv::Mat_<cv::Vec3d> saved_dpoints;
                    cv::Mat_<uint8_t> saved_state;
                    if (use_ml) {
                        saved_dpoints.create(snap_rect.height, snap_rect.width);
                        saved_state.create(snap_rect.height, snap_rect.width);
                        for (int sy = snap_y0; sy <= snap_y1; ++sy) {
                            const int dy = sy - p[0];
                            for (int sx = snap_x0; sx <= snap_x1; ++sx) {
                                const int dx = sx - p[1];
                                if (dy * dy + dx * dx <= snap_r * snap_r) {
                                    saved_dpoints(sy - snap_y0, sx - snap_x0) = trace_params.dpoints(sy, sx);
                                    saved_state(sy - snap_y0, sx - snap_x0) = trace_params.state(sy, sx);
                                }
                            }
                        }
                    }

                    bool has_extrap = false;
                    cv::Vec3d p_extrap(0.0, 0.0, 0.0);
                    cv::Vec3d n_ref(0.0, 0.0, 0.0);
                    if (use_ml) {
                        static const cv::Vec2i extrap_dirs[8] = {
                            {1,0}, {-1,0}, {0,1}, {0,-1}, {1,1}, {1,-1}, {-1,1}, {-1,-1}
                        };
                        int n_ext = 0;
                        for (const auto& d : extrap_dirs) {
                            cv::Vec2i q1 = p - d;
                            cv::Vec2i q2 = p - 2 * d;
                            if (point_in_bounds(trace_params.state, q1) && point_in_bounds(trace_params.state, q2) &&
                                (trace_params.state(q1) & STATE_LOC_VALID) && (trace_params.state(q2) & STATE_LOC_VALID)) {
                                p_extrap += (2.0 * trace_params.dpoints(q1) - trace_params.dpoints(q2));
                                ++n_ext;
                            }
                        }
                        if (n_ext > 0) {
                            p_extrap *= (1.0 / static_cast<double>(n_ext));
                            has_extrap = true;
                            ml_extrap_inits.fetch_add(1, std::memory_order_relaxed);
                        }
                        // Gather consistent local reference normal from adjacent valid vertices
                        cv::Vec3d n_acc(0.0, 0.0, 0.0);
                        for (const auto& q : srcs) {
                            cv::Vec3d nq = surface_normals(q);
                            if (cv::norm(nq) < 0.5) {
                                nq = compute_surface_normal_at(q, trace_params.dpoints, trace_params.state, &surface_normals);
                            }
                            if (cv::norm(nq) > 0.5) {
                                if (cv::norm(n_acc) > 1e-6 && nq.dot(n_acc) < 0.0) nq = -nq;
                                n_acc += nq;
                            }
                        }
                        double nlen = cv::norm(n_acc);
                        if (nlen > 0.5) n_ref = n_acc / nlen;
                    }

                    cv::Vec3d init = has_extrap
                        ? (p_extrap + random_perturbation(0.02))
                        : (trace_params.dpoints(best_l) + random_perturbation());
                    trace_params.dpoints(p) = init;

                    ceres::Problem problem;
                    DirectionLosses directions(problem);
                    trace_params.state(p) = STATE_LOC_VALID | STATE_COORD_VALID;

                    int flags = LOSS_DIST | LOSS_STRAIGHT;

                    add_losses(problem, p, trace_params, trace_data, gen_loss, flags);
                    add_direction_losses(directions, p, trace_params, trace_data, gen_loss);
                    if (use_ml && has_extrap && cv::norm(n_ref) > 0.5 && gen_loss.merger_lock.extrap_weight > 0.0) {
                        problem.AddResidualBlock(
                            NormalOffsetPriorLoss::Create(p_extrap, n_ref,
                                                          gen_loss.merger_lock.extrap_deadzone_vx,
                                                          gen_loss.merger_lock.extrap_weight),
                            nullptr, &trace_params.dpoints(p)[0]);
                    }

                    const auto fixParameters = [&] {
                        std::vector<double*> parameter_blocks;
                        problem.GetParameterBlocks(&parameter_blocks);
                        double* candidate = trace_params.dpoints(p).val;
                        for (auto* block : parameter_blocks)
                            if (block != candidate)
                                problem.SetParameterBlockConstant(block);
                    };
                    fixParameters();

                    ceres::Solver::Summary summary;
                    directions.solve(options, trace_data.seed_anchor, fixParameters, summary);

                    local_optimization(1, p, trace_params, trace_data, gen_loss, true, false);
                    if (local_opt_r > 1)
                        local_optimization(local_opt_r, p, trace_params, trace_data, gen_loss, true, false);

                    if (use_ml) {
                        bool reject = false;
                        bool reject_ct = false;
                        const cv::Vec3d p_final = trace_params.dpoints(p);
                        // Gate 1: curvature-safe normal-axis sheet-jump check
                        // When 2-step extrapolation is available, (p_final - p_extrap).n_ref accounts for local slope.
                        // Fall back to pre-solve neighbor positions (scaled 1.35x for diagonal steps) only when !has_extrap.
                        if (cv::norm(n_ref) > 0.5) {
                            if (has_extrap) {
                                double nj_ext = std::abs((p_final - p_extrap).dot(n_ref));
                                if (nj_ext > gen_loss.merger_lock.max_normal_jump_vx) {
                                    reject = true;
                                }
                            } else {
                                double min_ratio = std::numeric_limits<double>::max();
                                for (const auto& q : srcs) {
                                    cv::Vec3d q_pre = saved_dpoints(q[0] - snap_y0, q[1] - snap_x0);
                                    double step_scale = (std::abs(p[0] - q[0]) + std::abs(p[1] - q[1]) >= 2) ? 1.35 : 1.0;
                                    double nj = std::abs((p_final - q_pre).dot(n_ref));
                                    min_ratio = std::min(min_ratio, nj / (gen_loss.merger_lock.max_normal_jump_vx * step_scale));
                                }
                                if (min_ratio > 1.0) {
                                    reject = true;
                                }
                            }
                        }
                        // Gate 2: CT inter-lamina dark-gap barrier (skip when smooth extrapolation agrees within 1.0 vx)
                        const bool nj_within_smooth = (cv::norm(n_ref) > 0.5 && has_extrap &&
                                                       std::abs((p_final - p_extrap).dot(n_ref)) <= 1.0);
                        if (!reject && !nj_within_smooth && gen_loss.merger_lock.ct_gap_enable && trace_data.raw_volume) {
                            const cv::Vec3d p0 = saved_dpoints(best_l[0] - snap_y0, best_l[1] - snap_x0);
                            constexpr int kSamples = 17;
                            double zyx[kSamples * 3];
                            float vals[kSamples];
                            for (int si = 0; si < kSamples; ++si) {
                                double t = static_cast<double>(si) / static_cast<double>(kSamples - 1);
                                cv::Vec3d pt = p0 + t * (p_final - p0);
                                zyx[si * 3 + 0] = pt[2];
                                zyx[si * 3 + 1] = pt[1];
                                zyx[si * 3 + 2] = pt[0];
                            }
                            // An exception must not escape the OpenMP region; it is rethrown after it.
                            try {
                                vc::cuda::sampleLinear(*trace_data.raw_volume, kVolumeType,
                                                       vc::cuda::toolReaderOf(*trace_data.raw_volume),
                                                       zyx, kSamples, vals);
                            } catch (...) {
                                #pragma omp critical
                                {
                                    if (!ct_read_error)
                                        ct_read_error = std::current_exception();
                                }
                                ct_read_failed = true;
                                break;
                            }
                            double i_end = std::min(static_cast<double>(vals[0]), static_cast<double>(vals[kSamples - 1]));
                            double i_mid_min = std::numeric_limits<double>::max();
                            for (int si = 2; si <= kSamples - 3; ++si) {
                                i_mid_min = std::min(i_mid_min, static_cast<double>(vals[si]));
                            }
                            if (i_end >= gen_loss.merger_lock.ct_sheet_min &&
                                (i_end - i_mid_min) >= gen_loss.merger_lock.ct_gap_drop) {
                                reject = true;
                                reject_ct = true;
                            }
                        }
                        if (reject) {
                            for (int sy = snap_y0; sy <= snap_y1; ++sy) {
                                const int dy = sy - p[0];
                                for (int sx = snap_x0; sx <= snap_x1; ++sx) {
                                    const int dx = sx - p[1];
                                    if (dy * dy + dx * dx <= snap_r * snap_r) {
                                        trace_params.dpoints(sy, sx) = saved_dpoints(sy - snap_y0, sx - snap_x0);
                                        trace_params.state(sy, sx) = saved_state(sy - snap_y0, sx - snap_x0);
                                    }
                                }
                            }
                            trace_params.state(p) = 0;
                            trace_params.dpoints(p) = cv::Vec3d(-1.0, -1.0, -1.0);
                            if (reject_ct) ml_rejected_ct_gap.fetch_add(1, std::memory_order_relaxed);
                            else ml_rejected_normal_jump.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                    }

                    generations(p) = generation;

                    #pragma omp critical
                    {
                        succ++;
                        succ_gen++;
                        if (!used_area.contains(cv::Point(p[1],p[0]))) {
                            used_area = used_area | cv::Rect(p[1],p[0],1,1);
                        }

                        fringe.push_back(p);
                        succ_gen_ps.push_back(p);
                    }
                }  // end parallel iteration over cands
            }
            if (ct_read_error)
                std::rethrow_exception(ct_read_error);
        }

        checkDirectionReads();
        // Update surface normals for all newly added points and their neighbors
        // This must be done after parallel section completes
        for (const auto& p : succ_gen_ps) {
            update_surface_normal(p, trace_params.dpoints, trace_params.state, surface_normals);
            // Also update neighbors since their geometry may have changed
            static const cv::Vec2i neighbor_offsets[] = {{-1,0}, {1,0}, {0,-1}, {0,1}};
            for (const auto& off : neighbor_offsets) {
                cv::Vec2i neighbor = p + off;
                if (neighbor[0] >= 0 && neighbor[0] < trace_params.dpoints.rows &&
                    neighbor[1] >= 0 && neighbor[1] < trace_params.dpoints.cols &&
                    (trace_params.state(neighbor) & STATE_LOC_VALID)) {
                    update_surface_normal(neighbor, trace_params.dpoints, trace_params.state, surface_normals);
                }
            }
        }

        if (neural_tracer && generation > pre_neural_gens) {
            // Skip optimizations
        } else if (!global_opt) {
            // For late generations, instead of re-solving the global problem, solve many local-ish problems, around each
            // of the newly added points
            std::vector<cv::Vec2i> opt_local;
            for(auto p : succ_gen_ps)
                if (p[0] % 4 == 0 && p[1] % 4 == 0)
                    opt_local.push_back(p);

            int done = 0;

            if (!opt_local.empty()) {
                OmpThreadPointCol opt_local_threadcol(LocalSolveConflicts(8), opt_local);

#pragma omp parallel
                while (!(control && control->stopping()))
                {
                    cv::Vec2i p = opt_local_threadcol.next();
                    if (p[0] == -1)
                        break;

                    local_optimization(8, p, trace_params, trace_data, gen_loss, true, false);

#pragma omp atomic
                    done++;
                }
            }
        }
        else {
            //we do the global opt only every 8 gens, as every add does a small local solve anyweays
            if (generation % 8 == 0) {
                local_optimization(stop_gen+10, {y0,x0}, trace_params, trace_data, gen_loss, false, true);
            }
        }

        checkDirectionReads();
        log_seed_anchor("after-generation");
        cands.resize(0);

        // --- Speed Reporting ---
        double elapsed_seconds = f_timer.seconds();
        double seconds_this_gen = elapsed_seconds - last_elapsed_seconds;
        int succ_this_gen = succ - last_succ;

        double const vx_per_quad = (double)step * step;
        double const voxelsize_mm = (double)voxelsize / 1000.0;
        double const voxelsize_m = (double)voxelsize / 1000000.0;
        double const mm2_per_quad = vx_per_quad * voxelsize_mm * voxelsize_mm;
        double const m2_per_quad = vx_per_quad * voxelsize_m * voxelsize_m;

        double const total_area_mm2 = succ * mm2_per_quad;
        double const total_area_m2 = succ * m2_per_quad;

        double const total_area_mm2_run = (succ-succ_start) * mm2_per_quad;
        double const total_area_m2_run = (succ-succ_start) * m2_per_quad;

        double avg_speed_mm2_s = (elapsed_seconds > 0) ? (total_area_mm2_run / elapsed_seconds) : 0.0;
        double current_speed_mm2_s = (seconds_this_gen > 0) ? (succ_this_gen * mm2_per_quad / seconds_this_gen) : 0.0;
        double avg_speed_m2_day = (elapsed_seconds > 0) ? (total_area_m2_run / (elapsed_seconds / (24.0 * 3600.0))) : 0.0;

        printf("-> done %d | fringe %ld | area %.2f mm^2 (%.6f m^2) | avg speed %.2f mm^2/s (%.6f m^2/day) | current speed %.2f mm^2/s\n",
               succ, (long)fringe.size(), total_area_mm2, total_area_m2, avg_speed_mm2_s, avg_speed_m2_day, current_speed_mm2_s);

        last_elapsed_seconds = elapsed_seconds;
        last_succ = succ;
        recent_gen_seconds[generation % recent_gen_seconds.size()] = seconds_this_gen;
        if (control && !control->stopping()) ++control->generations_done;

        timer_gen.unit = succ_gen * vx_per_quad;
        timer_gen.unit_string = "vx^2";

        if (!tgt_path.empty() && snapshot_interval > 0 && generation % snapshot_interval == 0 && snapshot_allowed()) {
            QuadSurface* surf = create_surface_from_state();
            surf->save(tgt_path, true);
            delete surf;
            std::cout << "saved snapshot in " << tgt_path << std::endl;
        }

    }  // end while fringe is non-empty
    // A stop during the last step, or before its first new point, leaves the loop another way.
    // A read failure outranks it: tracer() then throws and there is no surface to keep.
    if (control && control->finish() && stop_reason != "read_failures")
        stop_reason = "stopped";
    if (stop_reason == "running")
        stop_reason = "fringe_empty";

    checkDirectionReads();
    QuadSurface* surf = create_surface_from_state();
    timer.reset();

    const double area_est_vx2 = ([&] { const auto& points = *std::as_const(*surf).rawPointsPtr(); return vc::geometry::surfaceGridArea(points.rows, points.cols,
            [&](int64_t r, int64_t c) -> const cv::Vec3f& { return points(int(r), int(c)); },
            [&](int64_t r, int64_t c) { return vc::geometry::validSurfacePoint(points(int(r), int(c))); }); }());
    const auto area_est_cm2 = vc::surface::areaCm2FromVox2(
        area_est_vx2, static_cast<double>(voxelsize));
    if (area_est_cm2) {
        printf("generated surface %f vx^2 (%f cm^2)\n", area_est_vx2, *area_est_cm2);
    } else {
        printf("generated surface %f vx^2 (cm^2 unknown: volume has no voxel size)\n",
               area_est_vx2);
    }

    if (loss_settings.merger_lock.enable) {
        std::cout << "Merger-Safe Sheet Lock stats: extrap_inits=" << ml_extrap_inits.load()
                  << " rejected_normal_jump=" << ml_rejected_normal_jump.load()
                  << " rejected_ct_gap=" << ml_rejected_ct_gap.load() << std::endl;
    }

    return surf;
}

QuadSurface *tracer(vcr::Array& volume, float scale, cv::Vec3f origin, const nlohmann::json &params, float voxelsize, QuadSurface* resume_surf, const std::filesystem::path& tgt_path, const nlohmann::json& meta_params, const PointCollections &corrections, const cv::Mat* allowed_growth_mask, TracerControl* control)
{
    return tracer(volume, scale, origin, params, voxelsize, resume_surf, tgt_path, meta_params,
                  corrections, allowed_growth_mask, vcr::zarr::LevelPlacement{}, control);
}

QuadSurface *tracer(vcr::Array& volume, float scale, cv::Vec3f origin, const nlohmann::json &params,
                    float voxelsize, QuadSurface* resume_surf, const std::filesystem::path& tgt_path,
                    const nlohmann::json& meta_params, const PointCollections& corrections,
                    const cv::Mat* allowed_growth_mask, const vcr::zarr::LevelPlacement& ctPlacement,
                    TracerControl* control)
{
    uint64_t normal_read_failures = 0;
    QuadSurface* surf = tracer_body(volume, scale, origin, params, voxelsize, resume_surf, tgt_path, meta_params,
                                    corrections, allowed_growth_mask, normal_read_failures, ctPlacement, control);
    // A slice read a part at a time that could not be read (nor read whole)
    // answered with no paths: its normals are missing, not absent. Callers
    // save what tracer returns, so such a patch is not returned at all.
    if (normal_read_failures) {
        delete surf;
        throw std::runtime_error("normal grid reads failed " + std::to_string(normal_read_failures) +
                                 " time(s) (see the messages above); the patch would be missing normal "
                                 "constraints, so it is not saved");
    }
    return surf;
}
