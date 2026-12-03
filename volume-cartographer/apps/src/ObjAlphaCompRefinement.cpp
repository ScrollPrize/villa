#include <nlohmann/json.hpp>
#include "vc_objrefine_offset_report.hpp"
#include "vc_objrefine_report_publish.hpp"


#include <vc_reader/grid.hpp>
#include <vc_reader/display.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_reader/array.hpp>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "vc/core/util/CudaSampling.hpp"
#include "vc/core/util/Geometry.hpp"
#include "vc/core/util/PlaneSurface.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/StoreToolOptions.hpp"
#include "vc/core/util/StreamOperators.hpp"
#include "vc/core/util/Surface.hpp"
#include <vc_reader/image_write.hpp>

#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <vector>
#include <iostream>
#include <cmath>
#include <type_traits>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <limits>

enum class SurfaceInputType {
    Obj,
    Tifxyz
};

struct RefinementConfig {
    bool refine = true;
    float start = -2.0f;
    float stop = 30.0f;
    float step = 2.0f;
    float low = 118.0f / 255.0f;
    float high = 165.0f / 255.0f;
    float border_off = 1.0f;
    int   r = 3;
    bool  gen_vertexcolor = false;
    bool  overwrite = true;
    float reader_scale = 0.5f;
    std::string dataset_group = "1";
    std::size_t cache_bytes = static_cast<std::size_t>(10e9);
    // tifxyz only: also save each vertex's offset and opacity as a report
    // (see docs/objrefine.md). It never changes the surface written.
    bool  offset_report = false;
    float offset_threshold = 5.0f;
    float offset_min_opacity = 0.5f;
};

static RefinementConfig parse_config(const nlohmann::json& params)
{
    RefinementConfig cfg;
    if (params.contains("refine")) cfg.refine = params.at("refine").get<bool>();
    if (params.contains("start")) cfg.start = params.at("start").get<float>();
    if (params.contains("stop")) cfg.stop = params.at("stop").get<float>();
    if (params.contains("step")) cfg.step = params.at("step").get<float>();
    if (params.contains("border_off")) cfg.border_off = params.at("border_off").get<float>();
    if (params.contains("r")) cfg.r = params.at("r").get<int>();
    if (params.contains("gen_vertexcolor")) cfg.gen_vertexcolor = params.at("gen_vertexcolor").get<bool>();
    if (params.contains("overwrite")) cfg.overwrite = params.at("overwrite").get<bool>();
    if (params.contains("reader_scale")) cfg.reader_scale = params.at("reader_scale").get<float>();
    if (params.contains("offset_report")) cfg.offset_report = params.at("offset_report").get<bool>();
    if (params.contains("offset_threshold")) cfg.offset_threshold = params.at("offset_threshold").get<float>();
    if (params.contains("offset_min_opacity")) cfg.offset_min_opacity = params.at("offset_min_opacity").get<float>();
    if (params.contains("cache_bytes")) {
        const auto bytes = params.at("cache_bytes").get<uint64_t>();
        cfg.cache_bytes = static_cast<std::size_t>(bytes);
    } else if (params.contains("cache_mb")) {
        const auto mb = params.at("cache_mb").get<double>();
        cfg.cache_bytes = static_cast<std::size_t>(std::max(1.0, mb) * 1024.0 * 1024.0);
    } else if (params.contains("cache_gb")) {
        const auto gb = params.at("cache_gb").get<double>();
        cfg.cache_bytes = static_cast<std::size_t>(std::max(0.001, gb) * 1024.0 * 1024.0 * 1024.0);
    }

    if (params.contains("low")) {
        double v = params.at("low").get<double>();
        if (v > 1.0) v /= 255.0;
        cfg.low = static_cast<float>(std::clamp(v, 0.0, 1.0));
    }
    if (params.contains("high")) {
        double v = params.at("high").get<double>();
        if (v > 1.0) v /= 255.0;
        cfg.high = static_cast<float>(std::clamp(v, 0.0, 1.0));
    }

    if (params.contains("scale_group")) {
        const auto& v = params.at("scale_group");
        cfg.dataset_group = v.is_string() ? v.get<std::string>()
                                          : std::to_string(v.get<int>());
    } else if (params.contains("scale_level")) {
        const auto& v = params.at("scale_level");
        cfg.dataset_group = v.is_string() ? v.get<std::string>()
                                          : std::to_string(v.get<int>());
    }

    return cfg;
}

static SurfaceInputType detect_surface_type(const std::filesystem::path& src)
{
    if (src.extension() == ".obj" && std::filesystem::is_regular_file(src)) {
        return SurfaceInputType::Obj;
    }

    if (std::filesystem::is_directory(src)) {
        const bool hasX = std::filesystem::exists(src / "x.tif");
        const bool hasY = std::filesystem::exists(src / "y.tif");
        const bool hasZ = std::filesystem::exists(src / "z.tif");
        if (hasX && hasY && hasZ) {
            return SurfaceInputType::Tifxyz;
        }
    }

    throw std::runtime_error("unsupported surface input: " + src.string());
}

cv::Vec3f parse_vec3f(std::string line, std::string type = "")
{
    cv::Vec3f v;
    std::istringstream iss(line);
    std::string t;
    if (!(iss >> t >> v[0] >> v[1] >> v[2]) || (type.size() && t != type)) {
        std::cout << t << v << type << line << std::endl;
        throw std::runtime_error("error in parse_vec3f()");
    }
    return v;
}

bool istype(const std::string &line, const std::string &type)
{
    return line.rfind(type+" ", 0) == 0;
}


// The sampled pyramid level of the volume and the placement of its level 0.
struct DSReader {
    vcr::zarr::OpenedArray& level;
    vcr::zarr::LevelPlacement base;
    float scale;
    std::filesystem::path path;  // the volume, for the offset report
};

// Trilinear samples at volume XYZ points (mapped through the levels' placements),
// rounded to 8 bits only for output.
static cv::Mat_<uint8_t> sample(DSReader& reader, const cv::Mat_<cv::Vec3f>& xyz)
{
    const auto map = reader.level.placement.indexMapFrom(reader.base);
    const std::size_t n = xyz.total();
    std::vector<double> zyx(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        const cv::Vec3f& p = xyz(int(i));
        for (std::size_t a = 0; a < 3; ++a)
            zyx[3 * i + a] = map.scale[a] * double(p[2 - int(a)]) + map.offset[a];
    }
    std::vector<float> values(n);
    vc::cuda::sampleLinear(*reader.level.array, reader.level.meta.type, vc::cuda::toolReader(reader.level), zyx.data(), n, values.data());
    cv::Mat_<uint8_t> out(xyz.size());
    vcr::display::toUint8(values.data(), n, out.ptr(), nullptr,
                         {1, vcr::display::Rounding::NearestEven, true});
    return out;
}

// The opacity-weighted offset along `normal` of the volume around `point`: the layers
// of a d x d plane patch (pixel (0, 0) at the point, steps of the plane's basis / scale)
// sampled linearly at start, start + step, ... stop, kept in float, blurred and
// composited front to back at the patch's centre pixel. `opacity`, when given,
// receives the accumulated opacity in [0, 1]; near 0 means no papyrus was found
// between start and stop.
float alphacomp_offset(DSReader &reader, cv::Vec3f point, cv::Vec3f normal, float start, float stop, float step, float low, float high, int r,
                       float* opacity = nullptr)
{
    int d = 2*r+1;
    cv::Size size = {d,d};
    cv::Point2i c = {r,r};

    float s = copysignf(1.0,step);
    std::vector<float> offsets;
    for(double off=start;off*s<=stop*s;off+=step)
        offsets.push_back(float(off));

    const PlaneSurface plane(point, normal);
    const float m = 1.0f / reader.scale;
    const cv::Vec3f dx = plane.basisX() * m, dy = plane.basisY() * m;
    vcr::grid::Request request;
    request.levels = {vcr::zarr::gridLevel(reader.level, reader.base, vc::cuda::toolReader(reader.level))};
    request.offsets = offsets;
    const auto layers = vcr::grid::sample(vcr::grid::Plane{{point[0], point[1], point[2]}, {dx[0], dx[1], dx[2]},
                                                           {dy[0], dy[1], dy[2]}, {normal[0], normal[1], normal[2]}, d, d},
                                          request);

    float transparent = 1;
    cv::Mat_<float> blur(size, 0);
    float integ_z = 0;
    cv::Mat_<float> floatslice(size);
    for (std::size_t k = 0; k < offsets.size(); ++k) {
        for (int i = 0; i < d * d; ++i) {
            const float v = layers.values[k * std::size_t(d * d) + std::size_t(i)];
            floatslice(i) = (std::isnan(v) ? 0.0f : std::clamp(v, 0.0f, 255.0f)) / 255.0f;
        }

        cv::GaussianBlur(floatslice, blur, {d,d}, 0);
        cv::Mat_<float> opaq_slice = blur;

        opaq_slice = (opaq_slice-low)/(high-low);
        opaq_slice = cv::min(opaq_slice,1);
        opaq_slice = cv::max(opaq_slice,0);

        float joint = transparent*opaq_slice(c);
        integ_z += joint * offsets[k];
        transparent = transparent-joint;
    }

    integ_z /= (1-transparent+1e-5);
    if (opacity) {
        *opacity = 1 - transparent;
    }

    return integ_z;
}

static inline bool normal_is_valid(const cv::Vec3f& n)
{
    return std::isfinite(n[0]) && std::isfinite(n[1]) && std::isfinite(n[2]) &&
           !(std::abs(n[0]) < 1e-6f && std::abs(n[1]) < 1e-6f && std::abs(n[2]) < 1e-6f);
}

static void refine_vertices(std::vector<cv::Vec3f>& vertices,
                            const std::vector<cv::Vec3f>& normals,
                            const RefinementConfig& cfg,
                            DSReader& reader)
{
    if (!cfg.refine) {
        return;
    }

#pragma omp parallel for
    for (int j = 0; j < static_cast<int>(vertices.size()); ++j) {
        const auto& normal = normals[j];
        if (!normal_is_valid(normal)) {
            continue;
        }
        const float off = alphacomp_offset(reader,
                                           vertices[j],
                                           normal,
                                           cfg.start,
                                           cfg.stop,
                                           cfg.step,
                                           cfg.low,
                                           cfg.high,
                                           cfg.r);
        vertices[j] += normal * (off + cfg.border_off);
    }
}

int process_obj(const std::string& src,
                const std::string& tgt,
                DSReader& reader,
                const RefinementConfig& cfg)
{
    std::ifstream obj(src);
    std::ofstream out(tgt);
    std::string line;
    std::string last_line;
    int v_count = 0;
    int vn_count = 0;
    std::vector<cv::Vec3f> vs;
    std::vector<cv::Vec3f> vns;

    while (std::getline(obj, line))
    {
        if (istype(line, "v")) {
            if (vs.size() != vns.size())
                throw std::runtime_error("sorry our taste in obj is quite peculiar ...");
            vs.push_back(parse_vec3f(line));
        }
        if (istype(line, "vn")) {
            if (vs.size()-1 != vns.size())
                throw std::runtime_error("sorry our taste in obj is quite peculiar ...");
                cv::Vec3f normal = parse_vec3f(line);
                normalize(normal, normal);
                vns.push_back(normal);
        }
        // if (vs.size() % 10000 == 0)
            // std::cout << vs.size() << std::endl;
    }

    if (vs.size() != vns.size())
        throw std::runtime_error("sorry our taste in obj is quite peculiar ...");

    if (cfg.offset_report) {
        std::cerr << "warning: offset_report needs tifxyz input (it writes maps on the segment grid); ignoring\n";
    }

    refine_vertices(vs, vns, cfg, reader);

    cv::Mat_<uint8_t> slice;
    bool vertexcolor = cfg.gen_vertexcolor;
    if (vertexcolor) {
        cv::Mat_<cv::Vec3f> vs_mat(static_cast<int>(vs.size()), 1, vs.data());
        slice = sample(reader, vs_mat);
    }

    obj.clear();
    obj.seekg(0);
    int v_counter = 0;
    while (std::getline(obj, line))
    {
        if (istype(line, "v")) {
            cv::Vec3f v = vs[v_counter];
            out << "v " << v[0] << " " << v[1] << " " << v[2];
            if (vertexcolor) {
                float col = int(slice(v_counter, 0)*1000/255.0)/1000.0;
                out << " " << col << " " << col << " " << col;
            }
            out << "\n";
            v_counter++;
        }
        else
            out << line << "\n";
    }

    return EXIT_SUCCESS;
}

namespace {

namespace fs = std::filesystem;

fs::path normalizedPath(const fs::path& p)
{
    // Absolute first: weakly_canonical leaves a fresh bare name ("out",
    // "alphacomp_offset") relative, which would compare as unrelated to an
    // absolute source and have no parent folder to lock in.
    std::error_code ec;
    fs::path abs = fs::absolute(p, ec);
    if (ec) {
        abs = p;
    }
    fs::path c = fs::weakly_canonical(abs, ec);
    if (ec || c.empty()) {
        c = abs.lexically_normal();
    }
    if (!c.has_filename() && c.has_parent_path() && c != c.root_path()) {
        c = c.parent_path();
    }
    return c;
}

// Keep the final entry of a named segment report. Following a replacement
// link here would select the linked report's lock and lose the segment journal.
fs::path reportOnlyDestination(const fs::path& dst)
{
    auto entry = dst;
    while (entry.has_relative_path() && (!entry.has_filename() || entry.filename() == ".")) {
        entry = entry.parent_path();
    }
    if (entry.filename() == "alphacomp_offset") {
        return normalizedPath(entry.has_parent_path() ? entry.parent_path() : fs::path(".")) / entry.filename();
    }
    return normalizedPath(dst);
}

// Check both containment after resolving links and the report directory
// entry itself. The lock step creates missing parent folders after validation.
std::string reportOnlyRefusal(const fs::path& src, const fs::path& reportDir, bool overwrite)
{
    const fs::path rel = normalizedPath(reportDir).lexically_relative(normalizedPath(src));
    if (!rel.empty() && *rel.begin() != "..") {
        return "the output must not be the source segment or a folder inside it";
    }
    return vc_objrefine::reportFolderRefusal(reportDir, overwrite, reportDir);
}

// A refine with the report replaces the report in <dst>/alphacomp_offset,
// so that folder may hold only an earlier vc_objrefine report (retired with
// the old surface) and nothing else. Checked before the scan and again just
// before the surface is saved, so a conflict never leaves a new surface
// without the report it asked for. Empty when allowed.
std::string refineReportRefusal(const fs::path& reportDir)
{
    return vc_objrefine::reportFolderRefusal(reportDir, /*overwrite=*/true, reportDir);
}

// Write the maps and report.json into a fresh staging folder beside `dir`,
// then swap it in (vc_objrefine::publishReport), so `dir` ends up with the
// whole new report or keeps what it had.
void writeOffsetReport(const fs::path& dir,
                       bool overwrite,
                       const cv::Mat_<float>& offsetMap,
                       const cv::Mat_<float>& opacityMap,
                       const nlohmann::json& report,
                       float dpi,
                       fs::path* keptAt)
{
    const std::string warning = vc_objrefine::publishReport(dir, overwrite, [&](const fs::path& tmp) {
        vcr::sources::TiffOptions tiff;
        if (dpi > 0) tiff.pixelUm = 25400.0 / dpi;
        const cv::Mat_<float> offsets = offsetMap.isContinuous() ? offsetMap : offsetMap.clone();
        const cv::Mat_<float> opacities = opacityMap.isContinuous() ? opacityMap : opacityMap.clone();
        vcr::sources::writeTiff(tmp / "offset.tif", offsets.ptr(), "<f4", offsets.rows, offsets.cols, 1, tiff);
        vcr::sources::writeTiff(tmp / "opacity.tif", opacities.ptr(), "<f4", opacities.rows, opacities.cols, 1, tiff);
        std::ofstream out(tmp / "report.json");
        out << report.dump(4) << std::endl;
        if (!out) {
            throw std::runtime_error("cannot write " + (tmp / "report.json").string());
        }
    }, vc_objrefine::plainRename, keptAt);
    if (!warning.empty()) {
        std::cerr << "warning: " << warning << std::endl;
    }
}

}  // namespace

// The surface with every valid vertex moved along its normal by the
// alpha-composited offset (unchanged without cfg.refine); null if it has no points.
// With offsetMap and opacityMap (the offset report), each vertex's offset and
// accumulated opacity also land there, on the surface grid; NaN marks vertices
// where no ray was cast: the same ones refine leaves in place (loc_valid fails,
// which includes the last row and column, or the surface has no valid normal there).
std::unique_ptr<QuadSurface> refine_surface(QuadSurface& surf, DSReader& reader, const RefinementConfig& cfg,
                                            cv::Mat_<float>* offsetMap = nullptr,
                                            cv::Mat_<float>* opacityMap = nullptr)
{
    cv::Mat_<cv::Vec3f> original = surf.rawPoints().clone();
    if (original.empty()) {
        std::cerr << "surface has no points\n";
        return nullptr;
    }

    cv::Mat_<cv::Vec3f> refined = original.clone();

    const bool report = offsetMap && opacityMap;
    if (report) {
        *offsetMap = cv::Mat_<float>(original.size(), std::numeric_limits<float>::quiet_NaN());
        *opacityMap = cv::Mat_<float>(original.size(), std::numeric_limits<float>::quiet_NaN());
    }

    if (cfg.refine || report) {
        const int rows = original.rows;
        const int cols = original.cols;

#pragma omp parallel for collapse(2)
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                if (!loc_valid(original, cv::Vec2d(y, x))) {
                    continue;
                }
                cv::Vec3f normal;
                const float normalGrid[]{float(x),float(y)};
                surf.pointSurface()->pointsAt(normalGrid,1,nullptr,normal.val);
                if (!normal_is_valid(normal)) {
                    continue;
                }
                const cv::Vec3f& point = original(y, x);
                float opacity = 0.0f;
                const float off = alphacomp_offset(reader,
                                                   point,
                                                   normal,
                                                   cfg.start,
                                                   cfg.stop,
                                                   cfg.step,
                                                   cfg.low,
                                                   cfg.high,
                                                   cfg.r,
                                                   &opacity);
                if (cfg.refine) {
                    refined(y, x) = point + normal * (off + cfg.border_off);
                }
                if (report) {
                    (*offsetMap)(y, x) = off;
                    (*opacityMap)(y, x) = opacity;
                }
            }
        }
    }

    auto out = std::make_unique<QuadSurface>(refined, surf.scale());
    if (!surf.meta.is_null()) {
        out->meta = surf.meta;
    }
    if (cfg.gen_vertexcolor) {
        std::cerr << "warning: gen_vertexcolor not supported for surface output; ignoring flag\n";
    }
    return out;
}

int process_tifxyz(const std::filesystem::path& src,
                   const std::filesystem::path& dst,
                   DSReader& reader,
                   const RefinementConfig& cfg)
{
    // Report-only: measure the source and write only the report, no surface.
    const bool reportOnly = cfg.offset_report && !cfg.refine;
    // Every path below is absolute and normalized, however the output was
    // spelled, so the same output gets the same lock and journal.
    const fs::path dstN = normalizedPath(dst);
    const fs::path reportDir = reportOnly ? reportOnlyDestination(dst) : dstN / "alphacomp_offset";
    // One run at a time per output (vc_objrefine::RunLock): a refine locks
    // its segment, a report-only run its report folder and, for a segment's
    // alphacomp_offset folder, that segment too. A refine that was killed
    // while it replaced a segment is finished first, so the surface and its
    // report come from the same run (vc_objrefine::recoverInterruptedRefine).
    std::vector<std::unique_ptr<vc_objrefine::RunLock>> locks;
    const auto lockOutput = [&](const fs::path& target) -> bool {
        // The lock file sits beside the target, so its parent is made first
        // when it is missing (the save would make it anyway): an output that
        // does not exist yet is locked from the start too, and a second run
        // to it waits its turn rather than racing the first to it.
        // Targets are absolute (normalizedPath), so a bare name's parent is
        // the current folder.
        std::error_code ec;
        const fs::path parent = fs::absolute(target, ec).parent_path();
        if (!ec) {
            fs::create_directories(parent, ec);
        }
        if (ec) {
            std::cerr << "cannot create " << parent << " for " << target << ": " << ec.message()
                      << "; nothing was changed" << std::endl;
            return false;
        }
        std::string why;
        auto lock = vc_objrefine::RunLock::acquire(vc_objrefine::lockPathFor(target), why);
        if (!lock) {
            std::cerr << why << "; nothing was changed" << std::endl;
            return false;
        }
        locks.push_back(std::move(lock));
        return true;
    };

    if (reportOnly) {
        const std::string why = reportOnlyRefusal(src, reportDir, cfg.overwrite);
        if (!why.empty()) {
            std::cerr << "offset report: " << why << std::endl;
            return EXIT_FAILURE;
        }
    }

    const fs::path segment = reportOnly ? reportDir.parent_path() : dstN;
    const auto needsSegmentLock = [&] {
        return reportDir.filename() == "alphacomp_offset" &&
               (!vc_objrefine::pathExists(segment) || vc_objrefine::holdsSurface(segment) ||
                vc_objrefine::pathExists(vc_objrefine::lockPathFor(segment)) ||
                vc_objrefine::pathExists(vc_objrefine::journalPathFor(segment)));
    };
    bool lockSegment = !reportOnly || needsSegmentLock();
    if (lockSegment && !lockOutput(segment)) {
        return EXIT_FAILURE;
    }
    // For an existing workspace the lock inside it serializes a standalone
    // report with the first refine turning that workspace into a segment.
    // For a missing workspace both runs lock beside it before creating it.
    if ((reportOnly || vc_objrefine::pathExists(segment)) && !lockOutput(reportDir)) {
        return EXIT_FAILURE;
    }
    // A refine could have finished or stopped between the first check and
    // taking the report lock. Recover its journal under the segment lock.
    if (!lockSegment && needsSegmentLock()) {
        if (!lockOutput(segment)) {
            return EXIT_FAILURE;
        }
        lockSegment = true;
    }
    if (lockSegment) {
        try {
            const std::string done = vc_objrefine::recoverInterruptedRefine(segment);
            if (!done.empty()) {
                std::cerr << "recovered: " << done << std::endl;
            }
        } catch (const std::exception& e) {
            std::cerr << "cannot finish an interrupted run on " << segment << ": " << e.what() << std::endl;
            return EXIT_FAILURE;
        }
    }
    if (reportOnly) {
        // Checked again after locking and recovering any interrupted refine.
        const std::string again = reportOnlyRefusal(src, reportDir, cfg.overwrite);
        if (!again.empty()) {
            std::cerr << "offset report: " << again << std::endl;
            return EXIT_FAILURE;
        }
    }
    if (!reportOnly && cfg.offset_report) {
        const std::string why = refineReportRefusal(reportDir);
        if (!why.empty()) {
            std::cerr << "offset report: " << why << "; nothing was changed" << std::endl;
            return EXIT_FAILURE;
        }
    }

    std::unique_ptr<QuadSurface> surf;
    try {
        surf = load_quad_from_tifxyz(src.string());
    } catch (const std::exception& e) {
        std::cerr << "failed to load tifxyz: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    cv::Mat_<float> offsetMap;
    cv::Mat_<float> opacityMap;
    auto outSurf = refine_surface(*surf, reader, cfg,
                                  cfg.offset_report ? &offsetMap : nullptr,
                                  cfg.offset_report ? &opacityMap : nullptr);
    if (!outSurf) return EXIT_FAILURE;

    nlohmann::json report;
    if (cfg.offset_report) {
        report = nlohmann::json::object();
        report["tool"] = "vc_objrefine";
        report["schema_version"] = 1;
        report["offset_map"] = "offset.tif";
        report["opacity_map"] = "opacity.tif";
        report["units"] = "source surface coordinates (full-resolution voxels) along the grid normal; positive is the normal direction";
        nlohmann::json inputs = nlohmann::json::object();
        inputs["volume"] = normalizedPath(reader.path).string();
        inputs["source_surface"] = normalizedPath(src).string();
        if (surf->meta.is_object() && surf->meta.contains("uuid") &&
            surf->meta["uuid"].is_string()) {
            inputs["source_uuid"] = surf->meta["uuid"].get<std::string>();
        } else {
            inputs["source_uuid"] = nullptr;
        }
        report["inputs"] = std::move(inputs);
        nlohmann::json params = nlohmann::json::object();
        params["refine"] = cfg.refine;
        params["start"] = static_cast<double>(cfg.start);
        params["stop"] = static_cast<double>(cfg.stop);
        params["step"] = static_cast<double>(cfg.step);
        params["low"] = static_cast<double>(cfg.low);
        params["high"] = static_cast<double>(cfg.high);
        params["r"] = cfg.r;
        params["border_off"] = static_cast<double>(cfg.border_off);
        params["reader_scale"] = static_cast<double>(cfg.reader_scale);
        params["scale_group"] = cfg.dataset_group;
        report["parameters"] = std::move(params);
        report["summary"] = vc_objrefine::summarizeOffsets(
            offsetMap, opacityMap, surf->validMask(),
            cfg.offset_threshold, cfg.offset_min_opacity);

    }
    const auto publish = [&](fs::path* keptAt) {
        writeOffsetReport(reportDir, cfg.overwrite, offsetMap, opacityMap, report, surf->dpi(), keptAt);
    };

    if (reportOnly) {
        try {
            publish(nullptr);
        } catch (const std::exception& e) {
            std::cerr << "failed to write the offset report: " << e.what() << std::endl;
            return EXIT_FAILURE;
        }
        std::cout << "offset report: " << reportDir << std::endl;
        return EXIT_SUCCESS;
    }

    outSurf->id = dstN.filename().string();  // also for "out/" or "."

    // An earlier report describes the geometry about to be replaced, and
    // saving over a segment keeps its subfolders. Retire it first, so it
    // goes with the old surface: deleted once the new surface is saved, put
    // back if anything fails before that. Only the files of a report
    // vc_objrefine wrote move; anything else in that folder stays, and a
    // report whose writer cannot be read stops the run. If the report
    // cannot be moved, nothing is saved.
    if (cfg.offset_report) {
        // Files may have arrived during the scan; a conflict found now
        // still leaves the surface unchanged.
        const std::string why = refineReportRefusal(reportDir);
        if (!why.empty()) {
            std::cerr << "offset report: " << why << "; nothing was changed" << std::endl;
            return EXIT_FAILURE;
        }
    }
    // When the save replaces an existing surface (in place, or an existing
    // output with overwrite), a journal beside it records what this run
    // changes until it ends, so a run killed in between is finished by the
    // next one (see recoverInterruptedRefine above) and never leaves the earlier
    // surface beside the new report, or the new surface beside the earlier one.
    // An existing folder without a surface in it is written like a new one.
    const bool replacesSurface = vc_objrefine::holdsSurface(dstN);
    std::optional<vc_objrefine::RefineJournal> journal;
    struct JournalEnd {
        std::optional<vc_objrefine::RefineJournal>* journal;
        bool keep = false;
        ~JournalEnd()
        {
            if (*journal && !keep) {
                vc_objrefine::removeJournal((*journal)->surface);
            }
        }
    } journalEnd{&journal};
    // The journal (and the save id it pairs with) is only needed when a
    // report must stay paired with the surface: this run writes one, or an
    // earlier vc_objrefine report there is retired with the old surface. A
    // plain refine of a segment without one writes exactly what main does.
    bool needsJournal = false;
    if (replacesSurface) {
        needsJournal = cfg.offset_report ||
                       vc_objrefine::reportOwner(reportDir) != vc_objrefine::ReportOwner::Foreign;
    }
    if (needsJournal) {
        try {
            vc_objrefine::RefineJournal j;
            j.surface = dstN;
            j.reportDir = dstN / "alphacomp_offset";
            j.aside = vc_objrefine::freeSibling(j.reportDir, "stale");
            j.saveId = vc_objrefine::newSaveId();
            vc_objrefine::writeJournal(j);
            journal = std::move(j);
        } catch (const std::exception& e) {
            std::cerr << "cannot record this run beside " << dst << ", so nothing was changed: " << e.what()
                      << std::endl;
            return EXIT_FAILURE;
        }
    }

    // The save carries this run's id in meta.json when it replaces a surface,
    // so recovery can tell a committed save from a rolled-back one even when
    // the coordinates are identical; a stale id from an earlier run is dropped.
    if (journal) {
        if (!outSurf->meta.is_object()) {
            outSurf->meta = nlohmann::json::object();
        }
        outSurf->meta[vc_objrefine::kSaveIdKey] = journal->saveId;
    } else if (outSurf->meta.is_object()) {
        outSurf->meta.erase(vc_objrefine::kSaveIdKey);
    }

    std::optional<vc_objrefine::RetiredReport> staleReport;
    try {
        staleReport = vc_objrefine::retireReport(reportDir, vc_objrefine::plainRename,
                                                 journal ? &journal->aside : nullptr);
    } catch (const std::exception& e) {
        if (journal && vc_objrefine::pathExists(journal->aside)) {
            journalEnd.keep = true;
        }
        std::cerr << "cannot move the earlier offset report in " << reportDir
                  << " aside; the surface was not saved: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    // Puts the earlier report back after a failure. The journal first records
    // that the earlier report is no longer aside, so a run stopped while it
    // comes back never takes it for this run's report; if that cannot be
    // recorded, the earlier report stays aside and the journal stays, and the
    // next run on this output puts it back.
    const auto restoreStale = [&] {
        if (journal && journal->retired) {
            journal->retired = false;
            try {
                vc_objrefine::writeJournal(*journal);
            } catch (const std::exception& e) {
                std::cerr << "cannot record the rollback beside " << dst << " (" << e.what()
                          << "); the earlier offset report stays in " << journal->aside
                          << " until the next vc_objrefine run on " << dst << " puts it back" << std::endl;
                journalEnd.keep = true;
                return;
            }
        }
        if (staleReport) {
            const std::string where = vc_objrefine::restoreRetiredReport(*staleReport);
            if (!where.empty()) {
                journalEnd.keep = true;
                std::cerr << where << std::endl;
            }
        }
    };

    if (journal) {
        journal->retired = true;
        try {
            vc_objrefine::writeJournal(*journal);
        } catch (const std::exception& e) {
            std::cerr << "cannot record this run beside " << dst << ", so nothing was changed: " << e.what()
                      << std::endl;
            restoreStale();
            return EXIT_FAILURE;
        }
    }

    // When the save replaces an existing surface, the new report is
    // published first: a file that arrives in the report folder during the
    // scan or the save can then only stop the run before the surface
    // changes, never leave a replaced surface without the report it asked
    // for. A save into a new folder replaces nothing, so its report follows it.
    bool reportPublished = false;
    if (cfg.offset_report && replacesSurface) {
        try {
            publish(nullptr);
        } catch (const std::exception& e) {
            std::cerr << "failed to write the offset report, so the surface was not saved: " << e.what()
                      << std::endl;
            restoreStale();
            return EXIT_FAILURE;
        }
        reportPublished = true;
    }

    try {
        outSurf->saveEdited(src, dstN, cfg.overwrite);
    } catch (const std::exception& e) {
        std::cerr << "failed to save tifxyz: " << e.what() << std::endl;
        if (reportPublished) {
            // The new report describes a surface that was not saved: take
            // back only its own files, then put the earlier one back.
            try {
                vc_objrefine::removeOwnReport(reportDir);
            } catch (const std::exception& retire) {
                std::cerr << "the new offset report in " << reportDir
                          << " describes a surface that was not saved and could not be removed: "
                          << retire.what() << "; the next vc_objrefine run on " << dst
                          << " tries again" << std::endl;
                journalEnd.keep = true;
                return EXIT_FAILURE;
            }
        }
        restoreStale();
        return EXIT_FAILURE;
    }

    if (staleReport) {
        const std::string warning = vc_objrefine::dropRetiredReport(*staleReport);
        if (!warning.empty()) {
            std::cerr << "warning: " << warning << std::endl;
        }
    }

    if (cfg.offset_report && !reportPublished) {
        try {
            // The surface is already saved, in a folder that did not exist,
            // so a report that cannot be put in place is kept beside it
            // rather than lost.
            fs::path keptAt;
            publish(&keptAt);
        } catch (const std::exception& e) {
            std::cerr << "the surface was saved to " << dst << ", but failed to write the offset report: "
                      << e.what() << std::endl;
            return EXIT_FAILURE;
        }
    }
    if (cfg.offset_report) {
        std::cout << "offset report: " << reportDir << std::endl;
    }

    return EXIT_SUCCESS;
}

// The stored --surface, refined in place, or into a new object named --name
// (tagged --tag). With --volume-uuid it is read in that volume's voxels (the
// zarr sampled), and a new object is bound to it.
int process_stored(StoreSurfaces& store, const StoreToolOptions& options, const nlohmann::json& parameters,
                   DSReader& reader, const RefinementConfig& cfg)
{
    // The offset report writes files beside a tifxyz folder; a stored surface
    // has none, so it needs a tifxyz path. Report-only would store an
    // unchanged revision, so refuse it; with refine, refine and skip the report.
    if (cfg.offset_report && !cfg.refine) {
        std::cerr << "offset report: needs a tifxyz folder, not a stored surface; nothing was changed" << std::endl;
        return EXIT_FAILURE;
    }
    if (cfg.offset_report) {
        std::cerr << "warning: offset_report needs a tifxyz folder, not a stored surface; ignoring\n";
    }

    const auto& uuid = options.surfaces.front();
    try {
        auto surf = store.load(uuid, true, options.volume);
        auto refined = refine_surface(*surf, reader, cfg);
        if (!refined) return EXIT_FAILURE;
        if (!options.name) {
            std::cout << "version: " << store.update(surf->id, *refined) << std::endl;
        } else {
            const auto created = store.create(*refined, *options.name, parameters, {surf->id}, options.tags);
            std::cout << "surface_uuid: " << created << std::endl;
        }
        store.objects().finish();
    } catch (const std::exception& e) {
        std::cerr << "failed to refine stored surface " << uuid << ": " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

class MeasureLife
{
public:
    MeasureLife(std::string msg)
    {
        std::cout << msg << std::flush;
        start = std::chrono::high_resolution_clock::now();
    }
    ~MeasureLife()
    {
        auto end = std::chrono::high_resolution_clock::now();
        std::cout << " took " << std::chrono::duration<double>(end-start).count() << " s" << std::endl;
    }
private:
    std::chrono::time_point<std::chrono::high_resolution_clock> start;
};

int main(int argc, char *argv[])
{
    // Store mode: the --surface is refined in place, or into a new surface
    // when --name is given; with --volume-uuid it is read in that volume's
    // voxels (the zarr's) through the store's view of it.
    vc::cuda::applyToolOptions(argc, argv);
    std::vector<std::string> args(argv + 1, argv + argc);
    std::optional<StoreToolOptions> store;
    try {
        store = StoreToolOptions::take(args, {.surfaces = true, .creates = true, .named = true});
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    if (store ? args.size() != 2 || store->surfaces.size() != 1 : args.size() != 4) {
        std::cout << "usage: " << argv[0] << " <zarr-volume> <src-surface> <out-surface> <json-params>" << std::endl
                  << "   or: " << argv[0]
                  << " --store <store> --surface <uuid> [--name <new surface>] [--volume-uuid <id>] [--tag <tag>]"
                  << " <zarr-volume> <json-params>" << std::endl
                  << "  in store mode the surface is refined in place, or into a new surface named --name; with"
                  << " --volume-uuid it is read in that volume's voxels (the zarr's) through the store's view of it"
                  << std::endl << vc::cuda::toolOptionsHelp();
        return EXIT_FAILURE;
    }

    const std::filesystem::path vol_path = args[0];
    const std::filesystem::path surface_src = store ? store->surfaces.front() : args[1];
    const std::filesystem::path surface_dst = store ? std::filesystem::path() : std::filesystem::path(args[2]);
    const std::filesystem::path params_path = store ? std::filesystem::path(args[1]) : std::filesystem::path(args[3]);

    std::ifstream params_f(params_path);
    if (!params_f) {
        std::cerr << "failed to open params json: " << params_path << std::endl;
        return EXIT_FAILURE;
    }

    const nlohmann::json params = nlohmann::json::parse(std::ifstream(params_path));
    const RefinementConfig cfg = parse_config(params);
    if (cfg.offset_report &&
        !(std::isfinite(cfg.offset_threshold) && cfg.offset_threshold >= 0.0f &&
          std::isfinite(cfg.offset_min_opacity) && cfg.offset_min_opacity >= 0.0f &&
          cfg.offset_min_opacity <= 1.0f)) {
        std::cerr << "offset_threshold must be >= 0 and offset_min_opacity in [0, 1]" << std::endl;
        return EXIT_FAILURE;
    }

    const int level = std::stoi(cfg.dataset_group);
    vcr::zarr::OpenOptions options;
    options.memoryCache = std::make_shared<vcr::MemoryCache>(cfg.cache_bytes);
    std::optional<vcr::zarr::OpenedArray> opened;
    vcr::zarr::LevelPlacement base;
    try {
        opened = vcr::zarr::openPyramidLevel(vol_path.string(), level, options);
        base = level == 0 ? opened->placement : vcr::zarr::openPyramidLevel(vol_path.string(), 0, {}).placement;
    } catch (const std::exception& e) {
        std::cerr << "Error: dataset group " << cfg.dataset_group << ": " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    const auto& shape = opened->meta.shape;
    const auto& chunk_shape = opened->meta.chunks;
    std::cout << "zarr dataset size for scale group " << cfg.dataset_group
              << " [" << shape[0] << ", " << shape[1] << ", " << shape[2] << "]" << std::endl;
    std::cout << "chunk shape shape "
              << "[" << chunk_shape[0] << ", " << chunk_shape[1] << ", " << chunk_shape[2] << "]" << std::endl;
    std::cout << "memory cache size (bytes) " << cfg.cache_bytes << std::endl;

    DSReader reader{*opened, base, cfg.reader_scale, vol_path};

    MeasureLife timer("processing surface ...\n");

    if (store) {
        StoreSurfaces surfaces(store->store, "vc_objrefine");
        return process_stored(surfaces, *store, params, reader, cfg);
    }

    int ret = EXIT_FAILURE;
    const SurfaceInputType inputType = detect_surface_type(surface_src);

    switch (inputType) {
        case SurfaceInputType::Obj:
            ret = process_obj(surface_src.string(), surface_dst.string(), reader, cfg);
            break;
        case SurfaceInputType::Tifxyz:
            ret = process_tifxyz(surface_src, surface_dst, reader, cfg);
            break;
    }

    return ret;
}
