// vc_tifxyz2obj.cpp
#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>  // operator<<(ostream, cv::Size) for the debug prints below

#include "vc/core/util/Geometry.hpp"
#include "vc/core/util/InpaintSurface.hpp"
#include "vc/core/util/Surface.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/StoreToolOptions.hpp"
#include "vc/core/util/SurfaceMeshing.hpp"

#include <nlohmann/json.hpp>

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <string>
#include <vc_object_store/Uuid.hpp>
#include <limits>


using Json = nlohmann::json;

// ---- small helpers ---------------------------------------------------------
static inline bool finite3(const cv::Vec3f& v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}
static inline cv::Vec3f unit_or_default(const cv::Vec3f& n, const cv::Vec3f& def={0.f,0.f,1.f}) {
    float L2 = n.dot(n);
    if (!std::isfinite(L2) || L2 <= 1e-24f) return def;
    cv::Vec3f u = n / std::sqrt(L2);
    return finite3(u) ? u : def;
}
static inline cv::Vec3f fd_fallback_normal(const cv::Mat_<cv::Vec3f>& P, int y, int x) {
    // Use local finite differences (very cheap) as a robust fallback
    cv::Vec3f dx(0,0,0), dy(0,0,0);
    bool okx=false, oky=false;

    if (x+1 < P.cols && P(y,x+1)[0] != -1) { dx = P(y,x+1) - P(y,x); okx=true; }
    else if (x-1 >= 0 && P(y,x-1)[0] != -1) { dx = P(y,x) - P(y,x-1); okx=true; }

    if (y+1 < P.rows && P(y+1,x)[0] != -1) { dy = P(y+1,x) - P(y,x); oky=true; }
    else if (y-1 >= 0 && P(y-1,x)[0] != -1) { dy = P(y,x) - P(y-1,x); oky=true; }

    if (okx && oky) return unit_or_default(dx.cross(dy));
    return {0.f,0.f,1.f};
}
// ---------------------------------------------------------------------------

// The OBJ text is built in a string with to_chars: the same text as an ofstream
// with std::fixed and setprecision(6) ("%.6f"), without the per-value stream cost.
static void append_float(std::string& out, float value)
{
    char text[64];
    out.append(text, std::to_chars(text, text + sizeof text, double(value), std::chars_format::fixed, 6).ptr);
}

static void append_index(std::string& out, int value)
{
    char text[16];
    out.append(text, std::to_chars(text, text + sizeof text, value).ptr);
}

static void append_line(std::string& out, const char* tag, std::initializer_list<float> values)
{
    out += tag;
    for (const float value : values) {
        out += ' ';
        append_float(out, value);
    }
    out += '\n';
}

// Writes the OBJ lines of one mesh vertex: v, vt (grid position scaled, or
// normalized) and vn.
static void write_vertex(std::string& out,
                         const cv::Mat_<cv::Vec3f>& points,
                         const cv::Mat_<cv::Vec3f>& normals,
                         cv::Vec2i loc,
                         bool normalize_uv,
                         float uv_fac_x,
                         float uv_fac_y)
{
    const cv::Vec3f p = points(loc);
    append_line(out, "v", {p[0], p[1], p[2]});

    // UVs: scaled by SCALE = 20
    const float u = normalize_uv ? float(loc[1]) / float(points.cols - 1) : float(loc[1]) * uv_fac_x;
    const float v = normalize_uv ? float(loc[0]) / float(points.rows - 1) : float(loc[0]) * uv_fac_y;
    append_line(out, "vt", {u, v});

    // Prefer precomputed per-vertex normal; validate; then fallback.
    cv::Vec3f n = normals(loc);
    bool ok = finite3(n);
    if (ok) n = unit_or_default(n);

    if (!ok || (n[0] == 0.f && n[1] == 0.f && n[2] == 0.f)) {
        n = fd_fallback_normal(points, loc[0], loc[1]);
    }
    append_line(out, "vn", {n[0], n[1], n[2]});
}

// Two full-resolution quads share OBJ geometry if they meet even at a single
// vertex. Label complete quads with 8-connectivity, then read the component
// touching each sampled vertex. A vertex with no incident full quad has no
// full-resolution OBJ representation.
static cv::Mat_<int> sampled_components(const cv::Mat_<cv::Vec3f>& full, int stride)
{
    cv::Mat_<int> sampled((full.rows + stride - 1) / stride,
                          (full.cols + stride - 1) / stride, 0);
    if (full.rows < 2 || full.cols < 2) return sampled;
    cv::Mat1b quads(full.rows - 1, full.cols - 1);
    for (int row = 0; row < quads.rows; ++row)
        for (int col = 0; col < quads.cols; ++col)
            quads(row, col) = loc_valid(full, cv::Vec2d(row, col));
    cv::Mat1i components;
    cv::connectedComponents(quads, components, 8, CV_32S);
    for (int row = 0; row < sampled.rows; ++row) {
        for (int col = 0; col < sampled.cols; ++col) {
            int r = row * stride, c = col * stride;
            for (int y = std::max(0, r - 1); y <= std::min(r, quads.rows - 1); ++y)
                for (int x = std::max(0, c - 1); x <= std::min(c, quads.cols - 1); ++x)
                    sampled(row, col) = std::max(sampled(row, col), components(y, x));
        }
    }
    return sampled;
}

static bool supported_face(const cv::Mat1i& components, const vc::meshing::GridMesh& mesh, const cv::Vec3i& face)
{
    if (components.empty()) return true;
    int a = components(mesh.cells[face[0]]);
    return a > 0 && a == components(mesh.cells[face[1]]) && a == components(mesh.cells[face[2]]);
}

static cv::Mat_<cv::Vec3f> build_vertex_normals_from_faces(
        const cv::Mat_<cv::Vec3f>& P, const vc::meshing::GridMesh& mesh, const cv::Mat1i& components)
{
    cv::Mat_<cv::Vec3f> nsum(P.size(), cv::Vec3f(0,0,0));
    for (const auto& f : mesh.faces) {
        if (!supported_face(components, mesh, f)) continue;
        const auto& a = mesh.cells[f[0]];
        const auto& b = mesh.cells[f[1]];
        const auto& c = mesh.cells[f[2]];
        const cv::Vec3f n = (P(b)-P(a)).cross(P(c)-P(a));
        for (const auto& cell : {a, b, c}) {
            nsum(cell) += n;
        }
    }

    // normalize (and guard against degenerate cases)
    for (int y = 0; y < P.rows; ++y)
        for (int x = 0; x < P.cols; ++x) {
            cv::Vec3f n = nsum(y,x);
            float L2 = n.dot(n);
            if (std::isfinite(L2) && L2 > 1e-20f)
                nsum(y,x) = n / std::sqrt(L2);
            else
                nsum(y,x) = cv::Vec3f(0,0,1); // safe default (rarely used now)
        }

    return nsum;
}

static bool surf_write_obj(QuadSurface *surf, const std::filesystem::path &out_fn, bool normalize_uv, bool align_grid, float keep_percent, bool clean_surface, float clean_sigma_k, bool inpaint_holes)
{
    cv::Mat_<cv::Vec3f> points = surf->rawPoints();
    
    // Clean surface outliers if requested
    if (clean_surface) {
        std::cout << "Cleaning surface outliers..." << std::endl;
        points = clean_surface_outliers(points, clean_sigma_k);
    }
    
    // If align_grid is enabled, align Z only:
    // - Rows: flatten Z per row (keep original X and Y)
    if (align_grid) {
        // Precompute row averages for Z only
        std::vector<float> row_avg_z(points.rows, std::numeric_limits<float>::quiet_NaN());

        // Row averages (Z only)
        for (int j = 0; j < points.rows; ++j) {
            double z_sum = 0.0; int n = 0;
            for (int i = 0; i < points.cols; ++i) {
                if (points(j, i)[0] != -1) { // valid point: x != -1 sentinel
                    z_sum += points(j, i)[2];
                    ++n;
                }
            }
            if (n > 0) {
                row_avg_z[j] = static_cast<float>(z_sum / n);
            }
        }

        // Apply alignment
        for (int j = 0; j < points.rows; ++j) {
            for (int i = 0; i < points.cols; ++i) {
                if (points(j, i)[0] == -1) continue;
                if (std::isfinite(row_avg_z[j])) points(j, i)[2] = row_avg_z[j];
            }
        }
    }
    
    cv::Mat1i components;
    // Apply decimation if requested: one pass, stride derived from the
    // requested keep fraction (decimationStride: round(1/sqrt(p))). Skip
    // when keep_percent >= 100 (no decimation).
    int stride = 1;
    if (keep_percent > 0.0f && keep_percent < 100.0f) {
        std::cout << "Original grid: " << points.rows << " x " << points.cols
                  << " (" << (points.rows * points.cols) << " points)" << std::endl;
        const float ratio = keep_percent / 100.0f;
        const int rows = points.rows, cols = points.cols;
        stride = vc::meshing::decimationStride(ratio);
        // Explicit inpainting permits inferred geometry. The ordinary export
        // may only join vertices belonging to the same full-resolution mesh.
        if (!inpaint_holes) components = sampled_components(points, stride);
        points = vc::meshing::decimateGrid(points, stride);
        float actual_ratio = float(points.rows * points.cols) / float(rows * cols);
        std::cout << "Decimation with ratio " << ratio << " (stride=" << stride << "): "
                  << "reduced to " << points.rows << " x " << points.cols
                  << " (" << (points.rows * points.cols) << " points, actual ratio: "
                  << std::fixed << std::setprecision(3) << actual_ratio << ")" << std::endl;
    }

    // Fill isolated interior holes that would otherwise create extra boundary
    // loops in the OBJ and break downstream flattening (SLIM goes NaN).
    if (inpaint_holes) {
        const int filled = vc::core::util::inpaintSurfaceHoles(points);
        if (filled > 0) {
            std::cerr << "warning: inpainted " << filled
                      << " invalid surface cell(s) from local neighbors "
                      << "(holes can break flattening; pass --no-inpaint to disable)\n";
        }
    }

    const auto mesh = vc::meshing::meshGrid(points);
    std::size_t removed = 0;
    if (!components.empty()) {
        for (const auto& face : mesh.faces)
            removed += !supported_face(components, mesh, face);
    }
    if (removed == mesh.faces.size() && removed != 0) {
        std::cerr << "error: every coarse face crossed a gap in the source mesh; increase --keep\n";
        return false;
    }
    std::vector<int> face_ids;
    if (removed != 0) {
        std::cerr << "warning: skipped " << removed << " coarse face(s) without full-resolution support\n";
        face_ids.assign(mesh.cells.size(), -1);
        for (const auto& face : mesh.faces) {
            if (!supported_face(components, mesh, face)) continue;
            for (int corner = 0; corner < 3; ++corner)
                face_ids[face[corner]] = 0;
        }
        int next_id = 0;
        for (auto& id : face_ids)
            if (id == 0) id = next_id++;
    }

    std::ofstream out(out_fn);
    if (!out) {
        std::cerr << "Failed to open for write: " << out_fn << "\n";
        return false;
    }

    cv::Mat_<cv::Vec3f> normals = build_vertex_normals_from_faces(points, mesh, components);

    std::cout << "Point dims: " << points.size()
              << " cols: " << points.cols
              << " rows: " << points.rows << std::endl;
    
    if (align_grid) {
        std::cout << "Grid alignment: enabled (rows: constant Z only)\n";
    }

    // Derive UV scale from meta: surf->scale() is typically micrometers-per-pixel (or similar).
    // You asked to use the reciprocal (1/scale) as the multiplier.
    // A decimated cell (r, c) sits at (r, c) * stride in the source grid: the
    // stride keeps a decimated export's UVs in the units of a full one.
    cv::Vec2f s = surf->scale();           // [sx, sy]
    float uv_fac_x = float(stride) * ((std::isfinite(s[0]) && s[0] > 0.f) ? 1.0f / s[0] : 1.0f);
    float uv_fac_y = float(stride) * ((std::isfinite(s[1]) && s[1] > 0.f) ? 1.0f / s[1] : 1.0f);
    if (normalize_uv) {
        std::cout << "UVs: normalized to [0,1]\n";
    } else {
        std::cout << "UVs: scaled by stride/scale from meta.json  (u*= " << uv_fac_x
                  << ", v*= " << uv_fac_y << " )\n";
        std::cout << "      (meta scale = [" << s[0] << ", " << s[1] << "])\n";
    }

    // Each quad's new vertices precede its retained faces.
    std::string text;
    const auto write_face = [&](const cv::Vec3i& face) {
        if (!supported_face(components, mesh, face)) return;
        // same index for v/vt/vn (1-based)
        text += 'f';
        for (int corner = 0; corner < 3; ++corner) {
            const int id = (face_ids.empty() ? face[corner] : face_ids[face[corner]]) + 1;
            text += ' ';
            for (int part = 0; part < 3; ++part) {
                if (part) text += '/';
                append_index(text, id);
            }
        }
        text += '\n';
    };
    std::size_t written = 0;
    for (std::size_t f = 0; f + 1 < mesh.faces.size(); f += 2) {
        const cv::Vec3i& a = mesh.faces[f];
        const cv::Vec3i& b = mesh.faces[f + 1];
        const std::size_t last = std::max({a[0], a[1], a[2], b[2]});
        for (; written <= last; ++written) {
            if (!face_ids.empty() && face_ids[written] < 0) continue;
            write_vertex(text, points, normals, mesh.cells[written], normalize_uv, uv_fac_x, uv_fac_y);
        }
        write_face(a);
        write_face(b);
        if (text.size() >= (std::size_t(1) << 20)) {
            out.write(text.data(), std::streamsize(text.size()));
            text.clear();
        }
    }
    out.write(text.data(), std::streamsize(text.size()));
    return true;
}

int main(int argc, char *argv[])
{
    const auto usage = [&] {
        std::cout << "usage: " << argv[0] << " <tiffxyz> <obj> [--normalize-uv] [--align-grid] [--keep=<p>] [--clean [K]] [--no-inpaint]\n"
                  << "       " << argv[0] << " --store <store> --surface <uuid> --name <obj-name> [--volume-uuid <id>] [options]\n"
                  << "  store mode writes the OBJ into the surface's artifact directory and prints obj: <path>\n"
                  << "  --volume-uuid <id> : store mode: export in that volume's voxels, through the store's view of the surface\n"
                  << "  --normalize-uv : Normalize UVs to [0,1] range\n"
                  << "  --align-grid   : Align grid Z only (flatten Z per row)\n"
                  << "  --keep=<p>     : Percent of source points to keep (1..100). 100 = no decimation. One pass; stride = round(1/sqrt(p/100)).\n"
                  << "  --clean [K]    : Remove outlier points far from surface using robust distance threshold; K is sigma multiplier (default 5.0)\n"
                  << "  --inpaint      : Fill isolated invalid cells via Ceres-smoothness solve before emitting OBJ. Off by default.\n"
                  << "  --no-inpaint   : Legacy alias (inpaint is off by default now).\n";
    };
    if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        usage();
        return EXIT_SUCCESS;
    }

    std::vector<std::string> args(argv + 1, argv + argc);
    std::optional<StoreToolOptions> store_options;
    try {
        store_options = StoreToolOptions::take(args, {.surfaces = true, .creates = false, .named = true});
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }

    bool normalize_uv = false;
    bool align_grid = false;
    bool clean_surface = false;
    float clean_sigma_k = 5.0f; // default K
    float keep_percent = 100.0f; // 100 = no decimation
    bool inpaint_holes = false;
    std::vector<std::string> positional;

    // Parse optional arguments
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--normalize-uv") {
            normalize_uv = true;
        } else if (arg == "--align-grid") {
            align_grid = true;
        } else if (arg.rfind("--keep=", 0) == 0) {
            try {
                float p = std::stof(arg.substr(7));
                if (p > 0.0f && p <= 100.0f) keep_percent = p;
                else {
                    std::cerr << "error: --keep must be in (0, 100]\n";
                    return EXIT_FAILURE;
                }
            } catch (...) {
                std::cerr << "error: --keep needs a numeric percent\n";
                return EXIT_FAILURE;
            }
        } else if (arg == "--inpaint") {
            inpaint_holes = true;
        } else if (arg == "--no-inpaint") {
            inpaint_holes = false;
        } else if (arg == "--clean") {
            clean_surface = true;
            // Optional numeric K argument following --clean
            if (i + 1 < args.size()) {
                try {
                    // Allow floats (e.g., 3, 3.5)
                    float k = std::stof(args[i + 1]);
                    if (std::isfinite(k) && k >= 0.0f) {
                        clean_sigma_k = k;
                        ++i; // consume K
                    }
                } catch (...) {
                    // Next token is not a number; keep default K
                }
            }
        } else if (arg.rfind("--", 0) == 0) {
            std::cerr << "error: unknown option '" << arg << "'\n";
            return EXIT_FAILURE;
        } else {
            positional.push_back(arg);
        }
    }
    if (store_options ? !positional.empty() || store_options->surfaces.size() != 1 || !store_options->name
                      : positional.size() != 2) {
        std::cerr << "error: give <tiffxyz> <obj>, or --store with one --surface and --name\n";
        usage();
        return EXIT_FAILURE;
    }

    std::unique_ptr<QuadSurface> surf;
    std::filesystem::path obj_path;
    std::unique_ptr<StoreSurfaces> store;
    std::filesystem::path scratch;
    if (store_options) {
        const std::filesystem::path name = *store_options->name;
        const auto& uuid = store_options->surfaces.front();
        if (name.has_parent_path() || name.empty()) {
            std::cerr << "error: --name is the artifact's file name, without directories\n";
            return EXIT_FAILURE;
        }
        try {
            store = std::make_unique<StoreSurfaces>(store_options->store, "vc_tifxyz2obj");
            surf = store->load(uuid, true, store_options->volume);
            // Written here, then published as an artifact of the surface version read.
            scratch = std::filesystem::temp_directory_path() / ("vc_tifxyz2obj-" + vc::objects::util::newUuid());
            std::filesystem::create_directories(scratch);
            obj_path = scratch / name;
        } catch (const std::exception& error) {
            std::cerr << "error when loading " << uuid << ": " << error.what() << std::endl;
            return EXIT_FAILURE;
        }
    } else {
        const std::filesystem::path seg_path = positional[0];
        obj_path = positional[1];
        try {
            surf = load_quad_from_tifxyz(seg_path);
        }
        catch (...) {
            std::cerr << "error when loading: " << seg_path << std::endl;
            return EXIT_FAILURE;
        }
    }

    if (!surf_write_obj(surf.get(), obj_path, normalize_uv, align_grid, keep_percent, clean_surface, clean_sigma_k, inpaint_holes)) {
        if (store_options) {
            std::error_code ignored;
            std::filesystem::remove_all(scratch, ignored);
        }
        return EXIT_FAILURE;
    }
    if (store_options) {
        int status = EXIT_SUCCESS;
        try {
            const auto& uuid = store_options->surfaces.front();
            const auto receipt = store->objects().publishArtifacts(uuid, {{*store_options->name, obj_path}});
            store->objects().finish();
            // The artifact's name, and the surface version that holds it.
            std::cout << "obj: " << *store_options->name << std::endl;
            std::cout << "artifact_version: " << receipt.objects.at(vc::objects::util::canonicalUuid(uuid)).value_or(0) << std::endl;
        } catch (const std::exception& error) {
            std::cerr << "error when publishing the OBJ: " << error.what() << std::endl;
            status = EXIT_FAILURE;
        }
        std::error_code ignored;
        std::filesystem::remove_all(scratch, ignored);
        return status;
    }

    return EXIT_SUCCESS;
}
