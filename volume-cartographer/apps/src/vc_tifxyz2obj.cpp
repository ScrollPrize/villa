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
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/objects/StoreReader.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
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

enum class InpaintMode { None, Ceres, Koiter };

static inline bool is_valid_point(const cv::Vec3f& p) {
    return p[0] != -1.f && finite3(p);
}

struct InteriorHoles {
    int components = 0;
    int cells = 0;
    cv::Mat1b mask;
};

struct DeliberateExclusions {
    int cells = 0;
    cv::Mat1b mask;
};

// Matches GrowPatch.cpp's growth_exclusions / mask contract: a non-zero mask
// entry reactivates the cell and overrides a stale growth_exclusions marker;
// otherwise a cell is deliberately excluded iff growth_exclusions is non-zero
// or mask is present and hides a valid stored XYZ sample.
static bool read_deliberate_exclusions(QuadSurface& surf, DeliberateExclusions& out)
{
    out = {};
    try {
        const auto mask = surf.vertexMask();
        const auto marker = surf.channel("growth_exclusions", SURF_CHANNEL_NORESIZE);
        if (mask.empty() && marker.empty()) return true;

        const auto stored = surf.pointsForStorage();
        if (!marker.empty() && (marker.size() != stored.size() || marker.type() != CV_8UC1)) {
            std::cerr << "error: growth_exclusions must be an 8-bit channel at the surface grid resolution\n";
            return false;
        }

        cv::Mat1b excluded(stored.size(), uchar(0));
        for (int r = 0; r < stored.rows; ++r) {
            for (int c = 0; c < stored.cols; ++c) {
                if (!mask.empty() && mask(r, c) != 0) continue;
                const bool marked = !marker.empty() && marker.at<uint8_t>(r, c) != 0;
                const bool has_hidden_xyz = !mask.empty()
                    && (surf.maskedVertices.get({c, r}).has_value() || is_valid_point(stored(r, c)));
                if (marked || has_hidden_xyz) {
                    excluded(r, c) = 1;
                    ++out.cells;
                }
            }
        }
        if (out.cells > 0) out.mask = std::move(excluded);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return false;
    }
}

// Finds 8-connected invalid components strictly inside the grid border
// (matching InpaintSurface.cpp's interior-hole notion so exterior cutouts are
// not reported as skipped holes). Pure deliberate exclusions are omitted when
// excluded_mask is provided so only unexpected/mixed skipped holes warn.
static InteriorHoles find_interior_holes(const cv::Mat_<cv::Vec3f>& points,
                                         const cv::Mat1b& excluded_mask = {})
{
    InteriorHoles result;
    if (points.rows < 3 || points.cols < 3) return result;

    cv::Mat1b missing(points.size(), uchar(0));
    bool any_missing = false;
    for (int r = 0; r < points.rows; ++r) {
        for (int c = 0; c < points.cols; ++c) {
            if (!is_valid_point(points(r, c))) {
                missing(r, c) = 1;
                any_missing = true;
            }
        }
    }
    if (!any_missing) return result;

    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(missing, labels, stats, centroids, 8, CV_32S);
    std::vector<uchar> has_unmarked(static_cast<std::size_t>(count), 0);
    for (int r = 0; r < points.rows; ++r) {
        for (int c = 0; c < points.cols; ++c) {
            const int id = labels.at<int>(r, c);
            if (id > 0 && (excluded_mask.empty() || excluded_mask(r, c) == 0)) {
                has_unmarked[static_cast<std::size_t>(id)] = 1;
            }
        }
    }
    std::vector<uchar> interior(static_cast<std::size_t>(count), 0);
    for (int i = 1; i < count; ++i) {
        if (!has_unmarked[static_cast<std::size_t>(i)]) continue;
        const int* s = stats.ptr<int>(i);
        const int left = s[cv::CC_STAT_LEFT];
        const int top = s[cv::CC_STAT_TOP];
        const int width = s[cv::CC_STAT_WIDTH];
        const int height = s[cv::CC_STAT_HEIGHT];
        if (left > 0 && top > 0 && left + width < points.cols && top + height < points.rows) {
            interior[static_cast<std::size_t>(i)] = 1;
            ++result.components;
            result.cells += s[cv::CC_STAT_AREA];
        }
    }
    if (result.components == 0) return result;

    result.mask = cv::Mat1b::zeros(points.size());
    for (int r = 0; r < points.rows; ++r) {
        for (int c = 0; c < points.cols; ++c) {
            if (interior[static_cast<std::size_t>(labels.at<int>(r, c))]) {
                result.mask(r, c) = 1;
            }
        }
    }
    return result;
}

// Marks each coarse quad (qr, qc) as clear (1) iff its native stride x stride
// inclusive footprint contains no cell set in blocked_mask.
static cv::Mat1b coarse_quads_without_mask(const cv::Mat1b& blocked_mask, int stride)
{
    const int dec_rows = (blocked_mask.rows + stride - 1) / stride;
    const int dec_cols = (blocked_mask.cols + stride - 1) / stride;
    if (blocked_mask.empty() || stride <= 1 || dec_rows < 2 || dec_cols < 2) {
        return cv::Mat1b();
    }
    cv::Mat1i integral_sum;
    cv::integral(blocked_mask, integral_sum, CV_32S);
    cv::Mat1b clear(dec_rows - 1, dec_cols - 1, uchar(0));
    for (int qr = 0; qr < clear.rows; ++qr) {
        const int r0 = qr * stride;
        const int r1 = (qr + 1) * stride;
        for (int qc = 0; qc < clear.cols; ++qc) {
            const int c0 = qc * stride;
            const int c1 = (qc + 1) * stride;
            const int hits = integral_sum(r1 + 1, c1 + 1)
                           - integral_sum(r0, c1 + 1)
                           - integral_sum(r1 + 1, c0)
                           + integral_sum(r0, c0);
            clear(qr, qc) = (hits == 0) ? 1 : 0;
        }
    }
    return clear;
}

static bool supported_face(const cv::Mat1i& components,
                           const cv::Mat1b& coarse_quad_clear,
                           const vc::meshing::GridMesh& mesh,
                           const cv::Vec3i& face)
{
    if (!components.empty()) {
        int a = components(mesh.cells[face[0]]);
        if (a <= 0 || a != components(mesh.cells[face[1]]) || a != components(mesh.cells[face[2]])) {
            return false;
        }
    }
    if (!coarse_quad_clear.empty()) {
        const auto& c0 = mesh.cells[face[0]];
        const auto& c1 = mesh.cells[face[1]];
        const auto& c2 = mesh.cells[face[2]];
        const int qr = std::min({c0[0], c1[0], c2[0]});
        const int qc = std::min({c0[1], c1[1], c2[1]});
        if (qr < 0 || qc < 0 || qr >= coarse_quad_clear.rows || qc >= coarse_quad_clear.cols
            || coarse_quad_clear(qr, qc) == 0) {
            return false;
        }
    }
    return true;
}

static cv::Mat_<cv::Vec3f> build_vertex_normals_from_faces(
        const cv::Mat_<cv::Vec3f>& P,
        const vc::meshing::GridMesh& mesh,
        const cv::Mat1i& components,
        const cv::Mat1b& coarse_quad_clear)
{
    cv::Mat_<cv::Vec3f> nsum(P.size(), cv::Vec3f(0,0,0));
    for (const auto& f : mesh.faces) {
        if (!supported_face(components, coarse_quad_clear, mesh, f)) continue;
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

static bool surf_write_obj(QuadSurface *surf, const std::filesystem::path &out_fn, bool normalize_uv, bool align_grid, float keep_percent, bool clean_surface, float clean_sigma_k, InpaintMode inpaint_mode, QuadSurface *exclusion_source = nullptr)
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
    
    // The Koiter (K=0) solver assumes native ~2-voxel grid spacing and rejects
    // ineligible, unsafe, or deliberately excluded holes atomically, so it runs
    // before --keep.
    InteriorHoles skipped_koiter_holes;
    DeliberateExclusions exclusions;
    if (inpaint_mode == InpaintMode::Koiter) {
        if (!read_deliberate_exclusions(exclusion_source ? *exclusion_source : *surf, exclusions)) {
            return false;
        }
        if (!exclusions.mask.empty() && exclusions.mask.size() != points.size()) {
            std::cerr << "error: exclusion mask size differs from surface grid\n";
            return false;
        }
        if (exclusions.cells > 0) {
            for (int r = 0; r < points.rows; ++r) {
                for (int c = 0; c < points.cols; ++c) {
                    if (exclusions.mask(r, c)) {
                        points(r, c) = {-1.f, -1.f, -1.f};
                    }
                }
            }
        }
        const int filled = vc::core::util::inpaintSurfaceHolesKoiter(points, 50, exclusions.mask);
        if (filled > 0) {
            std::cerr << "warning: inpainted " << filled
                      << " invalid surface cell(s) at native resolution via Koiter (K=0) "
                      << "(inferred geometry; inspect against CT; pass --no-inpaint to disable)\n";
        }
        if (exclusions.cells > 0) {
            std::cerr << "warning: preserved " << exclusions.cells
                      << " deliberately excluded surface cell(s) (growth_exclusions/mask)\n";
        }
        skipped_koiter_holes = find_interior_holes(points, exclusions.mask);
        if (skipped_koiter_holes.components > 0) {
            std::cerr << "warning: Koiter inpainting left " << skipped_koiter_holes.components
                      << " interior hole(s) (" << skipped_koiter_holes.cells
                      << " cell(s)) open (ineligible or rejected by safety guards; no fallback to --inpaint)\n";
        }
    }

    cv::Mat1i components;
    cv::Mat1b coarse_quad_clear;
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
        // Explicit --inpaint permits inferred geometry after decimation.
        // Ordinary export and --inpaint-koiter may only join vertices that
        // belong to the same full-resolution mesh (post-Koiter for the latter),
        // and --inpaint-koiter must never bridge a skipped or excluded hole.
        if (inpaint_mode != InpaintMode::Ceres) {
            components = sampled_components(points, stride);
        }
        if (inpaint_mode == InpaintMode::Koiter) {
            cv::Mat1b coarse_blocked;
            if (!skipped_koiter_holes.mask.empty() && !exclusions.mask.empty()) {
                cv::bitwise_or(skipped_koiter_holes.mask, exclusions.mask, coarse_blocked);
            } else if (!skipped_koiter_holes.mask.empty()) {
                coarse_blocked = skipped_koiter_holes.mask;
            } else if (!exclusions.mask.empty()) {
                coarse_blocked = exclusions.mask;
            }
            if (!coarse_blocked.empty()) {
                coarse_quad_clear = coarse_quads_without_mask(coarse_blocked, stride);
            }
        }
        points = vc::meshing::decimateGrid(points, stride);
        float actual_ratio = float(points.rows * points.cols) / float(rows * cols);
        std::cout << "Decimation with ratio " << ratio << " (stride=" << stride << "): "
                  << "reduced to " << points.rows << " x " << points.cols
                  << " (" << (points.rows * points.cols) << " points, actual ratio: "
                  << std::fixed << std::setprecision(3) << actual_ratio << ")" << std::endl;
    }

    // Fill isolated interior holes that would otherwise create extra boundary
    // loops in the OBJ and break downstream flattening (SLIM goes NaN).
    if (inpaint_mode == InpaintMode::Ceres) {
        const int filled = vc::core::util::inpaintSurfaceHoles(points);
        if (filled > 0) {
            std::cerr << "warning: inpainted " << filled
                      << " invalid surface cell(s) from local neighbors "
                      << "(holes can break flattening; pass --no-inpaint to disable)\n";
        }
    }

    const auto mesh = vc::meshing::meshGrid(points);
    std::size_t removed = 0;
    if (!components.empty() || !coarse_quad_clear.empty()) {
        for (const auto& face : mesh.faces)
            removed += !supported_face(components, coarse_quad_clear, mesh, face);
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
            if (!supported_face(components, coarse_quad_clear, mesh, face)) continue;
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

    cv::Mat_<cv::Vec3f> normals = build_vertex_normals_from_faces(points, mesh, components, coarse_quad_clear);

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
        if (!supported_face(components, coarse_quad_clear, mesh, face)) return;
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
        std::cout << "usage: " << argv[0] << " <tiffxyz> <obj> [--normalize-uv] [--align-grid] [--keep=<p>] [--clean [K]] [--inpaint | --inpaint-koiter | --no-inpaint]\n"
                  << "       " << argv[0] << " --store <store> --surface <uuid> --name <obj-name> [--volume-uuid <id>] [options]\n"
                  << "  store mode writes the OBJ into the surface's artifact directory and prints obj: <path>\n"
                  << "  --volume-uuid <id> : store mode: export in that volume's voxels, through the store's view of the surface\n"
                  << "  --normalize-uv   : Normalize UVs to [0,1] range\n"
                  << "  --align-grid     : Align grid Z only (flatten Z per row)\n"
                  << "  --keep=<p>       : Percent of source points to keep (1..100). 100 = no decimation. One pass; stride = round(1/sqrt(p/100)).\n"
                  << "  --clean [K]      : Remove outlier points far from surface using robust distance threshold; K is sigma multiplier (default 5.0)\n"
                  << "  --inpaint        : Fill isolated invalid cells via Ceres-smoothness solve before emitting OBJ. Off by default.\n"
                  << "  --inpaint-koiter : Fill isolated interior holes at native resolution (before --keep) via geometry-only Koiter (K=0) solve. Skipped holes stay open (no fallback to --inpaint) and are not bridged by --keep. Off by default; cannot be combined with --inpaint.\n"
                  << "  --no-inpaint     : Legacy alias (inpaint is off by default now).\n";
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
    InpaintMode inpaint_mode = InpaintMode::None;
    bool saw_inpaint = false;
    bool saw_inpaint_koiter = false;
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
            saw_inpaint = true;
            inpaint_mode = InpaintMode::Ceres;
        } else if (arg == "--inpaint-koiter") {
            saw_inpaint_koiter = true;
            inpaint_mode = InpaintMode::Koiter;
        } else if (arg == "--no-inpaint") {
            inpaint_mode = InpaintMode::None;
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
    if (saw_inpaint && saw_inpaint_koiter) {
        std::cerr << "error: --inpaint and --inpaint-koiter cannot be combined\n";
        return EXIT_FAILURE;
    }
    if (store_options ? !positional.empty() || store_options->surfaces.size() != 1 || !store_options->name
                      : positional.size() != 2) {
        std::cerr << "error: give <tiffxyz> <obj>, or --store with one --surface and --name\n";
        usage();
        return EXIT_FAILURE;
    }

    std::unique_ptr<QuadSurface> surf;
    std::unique_ptr<QuadSurface> exclusion_surf;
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
            if (store_options->volume && inpaint_mode == InpaintMode::Koiter) {
                const auto& session = store->objects().session();
                const auto& attachment = store->objects().attachment();
                std::optional<vc::objects::PinnedObject> pin;
                bool identity = true;
                std::optional<vc::objects::CheckVolumeMappingOp> mapping;
                session->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                    const auto activeGeneration = reader.status().generation;
                    const auto head = reader.currentObject(vc::objects::util::canonicalUuid(uuid));
                    if (!head || !head->geometryRevision) {
                        throw std::runtime_error("not a stored surface: " + uuid);
                    }
                    const auto view = vc::objects::GeometrySnapshot(reader).viewTransformedAt(
                        *head, store_options->volume->volume, store_options->volume->scale);
                    identity = view.mapping() == vc::objects::VolumeAffine::identity();
                    mapping = view.checkMappingOperation();
                    surf = load_quad_from_store(reader, *head, true, &view);
                    exclusion_surf = load_quad_from_store(reader, *head, true);
                    pin = vc::objects::pinOf(attachment, *head, activeGeneration);
                });
                store->objects().noteRead(*pin, store_options->volume, identity, mapping);
                auto loader = store_channel_loader(session, attachment, *pin->geometryRevision);
                surf->setChannelLoader(loader);
                exclusion_surf->setChannelLoader(loader);
            } else {
                surf = store->load(uuid, true, store_options->volume);
            }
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

    if (!surf_write_obj(surf.get(), obj_path, normalize_uv, align_grid, keep_percent, clean_surface, clean_sigma_k, inpaint_mode, exclusion_surf.get())) {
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
