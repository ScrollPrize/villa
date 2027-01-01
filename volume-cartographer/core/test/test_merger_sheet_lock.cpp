// Synthetic unit tests for Merger-Safe Sheet Lock and merger_warmup_gens in GrowPatch.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/tracer/Tracer.hpp"
#include "vc/tracer/CostFunctions.hpp"
#include "vc/core/types/Volume.hpp"
#include "vc/core/util/CudaSampling.hpp"
#include "vc/core/util/GridStore.hpp"
#include "vc/core/util/NormalGridVolume.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc_reader/array.hpp"
#include "vc_reader/zarr.hpp"
#include "support/TracerGeneration.hpp"

#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;

void set_env_var(const char* name, const char* value)
{
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

struct OmpThreadGuard {
    int prev = 0;
    explicit OmpThreadGuard(int num_threads)
    {
#ifdef _OPENMP
        prev = omp_get_max_threads();
        omp_set_num_threads(num_threads);
#else
        (void)num_threads;
#endif
    }
    ~OmpThreadGuard()
    {
#ifdef _OPENMP
        if (prev > 0) {
            omp_set_num_threads(prev);
        }
#endif
    }
};

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const std::string& prefix)
    {
        std::mt19937_64 rng(std::random_device{}());
        path = fs::temp_directory_path() / (prefix + "_" + std::to_string(rng()));
        fs::create_directories(path);
    }
    ~TempDirGuard()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string pad6_grid(int v)
{
    char b[16];
    std::snprintf(b, sizeof(b), "%06d.grid", v);
    return std::string(b);
}

void write_uint8_zarr(const fs::path& zarr_dir, int nz, int ny, int nx, const std::vector<uint8_t>& buf)
{
    fs::create_directories(zarr_dir / "0/0/0");
    {
        std::ofstream f(zarr_dir / ".zgroup");
        f << R"({"zarr_format": 2})";
    }
    {
        std::ofstream f(zarr_dir / ".zattrs");
        f << R"({"multiscales":[{"datasets":[{"path":"0"}]}]})";
    }
    {
        nlohmann::json za = {
            {"zarr_format", 2},
            {"shape", {nz, ny, nx}},
            {"chunks", {nz, ny, nx}},
            {"dtype", "|u1"},
            {"compressor", nullptr},
            {"fill_value", 0},
            {"order", "C"},
            {"filters", nullptr},
            {"dimension_separator", "/"}
        };
        std::ofstream f(zarr_dir / "0/.zarray");
        f << za.dump(2);
    }
    std::ofstream f(zarr_dir / "0/0/0/0", std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

void write_ng_metadata(const fs::path& ng_dir, int nz, int ny, int nx, double spiral_step)
{
    nlohmann::json meta = {
        {"format", "normal_grids"},
        {"sparse-volume", 1},
        {"grid-step", 32},
        {"spiral-step", spiral_step},
        {"output-spiral-step", spiral_step},
        {"volume_shape", {nz, ny, nx}},
        {"levels", {0}}
    };
    std::ofstream f(ng_dir / "metadata.json");
    f << meta.dump(2);
}

double sheet_b_z(double x)
{
    // Smooth Gaussian pinch from z=69 down to z=63.2 centered at x=128 (sigma=14)
    double d = (x - 128.0) / 14.0;
    return 69.0 - 5.8 * std::exp(-0.5 * d * d);
}

void write_y_junction_dataset(const fs::path& zarr_dir, const fs::path& ng_dir, int nz, int ny, int nx)
{
    std::vector<uint8_t> buf(static_cast<size_t>(nz) * ny * nx, 35);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                double da = std::abs(double(z) - 60.0);
                double db = std::abs(double(z) - sheet_b_z(double(x)));
                double val = 35.0;
                if (da < 2.2) val = std::max(val, 155.0 - 30.0 * da);
                if (db < 2.2) val = std::max(val, 155.0 - 30.0 * db);
                buf[(static_cast<size_t>(z) * ny + y) * nx + x] =
                    static_cast<uint8_t>(std::clamp(val, 0.0, 255.0));
            }
        }
    }
    write_uint8_zarr(zarr_dir, nz, ny, nx, buf);

    fs::create_directories(ng_dir / "xy");
    fs::create_directories(ng_dir / "xz");
    fs::create_directories(ng_dir / "yz");
    write_ng_metadata(ng_dir, nz, ny, nx, 16.0);

    std::vector<cv::Point> path_y_junction;
    for (int x = 16; x <= 116; x += 16) path_y_junction.emplace_back(x, 60);
    path_y_junction.emplace_back(132, 68);
    for (int x = 148; x <= 244; x += 16) path_y_junction.emplace_back(x, 69);

    std::vector<cv::Point> path_a_right;
    for (int x = 140; x <= 244; x += 16) path_a_right.emplace_back(x, 60);

    std::vector<cv::Point> path_b_left;
    for (int x = 16; x <= 116; x += 16) path_b_left.emplace_back(x, int(std::round(sheet_b_z(x))));

    for (int y = 0; y < ny; ++y) {
        vc::core::util::GridStore gs(cv::Rect(0, 0, nx, nz), 32);
        gs.add(path_y_junction);
        gs.add(path_a_right);
        gs.add(path_b_left);
        gs.save((ng_dir / "xz" / pad6_grid(y)).string(), {.verify_reload = false});
    }

    for (int x = 0; x < nx; ++x) {
        vc::core::util::GridStore gs(cv::Rect(0, 0, ny, nz), 32);
        std::vector<cv::Point> pa, pb;
        int zb = int(std::round(sheet_b_z(x)));
        for (int y = 16; y <= ny - 16; y += 16) {
            if (x < 118 || x > 138) pa.emplace_back(y, 60);
            pb.emplace_back(y, zb);
        }
        if (pa.size() >= 2) gs.add(pa);
        if (pb.size() >= 2) gs.add(pb);
        gs.save((ng_dir / "yz" / pad6_grid(x)).string(), {.verify_reload = false});
    }

    vc::core::util::GridStore empty_xy(cv::Rect(0, 0, nx, ny), 32);
    for (int z = 0; z < nz; ++z) {
        empty_xy.save((ng_dir / "xy" / pad6_grid(z)).string(), {.verify_reload = false});
    }
}

struct YJunctionStats {
    int total_valid = 0;
    int past_merger = 0;
    int on_sheet_a = 0;
    int on_sheet_b = 0;
    double mean_z_past = 0.0;
};

YJunctionStats eval_y_junction(const QuadSurface* surf)
{
    YJunctionStats st;
    const auto& pts = *surf->rawPointsPtr();
    double sum_z = 0.0;
    for (int r = 0; r < pts.rows; ++r) {
        for (int c = 0; c < pts.cols; ++c) {
            const cv::Vec3f& p = pts(r, c);
            if (p[0] < 0.0f) continue;
            st.total_valid++;
            if (p[0] >= 150.0f && p[0] <= 230.0f) {
                st.past_merger++;
                sum_z += p[2];
                if (std::abs(p[2] - 60.0f) < 2.5f) st.on_sheet_a++;
                if (std::abs(p[2] - 69.0f) < 3.0f) st.on_sheet_b++;
            }
        }
    }
    if (st.past_merger > 0) st.mean_z_past = sum_z / st.past_merger;
    return st;
}

double tilted_sheet_z(double x)
{
    return 96.0 + (x - 128.0) * std::tan(35.0 * kPi / 180.0);
}

void write_tilted_sheet_dataset(const fs::path& zarr_dir, const fs::path& ng_dir, int nz, int ny, int nx)
{
    const double cos_tilt = std::cos(35.0 * kPi / 180.0);
    const double tan_tilt = std::tan(35.0 * kPi / 180.0);
    std::vector<uint8_t> buf(static_cast<size_t>(nz) * ny * nx, 35);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                double d_perp = std::abs(double(z) - tilted_sheet_z(double(x))) * cos_tilt;
                double val = 35.0;
                if (d_perp < 2.2) {
                    val = std::max(val, 155.0 - 30.0 * d_perp);
                }
                buf[(static_cast<size_t>(z) * ny + y) * nx + x] =
                    static_cast<uint8_t>(std::clamp(val, 0.0, 255.0));
            }
        }
    }
    write_uint8_zarr(zarr_dir, nz, ny, nx, buf);

    fs::create_directories(ng_dir / "xy");
    fs::create_directories(ng_dir / "xz");
    fs::create_directories(ng_dir / "yz");
    write_ng_metadata(ng_dir, nz, ny, nx, 12.0);

    // XZ slices: tilted line z(x)
    std::vector<cv::Point> xz_line;
    for (int x = 12; x <= nx - 12; x += 10) {
        int z = int(std::round(tilted_sheet_z(double(x))));
        if (z >= 4 && z < nz - 4) {
            xz_line.emplace_back(x, z);
        }
    }
    for (int y = 0; y < ny; ++y) {
        vc::core::util::GridStore gs(cv::Rect(0, 0, nx, nz), 32);
        if (xz_line.size() >= 2) gs.add(xz_line);
        gs.save((ng_dir / "xz" / pad6_grid(y)).string(), {.verify_reload = false});
    }

    // YZ slices: horizontal line at z_true(x)
    for (int x = 0; x < nx; ++x) {
        vc::core::util::GridStore gs(cv::Rect(0, 0, ny, nz), 32);
        int z = int(std::round(tilted_sheet_z(double(x))));
        if (z >= 4 && z < nz - 4) {
            std::vector<cv::Point> py;
            for (int y = 12; y <= ny - 12; y += 12) {
                py.emplace_back(y, z);
            }
            if (py.size() >= 2) gs.add(py);
        }
        gs.save((ng_dir / "yz" / pad6_grid(x)).string(), {.verify_reload = false});
    }

    // XY slices: vertical line at x_at_z
    for (int z = 0; z < nz; ++z) {
        vc::core::util::GridStore gs(cv::Rect(0, 0, nx, ny), 32);
        int x_at_z = int(std::round(128.0 + (double(z) - 96.0) / tan_tilt));
        if (x_at_z >= 12 && x_at_z <= nx - 12) {
            std::vector<cv::Point> px;
            for (int y = 12; y <= ny - 12; y += 12) {
                px.emplace_back(x_at_z, y);
            }
            if (px.size() >= 2) gs.add(px);
        }
        gs.save((ng_dir / "xy" / pad6_grid(z)).string(), {.verify_reload = false});
    }
}

struct TiltedStats {
    int valid_count = 0;
    int on_sheet_count = 0;
    double on_sheet_frac = 0.0;
    double mean_abs_dz = 0.0;
};

TiltedStats eval_tilted(const QuadSurface* surf)
{
    TiltedStats st;
    const auto& pts = *surf->rawPointsPtr();
    double sum_abs_dz = 0.0;
    for (int r = 0; r < pts.rows; ++r) {
        for (int c = 0; c < pts.cols; ++c) {
            const cv::Vec3f& p = pts(r, c);
            if (p[0] < 0.0f) continue;
            st.valid_count++;
            double dz = std::abs(double(p[2]) - tilted_sheet_z(double(p[0])));
            sum_abs_dz += dz;
            if (dz <= 2.0) st.on_sheet_count++;
        }
    }
    if (st.valid_count > 0) {
        st.on_sheet_frac = static_cast<double>(st.on_sheet_count) / static_cast<double>(st.valid_count);
        st.mean_abs_dz = sum_abs_dz / static_cast<double>(st.valid_count);
    }
    return st;
}

}  // namespace

TEST_CASE("merger sheet lock prevents Y-junction sheet jump while disabled preserves baseline")
{
    OmpThreadGuard omp_guard(1);
    set_env_var("VC_GROWPATCH_RNG_SEED", "42");
    TempDirGuard tmp("vc_test_merger_lock");

    const int nz = 128, ny = 256, nx = 256;
    fs::path zarr_dir = tmp.path / "ct.zarr";
    fs::path ng_dir = tmp.path / "normal_grids";
    write_y_junction_dataset(zarr_dir, ng_dir, nz, ny, nx);

    vcr::cache::configureProcessCaches({.memoryBytes = size_t(256ULL * 1024 * 1024)});
    auto volume = Volume::New(zarr_dir);
    auto level0 = std::make_shared<vcr::zarr::OpenedArray>(volume->openLevel(0));
    (void)vc::cuda::toolReader(*level0);
    vcr::Array& arr_ref = *level0->array;

    cv::Mat_<cv::Vec3f> seed_pts(4, 4, cv::Vec3f(-1, -1, -1));
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            seed_pts(r, c) = cv::Vec3f(44.0f + 16.0f * c, 104.0f + 16.0f * r, 60.0f);
        }
    }

    auto run_case = [&](bool enable_ml, int rng_seed = 42) -> std::unique_ptr<QuadSurface> {
        set_env_var("VC_GROWPATCH_RNG_SEED", std::to_string(rng_seed).c_str());
        QuadSurface seed_copy(seed_pts.clone(), {1.0f / 16.0f, 1.0f / 16.0f});
        nlohmann::json params = {
            {"normal_grid_path", ng_dir.string()},
            {"step_size", 16.0},
            {"voxelsize", 9.362},
            {"min_area_cm", 0.0},
            {"thread_limit", 1},
            {"grow_steps", 12},
            {"grow_extra_cols", 12},
            {"grow_extra_rows", 2},
            {"x_min", 20}, {"x_max", 236},
            {"y_min", 24}, {"y_max", 232},
            {"z_min", 10}, {"z_max", 118},
            {"snap_weight", 0.5},
            {"normal_weight", 10.0},
            {"merger_lock_enable", enable_ml},
            {"merger_max_snap_dist", 3.5},
            {"merger_max_seg_turn_deg", 20.0},
            {"merger_max_bend_deg", 12.0},
            {"merger_max_normal_jump_vx", 3.8},
            {"merger_extrap_deadzone_vx", 1.2},
            {"merger_extrap_weight", 0.6},
            {"merger_ct_gap_enable", true},
            {"merger_ct_sheet_min", 100.0},
            {"merger_ct_gap_drop", 40.0}
        };
        return std::unique_ptr<QuadSurface>(
            tracer(arr_ref, 1.0f, cv::Vec3f(60, 128, 60), params, 9.362f, &seed_copy));
    };

    // Order 1: locked first from fresh RNG state (previously jumped onto sheet B on macOS/Ubuntu)
    auto m1_first_surf = run_case(true);
    YJunctionStats m1_first = eval_y_junction(m1_first_surf.get());
    REQUIRE(m1_first_surf->meta.contains("merger_lock_stats"));
    CHECK(m1_first_surf->meta["merger_lock_stats"]["warmup_gens"].get<int>() == 0);
    REQUIRE(m1_first.past_merger >= 10);
    CHECK(static_cast<double>(m1_first.on_sheet_a) / static_cast<double>(m1_first.past_merger) >= 0.98);
    CHECK(m1_first.on_sheet_b == 0);
    CHECK(std::abs(m1_first.mean_z_past - 60.0) < 1.0);

    // Order 2: baseline first, then locked from identical re-seeded RNG state
    auto b0_surf = run_case(false);
    YJunctionStats b0 = eval_y_junction(b0_surf.get());
    CHECK_FALSE(b0_surf->meta.contains("merger_lock_stats"));
    CHECK(b0.on_sheet_b > 0);

    auto m1_after_b0_surf = run_case(true);
    YJunctionStats m1_after_b0 = eval_y_junction(m1_after_b0_surf.get());
    REQUIRE(m1_after_b0_surf->meta.contains("merger_lock_stats"));
    CHECK(m1_after_b0.past_merger == m1_first.past_merger);
    CHECK(m1_after_b0.on_sheet_a == m1_first.on_sheet_a);
    CHECK(m1_after_b0.on_sheet_b == 0);
    CHECK(std::abs(m1_after_b0.mean_z_past - m1_first.mean_z_past) < 1e-6);

    // Regression across additional seeds that previously triggered sheet jumps
    for (int extra_seed : {0, 2, 10, 69}) {
        auto ms = run_case(true, extra_seed);
        YJunctionStats st = eval_y_junction(ms.get());
        REQUIRE(st.past_merger >= 10);
        CHECK(static_cast<double>(st.on_sheet_a) / static_cast<double>(st.past_merger) >= 0.98);
        CHECK(st.on_sheet_b == 0);
        CHECK(std::abs(st.mean_z_past - 60.0) < 1.0);
    }
    set_env_var("VC_GROWPATCH_RNG_SEED", "42");
}

TEST_CASE("TracerControl stops growth and keeps the surface")
{
    OmpThreadGuard omp_guard(1);
    set_env_var("VC_GROWPATCH_RNG_SEED", "42");
    TempDirGuard tmp("vc_test_tracer_control");
    write_y_junction_dataset(tmp.path / "ct.zarr", tmp.path / "normal_grids", 128, 256, 256);
    vcr::cache::configureProcessCaches({.memoryBytes = size_t(256ULL * 1024 * 1024)});
    auto volume = Volume::New(tmp.path / "ct.zarr");
    auto level0 = std::make_shared<vcr::zarr::OpenedArray>(volume->openLevel(0));
    (void)vc::cuda::toolReader(*level0);

    cv::Mat_<cv::Vec3f> seed(4, 4);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            seed(r, c) = cv::Vec3f(44.0f + 16.0f * c, 104.0f + 16.0f * r, 60.0f);

    auto grow = [&](int steps, TracerControl* control) {
        QuadSurface start(seed.clone(), {1.0f / 16.0f, 1.0f / 16.0f});
        const nlohmann::json params = {
            {"normal_grid_path", (tmp.path / "normal_grids").string()},
            {"step_size", 16.0}, {"voxelsize", 9.362}, {"thread_limit", 1}, {"grow_steps", steps},
            {"grow_extra_cols", 12}, {"grow_extra_rows", 12},
            {"x_min", 20}, {"x_max", 236}, {"y_min", 24}, {"y_max", 232}, {"z_min", 10}, {"z_max", 118}};
        return std::unique_ptr<QuadSurface>(tracer(*level0->array, 1.0f, cv::Vec3f(60, 128, 60), params, 9.362f,
                                                   &start, "", {}, PointCollections(), nullptr, control));
    };
    auto valid = [](const QuadSurface& surf) { return eval_y_junction(&surf).total_valid; };

    TracerControl untouched;
    auto full = grow(8, &untouched);
    CHECK(full->meta["stop_reason"] == "generations");
    CHECK(untouched.generations_done == 8);
    CHECK_FALSE(untouched.requestStop());
    CHECK(valid(*full) == valid(*grow(8, nullptr)));

    TracerControl before;
    REQUIRE(before.requestStop());
    CHECK_FALSE(before.requestStop());
    auto none = grow(8, &before);
    CHECK(none->meta["stop_reason"] == "stopped");
    CHECK(before.generations_done == 0);
    CHECK(valid(*none) == 16);

    TracerControl during;
    std::unique_ptr<QuadSurface> part;
    {
        const vc::test::OnTracerGeneration third(3, [&] { during.requestStop(); });
        part = grow(8, &during);
    }
    CHECK(part->meta["stop_reason"] == "stopped");
    CHECK(during.generations_done == 2);
    CHECK(valid(*part) > 16);
    CHECK(valid(*part) < valid(*full));
    // Only the two whole generations are there, vertex by vertex.
    const auto two = grow(2, nullptr);
    REQUIRE(part->rawPointsPtr()->size() == two->rawPointsPtr()->size());
    CHECK(cv::norm(*part->rawPointsPtr(), *two->rawPointsPtr(), cv::NORM_INF) == 0.0);
}

TEST_CASE("cached snap rechecks turn limit across cached hits and misses")
{
    TempDirGuard tmp("vc_test_snap_cache_turn");
    fs::path ng_dir = tmp.path / "normal_grids";
    fs::create_directories(ng_dir / "xy");
    fs::create_directories(ng_dir / "xz");
    fs::create_directories(ng_dir / "yz");
    write_ng_metadata(ng_dir, 64, 64, 64, 20.0);

    vc::core::util::GridStore gs(cv::Rect(0, 0, 64, 64), 32);
    gs.add(std::vector<cv::Point>{{0, 20}, {20, 20}, {40, 20}});
    for (int z = 0; z < 64; ++z) {
        gs.save((ng_dir / "xy" / pad6_grid(z)).string(), {.verify_reload = false});
    }

    vc::core::util::NormalGridVolume ngv(ng_dir.string(), 0);
    const double cos_22 = std::cos(22.0 * kPi / 180.0);

    auto eval_snap = [&](const NormalConstraintPlane& cost, double x1, double y1) -> double {
        // Plane 0 (XY, z=10): quad with pA=(x1,y1,10), pC=(24,16.1,10), pB1/pB2 straddling z=10
        // so plane intersection pE equals pC=(24,16.1,10), giving edge pA->pE = (x1,y1)->(24,16.1).
        // With angle_weight = 0.5 * (1 - nz^2) = 0.5 (vertical quad normal in XY), residual = 0.5 * snap.
        const double pA[3]  = {x1,   y1,   10.0};
        const double pB1[3] = {24.0, 16.1, 20.0};
        const double pB2[3] = {x1,   y1,   0.0};
        const double pC[3]  = {24.0, 16.1, 10.0};
        double residual = -1.0;
        REQUIRE(cost(pA, pB1, pB2, pC, &residual));
        return residual;
    };

    // 1) Cached hit -> turn-limit violation (21.53 deg -> 22.73 deg within cache_radius_snap_=1.0)
    //    and cached miss -> valid angle (22.73 deg -> 21.53 deg) on the SAME evaluator.
    NormalConstraintPlane reused(ngv, /*plane_idx=*/0, /*w_normal=*/0.0, /*w_snap=*/1.0,
                                 /*direction_aware=*/false, /*z_min=*/-1, /*z_max=*/-1,
                                 /*invert_dir=*/false, /*snap_search_range=*/4.0,
                                 /*max_snap_seg_turn_cos=*/cos_22, /*coast_on_no_snap=*/true);
    const double r_valid_1 = eval_snap(reused, 6.0, 23.20);   // 21.53 deg (< 22 deg) -> snap active
    const double r_over    = eval_snap(reused, 6.0, 23.64);   // 22.73 deg (> 22 deg) -> must reject (0.0)
    const double r_valid_2 = eval_snap(reused, 6.0, 23.20);   // back to 21.53 deg -> must re-enable snap

    NormalConstraintPlane fresh_over(ngv, 0, 0.0, 1.0, false, -1, -1, false, 4.0, cos_22, true);
    const double r_fresh_over = eval_snap(fresh_over, 6.0, 23.64);
    const double r_fresh_back = eval_snap(fresh_over, 6.0, 23.20);

    // angle_weight = 0.5 for a vertical quad in XY; raw snapping_loss at (6,23.20)->(24,16.1) is 0.99500
    CHECK(std::abs(r_valid_1 - 0.5 * 0.995) < 1e-4);
    CHECK(r_over == doctest::Approx(0.0));
    CHECK(r_fresh_over == doctest::Approx(0.0));
    CHECK(std::abs(r_valid_2 - r_valid_1) < 1e-9);
    CHECK(std::abs(r_fresh_back - r_valid_1) < 1e-9);
}

TEST_CASE("merger_lock_enable explicitly rejects neural_socket, projection, and streamline")
{
    TempDirGuard tmp("vc_test_merger_unsupported_reject");
    fs::path zarr_dir = tmp.path / "ct.zarr";
    std::vector<uint8_t> buf(32 * 32 * 32, 128);
    write_uint8_zarr(zarr_dir, 32, 32, 32, buf);

    vcr::cache::configureProcessCaches({.memoryBytes = size_t(64ULL * 1024 * 1024)});
    auto volume = Volume::New(zarr_dir);
    auto level0 = std::make_shared<vcr::zarr::OpenedArray>(volume->openLevel(0));
    (void)vc::cuda::toolReader(*level0);
    vcr::Array& arr_ref = *level0->array;

    auto expect_merger_lock_reject = [&](const nlohmann::json& params, const std::string& expected_substr) {
        bool threw = false;
        try {
            (void)tracer(arr_ref, 1.0f, cv::Vec3f(16, 16, 16), params, 9.362f, nullptr);
        } catch (const std::invalid_argument& e) {
            threw = true;
            const std::string msg = e.what();
            CHECK(msg.find("merger_lock_enable") != std::string::npos);
            CHECK(msg.find(expected_substr) != std::string::npos);
        }
        CHECK(threw);
    };

    expect_merger_lock_reject({
        {"merger_lock_enable", true},
        {"neural_socket", (tmp.path / "unused_neural.sock").string()},
        {"generations", 2}
    }, "neural_socket");

    expect_merger_lock_reject({
        {"merger_lock_enable", true},
        {"growth_method", "projection"},
        {"generations", 2}
    }, "projection");

    expect_merger_lock_reject({
        {"merger_lock_enable", true},
        {"growth_method", "streamline"},
        {"generations", 2}
    }, "streamline");
}

TEST_CASE("merger_warmup_gens allows pure single-point seed on tilted sheet")
{
    OmpThreadGuard omp_guard(1);
    set_env_var("VC_GROWPATCH_RNG_SEED", "42");
    TempDirGuard tmp("vc_test_merger_warmup");

    const int nz = 192, ny = 256, nx = 256;
    fs::path zarr_dir = tmp.path / "ct.zarr";
    fs::path ng_dir = tmp.path / "normal_grids";
    write_tilted_sheet_dataset(zarr_dir, ng_dir, nz, ny, nx);

    vcr::cache::configureProcessCaches({.memoryBytes = size_t(256ULL * 1024 * 1024)});
    auto volume = Volume::New(zarr_dir);
    auto level0 = std::make_shared<vcr::zarr::OpenedArray>(volume->openLevel(0));
    (void)vc::cuda::toolReader(*level0);
    vcr::Array& arr_ref = *level0->array;

    auto make_params = [&](bool enable_ml, int warmup_override = -1) {
        nlohmann::json params = {
            {"normal_grid_path", ng_dir.string()},
            {"step_size", 12.0},
            {"voxelsize", 9.362},
            {"min_area_cm", 0.0},
            {"thread_limit", 1},
            {"generations", 12},
            {"x_min", 16}, {"x_max", 240},
            {"y_min", 16}, {"y_max", 240},
            {"z_min", 10}, {"z_max", 182},
            {"snap_weight", 0.5},
            {"normal_weight", 10.0},
            {"merger_lock_enable", enable_ml},
            {"merger_max_snap_dist", 3.5},
            {"merger_max_seg_turn_deg", 20.0},
            {"merger_max_bend_deg", 12.0},
            {"merger_max_normal_jump_vx", 3.8},
            {"merger_extrap_deadzone_vx", 1.2},
            {"merger_extrap_weight", 0.6},
            {"merger_ct_gap_enable", true},
            {"merger_ct_sheet_min", 100.0},
            {"merger_ct_gap_drop", 40.0}
        };
        if (warmup_override >= 0) {
            params["merger_warmup_gens"] = warmup_override;
        }
        return params;
    };

    // Run A: merger_lock_enable=true with omitted merger_warmup_gens (defaults to 4 for --seed)
    {
        auto surf_warmup = std::unique_ptr<QuadSurface>(
            tracer(arr_ref, 1.0f, cv::Vec3f(128.0f, 128.0f, 96.0f), make_params(true), 9.362f, nullptr));
        TiltedStats st_warmup = eval_tilted(surf_warmup.get());
        REQUIRE(surf_warmup->meta.contains("merger_lock_stats"));
        CHECK(surf_warmup->meta["merger_lock_stats"]["warmup_gens"].get<int>() == 4);
        CHECK(st_warmup.valid_count >= 100);
        CHECK(st_warmup.on_sheet_frac >= 0.95);
        CHECK(st_warmup.mean_abs_dz < 1.5);

        // Run B: merger_lock_enable=true with merger_warmup_gens=0 (fails to track 35-deg sheet)
        auto surf_nowarmup = std::unique_ptr<QuadSurface>(
            tracer(arr_ref, 1.0f, cv::Vec3f(128.0f, 128.0f, 96.0f), make_params(true, 0), 9.362f, nullptr));
        TiltedStats st_nowarmup = eval_tilted(surf_nowarmup.get());
        REQUIRE(surf_nowarmup->meta.contains("merger_lock_stats"));
        CHECK(surf_nowarmup->meta["merger_lock_stats"]["warmup_gens"].get<int>() == 0);
        CHECK((st_nowarmup.mean_abs_dz > 5.0 ||
               st_nowarmup.on_sheet_count < st_warmup.valid_count / 2 ||
               st_nowarmup.valid_count < st_warmup.valid_count / 2));
    }

    // Run C: merger_lock_enable=false baseline works identically
    {
        auto surf_base = std::unique_ptr<QuadSurface>(
            tracer(arr_ref, 1.0f, cv::Vec3f(128.0f, 128.0f, 96.0f), make_params(false), 9.362f, nullptr));
        TiltedStats st_base = eval_tilted(surf_base.get());
        CHECK_FALSE(surf_base->meta.contains("merger_lock_stats"));
        CHECK(st_base.valid_count >= 100);
        CHECK(st_base.mean_abs_dz < 1.5);
    }
}
