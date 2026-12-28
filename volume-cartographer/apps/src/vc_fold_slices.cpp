// vc_fold_slices <sign store> <ct root> <ct level> <out dir> <name> <mode> <x,y,z | random:<seed>>
// A labelling image for painting fold annotations: one CT slice through the centre, sampled from CT level <ct level>
// (2^level voxels per px). random:<seed>: a uniform random point of the volume box with CT > 0 there and >= 5000 strip
// samples within 1000 voxels (redrawn otherwise, at most 200 draws).
// mode z: slice normal = z.
// mode fit<sigma>: slice normal p = least eigenvector of sum w n n^T over the pass-1 sheet normals n of all strip
// samples, w = exp(-|x - c|^2 / 2 sigma^2) (within 3 sigma): the plane that holds the sheet normals, i.e. cuts the
// sheets at right angles, seen from the side. E.g. fit1000.
// Out: <name>.tif, 8-bit grey pages ct (JPEG) | fold | nofold | undefined (LZW; black, to paint white), cropped to the
// scroll (CT > 0). <name>.json: the plane, voxel (x y z) of pixel (col, row) = origin + col * px * u + row * px * v,
// level-0 voxels.
#include "FoldToolCommon.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <omp.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>

int main(int argc, char** argv)
{
    if (argc != 8) {
        std::cerr << "usage: vc_fold_slices store ct_root ct_level out_dir name z|fit<sigma> x,y,z|random:<seed>\n";
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    omp_set_num_threads(std::min(32, omp_get_max_threads()));
    const std::string store = argv[1], ctRoot = argv[2], out = argv[4], name = argv[5], mode = argv[6];
    const int level = std::stoi(argv[3]);
    const double PX = double(1 << level);
    auto ct = vcr::zarr::openArray(ctRoot + "/" + std::to_string(level), {});
    cv::Vec3d VOL;  // volume extent, level-0 voxels (x y z)
    for (int a = 0; a < 3; ++a) VOL[a] = double(ct.meta.shape[2 - a]) * PX;
    const std::string centreArg = argv[7];
    cv::Vec3d c;
    int draws = 0;
    if (centreArg.rfind("random:", 0) == 0) {
        std::mt19937_64 rng(std::stoull(centreArg.substr(7)));
        for (;; ++draws) {
            if (draws == 200) throw std::runtime_error("no centre with CT and strip samples in 200 draws");
            for (int a = 0; a < 3; ++a) c[a] = std::uniform_real_distribution<double>(0, VOL[a])(rng);
            const double zyx[3] = {c[2] / PX, c[1] / PX, c[0] / PX};
            float v = 0;
            ct.array->sample_linear(zyx, 1, ct.meta.type, false, &v);
            if (v <= 0) continue;
            const std::vector<double> pt{c[0], c[1], c[2]};
            const auto region = vc::fiber_tracer::stripRegion(pt, 1000.);
            const auto nearby = vc::fiber_tracer::readSignedStripField(store, std::nullopt, std::nullopt, &region, 32);
            std::size_t n = 0;
            for (const auto& f : nearby.samples)
                for (const auto& s : f) n += cv::norm(cv::Vec3d(s.point[0], s.point[1], s.point[2]) - c) <= 1000;
            if (n >= 5000) break;
        }
        std::cerr << "random centre " << c << " after " << draws + 1 << " draws, " << secs(t0) << " s\n";
    } else if (std::sscanf(centreArg.c_str(), "%lf,%lf,%lf", &c[0], &c[1], &c[2]) != 3)
        throw std::runtime_error("centre must be x,y,z or random:<seed>");

    // slice normal
    cv::Vec3d p(0, 0, 1);
    nlohmann::json fit = nullptr;
    if (mode.rfind("fit", 0) == 0) {
        const double sig = std::stod(mode.substr(3));
        const std::vector<double> centre{c[0], c[1], c[2]};
        const auto region = vc::fiber_tracer::stripRegion(centre, 3 * sig);
        const auto field = vc::fiber_tracer::readSignedStripField(store, std::nullopt, std::nullopt, &region, 32);
        cv::Matx33d S = cv::Matx33d::zeros();
        double W = 0;
        for (const auto& f : field.samples)
            for (const auto& s : f) {
                const cv::Vec3d d = cv::Vec3d(s.point[0], s.point[1], s.point[2]) - c;
                const double r2 = d.dot(d);
                if (r2 > 9 * sig * sig) continue;
                const double w = std::exp(-r2 / (2 * sig * sig));
                const cv::Vec3d n = cv::normalize(cv::Vec3d(s.normal[0], s.normal[1], s.normal[2]));
                S += w * n * n.t();
                W += w;
            }
        if (W <= 0) throw std::runtime_error("no strip samples within 3 sigma of the centre");
        cv::Matx31d ev;
        cv::Matx33d evec;
        cv::eigen(S * (1. / W), ev, evec);  // descending
        p = cv::Vec3d(evec(2, 0), evec(2, 1), evec(2, 2));
        fit = {{"sigma", sig}, {"weighted_mean_n_nT_eigenvalues", {ev(0), ev(1), ev(2)}},
               {"rms_cos_normal_to_slice_normal", std::sqrt(std::max(0., ev(2)))}};
        std::cerr << "fit sigma " << sig << ": n n^T eigenvalues " << ev(0) << " " << ev(1) << " " << ev(2)
                  << " (last = mean cos^2 of sheet normal vs slice normal), " << secs(t0) << " s\n";
    } else if (mode != "z")
        throw std::runtime_error("mode must be z or fit<sigma>");
    if (p[2] < 0) p = -p;
    // in-slice axes: u horizontal (perpendicular to z) unless the slice is ~ a z slice; v = p x u, pointing down in z
    cv::Vec3d u = std::abs(p[2]) > .99 ? cv::Vec3d(1, 0, 0) : cv::normalize(cv::Vec3d(0, 0, 1).cross(p));
    u = cv::normalize(u - u.dot(p) * p);
    cv::Vec3d v = p.cross(u);
    if (std::abs(p[2]) <= .99 && v[2] < 0) { v = -v; u = -u; }

    // extent: the volume box projected onto (u, v), then cropped to CT > 0
    double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
    for (int k = 0; k < 8; ++k) {
        const cv::Vec3d q = cv::Vec3d(k & 1 ? VOL[0] : 0, k & 2 ? VOL[1] : 0, k & 4 ? VOL[2] : 0) - c;
        const double a[2] = {q.dot(u), q.dot(v)};
        for (int i = 0; i < 2; ++i) { lo[i] = std::min(lo[i], a[i]); hi[i] = std::max(hi[i], a[i]); }
    }
    int cols = int(std::ceil((hi[0] - lo[0]) / PX)), rows = int(std::ceil((hi[1] - lo[1]) / PX));
    cv::Vec3d origin = c + lo[0] * u + lo[1] * v;
    cv::Mat raw = sampleCtPlane(ct, PX, origin, u, v, cols, rows);
    std::cerr << "CT sampled, " << secs(t0) << " s\n";
    // crop to the scroll, contrast p1..p99 of the nonzero CT
    const cv::Rect box = cv::boundingRect(raw > 0);
    if (box.empty()) throw std::runtime_error("the slice misses the scroll");
    const auto range = ctRange(raw);
    origin += (box.x * PX) * u + (box.y * PX) * v;
    raw = raw(box).clone();
    cols = box.width;
    rows = box.height;
    const cv::Mat g = ctGray(raw, range);
    cv::imwrite(out + "/" + name + ".jpg", g);
    const cv::Mat black = cv::Mat::zeros(rows, cols, CV_8U);
    writeLayers(out + "/" + name + ".tif", {g, black, black, black}, {"ct", "fold", "nofold", "undefined"},
                {COMPRESSION_JPEG, COMPRESSION_LZW, COMPRESSION_LZW, COMPRESSION_LZW});
    const nlohmann::json meta = {
        {"tif", name + ".tif"}, {"ct_root", ctRoot}, {"ct_level", level}, {"voxels_per_px", PX},
        {"width_px", cols}, {"height_px", rows}, {"centre", {c[0], c[1], c[2]}}, {"centre_arg", centreArg}, {"mode", mode},
        {"normal", {p[0], p[1], p[2]}}, {"u", {u[0], u[1], u[2]}}, {"v", {v[0], v[1], v[2]}}, {"fit", fit},
        {"pixel_to_voxel", "xyz = origin + col * voxels_per_px * u + row * voxels_per_px * v (level-0 voxels)"},
        {"origin", {origin[0], origin[1], origin[2]}}, {"pages", {"ct", "fold", "nofold", "undefined"}},
        {"sign_store", store}};
    std::ofstream(out + "/" + name + ".json") << meta.dump(2) << "\n";
    std::cerr << name << ": " << cols << " x " << rows << " px, normal " << p << ", " << secs(t0) << " s\n";
}
