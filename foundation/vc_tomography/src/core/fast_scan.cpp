#include "vc_tomography/fast_scan.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <memory>
#include <numbers>
#include <numeric>
#include <sstream>
#include <thread>

#include "common/accumulate_core.hpp"
#include "io/json.hpp"
#include "vc_tomography/helical.hpp"
#include "vc_tomography/projection_subset.hpp"
#include "vc_tomography/raw_reader.hpp"

namespace vc_tomography {
namespace fs = std::filesystem;
namespace {

double sinc(double x) { return x == 0 ? 1. : std::sin(std::numbers::pi * x) / (std::numbers::pi * x); }

// Unit noise of a frame's rows, by the numbers of noise splitting (accumulate_core.hpp)
class NoiseField {
  public:
    NoiseField(const DetectorNoise& n, std::uint32_t key, int cols) : cols_(cols), gain_(cols) {
        if (n.gain.empty() || !(n.floor >= 0) || !std::isfinite(n.floor)) throw Error("fast scan: the noise needs a gain and a floor of 0 or more");
        for (float g : n.gain)
            if (!(g >= 0) || !std::isfinite(g)) throw Error("fast scan: the noise's gain must be 0 or more");
        const int groups = static_cast<int>(n.gain.size());
        for (int c = 0; c < cols; ++c) {
            const double p = std::clamp((c + .5) / cols * groups - .5, 0., groups - 1.);
            const int i = std::min(static_cast<int>(p), std::max(groups - 2, 0));
            gain_[c] = static_cast<float>(groups == 1 ? n.gain[0] : n.gain[i] + (p - i) * (n.gain[i + 1] - n.gain[i]));
        }
        floor_ = n.floor;
        view_.split_key = key;
        float total = 1;
        for (int i = 0; i < 2; ++i) {
            if (!(n.smooth_share[i] >= 0) || (n.smooth_share[i] > 0 && !(n.smooth_spacing[i] >= 1 && n.smooth_spacing[i] <= 1024)))
                throw Error("fast scan: the noise's smooth part needs a share of 0 or more and a spacing of 1 to 1024 pixels");
            view_.split_amp[i] = std::sqrt(n.smooth_share[i]), view_.split_spacing[i] = n.smooth_spacing[i], total += n.smooth_share[i];
        }
        view_.split_norm = 1 / std::sqrt(total);
    }
    float variance(float signal, int col) const { return gain_[col] * std::max(signal, 0.f) + floor_; }
    float photon(float signal, int col) const { return gain_[col] * std::max(signal, 0.f); }
    float floor() const { return floor_; }
    // the same numbers as split_number(view, frame, r, c, pixel), the lattice evaluated once
    void rows(std::uint32_t frame, int r0, int r1, std::vector<float>& out) const {
        const int nr = r1 - r0;
        out.resize(static_cast<std::size_t>(nr) * cols_);
        for (int r = 0; r < nr; ++r)
            for (int c = 0; c < cols_; ++c)
                out[static_cast<std::size_t>(r) * cols_ + c] = accum_core::split_normal(view_, frame, static_cast<std::size_t>(r0 + r) * cols_ + c);
        bool any = false;
        for (int k = 0; k < 2; ++k) {
            if (view_.split_amp[k] == 0) continue;
            any = true;
            const float step = view_.split_spacing[k];
            const int iy0 = static_cast<int>(std::floor(r0 / step)), ny = static_cast<int>(std::floor((r1 - 1) / step)) - iy0 + 4;
            const int nx = static_cast<int>(std::floor((cols_ - 1) / step)) + 4;
            std::vector<float> node(static_cast<std::size_t>(ny) * nx), line(nx);
            for (int i = 0; i < ny; ++i)
                for (int j = 0; j < nx; ++j) node[static_cast<std::size_t>(i) * nx + j] = accum_core::split_node(view_, frame, static_cast<std::uint32_t>(k), iy0 + i, j);
            std::vector<int> at(cols_);
            std::vector<float> wx(static_cast<std::size_t>(cols_) * 4);
            for (int c = 0; c < cols_; ++c) {
                const float g = static_cast<float>(c) / step;
                at[c] = static_cast<int>(std::floor(g));
                accum_core::split_spline(g - std::floor(g), &wx[static_cast<std::size_t>(c) * 4]);
            }
            const float amp = view_.split_amp[k] * accum_core::kSplitSplineNorm;
            for (int r = 0; r < nr; ++r) {
                const float g = static_cast<float>(r0 + r) / step;
                float wy[4];
                accum_core::split_spline(g - std::floor(g), wy);
                const float* n = &node[static_cast<std::size_t>(static_cast<int>(std::floor(g)) - iy0) * nx];
                for (int j = 0; j < nx; ++j) line[j] = wy[0] * n[j] + wy[1] * n[nx + j] + wy[2] * n[2 * nx + j] + wy[3] * n[3 * nx + j];
                float* o = &out[static_cast<std::size_t>(r) * cols_];
                for (int c = 0; c < cols_; ++c) {
                    const float *w = &wx[static_cast<std::size_t>(c) * 4], *l = &line[at[c]];
                    o[c] += amp * (w[0] * l[0] + w[1] * l[1] + w[2] * l[2] + w[3] * l[3]);
                }
            }
        }
        if (any)
            for (float& v : out) v *= view_.split_norm;
    }

  private:
    int cols_;
    std::vector<float> gain_;
    float floor_ = 0;
    AccumScanView view_{};
};

struct Shares {  // of the noise to add
    double shared = 0, own_photon = 0, own_floor = 0;
};

void write_views(const calibration::Scan& scan, const FrameRows& rows, const std::string& root, const std::string& output, const std::vector<float>& dark,
                 const std::vector<std::int64_t>& views, const DetectorNoise& noise, std::uint32_t seed, int threads, const Shares& add,
                 const AttenuationCorrection& correction, const FastScanProgress& progress, FastScanRecord& record) {
    const calibration::FrameList& list = scan.projections;
    const std::size_t cols = static_cast<std::size_t>(scan.cols);
    if (scan.dtype != "uint16") throw Error("fast scan: expected uint16 frames, not " + scan.dtype);
    if (rows.size() != list.size()) throw Error("fast scan: the rows on disk do not match the scan's projections");
    if (dark.size() != static_cast<std::size_t>(scan.rows) * cols) throw Error("fast scan: the dark does not match the detector");
    if (views.empty()) throw Error("fast scan: no views");
    if (correction.values && correction.first_row.size() != views.size()) throw Error("fast scan: the correction needs a first row for every view");
    for (std::size_t i = 0; i < views.size(); ++i) {
        if (views[i] < 0 || views[i] >= static_cast<std::int64_t>(rows.size()) || (i && views[i] <= views[i - 1]))
            throw Error("fast scan: the views must be increasing projections of the scan");
        const auto [lo, hi] = rows[views[i]];
        if (!(0 <= lo && lo < hi && hi <= scan.rows)) throw Error("fast scan: view " + std::to_string(views[i]) + " is not on disk");
    }
    const auto copy_of = [&](const std::string& path) {
        const fs::path below = fs::weakly_canonical(path).lexically_relative(fs::weakly_canonical(root));
        if (below.empty() || *below.begin() == "..") throw Error("fast scan: " + path + " is not below " + root);
        const fs::path to = fs::path(output) / below;
        if (fs::exists(to)) throw Error("fast scan: " + to.string() + " exists");
        fs::create_directories(to.parent_path());
        return to;
    };
    const fs::path master = copy_of(scan.master);
    std::vector<std::int64_t> frames(list.files.size(), 0);
    for (std::size_t i = 0; i < list.size(); ++i) frames[list.file_index[i]] = std::max<std::int64_t>(frames[list.file_index[i]], list.frame_index[i] + 1);
    std::map<int, std::unique_ptr<UncompressedFrameWriter>> writers;
    for (std::int64_t v : views) {
        auto& w = writers[list.file_index[v]];
        if (!w) w = std::make_unique<UncompressedFrameWriter>(copy_of(list.files[list.file_index[v]]).string(), list.dataset, frames[list.file_index[v]], scan.rows, scan.cols, "uint16", true);
    }
    fs::copy_file(scan.master, master);

    RawReader reader(list.files, list.dataset, scan.rows, scan.cols);
    const NoiseField shared_noise(noise, seed * 0x9e3779b1U ^ 0x5ca1ab1eU, scan.cols), own_noise(noise, seed * 0x9e3779b1U ^ 0x0ddba110U, scan.cols);
    std::atomic<std::size_t> next{0}, done{0};
    std::atomic<std::int64_t> clipped{0};
    std::mutex report;
    std::exception_ptr failed;
    const auto work = [&] {
        std::vector<std::uint16_t> raw, counts;
        std::vector<float> mean, extra, z;
        std::vector<std::int32_t> file, frame, row;
        for (;;) {
            const std::size_t i = next++;
            if (i >= views.size()) return;
            const std::int64_t view = views[i];
            // the neighbours on disk (at a band's ends some are not), over the rows they all hold
            std::vector<std::pair<std::int64_t, float>> used;
            double total = 0;
            int lo = rows[view].first, hi = rows[view].second;
            for (const auto& [k, w] : record.weights) {
                const std::int64_t f = view + k;
                if (f < 0 || f >= static_cast<std::int64_t>(rows.size()) || rows[f].first >= rows[f].second) continue;
                used.emplace_back(f, static_cast<float>(w)), total += w;
                lo = std::max(lo, rows[f].first), hi = std::min(hi, rows[f].second);
            }
            if (lo >= hi) throw Error("fast scan: the frames of view " + std::to_string(view) + " have no rows in common");
            const std::size_t n = static_cast<std::size_t>(hi - lo) * cols;
            file.clear(), frame.clear(), row.assign(used.size(), lo);
            for (const auto& u : used) file.push_back(list.file_index[u.first]), frame.push_back(list.frame_index[u.first]);
            raw.resize(n * used.size());
            reader.read_rows(file.data(), frame.data(), row.data(), used.size(), hi - lo, raw.data(), 1);
            mean.assign(n, 0.f), extra.assign(n, 0.f), counts.resize(n);
            const float* d = &dark[static_cast<std::size_t>(lo) * cols];
            for (std::size_t u = 0; u < used.size(); ++u) {
                const float w = static_cast<float>(used[u].second / total), a = static_cast<float>(add.shared) * w;
                const std::uint16_t* s = &raw[u * n];
                for (std::size_t p = 0; p < n; ++p) mean[p] += w * (static_cast<float>(s[p]) - d[p]);
                if (a == 0) continue;
                shared_noise.rows(static_cast<std::uint32_t>(used[u].first), lo, hi, z);
                for (std::size_t p = 0; p < n; ++p) extra[p] += a * z[p] * std::sqrt(shared_noise.variance(static_cast<float>(s[p]) - d[p], static_cast<int>(p % cols)));
            }
            if (correction.values) {
                const int r0 = correction.first_row[i];
                for (int r = std::max(lo, r0); r < std::min(hi, r0 + correction.rows); ++r) {
                    const float* c = correction.values + (i * correction.rows + (r - r0)) * cols;
                    float* m = &mean[static_cast<std::size_t>(r - lo) * cols];
                    for (std::size_t x = 0; x < cols; ++x) m[x] *= std::exp(-c[x]);
                }
            }
            if (add.own_photon > 0 || add.own_floor > 0) {
                own_noise.rows(static_cast<std::uint32_t>(view), lo, hi, z);
                const float a = static_cast<float>(add.own_photon), b = static_cast<float>(add.own_floor) * own_noise.floor();
                for (std::size_t p = 0; p < n; ++p) extra[p] += z[p] * std::sqrt(a * own_noise.photon(mean[p], static_cast<int>(p % cols)) + b);
            }
            std::int64_t out = 0;
            for (std::size_t p = 0; p < n; ++p) {
                const float v = std::nearbyint(mean[p] + extra[p] + d[p]);
                out += !(v >= 0.f && v <= 65535.f);
                counts[p] = static_cast<std::uint16_t>(std::clamp(v, 0.f, 65535.f));
            }
            clipped += out;
            writers.at(list.file_index[view])->write_rows(list.frame_index[view], lo, hi - lo, counts.data());
            const std::size_t k = ++done;
            if (progress && (k % 1000 == 0 || k == views.size())) { std::lock_guard<std::mutex> l(report); progress(k, views.size()); }
        }
    };
    const auto guarded = [&] {
        try { work(); }
        catch (...) { std::lock_guard<std::mutex> l(report); if (!failed) failed = std::current_exception(); next = views.size(); }
    };
    std::vector<std::thread> pool;
    const int n_threads = threads > 0 ? threads : std::max(1U, std::thread::hardware_concurrency());
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(guarded);
    guarded();
    for (auto& t : pool) t.join();
    if (failed) std::rethrow_exception(failed);
    for (auto& [f, w] : writers) w->close();
    record.views = static_cast<std::int64_t>(views.size()), record.clipped = clipped;
}

}  // namespace

std::vector<std::pair<int, double>> exposure_arc_weights(int gates, double duty) {
    if (gates < 1 || !(duty > 0 && duty <= 1)) throw Error("fast scan: a view is one or more recorded gates long, each at most a frame period");
    if (gates == 1) return {{0, 1.}};
    constexpr int taps = 3;  // Lanczos
    const int reach = static_cast<int>(std::ceil((gates - 1) * .5 * duty)) + taps;
    std::vector<std::pair<int, double>> out;
    double total = 0;
    for (int k = -reach; k <= reach; ++k) {
        double w = 0;
        for (int g = 0; g < gates; ++g) {
            const double x = k - (g - (gates - 1) * .5) * duty;
            if (std::abs(x) < taps) w += sinc(x) * sinc(x / taps);
        }
        if (std::abs(w) > 1e-9) out.emplace_back(k, w), total += w;
    }
    for (auto& [k, w] : out) w /= total;
    return out;
}

FrameRows whole_frames(const calibration::Scan& scan) { return FrameRows(scan.projections.size(), {0, scan.rows}); }

FrameRows fetched_rows(const calibration::Scan& scan, const std::string& folder) {
    std::ifstream in(fs::path(folder) / "band_plan.json");
    if (!in) throw Error("fast scan: no band_plan.json in " + folder);
    std::stringstream text;
    text << in.rdbuf();
    const Json plan = Json::parse(text.str());
    std::map<std::string, const Json*> frames;  // of each fetched projection file
    if (const Json* jobs = plan.find("jobs"))
        for (const Json& j : jobs->array) {
            const Json *role = j.find("role"), *file = j.find("file"), *f = j.find("frames");
            if (role && role->string == "projection" && file && f) frames[fs::weakly_canonical(fs::path(folder) / file->string).string()] = f;
        }
    const calibration::FrameList& list = scan.projections;
    std::vector<std::map<int, std::pair<int, int>>> of_file(list.files.size());
    for (std::size_t i = 0; i < list.files.size(); ++i)
        if (const auto f = frames.find(fs::weakly_canonical(list.files[i]).string()); f != frames.end())
            for (const auto& [frame, span] : f->second->object) {
                if (span.array.size() != 2) throw Error("fast scan: unexpected band_plan.json in " + folder);
                of_file[i][std::stoi(frame)] = {static_cast<int>(span.array[0].number), static_cast<int>(span.array[1].number)};
            }
    FrameRows out(list.size(), {0, 0});
    bool any = false;
    for (std::size_t i = 0; i < out.size(); ++i)
        if (const auto r = of_file[list.file_index[i]].find(list.frame_index[i]); r != of_file[list.file_index[i]].end()) out[i] = r->second, any = true;
    if (!any) throw Error("fast scan: " + folder + " holds no rows of " + scan.name);
    return out;
}

namespace {
std::vector<double> angles_of(const calibration::Scan& scan, std::int64_t first, std::int64_t count) {
    if (first < 0 || count < 2 || first + count > static_cast<std::int64_t>(scan.unwrapped_angles_deg.size())) throw Error("fast scan: the frames named are not among the scan's");
    return {scan.unwrapped_angles_deg.begin() + first, scan.unwrapped_angles_deg.begin() + first + count};
}
}  // namespace

double fast_scan_phase(const calibration::Scan& scan, std::int64_t first, std::int64_t count) {
    const auto angles = angles_of(scan, first, count);
    return angle_grid_phase(angles, grid_angle_count(angles));
}

std::vector<std::int64_t> fast_scan_views(const calibration::Scan& scan, std::int64_t first, std::int64_t count, int speed, int index, std::optional<double> phase) {
    const auto angles = angles_of(scan, first, count);
    const int grid = grid_angle_count(angles);
    std::vector<std::int64_t> out;
    for (std::int32_t k : angle_subset(angles, grid, phase ? *phase : angle_grid_phase(angles, grid), speed, index)) out.push_back(first + k);
    return out;
}

FastScanRecord simulate_fast_scan(const calibration::Scan& scan, const FrameRows& rows, const std::string& root, const std::string& output,
                                  const std::vector<float>& dark, const std::vector<std::int64_t>& views, const FastScanOptions& o,
                                  const AttenuationCorrection& correction, const FastScanProgress& progress) {
    const double gates = o.speed * o.exposure;
    if (o.speed < 1 || !(o.exposure > 0) || std::abs(gates - std::round(gates)) > 1e-9 || std::round(gates) < 1)
        throw Error("fast scan: speed x exposure must be a whole number of recorded exposures");
    FastScanRecord r;
    r.weights = exposure_arc_weights(static_cast<int>(std::round(gates)), o.duty);
    r.recorded_variance = std::accumulate(r.weights.begin(), r.weights.end(), 0., [](double s, const auto& w) { return s + w.second * w.second; });
    r.added_photon = 1 / o.exposure - r.recorded_variance, r.added_floor = 1 / (o.exposure * o.exposure) - r.recorded_variance;
    const double least = std::min(r.added_photon, r.added_floor);
    if (least < -1e-9) throw Error("fast scan: the recorded frames are noisier than the scan to simulate");
    r.shared = o.shared ? *o.shared : r.weights.size() > 1 ? std::min(1., std::sqrt(std::max(least, 0.) / r.recorded_variance)) : 0.;
    const double used = r.shared * r.shared * r.recorded_variance;
    if (!(r.shared >= 0) || used > least + 1e-9) throw Error("fast scan: the shared noise exceeds the noise to add");
    const Shares add{r.shared, std::max(0., r.added_photon - used), std::max(0., r.added_floor - used)};
    write_views(scan, rows, root, output, dark, views, o.noise, o.seed, o.threads, add, correction, progress, r);
    return r;
}

FastScanRecord add_frame_noise(const calibration::Scan& scan, const FrameRows& rows, const std::string& root, const std::string& output,
                               const std::vector<float>& dark, const std::vector<std::int64_t>& views, const DetectorNoise& noise,
                               std::uint32_t seed, int threads, const FastScanProgress& progress) {
    FastScanRecord r;
    r.weights = {{0, 1.}}, r.added_photon = r.added_floor = r.shared = 1;
    write_views(scan, rows, root, output, dark, views, noise, seed, threads, {1, 0, 0}, {}, progress, r);
    return r;
}

}  // namespace vc_tomography
