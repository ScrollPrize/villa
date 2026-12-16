// Native CPU normal-sign solve over an extracted fiber-constraint store.
//
// Reads one store's compact constraint graph and its radial priors, assembles
// the sign problem the same way the reference stage does, runs one of the CPU
// backends and writes a JSON summary. Optionally writes the per-fiber signs
// and the prepared events, so another solver's result can be compared against
// the same inputs. With `support_output` it instead reports the sign support
// of given signs (FiberSignSupport.hpp) and solves nothing; with
// `winding_cut_input` the local cut of whole fibers over given weighted links;
// with `winding_core_input` the weakly held groups of those links (fiberCoreGroups).
//
// Sign solve options beyond the reference stage:
//  - `classification: "run"`: only crossings of two fibers the store's classification run enabled (the
//    reference stage's fixed keep; `classification_run` selects one of several runs).
//  - `region: [x0, y0, z0, x1, y1, z1]` (volume voxels): only the crossings whose midpoint lies in the box,
//    and the fibers they join. A crossing's points are its two fibers' extraction strip samples at its arcs.
//  - `folds: {path, dilate}`: each crossing's weight times 1 - p, p the largest fold probability (a uint8
//    fold-detection array on a 32-voxel token grid, p = v / 255) of the tokens along the segment between
//    its two points, the array max-dilated by `dilate` tokens first. Needs `region`.
//  - `consensus_output` (prefix, needs `region`): the solved signs' local consensus per cubic cell of
//    `consensus_cell` voxels (default 128): every crossing gives its two fibers' signed normals (solved sign
//    times the measured axis, inward convention) with half its solve weight each; the principal axis of the
//    cell's weighted n n^T splits them into two sides. <prefix>_cells.tsv: per cell with at least
//    `consensus_min_crossings` (3) crossings both sides' weight shares and mean directions, contradiction =
//    the smaller side holds more than `consensus_contradiction` (0.2) of the weight; <prefix>_arrows.obj
//    (+ .mtl): per cell one arrow per side from the cell centre, length share * cell / 2, grey or red.
#include "vc/fiber_tracer/FiberNormalSign.hpp"
#include "vc/fiber_tracer/FiberSignSupport.hpp"
#include "vc/fiber_tracer/FiberStripStore.hpp"

#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include <vc_object_store/objects/FiberGraphSolveExtension.hpp>
#include <vc_object_store/objects/FiberStripSamples.hpp>
#include <vc_object_store/objects/ObjectCollection.hpp>
#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>

#include <Eigen/Dense>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <iostream>
#include <map>
#include <optional>
#include <string_view>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace vc::fiber_tracer;

Json readJson(const std::string& path)
{
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot read " + path);
    Json value;
    stream >> value;
    return value;
}

void writeJson(const std::string& path, const Json& value)
{
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot write " + path);
    stream << value.dump(1) << '\n';
}

double seconds(const Clock::time_point since)
{
    return std::chrono::duration<double>(Clock::now() - since).count();
}

FiberSignOptions optionsFrom(const Json& cfg)
{
    FiberSignOptions options;
    const auto backend = cfg.value("backend", std::string{"irls"});
    if (backend == "irls") options.backend = FiberSignBackend::Irls;
    else if (backend == "ceres") options.backend = FiberSignBackend::Ceres;
    else throw std::invalid_argument("backend must be irls or ceres");
    options.linearSolver =
        vc::fiber_tracer::parseCeresLinearSolver(cfg.value("ceres_linear_solver", std::string{"sparse_normal_cholesky"}));
    const auto distance = cfg.value("winding_distance_weight", std::string{"inverse_square"});
    if (distance == "inverse_square") options.distanceWeight = FiberSignDistanceWeight::InverseSquare;
    else if (distance == "none") options.distanceWeight = FiberSignDistanceWeight::None;
    else throw std::invalid_argument("winding_distance_weight must be inverse_square or none");
    options.dotWeightPower = cfg.value("normal_dot_weight_power", options.dotWeightPower);
    options.priorWeight = cfg.value("prior_weight", options.priorWeight);
    options.fixedSignWeight = cfg.value("fixed_sign_weight", options.fixedSignWeight);
    options.brokenPenalty = cfg.value("broken_penalty", options.brokenPenalty);
    options.epsilon = cfg.value("epsilon", options.epsilon);
    options.iterations = cfg.value("iterations", options.iterations);
    options.cgIterations = cfg.value("cg_iterations", options.cgIterations);
    options.cgTolerance = cfg.value("cg_tolerance", options.cgTolerance);
    options.keepRounds = cfg.value("keep_rounds", options.keepRounds);
    options.tolerance = cfg.value("tolerance", options.tolerance);
    options.fixedKeep = cfg.value("fixed_keep", options.fixedKeep);
    options.threads = cfg.value("threads", options.threads);
    options.history = cfg.value("history", true);
    return options;
}

Json optionsJson(const Json& cfg, const FiberSignOptions& options)
{
    return Json{{"backend", cfg.value("backend", std::string{"irls"})},
                {"ceres_linear_solver", cfg.value("ceres_linear_solver", std::string{"sparse_normal_cholesky"})},
                {"winding_distance_weight", cfg.value("winding_distance_weight", std::string{"inverse_square"})},
                {"normal_dot_weight_power", options.dotWeightPower},
                {"prior_weight", options.priorWeight},
                {"fixed_sign_weight", options.fixedSignWeight},
                {"broken_penalty", options.brokenPenalty},
                {"epsilon", options.epsilon},
                {"iterations", options.iterations},
                {"cg_iterations", options.cgIterations},
                {"cg_tolerance", options.cgTolerance},
                {"keep_rounds", options.keepRounds},
                {"tolerance", options.tolerance},
                {"fixed_keep", options.fixedKeep},
                {"threads", options.threads}};
}

// The reference stage's metric names, so a comparison is a literal diff.
Json metricsJson(const FiberSignMetrics& metrics)
{
    return Json{{"broken_fibers_percent", metrics.brokenFibersPercent},
                {"expected_broken_percent", metrics.expectedBrokenPercent},
                {"retained_events_percent", metrics.retainedEventsPercent},
                {"weighted_disagreement_all_percent", metrics.weightedDisagreementPercent},
                {"weighted_disagreement_retained_percent", metrics.weightedRetainedDisagreementPercent},
                {"retained_disagreement_original_weight_percent", metrics.retainedDisagreementOriginalWeightPercent},
                {"outward_agreement", metrics.outwardAgreement},
                {"uncertain_signs_percent", metrics.uncertainSignsPercent},
                {"strict_events", metrics.strictEvents},
                {"strict_disagreement_percent", metrics.strictDisagreementPercent},
                {"strict_retained_disagreement_percent", metrics.strictRetainedDisagreementPercent}};
}

// The crossings the sign solve uses: perpendicular, with a valid normal on both
// sides (the reference stage's selection). Counts the perpendicular ones.
std::vector<std::size_t> signEventRows(const vc::objects::FiberGraphColumns& columns, std::size_t& perpendicular)
{
    std::vector<std::size_t> rows;
    perpendicular = 0;
    for (std::size_t e = 0; e < columns.events; ++e) {
        if (columns.parallel[e] != 0) continue;
        ++perpendicular;
        if (columns.validA[e] != 0 && columns.validB[e] != 0) rows.push_back(e);
    }
    return rows;
}

double eventDot(const vc::objects::FiberGraphColumns& columns, const std::size_t e)
{
    const auto& a = columns.normalA[e];
    const auto& b = columns.normalB[e];
    return std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0, 1.0);
}

using Point3 = std::array<double, 3>;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Region {
    Point3 lo, hi;
    [[nodiscard]] bool contains(const Point3& p) const
    {
        for (int a = 0; a < 3; ++a)
            if (!(p[a] >= lo[a] && p[a] < hi[a])) return false;
        return true;
    }
};

std::optional<Region> regionFrom(const Json& cfg)
{
    if (!cfg.contains("region")) return std::nullopt;
    const auto v = cfg.at("region").get<std::vector<double>>();
    if (v.size() != 6) throw std::invalid_argument("region must be [x0, y0, z0, x1, y1, z1]");
    Region region{{v[0], v[1], v[2]}, {v[3], v[4], v[5]}};
    for (int a = 0; a < 3; ++a)
        if (!(region.lo[a] < region.hi[a])) throw std::invalid_argument("region needs x0 < x1, y0 < y1, z0 < z1");
    return region;
}

// Per sign row: its two fibers' points at the crossing's arcs, interpolated between the extraction run's strip
// samples read in `region` (NaN where the fiber has no samples there).
std::vector<std::array<Point3, 2>> crossingPoints(const vc::objects::ObjectCollection& store,
    const vc::objects::CollectionTxn& txn, const vc::objects::FiberGraphColumns& columns,
    const std::vector<std::size_t>& rows, const Region& region, const std::size_t workers)
{
    const vc::objects::StripSampleReader reader(
        store, txn, vc::objects::selectFiberGraphRun(store, txn, "constraint_extraction", std::nullopt));
    // the box as balls of radius step * sqrt(3) / 2 around a grid of step voxels
    constexpr double step = 256.;
    std::vector<std::array<double, 3>> query;
    std::array<int, 3> count{};
    for (int a = 0; a < 3; ++a) count[a] = std::max(1, int(std::ceil((region.hi[a] - region.lo[a]) / step)));
    for (int z = 0; z < count[2]; ++z)
        for (int y = 0; y < count[1]; ++y)
            for (int x = 0; x < count[0]; ++x)
                query.push_back({region.lo[0] + step * (x + .5), region.lo[1] + step * (y + .5),
                                 region.lo[2] + step * (z + .5)});
    const auto pieces = reader.region(query, step * std::sqrt(3.) / 2 + vc::fiber_tracer::kStripRegionMargin, workers);
    std::vector<std::vector<std::uint32_t>> nodePieces(columns.nodes);
    const auto* first = columns.fiberUuids.get();
    const auto* last = first + columns.nodes;
    for (std::size_t k = 0; k < pieces.size(); ++k) {
        const auto at = std::lower_bound(first, last, pieces[k].samples.fiber);
        if (at != last && *at == pieces[k].samples.fiber) nodePieces[std::size_t(at - first)].push_back(std::uint32_t(k));
    }
    std::vector<std::array<Point3, 2>> out(rows.size(), {Point3{kNaN, kNaN, kNaN}, Point3{kNaN, kNaN, kNaN}});
#pragma omp parallel for schedule(dynamic, 65536) num_threads(int(workers))
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::size_t e = rows[r];
        for (int side = 0; side < 2; ++side) {
            const double arc = columns.arcs[e][side];
            for (const auto k : nodePieces[std::size_t(columns.endpoints[e][side])]) {
                const auto& f = pieces[k].samples.samples;
                if (f.size() < 2 || arc < f.front().arc || arc > f.back().arc) continue;
                const auto j = std::size_t(std::lower_bound(f.begin(), f.end(), arc,
                    [](const vc::objects::StripSample& s, double a) { return s.arc < a; }) - f.begin());
                const std::size_t j1 = std::min(f.size() - 1, std::max<std::size_t>(j, 1)), j0 = j1 - 1;
                const double t = f[j1].arc > f[j0].arc ? (arc - f[j0].arc) / (f[j1].arc - f[j0].arc) : 0.;
                for (int a = 0; a < 3; ++a) out[r][side][a] = f[j0].point[a] + t * (f[j1].point[a] - f[j0].point[a]);
                break;
            }
        }
    }
    return out;
}

Point3 midpoint(const std::array<Point3, 2>& p)
{
    return {(p[0][0] + p[1][0]) * .5, (p[0][1] + p[1][1]) * .5, (p[0][2] + p[1][2]) * .5};
}

// The fold probability (uint8) on the token grid around `region`, max-dilated by `dilate` tokens.
struct FoldGrid {
    static constexpr double token = 32.;
    std::array<std::int64_t, 3> lo{}, n{};  // zyx tokens
    std::vector<std::uint8_t> p;
    [[nodiscard]] std::uint8_t at(const Point3& x) const
    {
        const std::int64_t t[3] = {std::int64_t(std::floor(x[2] / token)) - lo[0],
                                   std::int64_t(std::floor(x[1] / token)) - lo[1],
                                   std::int64_t(std::floor(x[0] / token)) - lo[2]};
        for (int a = 0; a < 3; ++a)
            if (t[a] < 0 || t[a] >= n[a]) return 0;
        return p[std::size_t((t[0] * n[1] + t[1]) * n[2] + t[2])];
    }
    // The largest value of the tokens along the segment a-b (sampled every quarter token).
    [[nodiscard]] std::uint8_t segmentMax(const Point3& a, const Point3& b) const
    {
        const double length = std::sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) +
                                         (b[2] - a[2]) * (b[2] - a[2]));
        const int steps = std::max(1, int(std::ceil(length / (token / 4))));
        std::uint8_t m = 0;
        for (int k = 0; k <= steps; ++k) {
            const double t = double(k) / steps;
            m = std::max(m, at({a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])}));
        }
        return m;
    }
};

FoldGrid foldGrid(const std::string& path, const Region& region, const int dilate)
{
    if (dilate < 0) throw std::invalid_argument("folds.dilate must be >= 0");
    auto opened = vcr::zarr::openArray(path, {});
    if (opened.meta.shape.size() != 3 || opened.meta.dtype != "|u1") throw std::invalid_argument("folds must be a 3D uint8 array");
    FoldGrid grid;
    const Point3 lo{region.lo[2], region.lo[1], region.lo[0]}, hi{region.hi[2], region.hi[1], region.hi[0]};
    for (int a = 0; a < 3; ++a) {
        const std::int64_t margin = dilate + 1;
        grid.lo[a] = std::max<std::int64_t>(0, std::int64_t(std::floor(lo[a] / FoldGrid::token)) - margin);
        const std::int64_t end = std::min<std::int64_t>(std::int64_t(opened.meta.shape[a]),
                                                        std::int64_t(std::ceil(hi[a] / FoldGrid::token)) + margin);
        grid.n[a] = std::max<std::int64_t>(0, end - grid.lo[a]);
    }
    const std::size_t plane = std::size_t(grid.n[1] * grid.n[2]);
    grid.p.assign(std::size_t(grid.n[0]) * plane, 0);
    std::vector<double> zyx(3 * plane);
    for (std::int64_t z = 0; z < grid.n[0]; ++z) {
        std::size_t k = 0;
        for (std::int64_t y = 0; y < grid.n[1]; ++y)
            for (std::int64_t x = 0; x < grid.n[2]; ++x, k += 3) {
                zyx[k] = double(grid.lo[0] + z);
                zyx[k + 1] = double(grid.lo[1] + y);
                zyx[k + 2] = double(grid.lo[2] + x);
            }
        opened.array->sample_nearest(zyx.data(), plane, grid.p.data() + std::size_t(z) * plane);
    }
    // separable max filter, radius `dilate`, along x, y, z
    const std::array<std::size_t, 3> stride{plane, std::size_t(grid.n[2]), 1};
    for (int axis = 2; axis >= 0 && dilate > 0; --axis) {
        const auto src = grid.p;
        const std::int64_t len = grid.n[axis];
#pragma omp parallel for schedule(static)
        for (std::int64_t i = 0; i < std::int64_t(src.size()); ++i) {
            const std::int64_t c = (i / std::int64_t(stride[axis])) % len;
            std::uint8_t m = 0;
            for (std::int64_t d = std::max<std::int64_t>(-dilate, -c); d <= std::min<std::int64_t>(dilate, len - 1 - c); ++d)
                m = std::max(m, src[std::size_t(i + d * std::int64_t(stride[axis]))]);
            grid.p[std::size_t(i)] = m;
        }
    }
    return grid;
}

struct ConsensusCrossing {
    std::array<Point3, 2> points;
    std::array<Point3, 2> normals;  // signed, unit
    double weight = 0.;
    double foldScale = 1.;
};

void writeConsensus(const std::string& prefix, const std::vector<ConsensusCrossing>& crossings, const double cell,
                    const double contradiction, const std::int64_t minCrossings, Json& report)
{
    struct Cell {
        Eigen::Matrix3d T = Eigen::Matrix3d::Zero();
        Eigen::Vector3d axis = Eigen::Vector3d::Zero();
        std::array<double, 2> weight{};
        std::array<Eigen::Vector3d, 2> mean{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
        std::int64_t crossings = 0;
        double foldScale = 0.;
        std::array<std::int64_t, 3> index{};
    };
    std::unordered_map<std::int64_t, Cell> cells;
    std::vector<Cell*> of(crossings.size());
    for (std::size_t k = 0; k < crossings.size(); ++k) {
        const auto& c = crossings[k];
        const Point3 m = midpoint(c.points);
        std::array<std::int64_t, 3> idx;
        for (int a = 0; a < 3; ++a) idx[a] = std::int64_t(std::floor(m[a] / cell));
        const std::int64_t key = ((idx[0] & 0x1fffff) << 42) | ((idx[1] & 0x1fffff) << 21) | (idx[2] & 0x1fffff);
        Cell& cl = cells[key];
        cl.index = idx;
        ++cl.crossings;
        cl.foldScale += c.foldScale;
        for (const auto& n : c.normals) {
            const Eigen::Vector3d v(n[0], n[1], n[2]);
            cl.T += .5 * c.weight * v * v.transpose();
        }
        of[k] = &cl;
    }
    for (auto& [key, cl] : cells) cl.axis = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(cl.T).eigenvectors().col(2);
    for (std::size_t k = 0; k < crossings.size(); ++k)
        for (const auto& n : crossings[k].normals) {
            const Eigen::Vector3d v(n[0], n[1], n[2]);
            const int side = v.dot(of[k]->axis) >= 0. ? 0 : 1;
            of[k]->weight[side] += .5 * crossings[k].weight;
            of[k]->mean[side] += .5 * crossings[k].weight * v;
        }
    std::vector<const Cell*> kept;
    for (const auto& [key, cl] : cells)
        if (cl.crossings >= minCrossings && cl.weight[0] + cl.weight[1] > 0.) kept.push_back(&cl);
    std::sort(kept.begin(), kept.end(), [](const Cell* a, const Cell* b) { return a->index < b->index; });
    std::ofstream tsv(prefix + "_cells.tsv");
    tsv << "cx\tcy\tcz\tcrossings\tweight_1\tweight_2\tshare_1\tshare_2\tm1_x\tm1_y\tm1_z\tm2_x\tm2_y\tm2_z\t"
           "fold_scale_mean\tcontradiction\n";
    const std::string obj = prefix + "_arrows.obj";
    std::ofstream mtl(prefix + "_arrows.mtl");
    mtl << "newmtl agree\nKd 0.75 0.75 0.75\nnewmtl contradiction\nKd 1 0 0\n";
    std::ostringstream groups[2];
    std::int64_t vertex = 0, contradictions = 0;
    std::vector<double> minority;
    for (const Cell* cl : kept) {
        const double total = cl->weight[0] + cl->weight[1];
        const std::array<double, 2> share{cl->weight[0] / total, cl->weight[1] / total};
        const bool bad = std::min(share[0], share[1]) > contradiction;
        contradictions += bad;
        minority.push_back(std::min(share[0], share[1]));
        Eigen::Vector3d centre;
        for (int a = 0; a < 3; ++a) centre[a] = (double(cl->index[a]) + .5) * cell;
        std::array<Eigen::Vector3d, 2> dir;
        for (int s = 0; s < 2; ++s) dir[s] = cl->mean[s].norm() > 0. ? Eigen::Vector3d(cl->mean[s].normalized()) : Eigen::Vector3d::Zero();
        tsv << centre[0] << '\t' << centre[1] << '\t' << centre[2] << '\t' << cl->crossings << '\t' << cl->weight[0] << '\t'
            << cl->weight[1] << '\t' << share[0] << '\t' << share[1];
        for (int s = 0; s < 2; ++s)
            for (int a = 0; a < 3; ++a) tsv << '\t' << dir[s][a];
        tsv << '\t' << cl->foldScale / double(cl->crossings) << '\t' << int(bad) << '\n';
        for (int s = 0; s < 2; ++s) {
            if (!(share[s] > 0.) || dir[s].norm() == 0.) continue;
            const Eigen::Vector3d tip = centre + dir[s] * share[s] * cell * .5;
            Eigen::Vector3d o = dir[s].cross(std::abs(dir[s][2]) < .9 ? Eigen::Vector3d::UnitZ() : Eigen::Vector3d::UnitX()).normalized();
            const double head = (tip - centre).norm() * .3;
            auto& g = groups[bad ? 1 : 0];
            for (const Eigen::Vector3d& q : {centre, tip, Eigen::Vector3d(tip - head * dir[s] + .5 * head * o),
                                             Eigen::Vector3d(tip - head * dir[s] - .5 * head * o)})
                g << "v " << q[0] << ' ' << q[1] << ' ' << q[2] << '\n';
            g << "l " << vertex + 1 << ' ' << vertex + 2 << "\nl " << vertex + 2 << ' ' << vertex + 3 << "\nl " << vertex + 2
              << ' ' << vertex + 4 << '\n';
            vertex += 4;
        }
    }
    std::ofstream out(obj);
    out << "mtllib " << std::filesystem::path(prefix + "_arrows.mtl").filename().string() << "\no agree\nusemtl agree\n"
        << groups[0].str() << "o contradiction\nusemtl contradiction\n" << groups[1].str();
    std::sort(minority.begin(), minority.end());
    const auto pct = [&](double q) { return minority.empty() ? kNaN : minority[std::size_t(q * double(minority.size() - 1))]; };
    report = Json{{"cells", kept.size()}, {"cell_voxels", cell}, {"min_crossings", minCrossings},
                  {"contradiction_threshold", contradiction},
                  {"contradiction_cells_percent", kept.empty() ? kNaN : 100. * double(contradictions) / double(kept.size())},
                  {"minority_share_p50", pct(.5)}, {"minority_share_p90", pct(.9)}};
}

// Sign support of the store's normal-sign run (`sign_run` selects one when
// there are several) over the sign solve's crossings that agree with its
// signs, weighted as the solve weights them (same config keys). Writes `support_output` (VCSUPP1:
// magic, u64 fibers, then per fiber a 16-byte uuid, u64 n and n samples of
// arc, missed length, missed crossing cost and local cut (fiberSignCut) as
// doubles) and its JSON summary next to it.
int runSupport(const Json& cfg)
{
    const auto started = Clock::now();
    vc::objects::OpenOptions storeOptions;
    storeOptions.readOnly = true;
    auto store = vc::objects::ObjectCollection::open(cfg.at("database").get<std::string>(), storeOptions);
    const auto txn = store.read();
    const auto columns = vc::objects::readFiberGraphColumns(store, txn, cfg.value("workers", std::size_t{32}));

    // Signs of the store's sign-stage run (or `sign_run`), read natively from its fiber result table.
    const std::string signRun = vc::objects::selectFiberGraphRun(store, txn, "normal_sign",
        cfg.contains("sign_run") ? std::optional<std::string>(cfg.at("sign_run").get<std::string>()) : std::nullopt);
    const auto results = vc::objects::readFiberGraphResultColumns(store, txn, signRun);
    constexpr std::size_t signColumn = 2;
    static_assert(std::string_view(vc::objects::FiberGraphResultColumns::names[signColumn]) == "normal_sign");
    std::map<vc::objects::FiberGraphUuid, int> lookup;
    for (std::size_t r = 0; r < results.fiberUuids.size(); ++r)
        if (results.valid[r][signColumn] != 0) lookup[results.fiberUuids[r]] = int(results.integers[r][signColumn]);
    std::vector<int> sign(columns.nodes, 0);
    std::vector<double> lengths(columns.lengths.get(), columns.lengths.get() + columns.nodes);
    for (std::size_t v = 0; v < columns.nodes; ++v) {
        const auto found = lookup.find(columns.fiberUuids[v]);
        if (found != lookup.end()) sign[v] = found->second;
    }

    // The sign solve's crossings and weights; those disagreeing with the signs are detected flips.
    const FiberSignOptions options = optionsFrom(cfg);
    std::size_t perpendicular = 0;
    std::vector<FiberSupportCrossing> crossings, disagreeingCrossings;
    std::int64_t used = 0, disagreeing = 0, weak = 0;
    const double minWeight = cfg.value("support_min_weight", 0.1);
    if (!(minWeight > 0.0)) throw std::invalid_argument("support_min_weight must be positive");
    for (const std::size_t e : signEventRows(columns, perpendicular)) {
        const auto a = columns.endpoints[e][0], b = columns.endpoints[e][1];
        if (a == b || sign[a] == 0 || sign[b] == 0) continue;
        const double dot = eventDot(columns, e);
        const double weight = fiberSignEventWeight(dot, columns.distance[e], options);
        // Weak crossings (perpendicular or far-apart axes) support nothing: 1 / weight would explode.
        if (!(weight >= minWeight)) {
            ++weak;
            continue;
        }
        ++used;
        const FiberSupportCrossing crossing{a, b, columns.arcs[e][0], columns.arcs[e][1], weight};
        if (dot * sign[a] * sign[b] < 0.0) {
            ++disagreeing;
            disagreeingCrossings.push_back(crossing);
            continue;
        }
        crossings.push_back(crossing);
    }
    const double spacing = cfg.value("support_spacing", 64.0);
    const FiberSupportResult result = fiberSignSupport(lengths, crossings, spacing);
    FiberCutOptions cutOptions;
    cutOptions.cap = cfg.value("support_cut_cap", cutOptions.cap);
    cutOptions.maxHops = cfg.value("support_cut_hops", cutOptions.maxHops);
    cutOptions.maxFibers = cfg.value("support_cut_fibers", cutOptions.maxFibers);
    cutOptions.chainWeightLength = cfg.value("support_cut_chain_length", cutOptions.chainWeightLength);
    const auto cutStarted = Clock::now();
    const FiberCutResult cut = fiberSignCut(lengths, crossings, spacing, cutOptions);
    const double cutSeconds = seconds(cutStarted);

    const std::string output = cfg.at("support_output").get<std::string>();
    std::ofstream file(output, std::ios::binary);
    if (!file) throw std::runtime_error("cannot write " + output);
    const char magic[8] = {'V', 'C', 'S', 'U', 'P', 'P', '1', 0};
    file.write(magic, sizeof magic);
    const std::uint64_t fibers = columns.nodes;
    file.write(reinterpret_cast<const char*>(&fibers), sizeof fibers);
    std::vector<double> buffer;
    double linked = 0.0, total = 0.0;
    for (std::size_t v = 0; v < columns.nodes; ++v) {
        const auto& points = result.points[v];
        file.write(reinterpret_cast<const char*>(columns.fiberUuids[v].data()), 16);
        const std::uint64_t n = points.size();
        file.write(reinterpret_cast<const char*>(&n), sizeof n);
        buffer.clear();
        for (std::size_t k = 0; k < points.size(); ++k) {
            const auto& p = points[k];
            buffer.insert(buffer.end(), {p.arc, p.missedLength, p.missedCrossingCost, cut.points[v][k].cut});
            total += 1.0;
            if (std::isfinite(p.missedLength)) linked += 1.0;
        }
        file.write(reinterpret_cast<const char*>(buffer.data()), std::streamsize(buffer.size() * sizeof(double)));
    }
    if (!file) throw std::runtime_error("write failed " + output);

    Json summary{{"store", store.uuid(txn)},
                       {"sign_run", signRun},
                       {"fibers", columns.nodes},
                       {"signed_fibers", std::count_if(sign.begin(), sign.end(), [](int s) { return s != 0; })},
                       {"crossings", used},
                       {"min_weight", minWeight},
                       {"weak_dropped", weak},
                       {"disagreeing_dropped", disagreeing},
                       {"crossing_ends", 2 * crossings.size()},
                       {"chain_edges", result.chainEdges},
                       {"bridge_chain_edges", result.bridgeChainEdges},
                       {"bridge_crossings", result.bridgeCrossings},
                       {"two_edge_connected_components", result.components},
                       {"core_ends", result.coreEnds},
                       {"unlinked_ends", result.unlinkedEnds},
                       {"spacing", spacing},
                       {"cut", Json{{"cap", cutOptions.cap}, {"hops", cutOptions.maxHops},
                                    {"fibers", cutOptions.maxFibers}, {"chain_length", cutOptions.chainWeightLength},
                                    {"segments", cut.segments}, {"seconds", cutSeconds}}},
                       {"samples", total},
                       {"linked_sample_percent", 100.0 * linked / std::max(total, 1.0)},
                       {"seconds", seconds(started)}};
    // lambda and q from the core's detectable flips (FiberSignSupport.hpp).
    const auto calibration = fiberSignCalibration(lengths, crossings, disagreeingCrossings,
                                                  cfg.value("calibration_min_bin_flips", std::int64_t{30}));
    const auto binsJson = [](const std::vector<FiberCalibrationBin>& bins, const char* exposure) {
        Json out = Json::array();
        for (const auto& b : bins)
            out.push_back(Json{{"lo", b.lo}, {"hi", std::isfinite(b.hi) ? Json(b.hi) : Json(nullptr)},
                               {"count", b.count}, {"flips", b.events}, {exposure, b.exposure},
                               {"rate", b.exposure > 0.0 ? Json(double(b.events) / b.exposure) : Json(nullptr)}});
        return out;
    };
    summary["calibration"] = Json{{"lambda_per_voxel", calibration.lambda},
                                  {"q_per_unit_weight", calibration.q},
                                  {"lambda_bound_per_voxel", calibration.lambdaBound},
                                  {"q_bound_per_unit_weight", calibration.qBound},
                                  {"core_crossings", calibration.coreCrossings},
                                  {"core_disagreeing", calibration.coreDisagreeing},
                                  {"chain_flips", calibration.chainSwitches},
                                  {"wrong_crossings", calibration.wrongCrossings},
                                  {"core_chain_length_voxels", calibration.coreChainLength},
                                  {"core_inverse_weight", calibration.coreInverseWeight},
                                  {"by_chain_gap_voxels", binsJson(calibration.gapBins, "chain_voxels")},
                                  {"by_crossing_weight", binsJson(calibration.weightBins, "inverse_weight")}};
    summary["seconds"] = seconds(started);
    writeJson(output + ".json", summary);
    std::cout << summary.dump() << '\n';
    return 0;
}

// Local cut on whole fibers (fiberNodeCut) over given links, e.g. the arcs of a
// winding solve weighted by the evidence that agrees with it. `winding_cut_input`
// (VCWLNK1: magic, u64 fibers, u64 links, then int64 a[links], int64 b[links],
// double weight[links]) -> `winding_cut_output` (VCWCUT1: magic, u64 fibers,
// double cut[fibers]) and its JSON summary next to it. Options: support_cut_cap,
// support_cut_hops, support_cut_fibers, workers.
// A VCWLNK1 file: magic, u64 fibers, u64 links, int64 a[], int64 b[], double weight[].
std::vector<FiberLink> readLinks(const std::string& input, std::uint64_t& fibers)
{
    std::ifstream in(input, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + input);
    char magic[8];
    std::uint64_t count = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&fibers), 8);
    in.read(reinterpret_cast<char*>(&count), 8);
    if (!in || std::string_view(magic, 8) != std::string_view("VCWLNK1\0", 8)) throw std::runtime_error("not a VCWLNK1 file: " + input);
    std::vector<std::int64_t> a(count), b(count);
    std::vector<double> w(count);
    in.read(reinterpret_cast<char*>(a.data()), std::streamsize(count * 8));
    in.read(reinterpret_cast<char*>(b.data()), std::streamsize(count * 8));
    in.read(reinterpret_cast<char*>(w.data()), std::streamsize(count * 8));
    if (!in) throw std::runtime_error("truncated " + input);
    std::vector<FiberLink> links(count);
    for (std::size_t k = 0; k < count; ++k) links[k] = {a[k], b[k], w[k]};
    return links;
}

int runNodeCut(const Json& cfg)
{
    const auto started = Clock::now();
    std::uint64_t fibers = 0;
    const auto links = readLinks(cfg.at("winding_cut_input").get<std::string>(), fibers);
    const std::uint64_t count = links.size();
    FiberCutOptions options;
    options.cap = cfg.value("support_cut_cap", options.cap);
    options.maxHops = cfg.value("support_cut_hops", options.maxHops);
    options.maxFibers = cfg.value("support_cut_fibers", options.maxFibers);
    options.threads = cfg.value("workers", 32u);
    const double readSeconds = seconds(started);
    const auto cutStarted = Clock::now();
    const auto cut = fiberNodeCut(std::int64_t(fibers), links, options);
    const double cutSeconds = seconds(cutStarted);
    const std::string output = cfg.at("winding_cut_output").get<std::string>();
    std::ofstream file(output, std::ios::binary);
    if (!file) throw std::runtime_error("cannot write " + output);
    const char outMagic[8] = {'V', 'C', 'W', 'C', 'U', 'T', '1', 0};
    file.write(outMagic, 8);
    file.write(reinterpret_cast<const char*>(&fibers), 8);
    file.write(reinterpret_cast<const char*>(cut.data()), std::streamsize(cut.size() * sizeof(double)));
    if (!file) throw std::runtime_error("write failed " + output);
    const Json summary{{"fibers", fibers}, {"links", count},
                       {"cut", Json{{"cap", options.cap}, {"hops", options.maxHops}, {"fibers", options.maxFibers}}},
                       {"read_seconds", readSeconds}, {"cut_seconds", cutSeconds}, {"seconds", seconds(started)}};
    writeJson(output + ".json", summary);
    std::cout << summary.dump() << '\n';
    return 0;
}

// Core groups over a VCWLNK1 file. Output VCWCOR1: magic, u64 fibers, u64
// levels, then per level (highest threshold first): double threshold, u64
// groups, int64 group[fibers] (-1 core), int64 size[groups], double boundary[groups].
int runCoreGroups(const Json& cfg)
{
    const auto started = Clock::now();
    std::uint64_t fibers = 0;
    const auto links = readLinks(cfg.at("winding_core_input").get<std::string>(), fibers);
    const double readSeconds = seconds(started);
    const auto levels = fiberCoreGroups(std::int64_t(fibers), links,
                                        cfg.value("winding_core_thresholds", std::vector<double>{4.0, 2.0, 1.0, 0.5}),
                                        cfg.value("workers", 32u));
    const std::string output = cfg.at("winding_core_output").get<std::string>();
    std::ofstream file(output, std::ios::binary);
    if (!file) throw std::runtime_error("cannot write " + output);
    const char magic[8] = {'V', 'C', 'W', 'C', 'O', 'R', '1', 0};
    const std::uint64_t count = levels.size();
    file.write(magic, 8);
    file.write(reinterpret_cast<const char*>(&fibers), 8);
    file.write(reinterpret_cast<const char*>(&count), 8);
    Json summary = Json::array();
    for (const auto& level : levels) {
        const std::uint64_t groups = level.size.size();
        file.write(reinterpret_cast<const char*>(&level.threshold), 8);
        file.write(reinterpret_cast<const char*>(&groups), 8);
        file.write(reinterpret_cast<const char*>(level.group.data()), std::streamsize(fibers * 8));
        file.write(reinterpret_cast<const char*>(level.size.data()), std::streamsize(groups * 8));
        file.write(reinterpret_cast<const char*>(level.boundary.data()), std::streamsize(groups * 8));
        const auto core = std::count(level.group.begin(), level.group.end(), std::int64_t(-1));
        summary.push_back(Json{{"threshold", level.threshold}, {"core_fibers", core}, {"groups", groups},
                               {"passes", level.passes}, {"contracted_nodes", level.contracted},
                               {"flows", level.flows}, {"seconds", level.seconds}});
    }
    if (!file) throw std::runtime_error("write failed " + output);
    const Json out{{"fibers", fibers}, {"links", links.size()}, {"levels", summary},
                   {"read_seconds", readSeconds}, {"seconds", seconds(started)}};
    writeJson(output + ".json", out);
    std::cout << out.dump() << '\n';
    return 0;
}

int run(const std::string& configPath)
{
    const Json cfg = readJson(configPath);
    if (cfg.contains("winding_core_input")) return runCoreGroups(cfg);
    if (cfg.contains("winding_cut_input")) return runNodeCut(cfg);
    if (cfg.contains("support_output")) return runSupport(cfg);
    const FiberSignOptions options = optionsFrom(cfg);
    const auto readStarted = Clock::now();

    vc::objects::OpenOptions storeOptions;
    storeOptions.readOnly = true;
    auto store = vc::objects::ObjectCollection::open(cfg.at("database").get<std::string>(), storeOptions);
    const auto txn = store.read();
    const auto columns =
        vc::objects::readFiberGraphColumns(store, txn, cfg.value("workers", std::size_t{32}));

    std::vector<std::string> ids(columns.nodes);
    for (std::size_t v = 0; v < columns.nodes; ++v) ids[v] = vc::objects::fiberGraphUuid(columns.fiberUuids[v]);

    const Json priors = readJson(cfg.at("priors").get<std::string>());
    if (priors.value("format", std::string{}) != "fiber-outward-priors")
        throw std::invalid_argument("priors are not fiber-outward-priors");
    const auto priorIds = priors.at("source_ids").get<std::vector<std::string>>();
    const auto agreement = priors.at("agreement").get<std::vector<double>>();
    if (priorIds.size() != columns.nodes || agreement.size() != columns.nodes)
        throw std::invalid_argument("priors cover a different fiber set");
    for (std::size_t v = 0; v < columns.nodes; ++v)
        if (priorIds[v] != ids[v]) throw std::invalid_argument("prior and graph fiber order differ");

    // Perpendicular crossings with a valid normal on both sides, exactly the
    // reference stage's selection.
    std::size_t perpendicular = 0;
    auto rows = signEventRows(columns, perpendicular);
    const std::size_t workers = cfg.value("workers", std::size_t{32});
    Json selection{{"sign_crossings", rows.size()}};

    // The classification run's enabled fibers (the reference stage's fixed keep): crossings of a disabled
    // fiber carry no evidence.
    const auto classification = cfg.value("classification", std::string{"none"});
    if (classification == "run") {
        const auto run = vc::objects::selectFiberGraphRun(store, txn, "classification",
            cfg.contains("classification_run") ? std::optional<std::string>(cfg.at("classification_run").get<std::string>())
                                               : std::nullopt);
        const auto results = vc::objects::readFiberGraphResultColumns(store, txn, run);
        constexpr std::size_t enabledColumn = 1;
        static_assert(std::string_view(vc::objects::FiberGraphResultColumns::names[enabledColumn]) == "enabled");
        std::vector<char> enabled(columns.nodes, 0);
        std::size_t covered = 0;
        const auto* first = columns.fiberUuids.get();
        const auto* last = first + columns.nodes;
        for (std::size_t r = 0; r < results.fiberUuids.size(); ++r) {
            const auto at = std::lower_bound(first, last, results.fiberUuids[r]);
            if (at == last || *at != results.fiberUuids[r] || results.valid[r][enabledColumn] == 0) continue;
            enabled[std::size_t(at - first)] = results.integers[r][enabledColumn] != 0;
            ++covered;
        }
        if (covered != columns.nodes) throw std::invalid_argument("classification run does not cover every fiber");
        const std::size_t before = rows.size();
        std::erase_if(rows, [&](std::size_t e) {
            return enabled[std::size_t(columns.endpoints[e][0])] == 0 || enabled[std::size_t(columns.endpoints[e][1])] == 0;
        });
        selection["classification_run"] = run;
        selection["enabled_fibers_percent"] =
            100. * double(std::count(enabled.begin(), enabled.end(), char(1))) / double(std::max<std::size_t>(1, columns.nodes));
        selection["disabled_fiber_crossings_dropped"] = before - rows.size();
    } else if (classification != "none")
        throw std::invalid_argument("classification must be none or run");

    const auto region = regionFrom(cfg);
    if ((cfg.contains("folds") || cfg.contains("consensus_output")) && !region)
        throw std::invalid_argument("folds and consensus_output need region");
    std::vector<std::array<Point3, 2>> points;
    if (region) {
        const auto all = crossingPoints(store, txn, columns, rows, *region, workers);
        std::vector<std::size_t> inside;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const Point3 m = midpoint(all[r]);
            if (!std::isfinite(m[0]) || !std::isfinite(m[1]) || !std::isfinite(m[2]) || !region->contains(m)) continue;
            inside.push_back(rows[r]);
            points.push_back(all[r]);
        }
        selection["region"] = cfg.at("region");
        selection["region_crossings"] = inside.size();
        selection["region_crossings_percent"] = 100. * double(inside.size()) / double(std::max<std::size_t>(1, rows.size()));
        rows = std::move(inside);
    }

    // The fibers the crossings join (all fibers without a region), renumbered.
    std::vector<std::int64_t> node(columns.nodes, region ? -1 : 0);
    if (region)
        for (const std::size_t e : rows) node[std::size_t(columns.endpoints[e][0])] = node[std::size_t(columns.endpoints[e][1])] = 0;
    std::vector<std::size_t> nodes;
    for (std::size_t v = 0; v < columns.nodes; ++v)
        if (node[v] == 0) {
            node[v] = std::int64_t(nodes.size());
            nodes.push_back(v);
        }
    std::vector<std::string> solveIds(nodes.size());
    std::vector<double> solveAgreement(nodes.size());
    for (std::size_t k = 0; k < nodes.size(); ++k) {
        solveIds[k] = ids[nodes[k]];
        solveAgreement[k] = agreement[nodes[k]];
    }

    // Fold factor per crossing: 1 - the largest fold probability along its connecting segment.
    std::vector<double> foldScale(rows.size(), 1.);
    if (cfg.contains("folds")) {
        const Json& folds = cfg.at("folds");
        const auto foldStarted = Clock::now();
        const FoldGrid grid = foldGrid(folds.at("path").get<std::string>(), *region, folds.value("dilate", 0));
        std::size_t high = 0;
        double sum = 0.;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const double p = double(grid.segmentMax(points[r][0], points[r][1])) / 255.;
            foldScale[r] = 1. - p;
            high += p >= .5;
            sum += foldScale[r];
        }
        selection["folds"] = Json{{"path", folds.at("path")}, {"dilate_tokens", folds.value("dilate", 0)},
                                  {"crossings_with_fold_p_ge_0.5_percent", 100. * double(high) / double(std::max<std::size_t>(1, rows.size()))},
                                  {"mean_scale", sum / double(std::max<std::size_t>(1, rows.size()))},
                                  {"seconds", seconds(foldStarted)}};
    }

    std::vector<FiberSignEvent> events;
    events.reserve(rows.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::size_t e = rows[r];
        FiberSignEvent event;
        event.a = node[std::size_t(columns.endpoints[e][0])];
        event.b = node[std::size_t(columns.endpoints[e][1])];
        event.dot = eventDot(columns, e);
        event.windingDistance = columns.distance[e];
        event.scale = foldScale[r];
        events.push_back(event);
    }

    std::vector<int> fixedSigns;
    std::size_t unknownFixed = 0;
    if (cfg.contains("fixed_signs")) {
        const Json fixed = readJson(cfg.at("fixed_signs").get<std::string>());
        std::map<std::string, int> lookup;
        for (const auto& [key, value] : fixed.items()) lookup[key] = value.get<int>();
        fixedSigns.assign(nodes.size(), 0);
        std::size_t used = 0;
        for (std::size_t v = 0; v < nodes.size(); ++v) {
            const auto found = lookup.find(solveIds[v]);
            if (found == lookup.end()) continue;
            fixedSigns[v] = found->second;
            ++used;
        }
        unknownFixed = lookup.size() - used;
    }
    const double readSeconds = seconds(readStarted);

    const FiberSignResult result = solveFiberNormalSigns(solveAgreement, events, options, fixedSigns);

    Json history = Json::array();
    for (const auto& row : result.history)
        history.push_back(Json{{"step", row.step},
                               {"loss", row.objective},
                               {"pair_loss", row.pairLoss},
                               {"prior_loss", row.priorLoss},
                               {"broken_loss", row.brokenLoss},
                               {"exact_wrapped_l1_objective", row.exactObjective},
                               {"linear_iterations", row.linearIterations},
                               {"backtracks", row.backtracks},
                               {"seconds", row.seconds}});

    Json summary{
        {"config", cfg},
        {"input",
         Json{{"store", store.uuid(txn)},
              {"fibers", result.nodes},
              {"perpendicular_events", perpendicular},
              {"used_events", result.events},
              {"invalid_events_skipped", std::int64_t(perpendicular) - std::int64_t(selection["sign_crossings"].get<std::size_t>())},
              {"self_events", result.selfEvents},
              {"events_with_winding_distance", result.eventsWithWindingDistance},
              {"isolated_fibers", result.isolatedNodes},
              {"node_chunks", result.nodeChunks},
              {"event_chunks", result.eventChunks},
              {"fixed_signs", result.fixedNodes},
              {"fixed_signs_for_unknown_fibers", unknownFixed},
              {"read_seconds", readSeconds},
              {"selection", selection}}},
        {"options", optionsJson(cfg, options)},
        {"result",
         Json{{"objective", result.objective},
              {"pair_loss", result.pairLoss},
              {"prior_loss", result.priorLoss},
              {"broken_loss", result.brokenLoss},
              {"exact_wrapped_l1_objective", result.exactObjective},
              {"iterations", result.iterations},
              {"linear_iterations", result.linearIterations},
              {"converged", result.converged},
              {"linear_solver", result.linearSolver},
              {"sparse_library", result.sparseLibrary},
              {"threads_used", result.threadsUsed},
              {"solve_seconds", result.seconds}}},
        {"metrics", metricsJson(result.metrics)},
        {"history", history}};

    if (cfg.contains("signs_output")) {
        Json signs{{"ids", solveIds},
                   {"normal_convention", "inward"},
                   {"normal_sign", Json::array()},
                   {"sign_probability", result.signProbability},
                   {"broken", Json::array()},
                   {"wrapped_phase", Json::array()}};
        for (std::size_t v = 0; v < nodes.size(); ++v) {
            signs["normal_sign"].push_back(int(result.sign[v]));
            signs["broken"].push_back(result.broken[v] != 0);
            double wrapped = std::fmod(result.phase[v] + 1.0, 2.0);
            if (wrapped < 0.0) wrapped += 2.0;
            signs["wrapped_phase"].push_back(wrapped);
        }
        writeJson(cfg.at("signs_output").get<std::string>(), signs);
    }
    if (cfg.contains("events_output")) {
        Json dump{{"i", Json::array()}, {"j", Json::array()}, {"dot", Json::array()}, {"distance", Json::array()}};
        for (const auto& event : events) {
            dump["i"].push_back(event.a);
            dump["j"].push_back(event.b);
            dump["dot"].push_back(event.dot);
            dump["distance"].push_back(event.windingDistance);
        }
        writeJson(cfg.at("events_output").get<std::string>(), dump);
    }
    if (cfg.contains("consensus_output")) {
        std::vector<ConsensusCrossing> crossings(rows.size());
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const std::size_t e = rows[r];
            const auto& ev = events[r];
            auto& c = crossings[r];
            c.points = points[r];
            const double sa = result.sign[std::size_t(ev.a)], sb = result.sign[std::size_t(ev.b)];
            for (int a = 0; a < 3; ++a) {
                c.normals[0][a] = sa * columns.normalA[e][a];
                c.normals[1][a] = sb * columns.normalB[e][a];
            }
            for (auto& n : c.normals) {
                const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                for (auto& x : n) x /= std::max(len, 1e-12);
            }
            c.weight = fiberSignEventWeight(ev.dot, ev.windingDistance, options) * ev.scale;
            c.foldScale = ev.scale;
        }
        Json consensus;
        writeConsensus(cfg.at("consensus_output").get<std::string>(), crossings, cfg.value("consensus_cell", 128.),
                       cfg.value("consensus_contradiction", .2), cfg.value("consensus_min_crossings", std::int64_t{3}),
                       consensus);
        summary["consensus"] = consensus;
    }
    if (cfg.contains("output")) writeJson(cfg.at("output").get<std::string>(), summary);

    Json line = summary;
    line.erase("history");
    line.erase("config");
    std::cout << line.dump() << '\n';
    return 0;
}

}  // namespace

int main(const int argc, const char* const* argv)
{
    if (argc != 2) {
        std::cerr << "usage: vc_fiber_sign <config.json>\n";
        return 2;
    }
    try {
        return run(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << "vc_fiber_sign: " << error.what() << '\n';
        return 1;
    }
}
