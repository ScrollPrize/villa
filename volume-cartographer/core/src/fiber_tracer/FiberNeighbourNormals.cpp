#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"
#include <vc_object_store/objects/FiberGraphRegion.hpp>

#include "vc/core/util/SpatialBatches.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace vc::fiber_tracer
{
namespace
{

cv::Vec3d unitOrZero(const cv::Vec3d& v)
{
    const double n = cv::norm(v);
    return n > 0. ? v / n : cv::Vec3d(0, 0, 0);
}

}  // namespace

namespace
{
std::vector<std::size_t> offsetsOf(const std::vector<std::vector<FiberStripSample>>& samples)
{
    std::vector<std::size_t> begin(samples.size() + 1, 0);
    for (std::size_t f = 0; f < samples.size(); ++f) begin[f + 1] = begin[f] + samples[f].size();
    return begin;
}
std::vector<FiberStripSample> flatten(std::vector<std::vector<FiberStripSample>> samples)
{
    std::vector<FiberStripSample> flat;
    flat.reserve(offsetsOf(samples).back());
    for (auto& f : samples) flat.insert(flat.end(), f.begin(), f.end());
    return flat;
}
}  // namespace

FiberNeighbourField::FiberNeighbourField(std::vector<std::vector<FiberStripSample>> samples, std::vector<int> signs, const double radius)
    : FiberNeighbourField(std::vector<FiberStripSample>{}, offsetsOf(samples), std::move(signs), radius, &samples)
{
}

FiberNeighbourField::FiberNeighbourField(std::vector<FiberStripSample> samples, std::vector<std::size_t> begin,
                                         std::vector<int> signs, const double radius)
    : FiberNeighbourField(std::move(samples), std::move(begin), std::move(signs), radius, nullptr)
{
}

FiberNeighbourField::FiberNeighbourField(std::vector<FiberStripSample> samples, std::vector<std::size_t> begin,
                                         std::vector<int> signs, const double radius,
                                         std::vector<std::vector<FiberStripSample>>* nested)
    : samples_(nested ? flatten(std::move(*nested)) : std::move(samples)), signs_(std::move(signs)), cell_(radius), begin_(std::move(begin))
{
    if (begin_.empty() || begin_.front() != 0 || begin_.back() != samples_.size() || !std::is_sorted(begin_.begin(), begin_.end()))
        throw std::invalid_argument("neighbour field: fiber offsets must ascend from 0 to the sample count");
    const std::size_t listed = begin_.size() - 1;
    if (listed != signs_.size()) throw std::invalid_argument("neighbour field: one sign per fiber required");
    if (!(cell_ > 0.)) throw std::invalid_argument("neighbour field: radius must be positive");
    const std::size_t total = samples_.size();
    owner_.resize(total);
    // Uniform grid (cells of kGatherCell voxels) over the signed samples, in the order of their cell and then of the
    // samples.
    std::vector<std::size_t> keyedBegin(listed + 1, 0);
    for (std::size_t f = 0; f < listed; ++f) keyedBegin[f + 1] = keyedBegin[f] + (signs_[f] != 0 ? begin_[f + 1] - begin_[f] : 0);
    keyed_.resize(keyedBegin.back());
    const int threads = int(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1, 16));
    {
        std::atomic<std::size_t> next{0};
        constexpr std::size_t block = 1024;
        const auto work = [&] {
            for (std::size_t first; (first = next.fetch_add(block)) < listed;)
                for (std::size_t f = first; f < std::min(first + block, listed); ++f)
                    for (std::size_t i = begin_[f]; i < begin_[f + 1]; ++i) {
                        owner_[i] = std::uint32_t(f);
                        if (signs_[f] != 0) keyed_[keyedBegin[f] + (i - begin_[f])] = {key(samples_[i].point), std::uint32_t(i)};
                    }
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < threads; ++t) pool.emplace_back(work);
        work();
        for (auto& thread : pool) thread.join();
    }
    // The pairs are all different, so the order is the same on any number of threads.
    core::util::parallelSort(keyed_, std::less<>{}, threads);
    // Columns: the keys put z last, so the cells of one (x, y) column are one range of keyed_.
    for (std::size_t a = 0; a < keyed_.size();) {
        std::size_t b = a;
        while (b < keyed_.size() && keyed_[b].first >> 21 == keyed_[a].first >> 21) ++b;
        columns_.emplace(keyed_[a].first >> 21, std::make_pair(a, b));
        a = b;
    }
}

std::span<const FiberStripSample> FiberNeighbourField::fiber(const std::size_t f) const
{
    if (f >= fibers()) throw std::out_of_range("neighbour field: fiber out of range");
    return {samples_.data() + begin_[f], begin_[f + 1] - begin_[f]};
}

// Per-thread scratch of infer() and crossings(), reused across calls: a warm query allocates nothing.
struct FiberNeighbourField::Scratch {
    // The neighbours of every query sample: sample s's at [begin[s], begin[s + 1]) of `near`.
    std::vector<Near> nearby;
    std::vector<std::size_t> begin;
    // Per neighbour its fiber's slot among the sample's neighbour fibers, and per sample the number of slots; the
    // slots come from per-fiber marks stamped per sample.
    std::vector<std::uint32_t> fiberSlot, owners, mark, slotOf;
    std::uint32_t stamp = 0;
    std::vector<double> fiberSum, capSum, capTop;
    // Contacts: open-addressing table field sample -> its nearest query sample (`own`), gap and position in
    // `samples` (the distinct neighbour samples ascending); runs of consecutive samples of one fiber.
    struct Slot { std::uint32_t key, own, pos; double gap; };
    static constexpr std::uint32_t kEmpty = 0xffffffffu;
    std::vector<Slot> table;
    std::size_t mask = 0;
    std::vector<std::uint32_t> samples;
    std::vector<std::pair<std::size_t, std::size_t>> runs;
    std::vector<std::size_t> minima;
    std::vector<Contact> made, contact;  // contact: per position in `samples`
    std::vector<double> w, across;
    // Fold factors by neighbour cell offset while the query stays in one fold cell (`stamp` == generation: valid).
    std::vector<double> foldValue;
    std::vector<std::uint32_t> foldStamp;
    std::uint32_t generation = 0;

    Slot& slot(const std::uint32_t key)
    {
        for (std::size_t h = std::size_t((std::uint64_t(key) * 0x9E3779B97F4A7C15ull) >> 32) & mask;; h = (h + 1) & mask)
            if (table[h].key == key || table[h].key == kEmpty) return table[h];
    }
};

FiberNeighbourField::Scratch& FiberNeighbourField::scratch()
{
    thread_local Scratch s;
    return s;
}

std::uint64_t FiberNeighbourField::pack(const std::int64_t x, const std::int64_t y, const std::int64_t z)
{
    const auto c = [](std::int64_t v) { return std::uint64_t(v + (1 << 20)) & 0x1fffff; };
    return (c(x) << 42) | (c(y) << 21) | c(z);
}

std::uint64_t FiberNeighbourField::key(const cv::Vec3d& p)
{
    const auto c = [](double x) { return std::int64_t(std::floor(x / kGatherCell)); };
    return pack(c(p[0]), c(p[1]), c(p[2]));
}

void FiberNeighbourField::gather(const std::span<const FiberStripSample> query, const std::int64_t self,
                                 const std::set<std::uint32_t>* excluded, Scratch& g) const
{
    g.nearby.clear();
    g.fiberSlot.clear();
    g.owners.clear();
    g.begin.assign(1, 0);
    if (g.mark.size() != fibers()) { g.mark.assign(fibers(), 0); g.slotOf.assign(fibers(), 0); g.stamp = 0; }
    const double R = cell_, R2 = R * R, G = kGatherCell;
    const auto reach = std::int64_t(std::ceil(R / G));
    const auto cellOf = [&](double x) { return std::int64_t(std::floor(x / G)); };
    for (std::size_t s = 0; s < query.size(); ++s) {
        const cv::Vec3d p = query[s].point;
        const std::int64_t cx = cellOf(p[0]), cy = cellOf(p[1]);
        // The gap from p to a cell's extent along one axis (0 inside).
        const auto gapTo = [&](std::int64_t c, std::int64_t own, double v) {
            return c > own ? double(c) * G - v : c < own ? v - double(c + 1) * G : 0.;
        };
        // Every (x, y) column of cells that the sphere of radius R reaches, and in it the z cells it can reach.
        for (std::int64_t x = cx - reach; x <= cx + reach; ++x) {
            const double ex = gapTo(x, cx, p[0]);
            if (ex > R) continue;
            for (std::int64_t y = cy - reach; y <= cy + reach; ++y) {
                const double ey = gapTo(y, cy, p[1]), d2 = ex * ex + ey * ey;
                if (d2 > R2) continue;
                const auto column = columns_.find(pack(x, y, 0) >> 21);
                if (column == columns_.end()) continue;
                const double h = std::sqrt(R2 - d2);
                const std::uint64_t k0 = pack(x, y, cellOf(p[2] - h)), k1 = pack(x, y, cellOf(p[2] + h));
                const auto first = keyed_.begin() + std::ptrdiff_t(column->second.first), last = keyed_.begin() + std::ptrdiff_t(column->second.second);
                for (auto it = std::lower_bound(first, last, std::make_pair(k0, std::uint32_t(0))); it != last && it->first <= k1; ++it) {
                    const std::uint32_t j = it->second, o = owner_[j];
                    if (std::int64_t(o) == self || (excluded && excluded->count(o))) continue;
                    const double distance = cv::norm(samples_[j].point - p);
                    if (distance > R) continue;
                    g.nearby.push_back({o, j, distance});
                }
            }
        }
        // Per neighbour a slot of its fiber among this sample's neighbour fibers (first come, first numbered).
        if (++g.stamp == 0) { std::fill(g.mark.begin(), g.mark.end(), 0); g.stamp = 1; }
        std::uint32_t owners = 0;
        for (std::size_t k = g.begin.back(); k < g.nearby.size(); ++k) {
            const auto o = g.nearby[k].owner;
            if (g.mark[o] != g.stamp) { g.mark[o] = g.stamp; g.slotOf[o] = owners++; }
            g.fiberSlot.push_back(g.slotOf[o]);
        }
        g.owners.push_back(owners);
        g.begin.push_back(g.nearby.size());
    }
}

void FiberNeighbourField::contacts(Scratch& g) const
{
    // Every gathered neighbour sample's nearest own sample and gap (the first one on a tie).
    std::size_t capacity = 16;
    while (capacity < 2 * g.nearby.size()) capacity <<= 1;
    if (g.table.size() < capacity) g.table.resize(capacity);
    std::fill_n(g.table.begin(), capacity, Scratch::Slot{Scratch::kEmpty, 0, 0, 0.});
    g.mask = capacity - 1;
    g.samples.clear();
    for (std::size_t s = 0; s + 1 < g.begin.size(); ++s)
        for (std::size_t k = g.begin[s]; k < g.begin[s + 1]; ++k) {
            const auto& nb = g.nearby[k];
            auto& slot = g.slot(nb.index);
            if (slot.key == Scratch::kEmpty) {
                slot = {nb.index, std::uint32_t(s), 0, nb.distance};
                g.samples.push_back(nb.index);
            } else if (nb.distance < slot.gap) {
                slot.gap = nb.distance;
                slot.own = std::uint32_t(s);
            }
        }
    auto& js = g.samples;
    std::sort(js.begin(), js.end());
    for (std::size_t m = 0; m < js.size(); ++m) g.slot(js[m]).pos = std::uint32_t(m);
    g.runs.clear();
    for (std::size_t r0 = 0; r0 < js.size();) {
        std::size_t r1 = r0 + 1;
        while (r1 < js.size() && js[r1] == js[r1 - 1] + 1 && owner_[js[r1]] == owner_[js[r0]]) ++r1;
        g.runs.emplace_back(r0, r1);
        r0 = r1;
    }
}

void FiberNeighbourField::minima(Scratch& g, const std::size_t first, const std::size_t last)
{
    const auto gap = [&](std::size_t k) { return g.slot(g.samples[k]).gap; };
    g.minima.clear();
    for (std::size_t k = first; k < last; ++k)
        if ((k == first || gap(k) < gap(k - 1)) && (k + 1 == last || gap(k) <= gap(k + 1))) g.minima.push_back(k);
}

std::vector<FiberCrossingAxis> FiberNeighbourField::crossings(const std::span<const FiberStripSample> query,
                                                              const std::int64_t self,
                                                              const std::set<std::uint32_t>* excluded) const
{
    std::vector<FiberCrossingAxis> out;
    const std::size_t Q = query.size();
    if (Q < 2) return out;
    auto& g = scratch();
    gather(query, self, excluded, g);
    contacts(g);
    const auto unit = [](const cv::Vec3d& v) { const double n = cv::norm(v); return n > 0. ? v / n : cv::Vec3d(0, 0, 0); };
    for (const auto [r0, r1] : g.runs) {
        const std::uint32_t o = owner_[g.samples[r0]];
        const std::size_t lo = begin_[o], hi = begin_[o + 1];
        minima(g, r0, r1);
        for (const std::size_t m : g.minima) {
            const std::uint32_t j = g.samples[m];
            const auto& slot = g.slot(j);
            const double gap = slot.gap;
            const std::size_t own = slot.own;
            // Tangents over the neighbouring samples, as the contacts of infer() take them.
            const cv::Vec3d ownTangent = unit(query[std::min(own + 1, Q - 1)].point - query[own > 0 ? own - 1 : own].point);
            const cv::Vec3d partnerTangent = unit(samples_[std::min<std::size_t>(j + 1, hi - 1)].point - samples_[j > lo ? j - 1 : j].point);
            const cv::Vec3d x = ownTangent.cross(partnerTangent);
            if (!(cv::norm(x) > .5)) continue;
            FiberCrossingAxis crossing;
            crossing.arc = query[own].arc;
            crossing.axis = x;
            crossing.offset = samples_[j].point - query[own].point;
            crossing.gap = gap;
            crossing.ownTangent = ownTangent;
            out.push_back(crossing);
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& x, const auto& y) { return x.arc < y.arc; });
    return out;
}

std::vector<FiberNeighbourEstimate> FiberNeighbourField::infer(const std::span<const FiberStripSample> query,
                                                               const std::span<const FiberNeighbourVariant> variants,
                                                               const std::int64_t self,
                                                               const std::set<std::uint32_t>* excluded,
                                                               FiberNeighbourCounts* counts,
                                                               const vc::objects::FiberDilatedGrid* fold,
                                                               const double foldStep) const
{
    const std::size_t V = variants.size(), Q = query.size();
    bool anyFiber = false;
    double firstSigma = 0.;
    for (const auto& v : variants) {
        if (!(v.radius > 0.) || v.radius > cell_) throw std::invalid_argument("neighbour field: a variant's radius must be positive and within the field's");
        if (!(v.scales[0] > 0. && v.scales[1] > 0. && v.scales[2] > 0.) || !(v.firstSigma > 0.)
            || !(v.parallelScales[0] > 0. && v.parallelScales[1] > 0. && v.parallelScales[2] > 0.))
            throw std::invalid_argument("neighbour field: positive scales and first_sigma required");
        anyFiber = anyFiber || v.frame == FiberNeighbourFrame::Fiber;
        if (v.frame == FiberNeighbourFrame::TwoPass || (v.frame == FiberNeighbourFrame::Fiber && v.estimatedParallelFrame)) {
            if (firstSigma > 0. && firstSigma != v.firstSigma) throw std::invalid_argument("neighbour field: one first_sigma for all variants that use a first estimate");
            firstSigma = v.firstSigma;
        }
    }
    std::vector<FiberNeighbourEstimate> out(Q * V);
    if (Q == 0 || V == 0) return out;
    auto& g = scratch();
    auto& w = g.w;
    std::size_t fallbacks = 0, crossingCount = 0, parallelCount = 0;
    const auto queryTangent = [&](std::size_t i) {
        return unitOrZero(query[std::min(i + 1, Q - 1)].point - query[i > 0 ? i - 1 : i].point);
    };
    const auto fieldTangent = [&](std::size_t i, std::size_t lo, std::size_t hi) {
        return unitOrZero(samples_[std::min(i + 1, hi - 1)].point - samples_[i > lo ? i - 1 : i].point);
    };
    gather(query, self, excluded, g);
    // Contacts (fiber frame): along each run of consecutive samples of a
    // neighbour fiber the local gap minima are its contacts.
    if (anyFiber) {
        contacts(g);
        const auto& js = g.samples;
        g.contact.resize(js.size());
        for (const auto [r0, r1] : g.runs) {
            minima(g, r0, r1);
            const std::uint32_t o = owner_[js[r0]];
            g.made.clear();
            for (std::size_t m : g.minima) {
                const auto& slot = g.slot(js[m]);
                const cv::Vec3d x = queryTangent(slot.own).cross(fieldTangent(js[m], begin_[o], begin_[o + 1]));
                g.made.push_back({query[slot.own].arc, slot.gap, samples_[js[m]].arc, cv::norm(x) > .5});
            }
            std::size_t c = 0;
            for (std::size_t k = r0; k < r1; ++k) {
                const auto away = [&](std::size_t m) { return m > k ? m - k : k - m; };
                while (c + 1 < g.minima.size() && away(g.minima[c + 1]) <= away(g.minima[c])) ++c;
                g.contact[k] = g.made[c];
            }
        }
    }
    // Fold factors: a dense cube of neighbour cell offsets around the query's fold cell.
    std::int64_t foldReach = 0, foldSide = 0;
    std::array<std::int64_t, 3> foldCell{std::numeric_limits<std::int64_t>::min(), 0, 0};
    if (fold) {
        foldReach = std::int64_t(std::ceil(cell_ / fold->cell())) + 2;
        foldSide = 2 * foldReach + 1;
        const auto cube = std::size_t(foldSide * foldSide * foldSide);
        if (g.foldStamp.size() != cube) { g.foldStamp.assign(cube, 0); g.foldValue.assign(cube, 0.); g.generation = 0; }
    }
    const auto firstFiber = std::find_if(variants.begin(), variants.end(), [](const auto& x) { return x.frame == FiberNeighbourFrame::Fiber; });
    for (std::size_t s = 0; s < Q; ++s) {
        const cv::Vec3d t = queryTangent(s);
        const std::span<const Near> nearby(g.nearby.data() + g.begin[s], g.begin[s + 1] - g.begin[s]);
        const std::span<const std::uint32_t> fiberSlot(g.fiberSlot.data() + g.begin[s], nearby.size());
        const std::uint32_t owners = g.owners[s];
        const auto offsetOf = [&](const Near& nb) { return samples_[nb.index].point - query[s].point; };
        const auto normalOf = [&](const Near& nb) { return samples_[nb.index].normal * double(signs_[nb.owner]); };
        const cv::Matx33d P = cv::Matx33d::eye() - t * t.t();
        // Principal axis perpendicular to t, signed by the weighted majority.
        const auto estimate = [&](const std::vector<double>& weight) {
            FiberNeighbourEstimate est;
            cv::Matx33d tensor = cv::Matx33d::zeros();
            cv::Vec3d sum{0, 0, 0};
            double w2 = 0., fiber2 = 0.;
            g.fiberSum.assign(owners, 0.);
            for (std::size_t k = 0; k < nearby.size(); ++k) {
                const double x = weight[k];
                if (!(x > 0.)) continue;
                const cv::Vec3d normal = normalOf(nearby[k]);
                tensor += x * (normal * normal.t());
                sum += x * normal;
                est.weight += x; w2 += x * x; g.fiberSum[fiberSlot[k]] += x; ++est.count;
            }
            for (const double f : g.fiberSum) fiber2 += f * f;
            if (!(est.weight > 0.)) return est;
            const cv::Matx33d M = P * tensor * P;
            cv::Vec3d values;
            cv::Matx33d vectors;
            cv::eigen(M, values, vectors);
            est.axis = {vectors(0, 0), vectors(0, 1), vectors(0, 2)};
            const double trace = values[0] + values[1] + values[2];
            est.coherence = trace > 0. ? (values[0] - values[1]) / trace : 0.;
            const double m = sum.dot(est.axis);
            if (m < 0.) est.axis = -est.axis;
            est.margin = std::abs(m) / est.weight;
            est.effectiveSamples = est.weight * est.weight / w2;
            est.effectiveFibers = fiber2 > 0. ? est.weight * est.weight / fiber2 : 0.;
            return est;
        };
        // Fold factor per neighbour sample (1 without a fold grid): the fold path between the grid cells of the query
        // sample and of the neighbour sample, computed once per cell pair while the query stays in one cell.
        auto& across = g.across;
        across.clear();
        if (fold) {
            across.resize(nearby.size());
            const auto qc = fold->cellOf({query[s].point[0], query[s].point[1], query[s].point[2]});
            if (qc != foldCell) {
                foldCell = qc;
                if (++g.generation == 0) { std::fill(g.foldStamp.begin(), g.foldStamp.end(), 0); g.generation = 1; }
            }
            for (std::size_t k = 0; k < nearby.size(); ++k) {
                const auto& x = samples_[nearby[k].index].point;
                const auto nc = fold->cellOf({x[0], x[1], x[2]});
                const std::int64_t dx = nc[0] - qc[0] + foldReach, dy = nc[1] - qc[1] + foldReach, dz = nc[2] - qc[2] + foldReach;
                if (dx < 0 || dx >= foldSide || dy < 0 || dy >= foldSide || dz < 0 || dz >= foldSide)
                    throw std::logic_error("neighbour field: a neighbour beyond the fold cache");
                const auto at = std::size_t((dx * foldSide + dy) * foldSide + dz);
                if (g.foldStamp[at] != g.generation) {
                    g.foldStamp[at] = g.generation;
                    g.foldValue[at] = 1. - double(fold->cellPathMax(qc, nc, foldStep)) / 255.;
                }
                across[k] = g.foldValue[at];
            }
        }
        const auto applyFold = [&](std::vector<double>& weight) {
            for (std::size_t k = 0; k < across.size(); ++k) weight[k] *= across[k];
        };
        cv::Vec3d firstAxis{0, 0, 0};
        if (firstSigma > 0.) {
            w.assign(nearby.size(), 0.);
            for (std::size_t k = 0; k < nearby.size(); ++k) w[k] = std::exp(-0.5 * nearby[k].distance * nearby[k].distance / (firstSigma * firstSigma));
            applyFold(w);
            firstAxis = estimate(w).axis;
        }
        for (std::size_t v = 0; v < V; ++v) {
            const auto& variant = variants[v];
            cv::Vec3d n{0, 0, 0};
            if (variant.frame == FiberNeighbourFrame::Own) n = query[s].normal;
            if (variant.frame == FiberNeighbourFrame::Prediction) n = query[s].prediction;
            if (variant.frame == FiberNeighbourFrame::TwoPass) n = firstAxis;
            n = unitOrZero(P * n);  // perpendicular to the own tangent
            const bool framed = variant.frame != FiberNeighbourFrame::Isotropic && cv::norm(n) > 0. && cv::norm(t) > 0.;
            fallbacks += variant.frame != FiberNeighbourFrame::Isotropic && variant.frame != FiberNeighbourFrame::Fiber && !framed;
            w.assign(nearby.size(), 0.);
            if (variant.frame == FiberNeighbourFrame::Fiber) {
                cv::Vec3d pn = unitOrZero(P * query[s].prediction);
                if (variant.estimatedParallelFrame && !(cv::norm(pn) > 0.)) pn = unitOrZero(P * firstAxis);
                const bool parallelFramed = cv::norm(pn) > 0. && cv::norm(t) > 0.;
                const bool count = &variant == &*firstFiber;
                for (std::size_t k = 0; k < nearby.size(); ++k) {
                    if (nearby[k].distance > variant.radius) continue;
                    const auto& c = g.contact[g.slot(nearby[k].index).pos];
                    double g;
                    if (c.crossing) {
                        const double a = (c.ownArc - query[s].arc) / variant.scales[0], h = c.gap / variant.scales[1],
                                     pa = (samples_[nearby[k].index].arc - c.partnerArc) / variant.scales[2];
                        g = std::sqrt(a * a + h * h + pa * pa);
                    } else {
                        g = parallelFramed ? scaledFrameGap(offsetOf(nearby[k]), t, pn, variant.parallelScales) : nearby[k].distance / variant.parallelScales[0];
                    }
                    if (count) (c.crossing ? crossingCount : parallelCount) += 1;
                    w[k] = gapFalloffFactor(variant.falloff, g);
                }
            } else
            for (std::size_t k = 0; k < nearby.size(); ++k) {
                if (nearby[k].distance > variant.radius) continue;
                const double g = framed ? scaledFrameGap(offsetOf(nearby[k]), t, n, variant.scales) : nearby[k].distance / variant.scales[0];
                w[k] = gapFalloffFactor(variant.falloff, g);
            }
            if (variant.fiberCap) {
                // Each neighbour fiber's weights scaled to sum to its largest one.
                g.capSum.assign(owners, 0.);
                g.capTop.assign(owners, 0.);
                for (std::size_t k = 0; k < nearby.size(); ++k) {
                    g.capSum[fiberSlot[k]] += w[k];
                    g.capTop[fiberSlot[k]] = std::max(g.capTop[fiberSlot[k]], w[k]);
                }
                for (std::size_t k = 0; k < nearby.size(); ++k)
                    if (g.capSum[fiberSlot[k]] > 0.) w[k] *= g.capTop[fiberSlot[k]] / g.capSum[fiberSlot[k]];
            }
            applyFold(w);
            out[s * V + v] = estimate(w);
        }
    }
    if (counts) {
        counts->frameFallbacks += fallbacks;
        counts->crossingPairs += crossingCount;
        counts->parallelPairs += parallelCount;
    }
    return out;
}

std::size_t setFiberNeighbourTargets(const FiberStripChain& chain, const std::span<const FiberStripSample> list,
                                     const double weight, const double sigma, std::vector<FiberStripAxisTarget>& targets)
{
    if (!(sigma > 0.) || weight < 0.) throw std::invalid_argument("neighbour_sigma must be positive and neighbour_weight >= 0");
    if (chain.points.empty() || list.empty()) return 0;
    if (targets.size() != chain.points.size()) throw std::invalid_argument("neighbour targets: one target per chain point required");
    std::size_t nodes = 0;
    for (std::size_t k = 0; k < chain.points.size(); ++k) {
        cv::Vec3d mean{0, 0, 0};
        double sum = 0.;
        const auto lo = std::lower_bound(list.begin(), list.end(), chain.arc[k] - 3 * sigma, [](const auto& a, double x) { return a.arc < x; });
        for (auto it = lo; it != list.end() && it->arc <= chain.arc[k] + 3 * sigma; ++it) {
            const double d = it->arc - chain.arc[k], f = std::exp(-0.5 * d * d / (sigma * sigma));
            mean += f * it->normal;
            sum += f;
        }
        const double length = cv::norm(mean);
        if (!(sum > 0.) || !(length > 0.)) continue;
        auto& target = targets[k];
        target.signedAxis = mean / length;
        target.signedWeight = weight * std::min(1., sum) * length / sum;
        ++nodes;
    }
    return nodes;
}

}  // namespace vc::fiber_tracer
