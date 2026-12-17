#include "vc_object_store/geometry/FiberCrossingExport.hpp"
#include "vc_object_store/ParallelFor.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace vc::geometry {

namespace {
constexpr std::size_t kBlock = 1 << 16;

struct Placed {bool aInner = true; uint8_t head = 0; int64_t label = 0; double separation = 0;};
}  // namespace

FiberCrossingExport fiberCrossingExport(const FiberCrossingExportInput& in, bool parallel, std::size_t workers)
{
    const std::size_t n = in.row.size(), fibers = in.family.size();
    const bool byWinding = !in.winding.empty();
    if (in.fiberA.size() != n || in.fiberB.size() != n || in.transport.size() != n || in.arcs.size() != 2 * n
        || in.anchors.size() != 6 * n || in.distance.size() != n || in.sign.size() != n)
        throw std::invalid_argument("crossing export event columns differ in length");
    if (byWinding != !in.main.empty() || (byWinding && (in.winding.size() != fibers || in.main.size() != fibers)))
        throw std::invalid_argument("crossing export: winding and main come together, one per catalog fiber");
    if (in.offset.size() != fibers + 1 || in.offset.front() != 0 || in.xyz.size() != 3 * std::size_t(in.offset.back())
        || in.arc.size() != std::size_t(in.offset.back()))
        throw std::invalid_argument("crossing export: packed catalog geometry differs from the catalog");
    if (!workers) throw std::invalid_argument("crossing export needs workers");

    // Which events are kept, and where each block's kept events start.
    const std::size_t blocks = (n + kBlock - 1) / kBlock;
    std::vector<std::size_t> start(blocks + 1, 0);
    vc::objects::parallelFor(blocks, workers, [&](std::size_t b) {
        std::size_t kept = 0;
        for (std::size_t k = b * kBlock; k < std::min(n, (b + 1) * kBlock); ++k) {
            const auto a = in.fiberA[k], c = in.fiberB[k];
            if (a < 0 || c < 0 || std::size_t(a) >= fibers || std::size_t(c) >= fibers)
                throw std::invalid_argument("crossing export: an event names a fiber outside the catalog");
            if ((in.family[a] == in.family[c]) != parallel)
                throw std::invalid_argument(parallel ? "a parallel constraint joins fibers of two families"
                                                     : "a perpendicular crossing joins two fibers of one family");
            if (!byWinding && !parallel && in.sign[k] == 0)
                throw std::invalid_argument("a used perpendicular crossing has no sign order");
            kept += !byWinding || (in.main[a] && in.main[c]);
        }
        start[b + 1] = kept;
    });
    for (std::size_t b = 0; b < blocks; ++b) start[b + 1] += start[b];
    const std::size_t m = start[blocks];

    FiberCrossingExport out;
    out.row.resize(m); out.inner.resize(m); out.outer.resize(m); out.head.resize(m);
    if (byWinding) {out.label.resize(m); out.separation.resize(m);}
    out.arcInner.resize(m); out.arcOuter.resize(m); out.anchorInner.resize(3 * m); out.anchorOuter.resize(3 * m);
    out.measuredSeparation.resize(m);

    const auto place = [&](std::size_t k) {
        const auto a = in.fiberA[k], c = in.fiberB[k];
        Placed p;
        if (!byWinding) {
            p.aInner = in.sign[k] >= 0;
            p.head = uint8_t(in.family[p.aInner ? a : c] != 0);
            return p;
        }
        const int64_t step = in.winding[c] - in.winding[a] - in.transport[k];
        if (parallel) {
            p.aInner = step >= 0;
            p.head = uint8_t(in.family[a] != 0);
            p.separation = double(std::llabs(step));
            p.label = std::min<int64_t>(std::llabs(step), 2);
            return p;
        }
        // Oriented from the H fiber, a step s places V at s + 1/2 turns outside H.
        const bool aIsH = in.family[a] == 0;
        const int64_t stepHv = aIsH ? step : -step;
        const bool hInner = stepHv >= 0;
        p.aInner = aIsH == hInner;
        p.head = uint8_t(!hInner);
        p.separation = std::abs(double(stepHv) + 0.5);
        p.label = std::min<int64_t>(hInner ? stepHv : -stepHv - 1, 2);
        return p;
    };
    vc::objects::parallelFor(blocks, workers, [&](std::size_t b) {
        std::size_t at = start[b];
        for (std::size_t k = b * kBlock; k < std::min(n, (b + 1) * kBlock); ++k) {
            const auto a = in.fiberA[k], c = in.fiberB[k];
            if (byWinding && !(in.main[a] && in.main[c])) continue;
            const auto p = place(k);
            const int first = p.aInner ? 0 : 1;
            out.row[at] = in.row[k];
            out.inner[at] = p.aInner ? a : c;
            out.outer[at] = p.aInner ? c : a;
            out.head[at] = p.head;
            if (byWinding) {out.label[at] = p.label; out.separation[at] = p.separation;}
            out.arcInner[at] = in.arcs[2 * k + first];
            out.arcOuter[at] = in.arcs[2 * k + 1 - first];
            std::copy_n(&in.anchors[6 * k + 3 * first], 3, &out.anchorInner[3 * at]);
            std::copy_n(&in.anchors[6 * k + 3 * (1 - first)], 3, &out.anchorOuter[3 * at]);
            out.measuredSeparation[at] = std::abs(in.distance[k]);
            ++at;
        }
    });

    // The fiber table: every catalog fiber a kept crossing names, ascending; crossings name table positions.
    std::vector<int64_t> position(fibers, -1);
    for (std::size_t i = 0; i < m; ++i) position[out.inner[i]] = position[out.outer[i]] = 0;
    for (std::size_t f = 0; f < fibers; ++f)
        if (position[f] == 0) {position[f] = int64_t(out.fibers.size()); out.fibers.push_back(int64_t(f));}
    vc::objects::parallelFor((m + kBlock - 1) / kBlock, workers, [&](std::size_t b) {
        for (std::size_t i = b * kBlock; i < std::min(m, (b + 1) * kBlock); ++i) {
            out.inner[i] = position[out.inner[i]];
            out.outer[i] = position[out.outer[i]];
        }
    });
    const std::size_t used = out.fibers.size();
    out.fiberOffset.resize(used + 1, 0);
    for (std::size_t t = 0; t < used; ++t)
        out.fiberOffset[t + 1] = out.fiberOffset[t] + (in.offset[out.fibers[t] + 1] - in.offset[out.fibers[t]]);
    const auto points = std::size_t(out.fiberOffset.back());
    out.fiberXyz.resize(3 * points);
    out.fiberArc.resize(points);
    vc::objects::parallelFor(used, workers, [&](std::size_t t) {
        const auto from = std::size_t(in.offset[out.fibers[t]]), to = std::size_t(out.fiberOffset[t]);
        const auto count = std::size_t(out.fiberOffset[t + 1]) - to;
        for (std::size_t p = 0; p < count; ++p) {
            for (int d = 0; d < 3; ++d) out.fiberXyz[3 * (to + p) + d] = float(in.xyz[3 * (from + p) + d]);
            out.fiberArc[to + p] = float(in.arc[from + p]);
        }
    });
    return out;
}

}  // namespace vc::geometry
