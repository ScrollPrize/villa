// vc_fold_crossing_cache <constraints store> <out.bin>
// One-time local cache of the measured H-V crossings of an extraction: every perpendicular graph event with a valid
// connector (base point b - base point a: the sheet normal at the crossing, sign meaningless).
// Out (VCXCON01): magic, u64 count, then per crossing fibre a's uuid (16 bytes), arc on fibre a (float, base voxels),
// connector xyz (3 floats). The position is fibre a's strip point at that arc (joined by the consumer).
#include "FoldToolCommon.hpp"
#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include <vc_object_store/objects/ObjectCollection.hpp>
#include <fstream>
#include <iostream>

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "usage: vc_fold_crossing_cache constraints.vcobj out.bin\n";
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    vc::objects::OpenOptions o;
    o.readOnly = true;
    auto store = vc::objects::ObjectCollection::open(argv[1], o);
    const auto txn = store.read();
    const auto g = vc::objects::readFiberGraphColumns(store, txn, 32);
    std::cerr << g.events << " events, " << g.nodes << " fibres, " << secs(t0) << " s\n";
    std::ofstream out(argv[2], std::ios::binary);
    out.write("VCXCON01", 8);
    std::uint64_t n = 0;
    out.write(reinterpret_cast<const char*>(&n), 8);
    std::size_t parallel = 0, invalid = 0;
    for (std::size_t e = 0; e < g.events; ++e) {
        if (g.parallel[e]) { ++parallel; continue; }
        const auto& c = g.connector[e];
        if (!g.validConnector[e] || !(c[0] * c[0] + c[1] * c[1] + c[2] * c[2] > 0)) { ++invalid; continue; }
        const auto& uuid = g.fiberUuids[g.endpoints[e][0]];
        const float rec[4] = {float(g.arcs[e][0]), float(c[0]), float(c[1]), float(c[2])};
        out.write(reinterpret_cast<const char*>(uuid.data()), 16);
        out.write(reinterpret_cast<const char*>(rec), sizeof rec);
        ++n;
    }
    out.seekp(8);
    out.write(reinterpret_cast<const char*>(&n), 8);
    std::cerr << n << " crossings written (" << 100. * n / g.events << " % of events; parallel "
              << 100. * parallel / g.events << " %, perpendicular without a valid connector "
              << 100. * invalid / g.events << " %), " << secs(t0) << " s\n";
}
