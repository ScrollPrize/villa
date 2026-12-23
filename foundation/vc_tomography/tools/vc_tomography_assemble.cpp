// vc_tomography_assemble: completes a volume that several runs wrote in parts (vc_tomography_reconstruct --part_of_z),
// once every part's store has been copied into one (vc_tomography::assemble_parts, vc_tomography/zarr.hpp).
//
//   vc_tomography_assemble STORE.zarr [--allow_gaps] [--plan] [--threads N]
//
// Writes the coarser levels' chunks that lie across parts, from the level below, then the group's attributes (a
// reader finds the volume only then), and - for parts written with --metadata_json - metadata.json last, removing the
// parts' records (vc_tomography_parts/: their content is in metadata.json and the attributes). Sharded levels are
// written in whole shards. Fails when the parts are not of one volume (calibration, window, options), overlap, or
// leave slices no part holds (--allow_gaps: those stay 0).
// --plan: writes nothing; prints the lowest level with chunks across parts. A copy of the store needs only the parts'
// records (vc_tomography_parts/), the arrays' metadata (*/.zarray or */zarr.json) and the levels from that level less
// one up. Parts on multiples of 2048 slices with the atlas shards (docs/reconstruction.md) share levels 6 and 7 only:
// the copy needs level 5 and up.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "vc_tomography/zarr.hpp"

int main(int argc, char** argv) {
    std::string store;
    bool allow_gaps = false, plan = false;
    int threads = 16;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--allow_gaps") allow_gaps = true;
        else if (arg == "--plan") plan = true;
        else if (arg == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!arg.empty() && arg[0] != '-' && store.empty()) store = arg;
        else store.clear(), i = argc;
    }
    if (store.empty() || threads < 1) {
        std::fprintf(stderr, "usage: vc_tomography_assemble STORE.zarr [--allow_gaps] [--plan] [--threads N]\n(see the head of tools/vc_tomography_assemble.cpp)\n");
        return 2;
    }
    try {
        const auto said = vc_tomography::assemble_parts(store, allow_gaps, plan, threads, [](const std::string& line) { std::printf("%s\n", line.c_str()); });
        if (plan) std::printf("first_shared_level %d\n", said.first_shared_level);
        else std::printf("%lld chunks of the coarser levels written\n", static_cast<long long>(said.chunks_written));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vc_tomography_assemble: %s\n", e.what());
        return 1;
    }
    return 0;
}
