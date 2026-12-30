// vc_fiber_cache <config.json>: builds the fiber cache of a winding solve, or
// reuses it when its inputs and parameters are unchanged
// (vc/fiber_graph/FiberCacheBuild.hpp), then optionally measures loading it.
//
// Keys: winding_store, umbilicus, cache (output file); optional winding_run,
// strip_run, sign_run, spacing (16), max_gap (48), lift_reach (75), lift_unit (1/128),
// z_range [z0, z1], workers (32).
// Loading: device (CUDA device to load onto), load_repeats (3), cold (drop the
// file from the page cache before each load). obj: an OBJ of the points of the
// obj_blocks (4) largest block entries, one group per family and winding.
// Prints a JSON report.
#include "vc/fiber_graph/FiberCacheBuild.hpp"

#ifdef __linux__
#include <fcntl.h>
#include <malloc.h>
#include <unistd.h>
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>

namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

void dropFromPageCache(const std::filesystem::path& path)
{
#ifdef __linux__
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + path.string());
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
#else
    throw std::runtime_error("cold loads need Linux (posix_fadvise): " + path.string());
#endif
}

Json checksumJson(const vc::geometry::FiberCacheChecksum& c)
{
    return {{"h_points", c.hPoints}, {"v_points", c.vPoints}, {"h_winding_sum", c.hWinding}, {"v_winding_sum", c.vWinding},
            {"v_lift_sum", c.vLift}, {"h_position_sum", c.hPosition}, {"v_position_sum", c.vPosition}};
}

Json stats(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    return {{"min", values.front()}, {"median", values[values.size() / 2]}, {"max", values.back()}, {"runs", values.size()}};
}

void writeObj(const std::filesystem::path& path, const vc::geometry::FiberCacheView& v, std::size_t count)
{
    std::vector<int64_t> order(std::size_t(v.blockCount));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return v.blocks[a].hCount + v.blocks[a].vCount > v.blocks[b].hCount + v.blocks[b].vCount;
    });
    order.resize(std::min<std::size_t>(count, order.size()));
    // (family, winding) -> points
    std::map<std::pair<int, int>, std::vector<std::array<float, 3>>> groups;
    for (const auto b : order) {
        const auto& block = v.blocks[b];
        for (int64_t i = block.hFirst; i < block.hFirst + block.hCount; ++i) {
            std::array<float, 3> p;
            vc::geometry::FiberCacheView::position(block, v.hXyz, i, p.data());
            groups[{0, v.hWinding[i]}].push_back(p);
        }
        for (int64_t i = block.vFirst; i < block.vFirst + block.vCount; ++i) {
            std::array<float, 3> p;
            vc::geometry::FiberCacheView::position(block, v.vXyz, i, p.data());
            groups[{1, v.vWinding[i]}].push_back(p);
        }
    }
    std::ofstream out(path);
    for (const auto& [group, points] : groups) {
        out << "g " << (group.first ? "v" : "h") << "_winding_" << group.second << '\n';
        for (const auto& p : points) out << "v " << p[0] << ' ' << p[1] << ' ' << p[2] << '\n';
    }
    if (!out.flush()) throw std::runtime_error("cannot write " + path.string());
}

int run(const Json& cfg)
{
    vc::fiber_graph::FiberCacheSource source;
    source.windingStore = cfg.at("winding_store").get<std::string>();
    source.umbilicus = cfg.at("umbilicus").get<std::string>();
    if (cfg.contains("winding_run")) source.windingRun = cfg.at("winding_run").get<std::string>();
    if (cfg.contains("strip_run")) source.stripRun = cfg.at("strip_run").get<std::string>();
    if (cfg.contains("sign_run")) source.signRun = cfg.at("sign_run").get<std::string>();
    vc::fiber_graph::FiberCacheBuildOptions options;
    options.spacing = cfg.value("spacing", options.spacing);
    options.maxGap = cfg.value("max_gap", options.maxGap);
    options.liftReach = cfg.value("lift_reach", options.liftReach);
    options.liftUnit = cfg.value("lift_unit", options.liftUnit);
    options.workers = cfg.value("workers", options.workers);
    if (cfg.contains("z_range")) options.zRange = cfg.at("z_range").get<std::array<double, 2>>();
    const std::filesystem::path cache = cfg.at("cache").get<std::string>();

    std::cerr << "fiber cache: start" << std::endl;
    Json report = vc::fiber_graph::ensureFiberCache(cache, source, options);
    std::cerr << "fiber cache: " << (report["cached"].get<bool>() ? "reused" : "built") << " " << cache << std::endl;
    report["bytes"] = std::filesystem::file_size(cache);

    const std::size_t repeats = cfg.value("load_repeats", std::size_t{3});
    const bool cold = cfg.value("cold", false);
    std::optional<vc::geometry::FiberCacheChecksum> hostSum;
    {
        std::vector<double> times;
        for (std::size_t r = 0; r < repeats; ++r) {
            if (cold) dropFromPageCache(cache);
            const auto at = Clock::now();
            const auto host = vc::geometry::readFiberCache(cache, options.workers);
            times.push_back(seconds(at));
            if (!hostSum) {
                hostSum = vc::geometry::fiberCacheChecksum(host.view());
                if (cfg.contains("obj")) writeObj(cfg.at("obj").get<std::string>(), host.view(), cfg.value("obj_blocks", std::size_t{4}));
            }
        }
        report["load_host_seconds"] = stats(times);
        std::cerr << "fiber cache: host loads done" << std::endl;
        report["checksum"] = checksumJson(*hostSum);
    }
    if (cfg.contains("device")) {
        const int device = cfg.at("device").get<int>();
        std::vector<double> total, header, allocate, transfer;
        bool agree = true;
        for (std::size_t r = 0; r < repeats; ++r) {
            if (cold) dropFromPageCache(cache);
            const vc::geometry::FiberCacheDevice loaded(cache, device, options.workers);
            const auto& t = loaded.timings();
            total.push_back(t.total); header.push_back(t.header); allocate.push_back(t.allocate); transfer.push_back(t.transfer);
            if (r == 0) agree = vc::geometry::fiberCacheChecksum(loaded) == *hostSum;
            std::cerr << "fiber cache: device load " << r << " in " << t.total << " s" << std::endl;
        }
        report["load_device"] = {{"device", device}, {"cold_page_cache", cold}, {"total_seconds", stats(total)},
                                 {"header_seconds", stats(header)}, {"allocate_seconds", stats(allocate)},
                                 {"transfer_seconds", stats(transfer)}, {"checksum_matches_host", agree}};
        if (!agree) { std::cout << report.dump(1) << '\n'; throw std::runtime_error("the device copy's checksum differs from the host's"); }
    }
    std::cout << report.dump(1) << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    // Many threads decode many small arrays: grow malloc's heaps in large steps, else their address-space lock
    // (taken per growth step) serialises the parallel reads.
#ifdef __GLIBC__
    mallopt(M_TOP_PAD, 64 << 20);
#endif
    try {
        if (argc != 2) {
            std::cerr << "usage: vc_fiber_cache <config.json>\n";
            return 2;
        }
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error(std::string("cannot read ") + argv[1]);
        Json cfg;
        in >> cfg;
        return run(cfg);
    } catch (const std::exception& problem) {
        std::cerr << "vc_fiber_cache: " << problem.what() << '\n';
        return 1;
    }
}
