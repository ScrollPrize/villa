// Second opinion on a tracer-Inpaint fill, without Python: the C++ port of
// inpaint_second_opinion.py. Writes next to the inpainted tifxyz, as the Python tool does:
//   inpaint_trust.tif    uint8, 0 not filled, 1 trusted, 2 check, 3 do not read ink here
//   inpaint_risk.tif     uint8, 0 not filled, else round(254 p) + 1
//   second_opinion.json  counts, alignment, fingerprint; the same block as "inpaint_trust" in meta.json
// The surface itself is not changed.

#include "vc/core/util/InpaintSecondOpinion.hpp"
#include "vc/core/util/QuadSurface.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace fs = std::filesystem;
namespace so = vc::core::util::second_opinion;

namespace {

void usage()
{
    std::cerr << "usage: vc_inpaint_second_opinion <inpainted.tifxyz> --prediction <zarr location>\n"
                 "                                 [--original <before-inpaint.tifxyz>] [--alignment <value>]\n"
                 "  --prediction  the surface-prediction volume (local path or s3:// / https:// zarr; level 0 is read)\n"
                 "  --original    the surface before Inpaint; else filled cells are where inpaint_support > 0\n"
                 "  --alignment   use this alignment value instead of measuring it\n";
}

void writeJson(const fs::path& path, const nlohmann::json& body)
{
    const fs::path tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp);
        out << body.dump(1) << "\n";
        if (!out) throw std::runtime_error("cannot write " + tmp.string());
    }
    fs::rename(tmp, path);
}

} // namespace

int main(int argc, char** argv)
{
    fs::path inpainted, original;
    std::string prediction;
    so::Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--prediction" && i + 1 < argc) prediction = argv[++i];
        else if (a == "--original" && i + 1 < argc) original = argv[++i];
        else if (a == "--alignment" && i + 1 < argc) options.alignmentOverride = std::stod(argv[++i]);
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (inpainted.empty() && !a.empty() && a[0] != '-') inpainted = a;
        else { usage(); return 2; }
    }
    if (inpainted.empty() || prediction.empty()) { usage(); return 2; }

    try {
        const auto t0 = std::chrono::steady_clock::now();
        auto surface = load_quad_from_tifxyz(inpainted);
        const cv::Mat_<cv::Vec3f> points = surface->rawPoints().clone();
        const auto names = surface->channelNames();
        const auto has = [&](const std::string& n) { return std::find(names.begin(), names.end(), n) != names.end(); };
        // The tracer's own flags (kept as inpaint_support_tracer when the Python tool's --overlay replaced them).
        const std::string supportName = has("inpaint_support_tracer") ? "inpaint_support_tracer" : "inpaint_support";
        cv::Mat_<uint8_t> support;
        if (has(supportName)) {
            const cv::Mat s = surface->channel(supportName, SURF_CHANNEL_NORESIZE);
            if (s.type() == CV_8UC1 && s.size() == points.size()) support = s;
        }
        so::ZarrSampler sampler(prediction);
        so::Result result;
        if (!original.empty()) {
            auto before = load_quad_from_tifxyz(original);
            result = so::secondOpinion(before->rawPoints(), points, support, sampler, {}, options);
        } else {
            if (support.empty()) throw std::runtime_error("no inpaint_support channel: pass --original");
            cv::Mat_<uint8_t> filled = support > 0;
            result = so::secondOpinion(points, filled, support, sampler, {}, options);
        }
        for (const auto& line : result.log) std::cout << line << "\n";
        if (result.alignment < options.minAlignment)
            std::cout << "WARNING: this trace does not sit on this prediction volume (alignment " << result.alignment
                      << "); every fill is marked \"do not read\".\n";

        if (!cv::imwrite((inpainted / "inpaint_trust.tif").string(), result.trust) ||
            !cv::imwrite((inpainted / "inpaint_risk.tif").string(), result.riskU8))
            throw std::runtime_error("cannot write the trust images");
        nlohmann::json report = so::trustReport(result, points, prediction);
        nlohmann::json full = report;
        full["holes"] = result.holes;
        full["holes_skipped"] = result.holesSkipped;
        writeJson(inpainted / "second_opinion.json", full);
        nlohmann::json meta = nlohmann::json::object();
        if (std::ifstream in(inpainted / "meta.json"); in) meta = nlohmann::json::parse(in);
        meta["inpaint_trust"] = report;
        writeJson(inpainted / "meta.json", meta);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "alignment " << result.alignment << ", " << result.filled << " filled cells: " << result.trusted << " trusted, "
                  << result.check << " check, " << result.doNotRead << " do not read (" << secs << " s)\n";
    } catch (const std::exception& e) {
        std::cerr << "vc_inpaint_second_opinion: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
