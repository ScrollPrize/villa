// Second opinion on a tracer-Inpaint fill, without Python: the C++ port of
// inpaint_second_opinion.py. Writes next to the inpainted tifxyz, as the Python tool does:
//   inpaint_trust.tif    uint8, 0 not filled, 1 trusted, 2 check, 3 do not read ink here
//   inpaint_risk.tif     uint8, 0 not filled, else round(254 p) + 1
//   second_opinion.json  counts, alignment, fingerprint; the same block as "inpaint_trust" in meta.json
// With --ct it also runs the drift check (has the fill climbed onto a neighbouring sheet?),
// moves every drifted cell down one trust class and writes
//   inpaint_drift.tif    float32, drift in voxels per checked filled cell, -1 elsewhere
// The surface itself is not changed.

#include "vc/core/util/InpaintSecondOpinion.hpp"
#include "vc/core/util/QuadSurface.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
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
                 "                                 [--ct <zarr location>] [--original <before-inpaint.tifxyz>]\n"
                 "                                 [--alignment <value>] [--alignment-samples <n>] [--alignment-only]\n"
                 "  --prediction  the surface-prediction volume (local path or s3:// / https:// zarr; level 0 is read)\n"
                 "  --ct          the CT volume of the same scan: also run the drift check and move a filled cell that\n"
                 "                drifted more than 2.5 voxels across the sheets down one class\n"
                 "  --original    the surface before Inpaint; else filled cells are where inpaint_support > 0\n"
                 "  --alignment   use this alignment value instead of measuring it\n"
                 "  --alignment-samples  traced cells sampled for the alignment check (default 1000)\n"
                 "  --alignment-only     print the alignment of the trace with the prediction volume and stop\n";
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
    std::string prediction, ct;
    so::Options options;
    bool alignmentOnly = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--prediction" && i + 1 < argc) prediction = argv[++i];
        else if (a == "--ct" && i + 1 < argc) ct = argv[++i];
        else if (a == "--original" && i + 1 < argc) original = argv[++i];
        else if (a == "--alignment" && i + 1 < argc) options.alignmentOverride = std::stod(argv[++i]);
        else if (a == "--alignment-samples" && i + 1 < argc) options.alignmentSamples = std::stoi(argv[++i]);
        else if (a == "--alignment-only") alignmentOnly = true;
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
        if (alignmentOnly) {
            // Of the traced cells only: the surface before Inpaint when given, else the cells Inpaint did not fill.
            cv::Mat_<cv::Vec3f> traced = points.clone();
            if (!original.empty()) traced = load_quad_from_tifxyz(original)->rawPoints().clone();
            else if (!support.empty()) traced.setTo(cv::Scalar::all(-1.0f), support > 0);
            const double value = so::alignment(traced, sampler, options.alignmentSamples);
            std::cout << "alignment " << value << (value < options.minAlignment ? " (below " : " (at or above ")
                      << options.minAlignment << ")\n";
            return 0;
        }
        so::Result result;
        cv::Mat_<uint8_t> filled;
        if (!original.empty()) {
            auto before = load_quad_from_tifxyz(original);
            const cv::Mat_<cv::Vec3f>& traced = before->rawPoints();
            if (traced.size() != points.size()) throw std::runtime_error("--original and the inpainted surface differ in size");
            filled = cv::Mat_<uint8_t>(points.rows, points.cols, uint8_t(0));
            for (int y = 0; y < points.rows; ++y)
                for (int x = 0; x < points.cols; ++x)
                    filled(y, x) = traced(y, x)[0] == -1.0f && points(y, x)[0] != -1.0f;
            result = so::secondOpinion(traced, points, support, sampler, {}, options);
        } else {
            if (support.empty()) throw std::runtime_error("no inpaint_support channel: pass --original");
            filled = support > 0;
            result = so::secondOpinion(points, filled, support, sampler, {}, options);
        }
        for (const auto& line : result.log) std::cout << line << "\n";
        so::DriftResult drift;
        if (!ct.empty()) {
            so::ZarrSampler ctSampler(ct, std::size_t(1) << 30);
            drift = so::fillDrift(points, filled, ctSampler, sampler);
            for (const auto& line : drift.log) std::cout << line << "\n";
            so::applyDriftVeto(result, drift);
        }
        if (result.alignment < options.minAlignment)
            std::cout << "WARNING: this trace does not sit on this prediction volume (alignment " << result.alignment
                      << "); every fill is marked \"do not read\".\n";

        if (!cv::imwrite((inpainted / "inpaint_trust.tif").string(), result.trust) ||
            !cv::imwrite((inpainted / "inpaint_risk.tif").string(), result.riskU8))
            throw std::runtime_error("cannot write the trust images");
        if (!ct.empty()) {
            cv::Mat_<float> driftImage(points.rows, points.cols, -1.0f);
            for (int y = 0; y < points.rows; ++y)
                for (int x = 0; x < points.cols; ++x)
                    if (std::isfinite(drift.drift(y, x))) driftImage(y, x) = float(drift.drift(y, x));
            if (!cv::imwrite((inpainted / "inpaint_drift.tif").string(), driftImage))
                throw std::runtime_error("cannot write the drift image");
        }
        nlohmann::json report = so::trustReport(result, points, prediction);
        if (!ct.empty()) report["drift"]["ct"] = ct;
        nlohmann::json full = report;
        full["holes"] = result.holes;
        full["holes_skipped"] = result.holesSkipped;
        if (!ct.empty()) full["drift"]["holes_skipped"] = drift.holesSkipped;
        writeJson(inpainted / "second_opinion.json", full);
        nlohmann::json meta = nlohmann::json::object();
        if (std::ifstream in(inpainted / "meta.json"); in) meta = nlohmann::json::parse(in);
        meta["inpaint_trust"] = report;
        writeJson(inpainted / "meta.json", meta);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "alignment " << result.alignment << ", " << result.filled << " filled cells: " << result.trusted << " trusted, "
                  << result.check << " check, " << result.doNotRead << " do not read";
        if (!ct.empty())
            std::cout << "; drift check: " << result.drifted << " of " << result.driftChecked << " cells over "
                      << result.driftThreshold << " vx, " << result.driftTrustedToCheck << " trusted -> check, "
                      << result.driftCheckToDoNotRead << " check -> do not read";
        std::cout << " (" << secs << " s)\n";
    } catch (const std::exception& e) {
        std::cerr << "vc_inpaint_second_opinion: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
