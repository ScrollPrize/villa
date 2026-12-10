// Second opinion on a tracer-Inpaint fill, without Python: the C++ port of
// inpaint_second_opinion.py. Writes into an output folder beside the inpainted tifxyz
// (<surface>_second_opinion, or --out), never into the surface: a .tif inside a tifxyz is
// loaded as a surface channel by VC3D and would then have to follow every edit and regrowth.
//   inpaint_trust.tif    uint8, 0 not filled, 1 trusted, 2 check, 3 do not read ink here
//   inpaint_risk.tif     uint8, 0 not filled, else round(254 p) + 1
//   second_opinion.json  counts, alignment, fingerprint of the scored cells, tracer-support and drift diagnostics
// With --ct it also runs the drift check (has the fill climbed onto a neighbouring sheet?),
// moves every drifted cell down one trust class and writes
//   inpaint_drift.tif    float32, drift in voxels per measured filled cell, -2 on a filled cell the
//                        drift check could not measure or did not check, -1 elsewhere
//   inpaint_drift_status.tif  uint8 DriftStatus per cell (1-3 measured and from which volume;
//                        10-13 not measured and why; 14-15 hole not checked; 0 not filled)
// and per-hole drift diagnostics in second_opinion.json. A cell without usable scan signal is
// never moved by the veto and is reported as not measured, not as zero drift.
// The report also says whether the tracer's support flags were used, and if not, why
// (e.g. growth_scale fills, where the tracer withholds them).
// The surface itself (points, channels, meta.json) is not changed.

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
                 "                                 [--out <folder>]\n"
                 "  --prediction  the surface-prediction volume (local path or s3:// / https:// zarr; level 0 is read)\n"
                 "  --ct          the CT volume of the same scan: also run the drift check and move a filled cell that\n"
                 "                drifted more than 2.5 voxels across the sheets down one class. Cells where neither\n"
                 "                volume has usable signal (or not joined to the traced rim) are reported as not\n"
                 "                measured (inpaint_drift_status.tif, second_opinion.json) and keep their class\n"
                 "  --original    the surface before Inpaint; else filled cells are where inpaint_support > 0\n"
                 "  --alignment   use this alignment value instead of measuring it\n"
                 "  --alignment-samples  traced cells sampled for the alignment check (default 1000)\n"
                 "  --alignment-only     print the alignment of the trace with the prediction volume and stop\n"
                 "  --out         output folder (default: <inpainted>_second_opinion beside the surface); must not be\n"
                 "                the surface folder\n";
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
    fs::path inpainted, original, outDir;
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
        else if (a == "--out" && i + 1 < argc) outDir = argv[++i];
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (inpainted.empty() && !a.empty() && a[0] != '-') inpainted = a;
        else { usage(); return 2; }
    }
    if (inpainted.empty() || prediction.empty()) { usage(); return 2; }
    while (inpainted.has_parent_path() && inpainted.filename().empty()) inpainted = inpainted.parent_path(); // trailing '/'
    if (outDir.empty()) outDir = inpainted.parent_path() / (inpainted.filename().string() + "_second_opinion");

    try {
        const auto t0 = std::chrono::steady_clock::now();
        auto surface = load_quad_from_tifxyz(inpainted);
        const cv::Mat_<cv::Vec3f> points = surface->rawPoints().clone();
        const auto names = surface->channelNames();
        const auto has = [&](const std::string& n) { return std::find(names.begin(), names.end(), n) != names.end(); };
        // The tracer's own flags (kept as inpaint_support_tracer when the Python tool's --overlay replaced them).
        const std::string supportName = has("inpaint_support_tracer") ? "inpaint_support_tracer" : "inpaint_support";
        cv::Mat_<uint8_t> support;
        nlohmann::json meta = nlohmann::json::object();
        if (std::ifstream in(inpainted / "meta.json"); in) meta = nlohmann::json::parse(in);
        // Whether the tracer's support flags (the model's "sup" feature) are available, and why not.
        nlohmann::json supportInfo = {{"channel", supportName}};
        if (has(supportName)) {
            const cv::Mat s = surface->channel(supportName, SURF_CHANNEL_NORESIZE);
            if (s.type() == CV_8UC1 && s.size() == points.size()) {
                support = s;
                supportInfo["status"] = "used";
            } else {
                supportInfo["status"] = "unusable";
                supportInfo["reason"] = "channel " + supportName + " is " + std::to_string(s.cols) + "x" + std::to_string(s.rows) +
                                        " type " + std::to_string(s.type()) + ", surface is " + std::to_string(points.cols) + "x" +
                                        std::to_string(points.rows) + " (needs uint8, same size)";
            }
        } else {
            supportInfo["status"] = "missing";
            const auto m = meta.find("inpaint_support");
            if (m != meta.end() && m->is_object() && m->value("status", "") == "not_scored")
                supportInfo["reason"] = "tracer withheld its support flags: " + m->value("reason", std::string("no reason given"));
            else
                supportInfo["reason"] = "no " + supportName + " channel and no tracer note in meta.json (tracer run without normal grids, or not a tracer Inpaint output)";
            if (meta.contains("growth_scale_factor")) supportInfo["growth_scale_factor"] = meta["growth_scale_factor"];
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
        std::error_code ec;
        if (fs::exists(outDir) && fs::equivalent(outDir, inpainted, ec))
            throw std::runtime_error("--out must not be the surface folder");
        fs::create_directories(outDir);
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
            if (support.empty())
                throw std::runtime_error("tracer support flags " + supportInfo["status"].get<std::string>() + " (" +
                                         supportInfo["reason"].get<std::string>() + "): pass --original to find the filled cells");
            filled = support > 0;
            result = so::secondOpinion(points, filled, support, sampler, {}, options);
        }
        for (const auto& line : result.log) std::cout << line << "\n";
        if (support.empty()) {
            std::cout << "WARNING: tracer support flags " << supportInfo["status"].get<std::string>() << ": "
                      << supportInfo["reason"].get<std::string>()
                      << ". The model's support feature is set to 3 (unsupported) for every filled cell; the classes are"
                         " not comparable with runs that had the flags.\n";
            supportInfo["sup_feature"] = "3 (unsupported) for every filled cell";
        } else {
            int unflagged = 0;
            for (int y = 0; y < points.rows; ++y)
                for (int x = 0; x < points.cols; ++x) unflagged += filled(y, x) && support(y, x) == 0;
            supportInfo["filled_cells_without_flag"] = unflagged;
            if (unflagged)
                std::cout << "WARNING: " << unflagged << " filled cells have no tracer support flag; they count as unsupported (3).\n";
        }
        so::DriftResult drift;
        if (!ct.empty()) {
            so::ZarrSampler ctSampler(ct, std::size_t(1) << 30);
            drift = so::fillDrift(points, filled, ctSampler, sampler);
            for (const auto& line : drift.log) std::cout << line << "\n";
            for (const auto& hd : drift.holeReports)
                if (hd.status != "measured")
                    std::cout << "drift: hole " << hd.id << " (" << hd.cells << " cells, rows " << hd.y0 << "-" << hd.y1 << ", cols "
                              << hd.x0 << "-" << hd.x1 << ") " << hd.status << ": " << hd.reason << "\n";
            so::applyDriftVeto(result, drift);
            if (result.driftNotMeasured + result.driftNotChecked > 0)
                std::cout << "WARNING: drift not measured on " << result.driftNotMeasured << " and not checked on "
                          << result.driftNotChecked << " filled cells (" << result.driftUnmeasuredByClass[1] << " trusted, "
                          << result.driftUnmeasuredByClass[2] << " check, " << result.driftUnmeasuredByClass[3]
                          << " do not read): their class is the regular score's alone.\n";
        }
        if (result.alignment < options.minAlignment)
            std::cout << "WARNING: this trace does not sit on this prediction volume (alignment " << result.alignment
                      << "); every fill is marked \"do not read\".\n";

        if (!cv::imwrite((outDir / "inpaint_trust.tif").string(), result.trust) ||
            !cv::imwrite((outDir / "inpaint_risk.tif").string(), result.riskU8))
            throw std::runtime_error("cannot write the trust images");
        if (!ct.empty()) {
            cv::Mat_<float> driftImage(points.rows, points.cols, -1.0f);
            for (int y = 0; y < points.rows; ++y)
                for (int x = 0; x < points.cols; ++x) {
                    const uint8_t st = drift.status(y, x);
                    if (std::isfinite(drift.drift(y, x))) driftImage(y, x) = float(drift.drift(y, x));
                    else if (st != so::DriftNotFilled && !so::driftMeasured(st)) driftImage(y, x) = -2.0f;
                }
            if (!cv::imwrite((outDir / "inpaint_drift.tif").string(), driftImage) ||
                !cv::imwrite((outDir / "inpaint_drift_status.tif").string(), drift.status))
                throw std::runtime_error("cannot write the drift images");
        }
        nlohmann::json report = so::trustReport(result, points, prediction);
        report["tracer_support"] = supportInfo;
        if (!ct.empty()) report["drift"]["ct"] = ct;
        nlohmann::json full = report;
        full["holes"] = result.holes;
        full["holes_skipped"] = result.holesSkipped;
        full["log"] = result.log;
        if (!ct.empty()) {
            full["drift"]["holes_skipped"] = drift.holesSkipped;
            full["drift"]["log"] = drift.log;
            nlohmann::json counts = nlohmann::json::object();
            for (int y = 0; y < points.rows; ++y)
                for (int x = 0; x < points.cols; ++x)
                    if (drift.status(y, x) != so::DriftNotFilled) {
                        auto& c = counts[so::driftStatusName(drift.status(y, x))];
                        c = c.is_null() ? 1 : c.get<int>() + 1;
                    }
            full["drift"]["cells_by_status"] = counts;
            nlohmann::json holes = nlohmann::json::array();
            for (const auto& hd : drift.holeReports) {
                nlohmann::json h = {{"id", hd.id}, {"cells", hd.cells}, {"rows", {hd.y0, hd.y1}}, {"cols", {hd.x0, hd.x1}},
                                    {"status", hd.status}, {"rim_cells", hd.rimCells}, {"rim_measured", hd.rimMeasured},
                                    {"measured", hd.measured}, {"not_measured", hd.notMeasured}, {"drifted", hd.drifted},
                                    {"measured_ct_and_prediction", hd.bySource[0]}, {"measured_ct_only", hd.bySource[1]},
                                    {"measured_prediction_only", hd.bySource[2]},
                                    {"rim_ct_and_prediction", hd.rimBySource[0]}, {"rim_ct_only", hd.rimBySource[1]},
                                    {"rim_prediction_only", hd.rimBySource[2]}};
                if (std::isfinite(hd.maxDrift)) h["max_drift"] = hd.maxDrift;
                if (!hd.reason.empty()) h["reason"] = hd.reason;
                holes.push_back(h);
            }
            full["drift"]["holes"] = holes;
        }
        full["surface"] = fs::absolute(inpainted).string();
        if (!original.empty()) full["original"] = fs::absolute(original).string();
        writeJson(outDir / "second_opinion.json", full);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "alignment " << result.alignment << ", " << result.filled << " filled cells: " << result.trusted << " trusted, "
                  << result.check << " check, " << result.doNotRead << " do not read";
        if (!ct.empty())
            std::cout << "; drift check: " << result.drifted << " of " << result.driftChecked << " measured cells over "
                      << result.driftThreshold << " vx, " << result.driftTrustedToCheck << " trusted -> check, "
                      << result.driftCheckToDoNotRead << " check -> do not read, " << result.driftNotMeasured
                      << " not measured, " << result.driftNotChecked << " not checked";
        std::cout << " (" << secs << " s)\nwrote " << outDir.string() << "\n";
    } catch (const std::exception& e) {
        std::cerr << "vc_inpaint_second_opinion: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
