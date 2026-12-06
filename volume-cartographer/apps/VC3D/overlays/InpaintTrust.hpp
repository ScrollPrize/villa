#pragma once

// Trust classes for tracer-inpaint fills, written by an external second-opinion
// tool next to a tifxyz surface:
//   inpaint_trust.tif    uint8 per grid cell: 0 not scored, 1 trusted, 2 check, 3 do not read ink
//   second_opinion.json  counts and a fingerprint of the scored cells
// The classes only describe the fill they were computed on. The fingerprint
// (grid size, number of scored cells, sum of their coordinates) lets a viewer
// tell when the surface has changed since, e.g. after another Inpaint run.

#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <string>

namespace vc3d::inpaint_trust {

inline constexpr const char* kChannel = "inpaint_trust";
inline constexpr const char* kReportFile = "second_opinion.json";

enum Class : uint8_t {
    None = 0,
    Trusted = 1,   // read ink here
    Check = 2,     // unknown: look before relying on it
    DoNotRead = 3, // the fill may sit on the wrong sheet
};

struct Summary {
    int trusted{0};
    int check{0};
    int doNotRead{0};
    // True only when the fingerprint in the report matches the surface now.
    bool current{false};
    std::string reason; // why it is not current
    [[nodiscard]] int scored() const { return trusted + check + doNotRead; }
};

// Counts the classes and checks them against the surface they are shown on.
inline Summary summarize(const cv::Mat& trust,
                         const cv::Mat_<cv::Vec3f>& points,
                         const nlohmann::json& report)
{
    Summary summary;
    if (trust.empty() || trust.type() != CV_8UC1) {
        summary.reason = "no trust map";
        return summary;
    }
    double coordSum = 0.0;
    bool scoredCellInvalid = false;
    const bool sameGrid = trust.rows == points.rows && trust.cols == points.cols;
    for (int y = 0; y < trust.rows; ++y) {
        const auto* row = trust.ptr<uint8_t>(y);
        for (int x = 0; x < trust.cols; ++x) {
            switch (row[x]) {
            case Trusted: ++summary.trusted; break;
            case Check: ++summary.check; break;
            case DoNotRead: ++summary.doNotRead; break;
            default: continue;
            }
            if (!sameGrid) {
                continue;
            }
            const cv::Vec3f& p = points(y, x);
            if (p[0] == -1.0f || !std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
                scoredCellInvalid = true;
                continue;
            }
            coordSum += static_cast<double>(p[0]) + static_cast<double>(p[1]) + static_cast<double>(p[2]);
        }
    }

    if (!sameGrid) {
        summary.reason = "trust map and surface grid differ in size";
        return summary;
    }
    if (scoredCellInvalid) {
        summary.reason = "a scored cell is no longer part of the surface";
        return summary;
    }
    if (!report.is_object() || !report.contains("fingerprint") || !report["fingerprint"].is_object()) {
        summary.reason = "no fingerprint to check the trust map against";
        return summary;
    }
    const auto& fp = report["fingerprint"];
    try {
        if (fp.at("rows").get<int>() != points.rows || fp.at("cols").get<int>() != points.cols) {
            summary.reason = "surface grid changed since scoring";
            return summary;
        }
        if (fp.at("scored_cells").get<int>() != summary.scored()) {
            summary.reason = "trust map does not match its report";
            return summary;
        }
        const double expected = fp.at("coord_sum").get<double>();
        // Both sides sum the same float32 coordinates in double; the slack only
        // covers summation order. Any real edit of a fill moves cells by far more.
        const double tolerance = 1.0e-3 + 1.0e-11 * std::abs(expected);
        if (!(std::abs(coordSum - expected) <= tolerance)) {
            summary.reason = "filled cells moved since scoring";
            return summary;
        }
    } catch (const std::exception&) {
        summary.reason = "unreadable fingerprint";
        return summary;
    }
    summary.current = true;
    return summary;
}

// BGRA colours per class. When the classes are not current every scored cell is
// shown as "do not read", so an out-of-date map can never mark a fill as safe.
inline cv::Vec4b colour(uint8_t cls, bool current)
{
    if (cls == None) {
        return {0, 0, 0, 0};
    }
    if (!current) {
        cls = DoNotRead;
    }
    switch (cls) {
    case Trusted: return {90, 190, 40, 255};  // green
    case Check: return {0, 200, 255, 255};    // yellow
    default: return {30, 30, 230, 255};       // red
    }
}

// Reading safety for ink detections shown on a filled surface.
enum class ReadSafety : uint8_t {
    Off = 0,          // show ink on every cell
    HideDoNotRead,    // hide ink on "do not read" fills
    HideCheck,        // hide ink on "check" and "do not read" fills
};

// 255 for the surface grid cells (rows x cols) whose ink must not be shown, else 0.
// Trust classes that are not current hide every scored cell; a trust map of
// another grid size cannot be placed, so it hides the whole surface.
inline cv::Mat_<uint8_t> hiddenInkCells(const cv::Mat& trust, bool current, ReadSafety safety, int rows, int cols)
{
    cv::Mat_<uint8_t> hidden(rows, cols, uint8_t(0));
    if (safety == ReadSafety::Off || trust.empty()) {
        return hidden;
    }
    if (trust.type() != CV_8UC1 || trust.rows != rows || trust.cols != cols) {
        hidden.setTo(255);
        return hidden;
    }
    const uint8_t lowestHidden = !current ? Trusted : safety == ReadSafety::HideCheck ? Check : DoNotRead;
    for (int y = 0; y < rows; ++y) {
        const auto* in = trust.ptr<uint8_t>(y);
        for (int x = 0; x < cols; ++x) {
            if (in[x] != None && in[x] >= lowestHidden) {
                hidden(y, x) = 255;
            }
        }
    }
    return hidden;
}

} // namespace vc3d::inpaint_trust
