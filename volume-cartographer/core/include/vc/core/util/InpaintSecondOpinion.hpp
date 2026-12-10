#pragma once

// Second opinion on a tracer-Inpaint fill: a C++ port of the Python tool
// (hole-filling/improve: inpaint_second_opinion.py, lab.py net_fill, confidence_model.json).
//
// For every hole the tracer filled it
//   1. fills the hole again, independently of the tracer: a thin-plate base, a cost
//      volume along the base normals from the surface-prediction volume, 8-direction
//      semi-global aggregation with a hard slope limit, sub-voxel ridge refine and a
//      second, narrower pass ("N1");
//   2. runs the same refine started from the tracer's fill ("N2");
//   3. turns 8 per-cell features into the probability that the tracer's fill is more
//      than 4 voxels off the sheet (logistic model), and a trust class.
// Nothing in the surface is changed.

#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace vc::core::util::second_opinion {

// Trilinear samples of the surface-prediction volume (uint8 scale 0..255) at
// xyz voxel positions. Positions handed to it are finite and >= 1 on every axis.
class VolumeSampler {
public:
    virtual ~VolumeSampler() = default;
    virtual void sample(const std::vector<cv::Vec3d>& xyz, std::vector<float>& out) = 0;
};

// The logistic model of confidence_model.json.
struct Model {
    // names: sup d_tn rimdist s_tr s_pol d_pn size margin
    std::array<double, 8> coef{0.18027117434373235, 0.4430494108395469, 0.6278333513804952,
                               0.03796133589905493, -1.3743053366651425, 0.5131423125007012,
                               0.28253364469827996, -0.6700257233950745};
    double intercept{-2.75937767947869};
    double trustBelow{0.07};  // p <= this: trusted
    double blockAbove{0.30};  // p > this: do not read
};

enum Feature : int { Sup = 0, DTn, RimDist, STr, SPol, DPn, Size, Margin, FeatureCount };

// Probability that a fill cell is > 4 vx off the sheet, from its 8 features
// (NaN features count as 30, as in the Python tool).
double risk(const std::array<double, FeatureCount>& features, const Model& model = {});

// Trust class from p: 1 trusted, 2 check, 3 do not read.
uint8_t trustClass(double p, const Model& model = {});

// Level 0 of a Zarr array or pyramid (local or remote, e.g. the Open Data surface-prediction
// zarr), sampled with vc_reader's trilinear sampling; outside the array reads as 0.
class ZarrSampler : public VolumeSampler {
public:
    explicit ZarrSampler(const std::string& location, std::size_t memoryCacheBytes = std::size_t(2) << 30);
    ~ZarrSampler() override;
    void sample(const std::vector<cv::Vec3d>& xyz, std::vector<float>& out) override;
    [[nodiscard]] const std::string& location() const { return _location; }

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
    std::string _location;
};

struct Options {
    int maxHoleCells{2500};
    // Alignment check: below this share of traced cells near a predicted sheet the
    // prediction volume does not fit the trace and every fill is "do not read".
    // A trace up to 3 voxels off its prediction reads 0.2 to 0.6 and keeps a trusted class
    // as clean as a well-fitting one, only smaller; another scroll's volume reads under 0.2.
    double minAlignment{0.5};
    // Use this alignment value instead of measuring it (< 0: measure).
    double alignmentOverride{-1.0};
    // Traced cells sampled for the alignment check, evenly spaced over the surface.
    int alignmentSamples{1000};
};

struct Result {
    cv::Mat_<uint8_t> trust;       // 0 not filled, 1 trusted, 2 check, 3 do not read
    cv::Mat_<uint8_t> riskU8;      // 0 not filled, else round(254 p) + 1 (255 when not scored)
    cv::Mat_<double> risk;         // NaN where not scored
    cv::Mat_<cv::Vec<double, 8>> features; // NaN where not scored
    cv::Mat_<cv::Vec3d> fill1;     // independent fill (N1), NaN outside scored holes
    cv::Mat_<cv::Vec3d> fill2;     // fill started from the tracer's (N2)
    double alignment{0.0};
    int filled{0}, scored{0}, trusted{0}, check{0}, doNotRead{0};
    int holes{0}, holesSkipped{0};
    std::vector<std::string> log;
    // Set by applyDriftVeto(Result&, ...): cells checked for drift, cells over the
    // threshold, and how many of those left "trusted" / left "check". -1: not run.
    int driftChecked{-1}, drifted{0}, driftTrustedToCheck{0}, driftCheckToDoNotRead{0};
    // Filled cells the drift check could not measure (missing or disconnected scan signal,
    // failed reads) or did not check (hole too large / not filled), and their final classes:
    // their class comes from the regular score alone.
    int driftNotMeasured{0}, driftNotChecked{0};
    std::array<int, 4> driftUnmeasuredByClass{0, 0, 0, 0};
    double driftThreshold{0.0};
};

// The alignment check alone: the share of `samples` evenly spaced traced cells of `traced`
// (x == -1 marks invalid cells) that have a predicted sheet within 2 voxels along the normal.
double alignment(const cv::Mat_<cv::Vec3f>& traced, VolumeSampler& sampler, int samples = Options{}.alignmentSamples);

// inpainted: the surface after Inpaint (x == -1 marks invalid cells).
// filledMask: nonzero where Inpaint filled a cell (e.g. the inpaint_support channel > 0).
// support: tracer support flag per cell (1 supported, 2 weak, 3 unsupported, 0 none); may be empty.
Result secondOpinion(const cv::Mat_<cv::Vec3f>& inpainted,
                     const cv::Mat_<uint8_t>& filledMask,
                     const cv::Mat_<uint8_t>& support,
                     VolumeSampler& sampler,
                     const Model& model = {},
                     const Options& options = {});

// Same, given the surface before Inpaint (Python's interface): traced cells are the
// valid cells of original, filled cells those valid only in inpainted.
Result secondOpinion(const cv::Mat_<cv::Vec3f>& original,
                     const cv::Mat_<cv::Vec3f>& inpainted,
                     const cv::Mat_<uint8_t>& support,
                     VolumeSampler& sampler,
                     const Model& model = {},
                     const Options& options = {});

// ---- Drift check: has a fill climbed onto a neighbouring sheet? ----
//
// A fill that slid onto the next wrap still lies on a sheet, so neither the tracer's
// support flag nor a per-cell look at the scan notices it. What does: follow the sheet
// direction from the traced rim into the hole and add up how far the fill has moved
// across the sheets. Each step between neighbouring cells is projected on the local
// sheet normal; the steps are integrated over the 4 grid directions (incl. diagonals)
// with the drift fixed at 0 on the traced rim (traced cells within 2 cells of the hole),
// first by least squares, then with 6 Huber re-weightings (delta 1 voxel).
// The sheet normal is the anisotropy-weighted mean of two structure-tensor normals
// (vc_reader StructureTensor, Gaussian derivative sigma 1.5, integration sigma 4,
// truncated at 3 sigma): one of the CT, one of the surface prediction, both
// sign-aligned to the fill normal. CT counts 0 where under half of its (sigma 2)
// neighbourhood is inside the scan mask.
//
// Missing scan signal is never read as a measurement. A source (CT or prediction) is
// usable at a cell only where its structure tensor has energy (trace >= minTensorEnergy;
// an empty, zero or constant volume has none, and a zero tensor has no direction) and,
// for the CT, the cell is inside the scan mask. A cell is measured only if at least one
// source is usable there and it is joined to a measured traced-rim cell through measured
// cells; drift is integrated over measured cells only. Every other filled cell is "not
// measured" (status below, NaN drift): the veto never moves it, and it is never counted
// as checked. A hole whose rim has no usable signal is not measured at all.
struct DriftOptions {
    int maxHoleCells{2500};
    // Rule: a filled cell with more drift than this (voxels) is "drifted".
    double threshold{2.5};
    // Structure-tensor trace (squared grey values per voxel, Gaussian-weighted) below
    // which a volume carries no sheet direction at a cell.
    double minTensorEnergy{1.0};
};

// Per filled cell: was drift measured there, from which source, or why not.
enum DriftStatus : uint8_t {
    DriftNotFilled = 0,           // not a filled cell (traced, invalid, or outside every hole)
    DriftMeasuredBoth = 1,        // measured: CT and prediction both usable
    DriftMeasuredCt = 2,          // measured: CT only (prediction has no signal here)
    DriftMeasuredPrediction = 3,  // measured: prediction only (CT outside the scan mask or flat)
    DriftNoSignal = 10,           // not measured: neither volume has usable signal at the cell
    DriftDisconnected = 11,       // not measured: not joined to the traced rim through measured cells
    DriftNoRimSignal = 12,        // not measured: no usable signal on the hole's traced rim
    DriftReadFailed = 13,         // not measured: reading or solving this hole failed (see the hole's reason)
    DriftHoleTooLarge = 14,       // not checked: hole over maxHoleCells
    DriftHoleNotFilled = 15,      // not checked: hole not completely filled
};
bool driftMeasured(uint8_t status);
const char* driftStatusName(uint8_t status);

// What happened in one hole (connected component of untraced cells).
struct HoleDrift {
    int id{0};
    int cells{0};                 // cells in the hole
    int y0{0}, x0{0}, y1{0}, x1{0}; // bounding box, inclusive
    int rimCells{0}, rimMeasured{0};
    std::array<int, 3> rimBySource{0, 0, 0}; // rim cells: both, CT only, prediction only
    int measured{0}, notMeasured{0}, drifted{0};
    std::array<int, 3> bySource{0, 0, 0}; // both, CT only, prediction only
    double maxDrift{std::numeric_limits<double>::quiet_NaN()};
    std::string status; // "measured", "partly measured", "not measured", "failed", "not checked"
    std::string reason; // empty when fully measured
};

struct DriftResult {
    cv::Mat_<double> drift;   // |drift| in voxels per measured filled cell, NaN elsewhere
    cv::Mat_<uint8_t> status; // DriftStatus per cell
    int holes{0}, holesSkipped{0};
    int checked{0}, drifted{0}; // checked: measured cells
    int notMeasured{0};         // filled cells in checked holes without a measurement
    int notChecked{0};          // filled cells in holes that were not checked (too large, not filled)
    std::vector<HoleDrift> holeReports;
    std::vector<std::string> log;
};

// inpainted, filledMask: as for secondOpinion. ct and prediction sample the CT volume
// and the surface-prediction volume of the same scan, in the surface's voxels.
// Holes over maxHoleCells or not fully filled are not checked. Nothing is changed.
DriftResult fillDrift(const cv::Mat_<cv::Vec3f>& inpainted,
                      const cv::Mat_<uint8_t>& filledMask,
                      VolumeSampler& ct,
                      VolumeSampler& prediction,
                      const DriftOptions& options = {});

// The veto: a drifted cell moves down one class (1 -> 2, 2 -> 3; 3 stays), so it is
// never "trusted" and, on tracer support flags, never "supported". Works on trust
// classes and on inpaint_support flags alike. Returns the number of cells moved.
int applyDriftVeto(cv::Mat_<uint8_t>& classes, const cv::Mat_<double>& drift, double threshold = DriftOptions{}.threshold);

// The same on a second opinion's result: its trust map and counts are updated and the
// drift summary is kept for trustReport.
void applyDriftVeto(Result& result, const DriftResult& drift, const DriftOptions& options = {});

// The summary written to second_opinion.json (as the Python tool writes it): counts,
// alignment, thresholds, the prediction volume and a fingerprint of the scored cells (grid
// size, number of scored cells, sum of their float32 coordinates) of `inpainted`, so a reader
// can tell whether the trust map still belongs to the surface it is shown on.
nlohmann::json trustReport(const Result& result, const cv::Mat_<cv::Vec3f>& inpainted,
                           const std::string& prediction, const Model& model = {});

namespace detail {
// Exposed for tests and the parity harness.
cv::Mat_<double> upsampleCubic(const cv::Mat_<double>& a, int f); // scipy map_coordinates order 3, mode nearest
std::vector<double> sgm(const std::vector<double>& D, int H, int W, int L, int s, double lam);
cv::Mat_<double> distanceToTraced(const cv::Mat_<uint8_t>& traced); // exact Euclidean (scipy distance_transform_edt)
} // namespace detail

} // namespace vc::core::util::second_opinion
