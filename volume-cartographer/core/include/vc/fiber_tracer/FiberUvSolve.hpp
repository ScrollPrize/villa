#pragma once

// Fixed-winding UV layout of whole fibers, on the CPU.
//
// Every fiber already has its integer winding. The solve places each fiber as
// one rigid straight segment of its true length on the unrolled sheet: an H
// fiber runs along U at one height, a V fiber along V at one U. The unknowns
// are one anchor per fiber - the position (U, V) in voxels of its arc 0 - and
// one width in voxels per winding. U in voxels and the winding position q in
// turns are the same coordinate through the widths: winding k spans
// [B_k, B_k + w_k) with B the running sum of the widths, and
//     q(U) = k + (U - B_k) / w_k.
// A fiber's point at signed arc s is (U + s, V) for H and (U, V + s) for V.
// Optionally a fiber may also turn about its anchor (FiberUvOptions::rotation).
//
// The objective is a sum of squares, the one of the reference GPU stage
// (vesuvius fiber_flow_uv):
//     winding   every perpendicular crossing (and a parallel pair of V
//               fibers): the two winding positions differ by the crossing's
//               fixed whole step, q_b - q_a = t
//     vertical  every perpendicular crossing (and a parallel pair of H
//               fibers): the two heights agree
//     meeting   a perpendicular crossing in one winding (t = 0): the two
//               fibers are at the same (U, V) there
//     priors    every fiber sample stays near its measured turn fraction and
//               height (weak)
//     widths    neighbouring windings have similar widths
// The crossing terms are means over their own counts, each with its weight
// and scale, so the weight of the meetings is set apart from the others'.
//
// V does not depend on U or the widths: it is one linear solve. U and the
// widths are solved together. Two backends solve the same objective:
//  - GaussNewton: damped Gauss-Newton steps, each solved matrix-free by the
//    preconditioned conjugate gradients the normal-sign IRLS solver uses
//    (ChunkedConjugateGradient.hpp), with the widths' block factored exactly.
//  - Ceres: the same residuals stated as a Ceres problem.

#include "vc/fiber_tracer/CeresLinearSolver.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vc::fiber_tracer
{

enum class FiberUvBackend { GaussNewton, Ceres };

FiberUvBackend parseFiberUvBackend(const std::string& name);
const char* fiberUvBackendName(FiberUvBackend);

struct FiberUvProblem {
    // Per fiber: 0 for H (runs along U), 1 for V (runs along V); the fixed
    // winding of its arc 0 (at least 0); the measured turn fraction and
    // height there.
    std::vector<std::int64_t> family;
    std::vector<std::int64_t> winding;
    std::vector<double> phase, z;
    // Per crossing of fibers a != b: the arc of each, signed so that it grows
    // with U (H) or V (V); whether the two run parallel; the fixed winding
    // step from a to b there.
    std::vector<std::int64_t> a, b;
    std::vector<double> arcA, arcB;
    std::vector<char> parallel;
    std::vector<std::int64_t> target;
    // Per crossing, optional: a factor on its winding and vertical terms (not
    // on its meeting term). Empty counts every crossing fully.
    std::vector<double> weight;
    // Per crossing, optional: nonzero leaves the crossing out of the solve
    // altogether (no term of it counts); its differences are still reported.
    std::vector<char> excluded;
    // Per crossing, optional: crossings sharing a number that is not negative
    // are one contact of their two fibers known only to a range - found more
    // than once, at places the fibers do not agree on. They must be
    // perpendicular crossings of the same a and b within one winding. Along U
    // and along V the contact costs nothing while the fibers lie between the
    // members' places (their differences there have both signs) and otherwise
    // what the nearest member costs; it counts as one meeting, and its members
    // have no winding term of their own. Negative: a crossing of its own.
    // Ceres only.
    std::vector<std::int64_t> group;
    // Samples along the fibers for the priors: the owner, the signed arc, the
    // measured turn fraction (relative to the owner's winding) and height.
    std::vector<std::int64_t> sampleOwner;
    std::vector<double> sampleArc, samplePhase, sampleZ;
    // The starting width of every winding, in voxels, positive.
    std::vector<double> initialWidth;
};

struct FiberUvOptions {
    FiberUvBackend backend = FiberUvBackend::GaussNewton;
    // Ceres: its linear solver. Ignored by GaussNewton.
    CeresLinearSolver linearSolver = CeresLinearSolver::SparseNormalCholesky;
    // Winding term (turns), vertical term (voxels / verticalScale), meeting
    // term (voxels / meetingScale).
    double distanceWeight = 1.0;
    double metricWeight = 1.0;
    double verticalScale = 1000.0;
    double meetingWeight = 1.0;
    double meetingScale = 128.0;
    // The share of the perpendicular crossings against the parallel pairs.
    double perpendicularRelativeWeight = 1.0;
    double priorWeight = 0.000625;
    double verticalPriorWeight = 0.01;
    double widthSmooth = 0.01;
    // Let every fiber turn about its anchor: an H fiber then runs along
    // (cos r, sin r) in (U, V) and a V fiber along (-sin r, cos r), so a
    // turned fiber is shorter along its own axis by what it gains across.
    // The rotation r, in radians, costs rotationWeight * r^2, as a mean over
    // the fibers. Ceres only; off keeps every fiber on its axis.
    bool rotation = false;
    double rotationWeight = 1000.0;
    // With the rotation on: a fiber longer than this many voxels takes
    // support points instead of the one rotation, one per this many voxels
    // of its length. It has a position across its axis at each (a height for
    // an H fiber, a U for a V fiber) and is straight between two; a stretch
    // that drifts across is shorter along the axis by what it gains across.
    // Every segment's drift angle costs as the rotation does (their mean per
    // fiber). 0 gives no fiber support points.
    double supportSpacing = 0.0;
    // With support points: every segment may also be a little longer or
    // shorter along its axis than its arc. The relative change e costs
    // stretchWeight * e^2 (their mean per fiber, then over the fibers).
    bool stretch = false;
    double stretchWeight = 1000.0;
    // Outer steps, and the relative improvement below which a step counts as
    // stalled (GaussNewton stops after five such steps in a row; Ceres takes
    // it as its function tolerance).
    int iterations = 1000;
    double tolerance = 1e-9;
    // GaussNewton: conjugate-gradient iterations per step and for the V
    // solve, their relative tolerance, and the first damping.
    int cgIterations = 100;
    int verticalCgIterations = 1000;
    double cgTolerance = 1e-6;
    double damping = 1e-3;
    int threads = 1;
};

struct FiberUvTerms {
    double winding = 0, vertical = 0, meeting = 0, phasePrior = 0, verticalPrior = 0, widthSmooth = 0, rotation = 0,
           stretch = 0;
    double total() const
    {
        return winding + vertical + meeting + phasePrior + verticalPrior + widthSmooth + rotation + stretch;
    }
};

struct FiberUvResult {
    // Per fiber: the position of its arc 0, in voxels.
    std::vector<double> u, v;
    // Per fiber: its rotation in radians (zero when the rotation is off).
    std::vector<double> rotation;
    // Per fiber with support points: their signed arcs, the position across
    // the fiber's axis at each (a height for H, a U for V, in voxels) and the
    // relative length change of every segment between two (empty for the
    // others), and how many fibers have them.
    std::vector<std::vector<double>> supportArc, supportAcross, supportStretch;
    std::int64_t supportedFibers = 0;
    // Per fiber: the fiber as laid out, a polyline from one end to the other
    // through its support points - the signed arc and the position (U, V) in
    // voxels at each.
    std::vector<std::vector<double>> lineArc, lineU, lineV;
    // Per winding: its width in voxels.
    std::vector<double> widths;
    // Per crossing, b minus a: the two positions' difference in voxels along
    // U and V, and the winding position's difference from the fixed step, in
    // turns.
    std::vector<double> eventU, eventV, eventWinding;
    // Per crossing: where fiber a is there, in voxels (b is that plus the
    // difference).
    std::vector<double> eventAtU, eventAtV;
    FiberUvTerms initial, final;
    // Outer steps taken and linear iterations in total (conjugate gradients,
    // or Ceres' linear solves).
    int iterations = 0;
    std::int64_t linearIterations = 0;
    bool converged = false;
    std::string stop;
    double seconds = 0;
    // Ceres: the seconds of its evaluations (residuals and Jacobians) and of
    // its linear solves. Zero for GaussNewton.
    double evaluationSeconds = 0, linearSeconds = 0;
};

FiberUvResult solveFiberUv(const FiberUvProblem&, const FiberUvOptions&);

} // namespace vc::fiber_tracer
