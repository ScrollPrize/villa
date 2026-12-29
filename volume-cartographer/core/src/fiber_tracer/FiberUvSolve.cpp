#include "vc/fiber_tracer/FiberUvSolve.hpp"

#include "CeresLinearSolverOptions.hpp"
#include "vc/fiber_tracer/ChunkedConjugateGradient.hpp"

#include <Eigen/Dense>
#include <ceres/ceres.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace vc::fiber_tracer
{

FiberUvBackend parseFiberUvBackend(const std::string& name)
{
    if (name == "gauss_newton") return FiberUvBackend::GaussNewton;
    if (name == "ceres") return FiberUvBackend::Ceres;
    throw std::invalid_argument("fiber UV: backend must be gauss_newton or ceres, not " + name);
}

const char* fiberUvBackendName(const FiberUvBackend backend)
{
    return backend == FiberUvBackend::Ceres ? "ceres" : "gauss_newton";
}

namespace
{

using chunked::chunkedSum;
using chunked::forChunks;

// The widths are softplus(raw) + kWidthFloor, as in the reference stage, so
// both backends walk the same parameters.
constexpr double kWidthFloor = 1e-4;
constexpr double kSoftplusLinear = 20.0;

double decodeWidth(const double raw)
{
    return (raw > kSoftplusLinear ? raw : std::log1p(std::exp(raw))) + kWidthFloor;
}

double widthSlope(const double raw)
{
    return raw > kSoftplusLinear ? 1.0 : 1.0 / (1.0 + std::exp(-raw));
}

double encodeWidth(const double width)
{
    const double value = width - kWidthFloor;
    if (!(value > 0.0)) throw std::invalid_argument("fiber UV: a starting width is not positive");
    return value > kSoftplusLinear ? value : std::log(std::expm1(value));
}

// Signed shortest difference of two turn fractions.
double circular(const double x)
{
    return x + 0.5 - std::floor(x + 0.5) - 0.5;
}

// The widths and their running sum.
struct Widths {
    std::vector<double> width, slope, bound;

    explicit Widths(const std::vector<double>& raw) : width(raw.size()), slope(raw.size()), bound(raw.size() + 1, 0.0)
    {
        for (std::size_t k = 0; k < raw.size(); ++k) {
            width[k] = decodeWidth(raw[k]);
            slope[k] = widthSlope(raw[k]);
            bound[k + 1] = bound[k] + width[k];
        }
    }
    std::size_t count() const { return width.size(); }
};

// A position on the width map: its winding, 1 / width there and the fraction
// of that winding. Beyond either end the end winding is extended.
struct Place {
    std::int64_t bucket = 0;
    double inverse = 0, fraction = 0;
    double q() const { return double(bucket) + fraction; }
};

Place place(const Widths& widths, const double position)
{
    const auto upper = std::upper_bound(widths.bound.begin(), widths.bound.end(), position);
    Place result;
    result.bucket = std::clamp<std::int64_t>(std::int64_t(upper - widths.bound.begin()) - 1, 0,
                                             std::int64_t(widths.count()) - 1);
    result.inverse = 1.0 / widths.width[std::size_t(result.bucket)];
    result.fraction = (position - widths.bound[std::size_t(result.bucket)]) * result.inverse;
    return result;
}

double positionOf(const Widths& widths, const double q)
{
    const auto bucket = std::clamp<std::int64_t>(std::int64_t(std::floor(q)), 0, std::int64_t(widths.count()) - 1);
    return widths.bound[std::size_t(bucket)] + (q - double(bucket)) * widths.width[std::size_t(bucket)];
}

// The prepared problem: the offsets along each axis and the coefficient of
// every squared residual.
struct Model {
    const FiberUvProblem* problem = nullptr;
    std::size_t nodes = 0, events = 0, samples = 0, bins = 0;
    int threads = 1;
    std::vector<double> ua, ub, va, vb;        // per event: the arc along U and along V on a and b
    std::vector<double> su, sv, phaseTarget;   // per sample
    std::vector<double> cWinding, cVertical, cMeeting, cPhase, cZ;
    // The contacts known to a range (FiberUvProblem::group): their member
    // events, whose own coefficients are zero, and the contact's coefficients.
    struct Range {
        std::vector<std::size_t> members;
        double cVertical = 0, cMeeting = 0;
    };
    std::vector<Range> ranges;
    double smoothScale = 0;                    // widths' residual: diff(width) * smoothScale
    // Incidence of every event on its two fibers, and the samples of a fiber.
    std::vector<std::int64_t> rowStart, incidentEvent;
    std::vector<double> incidentSign;          // -1 on the a side, +1 on the b side
    std::vector<std::int64_t> sampleStart, sampleOf;
};

Model build(const FiberUvProblem& problem, const FiberUvOptions& options)
{
    Model model;
    model.problem = &problem;
    model.nodes = problem.family.size();
    model.events = problem.a.size();
    model.samples = problem.sampleOwner.size();
    model.bins = problem.initialWidth.size();
    model.threads = std::max(1, options.threads);
    const std::size_t n = model.nodes, m = model.events;
    if (n == 0 || m == 0 || model.bins == 0) throw std::invalid_argument("fiber UV: empty problem");
    if (problem.winding.size() != n || problem.phase.size() != n || problem.z.size() != n)
        throw std::invalid_argument("fiber UV: fiber columns differ");
    if (problem.b.size() != m || problem.arcA.size() != m || problem.arcB.size() != m || problem.parallel.size() != m ||
        problem.target.size() != m)
        throw std::invalid_argument("fiber UV: crossing columns differ");
    if (!problem.weight.empty() && problem.weight.size() != m) throw std::invalid_argument("fiber UV: crossing weights differ");
    if (!problem.excluded.empty() && problem.excluded.size() != m) throw std::invalid_argument("fiber UV: crossing exclusions differ");
    const auto used = [&](const std::size_t e) { return problem.excluded.empty() || problem.excluded[e] == 0; };
    for (const double value : problem.weight)
        if (!std::isfinite(value) || value < 0.0) throw std::invalid_argument("fiber UV: a crossing weight is not finite or negative");
    if (problem.sampleArc.size() != model.samples || problem.samplePhase.size() != model.samples ||
        problem.sampleZ.size() != model.samples)
        throw std::invalid_argument("fiber UV: sample columns differ");
    for (const double value : {options.distanceWeight, options.metricWeight, options.meetingWeight, options.priorWeight,
                               options.verticalPriorWeight, options.widthSmooth})
        if (!std::isfinite(value) || value < 0.0) throw std::invalid_argument("fiber UV: weights must be finite, not negative");
    for (const double value : {options.verticalScale, options.meetingScale, options.perpendicularRelativeWeight})
        if (!std::isfinite(value) || value <= 0.0) throw std::invalid_argument("fiber UV: scales must be finite and positive");
    for (std::size_t v = 0; v < n; ++v) {
        if (problem.family[v] != 0 && problem.family[v] != 1) throw std::invalid_argument("fiber UV: family must be H or V");
        if (problem.winding[v] < 0) throw std::invalid_argument("fiber UV: windings must not be negative");
    }
    if (!problem.group.empty() && problem.group.size() != m) throw std::invalid_argument("fiber UV: crossing groups differ");
    std::map<std::int64_t, std::size_t> rangeOf;
    for (std::size_t e = 0; e < m && !problem.group.empty(); ++e) {
        if (problem.group[e] < 0) continue;
        if (!used(e) || problem.parallel[e] || problem.target[e] != 0)
            throw std::invalid_argument("fiber UV: a grouped crossing must be a used perpendicular one within one winding");
        const auto [at, fresh] = rangeOf.emplace(problem.group[e], model.ranges.size());
        if (fresh) model.ranges.emplace_back();
        auto& members = model.ranges[at->second].members;
        if (!members.empty() && (problem.a[members.front()] != problem.a[e] || problem.b[members.front()] != problem.b[e]))
            throw std::invalid_argument("fiber UV: the crossings of a group must share their two fibers");
        members.push_back(e);
    }
    const auto grouped = [&](const std::size_t e) { return !problem.group.empty() && problem.group[e] >= 0; };
    std::array<std::size_t, 2> classCount{0, 0};
    std::size_t same = model.ranges.size();
    for (std::size_t e = 0; e < m; ++e) {
        const auto a = problem.a[e], b = problem.b[e];
        if (a < 0 || b < 0 || std::size_t(a) >= n || std::size_t(b) >= n || a == b)
            throw std::invalid_argument("fiber UV: a crossing needs two different fibers of the problem");
        if (!used(e)) continue;
        ++classCount[problem.parallel[e] ? 1 : 0];
        if (!problem.parallel[e] && problem.target[e] == 0 && !grouped(e)) ++same;
    }
    if (same == 0) throw std::invalid_argument("fiber UV: no perpendicular crossing within one winding");

    // Equal class means, then the perpendicular share; held in single
    // precision as the reference stage holds them.
    std::array<double, 2> share{options.perpendicularRelativeWeight, 1.0};
    for (std::size_t c = 0; c < 2; ++c)
        if (classCount[c] == 0) share[c] = 0.0;
    const std::size_t usedCount = classCount[0] + classCount[1];
    std::array<double, 2> classWeight{};
    for (std::size_t c = 0; c < 2; ++c)
        classWeight[c] = double(float(double(usedCount) * share[c] / ((share[0] + share[1]) * double(std::max<std::size_t>(classCount[c], 1)))));

    model.ua.resize(m);
    model.ub.resize(m);
    model.va.resize(m);
    model.vb.resize(m);
    model.cWinding.resize(m);
    model.cVertical.resize(m);
    model.cMeeting.resize(m);
    for (std::size_t e = 0; e < m; ++e) {
        const auto familyA = problem.family[std::size_t(problem.a[e])], familyB = problem.family[std::size_t(problem.b[e])];
        model.ua[e] = familyA == 0 ? problem.arcA[e] : 0.0;
        model.ub[e] = familyB == 0 ? problem.arcB[e] : 0.0;
        model.va[e] = familyA == 1 ? problem.arcA[e] : 0.0;
        model.vb[e] = familyB == 1 ? problem.arcB[e] : 0.0;
        const bool parallel = problem.parallel[e] != 0;
        if (!used(e)) {
            model.cWinding[e] = model.cVertical[e] = model.cMeeting[e] = 0.0;
            continue;
        }
        const double weight = classWeight[parallel ? 1 : 0] * (problem.weight.empty() ? 1.0 : problem.weight[e]);
        model.cWinding[e] = (!parallel || familyA == 1) ? weight / double(usedCount) * options.distanceWeight : 0.0;
        model.cVertical[e] = (!parallel || familyA == 0)
                                 ? weight / double(usedCount) * options.metricWeight / (options.verticalScale * options.verticalScale)
                                 : 0.0;
        model.cMeeting[e] = (!parallel && problem.target[e] == 0)
                                ? 1.0 / double(same) / (options.meetingScale * options.meetingScale) * options.meetingWeight
                                : 0.0;
    }

    for (auto& range : model.ranges) {
        for (const auto e : range.members) {
            range.cMeeting = model.cMeeting[e];
            range.cVertical += model.cVertical[e] / double(range.members.size());
            model.cWinding[e] = model.cVertical[e] = model.cMeeting[e] = 0.0;
        }
    }

    std::vector<std::int64_t> sampleCount(n, 0);
    for (const auto owner : problem.sampleOwner) {
        if (owner < 0 || std::size_t(owner) >= n) throw std::invalid_argument("fiber UV: sample outside the fibers");
        ++sampleCount[std::size_t(owner)];
    }
    model.su.resize(model.samples);
    model.sv.resize(model.samples);
    model.phaseTarget.resize(model.samples);
    model.cPhase.resize(model.samples);
    model.cZ.resize(model.samples);
    for (std::size_t s = 0; s < model.samples; ++s) {
        const auto owner = std::size_t(problem.sampleOwner[s]);
        model.su[s] = problem.family[owner] == 0 ? problem.sampleArc[s] : 0.0;
        model.sv[s] = problem.family[owner] == 1 ? problem.sampleArc[s] : 0.0;
        model.phaseTarget[s] = problem.samplePhase[s] + double(problem.winding[owner]);
        const double share = 1.0 / double(sampleCount[owner]) / double(n);
        model.cPhase[s] = share * options.priorWeight;
        model.cZ[s] = share * options.verticalPriorWeight / (1000.0 * 1000.0);
    }

    double meanWidth = 0.0;
    for (const double width : problem.initialWidth) meanWidth += width;
    meanWidth /= double(model.bins);
    model.smoothScale = model.bins > 1 ? std::sqrt(options.widthSmooth / double(model.bins - 1)) / meanWidth : 0.0;

    model.rowStart.assign(n + 1, 0);
    for (std::size_t e = 0; e < m; ++e) {
        ++model.rowStart[std::size_t(problem.a[e]) + 1];
        ++model.rowStart[std::size_t(problem.b[e]) + 1];
    }
    for (std::size_t v = 0; v < n; ++v) model.rowStart[v + 1] += model.rowStart[v];
    model.incidentEvent.resize(2 * m);
    model.incidentSign.resize(2 * m);
    auto cursor = model.rowStart;
    for (std::size_t e = 0; e < m; ++e) {
        const auto atA = std::size_t(cursor[std::size_t(problem.a[e])]++);
        model.incidentEvent[atA] = std::int64_t(e);
        model.incidentSign[atA] = -1.0;
        const auto atB = std::size_t(cursor[std::size_t(problem.b[e])]++);
        model.incidentEvent[atB] = std::int64_t(e);
        model.incidentSign[atB] = 1.0;
    }
    model.sampleStart.assign(n + 1, 0);
    for (const auto owner : problem.sampleOwner) ++model.sampleStart[std::size_t(owner) + 1];
    for (std::size_t v = 0; v < n; ++v) model.sampleStart[v + 1] += model.sampleStart[v];
    model.sampleOf.resize(model.samples);
    cursor = model.sampleStart;
    for (std::size_t s = 0; s < model.samples; ++s)
        model.sampleOf[std::size_t(cursor[std::size_t(problem.sampleOwner[s])]++)] = std::int64_t(s);
    return model;
}

// How a fiber lies about its anchor, and what the solve may change of it.
// Without support points it is a straight segment turned by one rotation: an
// H fiber runs along (cos r, sin r) in (U, V) and a V fiber along
// (-sin r, cos r). With support points it has a position across its own axis
// at every support arc - a height for an H fiber, a U for a V fiber - and is
// straight between two of them; a stretch that drifts across is shorter
// along the axis by what it gains across, so the fiber keeps its length.
// Those positions are absolute, and the anchor's coordinate across the axis
// is not used.
struct Shape {
    std::int64_t family = 0;
    std::vector<double> supportArc;   // ascending signed arcs; empty for a rotation
    // With support points: every segment also has a relative length change
    // (its parameters follow the positions), so the fiber may be a little
    // longer or shorter along its axis there than its arc.
    bool stretch = false;

    std::size_t size() const
    {
        if (supportArc.empty()) return 1;
        return supportArc.size() + (stretch ? supportArc.size() - 1 : 0);
    }
    bool supported() const { return !supportArc.empty(); }

    // The offset along U from the anchor's U and along V from the anchor's V
    // at a signed arc (across the axis: the position itself with support
    // points), and their derivatives over the shape's parameters when asked.
    void at(const double* shape, const double arc, double& u, double& v, double* uSlope, double* vSlope) const
    {
        if (!supported()) {
            const double c = std::cos(shape[0]), sn = std::sin(shape[0]);
            u = family == 0 ? arc * c : -arc * sn;
            v = family == 0 ? arc * sn : arc * c;
            if (uSlope) uSlope[0] = family == 0 ? -arc * sn : -arc * c;
            if (vSlope) vSlope[0] = family == 0 ? arc * c : -arc * sn;
            return;
        }
        // Along the fiber's own axis and across it; U and V are the two in
        // the order of the family.
        double& along = family == 0 ? u : v;
        double& across = family == 0 ? v : u;
        double* alongSlope = family == 0 ? uSlope : vSlope;
        double* acrossSlope = family == 0 ? vSlope : uSlope;
        const std::size_t count = supportArc.size();
        if (uSlope) std::fill(uSlope, uSlope + size(), 0.0);
        if (vSlope) std::fill(vSlope, vSlope + size(), 0.0);
        along = 0.0;
        const double inf = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k + 1 < count; ++k) {
            // The stretch of [0, arc] on this segment; the end segments
            // carry on beyond the fiber's ends.
            const double lo = k == 0 ? -inf : supportArc[k], hi = k + 2 == count ? inf : supportArc[k + 1];
            const double length = std::clamp(arc, lo, hi) - std::clamp(0.0, lo, hi);
            if (length == 0.0) continue;
            const double span = supportArc[k + 1] - supportArc[k];
            const double drift = (shape[k + 1] - shape[k]) / span;
            const double cosine = std::sqrt(std::max(1.0 - drift * drift, 1e-6));
            const double scale = stretch ? 1.0 + shape[count + k] : 1.0;
            along += scale * cosine * length;
            if (alongSlope && stretch) alongSlope[count + k] = cosine * length;
            if (alongSlope && drift * drift < 1.0 - 1e-6) {
                const double slope = -drift / (cosine * span) * length * scale;
                alongSlope[k + 1] += slope;
                alongSlope[k] -= slope;
            }
        }
        std::size_t segment = 0;
        while (segment + 2 < count && arc >= supportArc[segment + 1]) ++segment;
        const double t = (arc - supportArc[segment]) / (supportArc[segment + 1] - supportArc[segment]);
        across = shape[segment] * (1.0 - t) + shape[segment + 1] * t;
        if (acrossSlope) {
            acrossSlope[segment] = 1.0 - t;
            acrossSlope[segment + 1] = t;
        }
    }
};

// The state the solve moves: every fiber's anchor, its shape parameters and
// the raw widths.
struct State {
    std::vector<double> x, v, raw;
    std::vector<Shape> shape;
    std::vector<std::vector<double>> shapeValue;
    // With support points the anchor's coordinate across the fiber's axis is
    // zero and held: the support positions are absolute.
};

// The shape's own penalty of one fiber: its rotation, or the climb angle of
// every segment between two support points (their mean, so that a fiber
// tilted as a whole costs what the rotation costs).
double shapePenalty(const Shape& shape, const std::vector<double>& value)
{
    if (!shape.supported()) return value[0] * value[0];
    const std::size_t count = shape.supportArc.size();
    double sum = 0.0;
    for (std::size_t k = 0; k + 1 < count; ++k) {
        const double climb = (value[k + 1] - value[k]) / (shape.supportArc[k + 1] - shape.supportArc[k]);
        const double angle = std::asin(std::clamp(climb, -1.0, 1.0));
        sum += angle * angle;
    }
    return sum / double(count - 1);
}

// The mean squared relative length change of a fiber's segments.
double stretchPenalty(const Shape& shape, const std::vector<double>& value)
{
    if (!shape.supported() || !shape.stretch) return 0.0;
    const std::size_t count = shape.supportArc.size();
    double sum = 0.0;
    for (std::size_t k = 0; k + 1 < count; ++k) sum += value[count + k] * value[count + k];
    return sum / double(count - 1);
}

// A contact known to a range, along one axis: the members' differences there.
// Between the members' places they have both signs and the contact is met;
// otherwise the member nearest counts. Returns that member's index, or -1.
std::ptrdiff_t nearestOfOneSign(const std::vector<double>& difference)
{
    std::ptrdiff_t nearest = 0;
    for (std::size_t k = 1; k < difference.size(); ++k) {
        if ((difference[k] > 0.0) != (difference[0] > 0.0) || difference[k] == 0.0) return -1;
        if (std::abs(difference[k]) < std::abs(difference[std::size_t(nearest)])) nearest = std::ptrdiff_t(k);
    }
    return difference[0] == 0.0 ? -1 : nearest;
}

// The objective's terms at a state, and each crossing's differences.
FiberUvTerms evaluate(const Model& model, const double rotationCoefficient, const double stretchCoefficient,
                      const State& state, FiberUvResult* differences)
{
    const auto& problem = *model.problem;
    const Widths widths(state.raw);
    FiberUvTerms terms;
    if (differences) {
        differences->eventU.assign(model.events, 0.0);
        differences->eventV.assign(model.events, 0.0);
        differences->eventWinding.assign(model.events, 0.0);
        differences->eventAtU.assign(model.events, 0.0);
        differences->eventAtV.assign(model.events, 0.0);
    }
    const auto point = [&](const std::size_t fiber, const double arc, double& u, double& v) {
        state.shape[fiber].at(state.shapeValue[fiber].data(), arc, u, v, nullptr, nullptr);
        u += state.x[fiber];
        v += state.v[fiber];
    };
    std::vector<double> eventU(model.ranges.empty() ? 0 : model.events), eventV(eventU.size());
    for (std::size_t e = 0; e < model.events; ++e) {
        double xa, va, xb, vb;
        point(std::size_t(problem.a[e]), problem.arcA[e], xa, va);
        point(std::size_t(problem.b[e]), problem.arcB[e], xb, vb);
        const double du = xb - xa, dv = vb - va;
        if (!eventU.empty()) {
            eventU[e] = du;
            eventV[e] = dv;
        }
        const double dq = place(widths, xb).q() - place(widths, xa).q() - double(problem.target[e]);
        terms.winding += model.cWinding[e] * dq * dq;
        terms.vertical += model.cVertical[e] * dv * dv;
        terms.meeting += model.cMeeting[e] * (du * du + dv * dv);
        if (differences) {
            differences->eventU[e] = du;
            differences->eventV[e] = dv;
            differences->eventWinding[e] = dq;
            differences->eventAtU[e] = xa;
            differences->eventAtV[e] = va;
        }
    }
    for (const auto& range : model.ranges) {
        std::vector<double> du, dv;
        for (const auto e : range.members) {
            du.push_back(eventU[e]);
            dv.push_back(eventV[e]);
        }
        const auto atU = nearestOfOneSign(du), atV = nearestOfOneSign(dv);
        const double u = atU < 0 ? 0.0 : du[std::size_t(atU)], v = atV < 0 ? 0.0 : dv[std::size_t(atV)];
        terms.vertical += range.cVertical * v * v;
        terms.meeting += range.cMeeting * (u * u + v * v);
    }
    for (std::size_t s = 0; s < model.samples; ++s) {
        double u, v;
        point(std::size_t(problem.sampleOwner[s]), problem.sampleArc[s], u, v);
        const double dq = circular(place(widths, u).q() - model.phaseTarget[s]);
        const double dz = v - problem.sampleZ[s];
        terms.phasePrior += model.cPhase[s] * dq * dq;
        terms.verticalPrior += model.cZ[s] * dz * dz;
    }
    for (std::size_t k = 0; k + 1 < model.bins; ++k) {
        const double value = (widths.width[k + 1] - widths.width[k]) * model.smoothScale;
        terms.widthSmooth += value * value;
    }
    for (std::size_t fiber = 0; fiber < model.nodes; ++fiber)
    {
        terms.rotation += rotationCoefficient * shapePenalty(state.shape[fiber], state.shapeValue[fiber]);
        terms.stretch += stretchCoefficient * stretchPenalty(state.shape[fiber], state.shapeValue[fiber]);
    }
    return terms;
}

// --- Gauss-Newton -------------------------------------------------------

// V is linear: a weighted graph Laplacian over the crossings plus the height
// prior of every fiber. Returns the conjugate-gradient iterations.
int solveVertical(const Model& model, const FiberUvOptions& options, std::vector<double>& v)
{
    const auto& problem = *model.problem;
    const std::size_t n = model.nodes;
    std::vector<double> unary(n, 0.0), rhs(n, 0.0), diagonal(n, 0.0), inverse(n, 0.0);
    for (std::size_t s = 0; s < model.samples; ++s) {
        const auto owner = std::size_t(problem.sampleOwner[s]);
        unary[owner] += model.cZ[s];
        rhs[owner] += model.cZ[s] * (problem.sampleZ[s] - model.sv[s]);
    }
    std::vector<double> weight(model.events);
    for (std::size_t e = 0; e < model.events; ++e) weight[e] = model.cVertical[e] + model.cMeeting[e];
    forChunks(n, model.threads, [&](const std::size_t lo, const std::size_t hi) {
        for (std::size_t node = lo; node < hi; ++node) {
            double diag = unary[node], right = rhs[node];
            for (std::int64_t k = model.rowStart[node]; k < model.rowStart[node + 1]; ++k) {
                const auto e = std::size_t(model.incidentEvent[std::size_t(k)]);
                diag += weight[e];
                // v_b - v_a = va - vb on the event's offsets.
                right += model.incidentSign[std::size_t(k)] * weight[e] * (model.va[e] - model.vb[e]);
            }
            diagonal[node] = diag;
            rhs[node] = right;
            inverse[node] = diag > 0.0 ? 1.0 / diag : 0.0;
        }
    });
    const auto apply = [&](const std::vector<double>& in, std::vector<double>& out) {
        forChunks(n, model.threads, [&](const std::size_t lo, const std::size_t hi) {
            for (std::size_t node = lo; node < hi; ++node) {
                double sum = unary[node] * in[node];
                for (std::int64_t k = model.rowStart[node]; k < model.rowStart[node + 1]; ++k) {
                    const auto e = std::size_t(model.incidentEvent[std::size_t(k)]);
                    const auto partner = std::size_t(model.incidentSign[std::size_t(k)] < 0 ? problem.b[e] : problem.a[e]);
                    sum += weight[e] * (in[node] - in[partner]);
                }
                out[node] = sum;
            }
        });
    };
    const auto jacobi = [&](const std::vector<double>& residual, std::vector<double>& z) {
        for (std::size_t node = 0; node < n; ++node) z[node] = residual[node] * inverse[node];
    };
    return chunked::conjugateGradient(n, model.threads, apply, jacobi, rhs, v, options.verticalCgIterations,
                                      options.cgTolerance);
}

// The U block linearized at one state: the places of every crossing end and
// sample on the width map, and what the Gauss-Newton operator needs of them.
struct Linearization {
    const Model* model = nullptr;
    Widths widths;
    std::vector<Place> a, b, p;
    std::vector<double> gradient;   // J^T r over [x, raw]
    std::vector<double> diagonal;   // of J^T J over [x, raw]
    Eigen::MatrixXd block;          // J^T J restricted to the widths

    Linearization(const Model& model, const std::vector<double>& x, const std::vector<double>& raw)
        : model(&model), widths(raw), a(model.events), b(model.events), p(model.samples)
    {
        const auto& problem = *model.problem;
        const std::size_t n = model.nodes, bins = model.bins;
        forChunks(model.events, model.threads, [&](const std::size_t lo, const std::size_t hi) {
            for (std::size_t e = lo; e < hi; ++e) {
                a[e] = place(widths, x[std::size_t(problem.a[e])] + model.ua[e]);
                b[e] = place(widths, x[std::size_t(problem.b[e])] + model.ub[e]);
            }
        });
        forChunks(model.samples, model.threads, [&](const std::size_t lo, const std::size_t hi) {
            for (std::size_t s = lo; s < hi; ++s) p[s] = place(widths, x[std::size_t(problem.sampleOwner[s])] + model.su[s]);
        });
        std::vector<double> edge(model.events), meet(model.events), prior(model.samples), smooth(bins > 1 ? bins - 1 : 0);
        for (std::size_t e = 0; e < model.events; ++e) {
            edge[e] = model.cWinding[e] * (b[e].q() - a[e].q() - double(problem.target[e]));
            meet[e] = model.cMeeting[e] *
                      (x[std::size_t(problem.b[e])] + model.ub[e] - x[std::size_t(problem.a[e])] - model.ua[e]);
        }
        for (std::size_t s = 0; s < model.samples; ++s)
            prior[s] = model.cPhase[s] * circular(p[s].q() - model.phaseTarget[s]);
        for (std::size_t k = 0; k + 1 < bins; ++k)
            smooth[k] = (widths.width[k + 1] - widths.width[k]) * model.smoothScale * model.smoothScale;
        gradient.assign(n + bins, 0.0);
        transpose(edge, meet, prior, smooth, gradient);

        diagonal.assign(n + bins, 0.0);
        forChunks(n, model.threads, [&](const std::size_t lo, const std::size_t hi) {
            for (std::size_t node = lo; node < hi; ++node) {
                double sum = 0.0;
                for (std::int64_t k = model.rowStart[node]; k < model.rowStart[node + 1]; ++k) {
                    const auto e = std::size_t(model.incidentEvent[std::size_t(k)]);
                    const double inverse = model.incidentSign[std::size_t(k)] < 0 ? a[e].inverse : b[e].inverse;
                    sum += model.cWinding[e] * inverse * inverse + model.cMeeting[e];
                }
                for (std::int64_t k = model.sampleStart[node]; k < model.sampleStart[node + 1]; ++k) {
                    const auto s = std::size_t(model.sampleOf[std::size_t(k)]);
                    sum += model.cPhase[s] * p[s].inverse * p[s].inverse;
                }
                diagonal[node] = sum;
            }
        });
        widthBlock();
        for (std::size_t k = 0; k < bins; ++k) diagonal[n + k] = std::max(0.0, block(Eigen::Index(k), Eigen::Index(k)));
    }

    // A place's derivative along a step [dx, dWidth], with prefix the running
    // sum of dWidth.
    static double tangent(const Place& at, const double dx, const std::vector<double>& prefix,
                          const std::vector<double>& dWidth)
    {
        return (dx - prefix[std::size_t(at.bucket)] - at.fraction * dWidth[std::size_t(at.bucket)]) * at.inverse;
    }

    // J^T applied to per-residual values (already times their coefficient).
    void transpose(const std::vector<double>& edge, const std::vector<double>& meet, const std::vector<double>& prior,
                   const std::vector<double>& smooth, std::vector<double>& out) const
    {
        const auto& m = *model;
        const std::size_t n = m.nodes, bins = m.bins;
        forChunks(n, m.threads, [&](const std::size_t lo, const std::size_t hi) {
            for (std::size_t node = lo; node < hi; ++node) {
                double sum = 0.0;
                for (std::int64_t k = m.rowStart[node]; k < m.rowStart[node + 1]; ++k) {
                    const auto e = std::size_t(m.incidentEvent[std::size_t(k)]);
                    const double sign = m.incidentSign[std::size_t(k)];
                    sum += sign * (edge[e] * (sign < 0 ? a[e].inverse : b[e].inverse) + meet[e]);
                }
                for (std::int64_t k = m.sampleStart[node]; k < m.sampleStart[node + 1]; ++k) {
                    const auto s = std::size_t(m.sampleOf[std::size_t(k)]);
                    sum += prior[s] * p[s].inverse;
                }
                out[node] = sum;
            }
        });
        // Per winding: what lands on the windings before a place, and what
        // lands on the place's own winding through its fraction.
        std::vector<double> before(bins, 0.0), own(bins, 0.0);
        const auto add = [&](const Place& at, const double value) {
            const double scaled = value * at.inverse;
            before[std::size_t(at.bucket)] -= scaled;
            own[std::size_t(at.bucket)] -= scaled * at.fraction;
        };
        for (std::size_t e = 0; e < m.events; ++e) {
            add(a[e], -edge[e]);
            add(b[e], edge[e]);
        }
        for (std::size_t s = 0; s < m.samples; ++s) add(p[s], prior[s]);
        double after = 0.0;
        for (std::size_t k = bins; k-- > 0;) {
            double value = after + own[k];
            after += before[k];
            if (k + 1 < bins) value -= smooth[k];
            if (k > 0) value += smooth[k - 1];
            out[n + k] = value * widths.slope[k];
        }
    }

    // J^T J applied to a step over [x, raw].
    void apply(const std::vector<double>& step, std::vector<double>& out) const
    {
        const auto& m = *model;
        const auto& problem = *m.problem;
        const std::size_t n = m.nodes, bins = m.bins;
        std::vector<double> dWidth(bins), prefix(bins + 1, 0.0);
        for (std::size_t k = 0; k < bins; ++k) {
            dWidth[k] = widths.slope[k] * step[n + k];
            prefix[k + 1] = prefix[k] + dWidth[k];
        }
        std::vector<double> edge(m.events), meet(m.events), prior(m.samples), smooth(bins > 1 ? bins - 1 : 0);
        forChunks(m.events, m.threads, [&](const std::size_t lo, const std::size_t hi) {
            for (std::size_t e = lo; e < hi; ++e) {
                const double dxa = step[std::size_t(problem.a[e])], dxb = step[std::size_t(problem.b[e])];
                edge[e] = m.cWinding[e] * (tangent(b[e], dxb, prefix, dWidth) - tangent(a[e], dxa, prefix, dWidth));
                meet[e] = m.cMeeting[e] * (dxb - dxa);
            }
        });
        forChunks(m.samples, m.threads, [&](const std::size_t lo, const std::size_t hi) {
            for (std::size_t s = lo; s < hi; ++s)
                prior[s] = m.cPhase[s] * tangent(p[s], step[std::size_t(problem.sampleOwner[s])], prefix, dWidth);
        });
        for (std::size_t k = 0; k + 1 < bins; ++k)
            smooth[k] = (dWidth[k + 1] - dWidth[k]) * m.smoothScale * m.smoothScale;
        transpose(edge, meet, prior, smooth, out);
    }

    // The widths' own block of J^T J, exactly, from a few moments per
    // winding: a place's row over the widths is -inverse (P_bucket + fraction
    // e_bucket) S, with P the running-sum pattern and S the widths' slopes.
    void widthBlock()
    {
        const auto& m = *model;
        const auto bins = Eigen::Index(m.bins);
        Eigen::VectorXd s0 = Eigen::VectorXd::Zero(bins), s1 = s0, s2 = s0;
        const auto moments = [&](const Place& at, const double weight) {
            const double w = weight * at.inverse * at.inverse;
            s0[at.bucket] += w;
            s1[at.bucket] += w * at.fraction;
            s2[at.bucket] += w * at.fraction * at.fraction;
        };
        Eigen::MatrixXd m0 = Eigen::MatrixXd::Zero(bins, bins), m1 = m0, m2 = m0, m3 = m0;
        for (std::size_t e = 0; e < m.events; ++e) {
            moments(a[e], m.cWinding[e]);
            moments(b[e], m.cWinding[e]);
            const double weight = m.cWinding[e] * a[e].inverse * b[e].inverse;
            m0(a[e].bucket, b[e].bucket) += weight;
            m1(a[e].bucket, b[e].bucket) += weight * a[e].fraction;
            m2(a[e].bucket, b[e].bucket) += weight * b[e].fraction;
            m3(a[e].bucket, b[e].bucket) += weight * a[e].fraction * b[e].fraction;
        }
        for (std::size_t s = 0; s < m.samples; ++s) moments(p[s], m.cPhase[s]);
        // P(row, column) = 1 for column < row: the windings before a place.
        Eigen::MatrixXd pattern = Eigen::MatrixXd::Zero(bins, bins);
        for (Eigen::Index row = 0; row < bins; ++row)
            for (Eigen::Index column = 0; column < row; ++column) pattern(row, column) = 1.0;
        Eigen::MatrixXd inner = pattern.transpose() * s0.asDiagonal() * pattern;
        inner += pattern.transpose() * s1.asDiagonal().toDenseMatrix();
        inner += s1.asDiagonal() * pattern;
        inner += s2.asDiagonal().toDenseMatrix();
        Eigen::MatrixXd cross = pattern.transpose() * m0 * pattern + m1 * pattern + pattern.transpose() * m2 + m3;
        inner -= cross + cross.transpose();
        const double smooth = m.smoothScale * m.smoothScale;
        for (Eigen::Index k = 0; k + 1 < bins; ++k) {
            inner(k, k) += smooth;
            inner(k + 1, k + 1) += smooth;
            inner(k, k + 1) -= smooth;
            inner(k + 1, k) -= smooth;
        }
        Eigen::VectorXd slope(bins);
        for (Eigen::Index k = 0; k < bins; ++k) slope[k] = widths.slope[std::size_t(k)];
        block = slope.asDiagonal() * inner * slope.asDiagonal();
        block = (block + block.transpose()).eval() * 0.5;
    }
};

double horizontalLoss(const Model& model, const std::vector<double>& x, const std::vector<double>& raw)
{
    const auto& problem = *model.problem;
    const Widths widths(raw);
    double loss = chunkedSum(model.events, model.threads, [&](const std::size_t lo, const std::size_t hi) {
        double sum = 0.0;
        for (std::size_t e = lo; e < hi; ++e) {
            const double xa = x[std::size_t(problem.a[e])] + model.ua[e], xb = x[std::size_t(problem.b[e])] + model.ub[e];
            const double dq = place(widths, xb).q() - place(widths, xa).q() - double(problem.target[e]);
            sum += model.cWinding[e] * dq * dq + model.cMeeting[e] * (xb - xa) * (xb - xa);
        }
        return sum;
    });
    loss += chunkedSum(model.samples, model.threads, [&](const std::size_t lo, const std::size_t hi) {
        double sum = 0.0;
        for (std::size_t s = lo; s < hi; ++s) {
            const double dq =
                circular(place(widths, x[std::size_t(problem.sampleOwner[s])] + model.su[s]).q() - model.phaseTarget[s]);
            sum += model.cPhase[s] * dq * dq;
        }
        return sum;
    });
    for (std::size_t k = 0; k + 1 < model.bins; ++k) {
        const double value = (widths.width[k + 1] - widths.width[k]) * model.smoothScale;
        loss += value * value;
    }
    return loss;
}

void solveGaussNewton(const Model& model, const FiberUvOptions& options, std::vector<double>& x, std::vector<double>& v,
                      std::vector<double>& raw, FiberUvResult& result)
{
    const std::size_t n = model.nodes, bins = model.bins;
    result.linearIterations += solveVertical(model, options, v);
    double current = horizontalLoss(model, x, raw);
    double damping = options.damping;
    if (!(damping > 0.0) || !std::isfinite(damping)) throw std::invalid_argument("fiber UV: damping must be finite and positive");
    int stalled = 0, step = 0;
    for (step = 1; step <= options.iterations; ++step) {
        const Linearization linear(model, x, raw);
        const double old = current;
        bool solved = false;
        std::vector<double> rhs(n + bins);
        for (std::size_t k = 0; k < n + bins; ++k) rhs[k] = -linear.gradient[k];
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<double> damp(n + bins), inverse(n);
            for (std::size_t k = 0; k < n + bins; ++k) damp[k] = damping * linear.diagonal[k];
            // The widths are few but coupled through their running sum:
            // their block is factored whole, the anchors take their diagonal.
            Eigen::MatrixXd block = linear.block;
            for (std::size_t k = 0; k < bins; ++k) block(Eigen::Index(k), Eigen::Index(k)) += damp[n + k];
            const double scale = block.diagonal().cwiseAbs().maxCoeff();
            block.diagonal().array() += scale > 0.0 ? scale * std::numeric_limits<double>::epsilon() * 16.0 : 1.0;
            const Eigen::LLT<Eigen::MatrixXd> factor(block);
            if (factor.info() != Eigen::Success) {
                damping = std::min(damping * 10.0, 1e12);
                continue;
            }
            for (std::size_t k = 0; k < n; ++k) {
                const double value = linear.diagonal[k] + damp[k];
                inverse[k] = value > 0.0 ? 1.0 / value : 0.0;
            }
            const auto apply = [&](const std::vector<double>& in, std::vector<double>& out) {
                linear.apply(in, out);
                for (std::size_t k = 0; k < n + bins; ++k) out[k] += damp[k] * in[k];
            };
            const auto precondition = [&](const std::vector<double>& residual, std::vector<double>& z) {
                for (std::size_t k = 0; k < n; ++k) z[k] = residual[k] * inverse[k];
                Eigen::VectorXd tail = Eigen::VectorXd::Zero(Eigen::Index(bins));
                for (std::size_t k = 0; k < bins; ++k) tail[Eigen::Index(k)] = residual[n + k];
                const Eigen::VectorXd answer = factor.solve(tail);
                for (std::size_t k = 0; k < bins; ++k) z[n + k] = answer[Eigen::Index(k)];
            };
            std::vector<double> delta(n + bins, 0.0);
            result.linearIterations += chunked::conjugateGradient(n + bins, model.threads, apply, precondition, rhs, delta,
                                                                  options.cgIterations, options.cgTolerance);
            solved = true;
            std::vector<double> candidate(n), proposed(bins);
            for (std::size_t k = 0; k < n; ++k) candidate[k] = x[k] + delta[k];
            for (std::size_t k = 0; k < bins; ++k) proposed[k] = raw[k] + delta[n + k];
            const double value = horizontalLoss(model, candidate, proposed);
            if (std::isfinite(value) && value <= current) {
                x = std::move(candidate);
                raw = std::move(proposed);
                current = value;
                damping = std::max(damping * 0.3, 1e-12);
                break;
            }
            damping = std::min(damping * 10.0, 1e12);
        }
        if (!solved) throw std::runtime_error("fiber UV: the widths' block stays indefinite after damping");
        stalled = old - current <= options.tolerance * std::max(1.0, std::abs(old)) ? stalled + 1 : 0;
        if (stalled >= 5) break;
    }
    result.iterations = std::min(step, options.iterations);
    result.converged = stalled >= 5;
    result.stop = stalled >= 5 ? "objective_plateau" : "iteration_limit";
}

// --- Ceres --------------------------------------------------------------

// One end of a pair, or a sample: the fiber's shape and the signed arc.
struct End {
    const Shape* shape = nullptr;
    double arc = 0;
};

// The shape's penalty as residuals: scale * rotation, or scale * climb angle
// of every segment and stretchScale * relative length change of every segment.
class ShapeCost final : public ceres::CostFunction
{
public:
    ShapeCost(const Shape& shape, const double scale, const double stretchScale)
        : shape_(&shape), scale_(scale), stretchScale_(stretchScale)
    {
        set_num_residuals(shape.supported() ? int(shape.size()) - 1 : 1);
        *mutable_parameter_block_sizes() = {int(shape.size())};
    }
    bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
    {
        const double* value = parameters[0];
        if (!shape_->supported()) {
            residuals[0] = scale_ * value[0];
            if (jacobians && jacobians[0]) jacobians[0][0] = scale_;
            return true;
        }
        const std::size_t count = shape_->supportArc.size(), size = shape_->size();
        if (jacobians && jacobians[0]) std::fill(jacobians[0], jacobians[0] + (size - 1) * size, 0.0);
        for (std::size_t k = 0; k + 1 < count; ++k) {
            const double span = shape_->supportArc[k + 1] - shape_->supportArc[k];
            const double climb = std::clamp((value[k + 1] - value[k]) / span, -0.999, 0.999);
            residuals[k] = scale_ * std::asin(climb);
            if (jacobians && jacobians[0]) {
                const double slope = scale_ / (std::sqrt(1.0 - climb * climb) * span);
                jacobians[0][k * size + k + 1] = slope;
                jacobians[0][k * size + k] = -slope;
            }
        }
        for (std::size_t k = count; k < size; ++k) {
            residuals[k - 1] = stretchScale_ * value[k];
            if (jacobians && jacobians[0]) jacobians[0][(k - 1) * size + k] = stretchScale_;
        }
        return true;
    }

private:
    const Shape* shape_;
    double scale_, stretchScale_;
};

// scale (p_b + offset_b - p_a - offset_a) over the two anchors' coordinate
// and the two shapes, along U or along V.
class PairCost final : public ceres::CostFunction
{
public:
    PairCost(const bool vertical, const double scale, const End a, const End b)
        : vertical_(vertical), scale_(scale), a_(a), b_(b)
    {
        set_num_residuals(1);
        *mutable_parameter_block_sizes() = {1, int(a.shape->size()), 1, int(b.shape->size())};
    }
    bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
    {
        double ua, va, ub, vb;
        std::vector<double> slopeA(a_.shape->size()), slopeB(b_.shape->size());
        a_.shape->at(parameters[1], a_.arc, ua, va, vertical_ ? nullptr : slopeA.data(), vertical_ ? slopeA.data() : nullptr);
        b_.shape->at(parameters[3], b_.arc, ub, vb, vertical_ ? nullptr : slopeB.data(), vertical_ ? slopeB.data() : nullptr);
        residuals[0] = scale_ * (parameters[2][0] + (vertical_ ? vb : ub) - parameters[0][0] - (vertical_ ? va : ua));
        if (jacobians) {
            if (jacobians[0]) jacobians[0][0] = -scale_;
            if (jacobians[1])
                for (std::size_t k = 0; k < slopeA.size(); ++k) jacobians[1][k] = -scale_ * slopeA[k];
            if (jacobians[2]) jacobians[2][0] = scale_;
            if (jacobians[3])
                for (std::size_t k = 0; k < slopeB.size(); ++k) jacobians[3][k] = scale_ * slopeB[k];
        }
        return true;
    }

private:
    bool vertical_;
    double scale_;
    End a_, b_;
};

// A contact known to a range, along U or along V: the PairCost of the member
// nearest when the members' differences have one sign, and nothing between
// their places. All members are crossings of the same two fibers.
class RangeCost final : public ceres::CostFunction
{
public:
    RangeCost(const bool vertical, const double scale, std::vector<End> a, std::vector<End> b)
        : vertical_(vertical), scale_(scale), a_(std::move(a)), b_(std::move(b))
    {
        set_num_residuals(1);
        *mutable_parameter_block_sizes() = {1, int(a_.front().shape->size()), 1, int(b_.front().shape->size())};
    }
    bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
    {
        const std::size_t sizeA = a_.front().shape->size(), sizeB = b_.front().shape->size();
        std::vector<double> difference(a_.size());
        const auto offsets = [&](const std::size_t k, double* slopeA, double* slopeB) {
            double ua, va, ub, vb;
            a_[k].shape->at(parameters[1], a_[k].arc, ua, va, vertical_ ? nullptr : slopeA, vertical_ ? slopeA : nullptr);
            b_[k].shape->at(parameters[3], b_[k].arc, ub, vb, vertical_ ? nullptr : slopeB, vertical_ ? slopeB : nullptr);
            return parameters[2][0] + (vertical_ ? vb : ub) - parameters[0][0] - (vertical_ ? va : ua);
        };
        for (std::size_t k = 0; k < a_.size(); ++k) difference[k] = offsets(k, nullptr, nullptr);
        const auto nearest = nearestOfOneSign(difference);
        residuals[0] = nearest < 0 ? 0.0 : scale_ * difference[std::size_t(nearest)];
        if (jacobians) {
            const double scale = nearest < 0 ? 0.0 : scale_;
            std::vector<double> slopeA(sizeA, 0.0), slopeB(sizeB, 0.0);
            if (nearest >= 0) offsets(std::size_t(nearest), slopeA.data(), slopeB.data());
            if (jacobians[0]) jacobians[0][0] = -scale;
            if (jacobians[1])
                for (std::size_t k = 0; k < sizeA; ++k) jacobians[1][k] = -scale * slopeA[k];
            if (jacobians[2]) jacobians[2][0] = scale;
            if (jacobians[3])
                for (std::size_t k = 0; k < sizeB; ++k) jacobians[3][k] = scale * slopeB[k];
        }
        return true;
    }

private:
    bool vertical_;
    double scale_;
    std::vector<End> a_, b_;
};

// scale (v + offset - z): a sample's height prior, over the anchor's V and
// the shape.
class HeightCost final : public ceres::CostFunction
{
public:
    HeightCost(const double scale, const End at, const double z) : scale_(scale), at_(at), z_(z)
    {
        set_num_residuals(1);
        *mutable_parameter_block_sizes() = {1, int(at.shape->size())};
    }
    bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
    {
        double u, v;
        std::vector<double> slope(at_.shape->size());
        at_.shape->at(parameters[1], at_.arc, u, v, nullptr, slope.data());
        residuals[0] = scale_ * (parameters[0][0] + v - z_);
        if (jacobians) {
            if (jacobians[0]) jacobians[0][0] = scale_;
            if (jacobians[1])
                for (std::size_t k = 0; k < slope.size(); ++k) jacobians[1][k] = scale_ * slope[k];
        }
        return true;
    }

private:
    double scale_;
    End at_;
    double z_;
};

// The derivative of a place's winding position over the raw widths, added to
// `row` with a factor.
void addWidthRow(const Widths& widths, const Place& at, const double factor, double* row)
{
    for (std::int64_t k = 0; k < at.bucket; ++k) row[k] -= factor * at.inverse * widths.slope[std::size_t(k)];
    row[at.bucket] -= factor * at.inverse * at.fraction * widths.slope[std::size_t(at.bucket)];
}

// scale (q(x_b + offset_b) - q(x_a + offset_a) - target) over the two
// anchors' U, the two shapes and the widths.
class WindingCost final : public ceres::CostFunction
{
public:
    WindingCost(const std::size_t bins, const double scale, const End a, const End b, const double target)
        : bins_(bins), scale_(scale), a_(a), b_(b), target_(target)
    {
        set_num_residuals(1);
        *mutable_parameter_block_sizes() = {1, int(a.shape->size()), 1, int(b.shape->size()), int(bins)};
    }
    bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
    {
        const Widths widths(std::vector<double>(parameters[4], parameters[4] + bins_));
        double ua, va, ub, vb;
        std::vector<double> slopeA(a_.shape->size()), slopeB(b_.shape->size());
        a_.shape->at(parameters[1], a_.arc, ua, va, slopeA.data(), nullptr);
        b_.shape->at(parameters[3], b_.arc, ub, vb, slopeB.data(), nullptr);
        const Place a = place(widths, parameters[0][0] + ua), b = place(widths, parameters[2][0] + ub);
        residuals[0] = scale_ * (b.q() - a.q() - target_);
        if (jacobians) {
            if (jacobians[0]) jacobians[0][0] = -scale_ * a.inverse;
            if (jacobians[1])
                for (std::size_t k = 0; k < slopeA.size(); ++k) jacobians[1][k] = -scale_ * a.inverse * slopeA[k];
            if (jacobians[2]) jacobians[2][0] = scale_ * b.inverse;
            if (jacobians[3])
                for (std::size_t k = 0; k < slopeB.size(); ++k) jacobians[3][k] = scale_ * b.inverse * slopeB[k];
            if (jacobians[4]) {
                std::fill(jacobians[4], jacobians[4] + bins_, 0.0);
                addWidthRow(widths, b, scale_, jacobians[4]);
                addWidthRow(widths, a, -scale_, jacobians[4]);
            }
        }
        return true;
    }

private:
    std::size_t bins_;
    double scale_;
    End a_, b_;
    double target_;
};

// scale circular(q(x + offset) - target) over the anchor's U, the shape and
// the widths.
class PhaseCost final : public ceres::CostFunction
{
public:
    PhaseCost(const std::size_t bins, const double scale, const End at, const double target)
        : bins_(bins), scale_(scale), at_(at), target_(target)
    {
        set_num_residuals(1);
        *mutable_parameter_block_sizes() = {1, int(at.shape->size()), int(bins)};
    }
    bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
    {
        const Widths widths(std::vector<double>(parameters[2], parameters[2] + bins_));
        double u, v;
        std::vector<double> slope(at_.shape->size());
        at_.shape->at(parameters[1], at_.arc, u, v, slope.data(), nullptr);
        const Place at = place(widths, parameters[0][0] + u);
        residuals[0] = scale_ * circular(at.q() - target_);
        if (jacobians) {
            if (jacobians[0]) jacobians[0][0] = scale_ * at.inverse;
            if (jacobians[1])
                for (std::size_t k = 0; k < slope.size(); ++k) jacobians[1][k] = scale_ * at.inverse * slope[k];
            if (jacobians[2]) {
                std::fill(jacobians[2], jacobians[2] + bins_, 0.0);
                addWidthRow(widths, at, scale_, jacobians[2]);
            }
        }
        return true;
    }

private:
    std::size_t bins_;
    double scale_;
    End at_;
    double target_;
};

// diff(width) * scale: neighbouring windings have similar widths.
class SmoothCost final : public ceres::CostFunction
{
public:
    SmoothCost(const std::size_t bins, const double scale) : bins_(bins), scale_(scale)
    {
        set_num_residuals(int(bins - 1));
        *mutable_parameter_block_sizes() = {int(bins)};
    }
    bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
    {
        const Widths widths(std::vector<double>(parameters[0], parameters[0] + bins_));
        for (std::size_t k = 0; k + 1 < bins_; ++k) residuals[k] = (widths.width[k + 1] - widths.width[k]) * scale_;
        if (jacobians && jacobians[0]) {
            std::fill(jacobians[0], jacobians[0] + (bins_ - 1) * bins_, 0.0);
            for (std::size_t k = 0; k + 1 < bins_; ++k) {
                jacobians[0][k * bins_ + k] = -scale_ * widths.slope[k];
                jacobians[0][k * bins_ + k + 1] = scale_ * widths.slope[k + 1];
            }
        }
        return true;
    }

private:
    std::size_t bins_;
    double scale_;
};

void solveCeres(const Model& model, const FiberUvOptions& options, const double rotationCoefficient,
                const double stretchCoefficient, State& state, FiberUvResult& result)
{
    const auto& problem = *model.problem;
    ceres::Problem ceresProblem;
    auto& x = state.x;
    auto& v = state.v;
    const auto shapeOf = [&](const std::size_t fiber) { return state.shapeValue[fiber].data(); };
    for (std::size_t e = 0; e < model.events; ++e) {
        const auto a = std::size_t(problem.a[e]), b = std::size_t(problem.b[e]);
        const End endA{&state.shape[a], problem.arcA[e]}, endB{&state.shape[b], problem.arcB[e]};
        if (model.cWinding[e] > 0.0)
            ceresProblem.AddResidualBlock(
                new WindingCost(model.bins, std::sqrt(model.cWinding[e]), endA, endB, double(problem.target[e])), nullptr,
                &x[a], shapeOf(a), &x[b], shapeOf(b), state.raw.data());
        if (model.cMeeting[e] > 0.0)
            ceresProblem.AddResidualBlock(new PairCost(false, std::sqrt(model.cMeeting[e]), endA, endB), nullptr, &x[a],
                                          shapeOf(a), &x[b], shapeOf(b));
        if (model.cVertical[e] + model.cMeeting[e] > 0.0)
            ceresProblem.AddResidualBlock(new PairCost(true, std::sqrt(model.cVertical[e] + model.cMeeting[e]), endA, endB),
                                          nullptr, &v[a], shapeOf(a), &v[b], shapeOf(b));
    }
    for (const auto& range : model.ranges) {
        const auto a = std::size_t(problem.a[range.members.front()]), b = std::size_t(problem.b[range.members.front()]);
        std::vector<End> endA, endB;
        for (const auto e : range.members) {
            endA.push_back({&state.shape[a], problem.arcA[e]});
            endB.push_back({&state.shape[b], problem.arcB[e]});
        }
        if (range.cMeeting > 0.0)
            ceresProblem.AddResidualBlock(new RangeCost(false, std::sqrt(range.cMeeting), endA, endB), nullptr, &x[a],
                                          shapeOf(a), &x[b], shapeOf(b));
        if (range.cVertical + range.cMeeting > 0.0)
            ceresProblem.AddResidualBlock(new RangeCost(true, std::sqrt(range.cVertical + range.cMeeting), endA, endB),
                                          nullptr, &v[a], shapeOf(a), &v[b], shapeOf(b));
    }
    for (std::size_t s = 0; s < model.samples; ++s) {
        const auto owner = std::size_t(problem.sampleOwner[s]);
        const End at{&state.shape[owner], problem.sampleArc[s]};
        if (model.cPhase[s] > 0.0)
            ceresProblem.AddResidualBlock(new PhaseCost(model.bins, std::sqrt(model.cPhase[s]), at, model.phaseTarget[s]),
                                          nullptr, &x[owner], shapeOf(owner), state.raw.data());
        if (model.cZ[s] > 0.0)
            ceresProblem.AddResidualBlock(new HeightCost(std::sqrt(model.cZ[s]), at, problem.sampleZ[s]), nullptr, &v[owner],
                                          shapeOf(owner));
    }
    if (model.bins > 1 && model.smoothScale > 0.0)
        ceresProblem.AddResidualBlock(new SmoothCost(model.bins, model.smoothScale), nullptr, state.raw.data());
    for (std::size_t fiber = 0; fiber < model.nodes; ++fiber) {
        const auto& shape = state.shape[fiber];
        // With support points the positions across the axis are the fiber's
        // own: its anchor's coordinate there stays out of it.
        double* across = shape.family == 0 ? &v[fiber] : &x[fiber];
        if (shape.supported() && ceresProblem.HasParameterBlock(across)) ceresProblem.SetParameterBlockConstant(across);
        if (!ceresProblem.HasParameterBlock(shapeOf(fiber))) continue;
        if (!options.rotation) ceresProblem.SetParameterBlockConstant(shapeOf(fiber));
        else if (rotationCoefficient > 0.0 || shape.stretch) {
            const double share = shape.supported() ? 1.0 / double(shape.supportArc.size() - 1) : 1.0;
            ceresProblem.AddResidualBlock(
                new ShapeCost(shape, std::sqrt(rotationCoefficient * share), std::sqrt(stretchCoefficient * share)), nullptr,
                shapeOf(fiber));
        }
    }

    ceres::Solver::Options solverOptions;
    setCeresLinearSolver(options.linearSolver, solverOptions);
    solverOptions.num_threads = std::max(1, options.threads);
    solverOptions.max_num_iterations = options.iterations;
    solverOptions.function_tolerance = options.tolerance;
    solverOptions.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    ceres::Solve(solverOptions, &ceresProblem, &summary);
    if (summary.termination_type == ceres::FAILURE) throw std::runtime_error("fiber UV: Ceres failed: " + summary.message);
    result.iterations = int(summary.iterations.size()) - 1;
    for (const auto& iteration : summary.iterations) result.linearIterations += iteration.linear_solver_iterations;
    result.converged = summary.termination_type == ceres::CONVERGENCE;
    result.stop = ceres::TerminationTypeToString(summary.termination_type);
    result.evaluationSeconds = summary.residual_evaluation_time_in_seconds + summary.jacobian_evaluation_time_in_seconds;
    result.linearSeconds = summary.linear_solver_time_in_seconds;
}

} // namespace

FiberUvResult solveFiberUv(const FiberUvProblem& problem, const FiberUvOptions& options)
{
    const auto started = std::chrono::steady_clock::now();
    const Model model = build(problem, options);
    if (!std::isfinite(options.rotationWeight) || options.rotationWeight < 0.0)
        throw std::invalid_argument("fiber UV: the rotation weight must be finite, not negative");
    if (!std::isfinite(options.supportSpacing) || options.supportSpacing < 0.0)
        throw std::invalid_argument("fiber UV: the support spacing must be finite, not negative");
    if (options.rotation && options.backend != FiberUvBackend::Ceres)
        throw std::invalid_argument("fiber UV: only the Ceres backend solves the fibers' rotation");
    if (!model.ranges.empty() && options.backend != FiberUvBackend::Ceres)
        throw std::invalid_argument("fiber UV: only the Ceres backend solves contacts known to a range");
    if (options.supportSpacing > 0.0 && !options.rotation)
        throw std::invalid_argument("fiber UV: support points need the rotation to be on");
    if (!std::isfinite(options.stretchWeight) || options.stretchWeight <= 0.0)
        throw std::invalid_argument("fiber UV: the stretch weight must be finite and positive");
    if (options.stretch && !(options.supportSpacing > 0.0))
        throw std::invalid_argument("fiber UV: a segment's length change needs support points");
    const double stretchCoefficient = options.stretchWeight / double(model.nodes);
    // A mean over the fibers, as the crossing terms are means over theirs.
    const double rotationCoefficient = options.rotationWeight / double(model.nodes);
    State state;
    state.raw.resize(model.bins);
    state.x.resize(model.nodes);
    state.v = problem.z;
    state.shape.resize(model.nodes);
    state.shapeValue.resize(model.nodes);
    for (std::size_t k = 0; k < model.bins; ++k) state.raw[k] = encodeWidth(problem.initialWidth[k]);
    // The signed arc of every fiber's far end: the sample farthest from arc 0.
    std::vector<double> endArc(model.nodes, 0.0);
    for (std::size_t s = 0; s < model.samples; ++s) {
        auto& end = endArc[std::size_t(problem.sampleOwner[s])];
        if (std::abs(problem.sampleArc[s]) > std::abs(end)) end = problem.sampleArc[s];
    }
    FiberUvResult result;
    {
        const Widths widths(state.raw);
        for (std::size_t fiber = 0; fiber < model.nodes; ++fiber) {
            state.x[fiber] = positionOf(widths, double(problem.winding[fiber]) + problem.phase[fiber]);
            auto& shape = state.shape[fiber];
            shape.family = problem.family[fiber];
            state.shapeValue[fiber] = {0.0};
            // A fiber longer than the spacing takes one support point per
            // spacing of its length, at its starting position across.
            const double length = std::abs(endArc[fiber]);
            if (options.supportSpacing > 0.0 && length > options.supportSpacing) {
                const auto segments = std::size_t(std::ceil(length / options.supportSpacing));
                const double lo = std::min(0.0, endArc[fiber]), hi = std::max(0.0, endArc[fiber]);
                for (std::size_t k = 0; k <= segments; ++k)
                    shape.supportArc.push_back(lo + (hi - lo) * double(k) / double(segments));
                auto& across = shape.family == 0 ? state.v[fiber] : state.x[fiber];
                state.shapeValue[fiber].assign(segments + 1, across);
                across = 0.0;
                shape.stretch = options.stretch;
                if (shape.stretch) state.shapeValue[fiber].resize(2 * segments + 1, 0.0);
                ++result.supportedFibers;
            }
        }
    }
    result.initial = evaluate(model, rotationCoefficient, stretchCoefficient, state, nullptr);
    if (options.backend == FiberUvBackend::Ceres)
        solveCeres(model, options, rotationCoefficient, stretchCoefficient, state, result);
    else solveGaussNewton(model, options, state.x, state.v, state.raw, result);
    result.final = evaluate(model, rotationCoefficient, stretchCoefficient, state, &result);
    result.u = std::move(state.x);
    result.v = std::move(state.v);
    result.rotation.assign(model.nodes, 0.0);
    result.lineArc.resize(model.nodes);
    result.lineU.resize(model.nodes);
    result.lineV.resize(model.nodes);
    for (std::size_t fiber = 0; fiber < model.nodes; ++fiber) {
        const auto& shape = state.shape[fiber];
        result.lineArc[fiber] = shape.supported()
                                    ? shape.supportArc
                                    : std::vector<double>{std::min(0.0, endArc[fiber]), std::max(0.0, endArc[fiber])};
        for (const double arc : result.lineArc[fiber]) {
            double u, v;
            shape.at(state.shapeValue[fiber].data(), arc, u, v, nullptr, nullptr);
            result.lineU[fiber].push_back(result.u[fiber] + u);
            result.lineV[fiber].push_back(result.v[fiber] + v);
        }
    }
    result.supportArc.resize(model.nodes);
    result.supportAcross.resize(model.nodes);
    result.supportStretch.resize(model.nodes);
    for (std::size_t fiber = 0; fiber < model.nodes; ++fiber) {
        if (state.shape[fiber].supported()) {
            const auto count = std::ptrdiff_t(state.shape[fiber].supportArc.size());
            result.supportArc[fiber] = state.shape[fiber].supportArc;
            result.supportAcross[fiber].assign(state.shapeValue[fiber].begin(), state.shapeValue[fiber].begin() + count);
            result.supportStretch[fiber].assign(state.shapeValue[fiber].begin() + count, state.shapeValue[fiber].end());
            // The position at arc 0, so that (u, v) is every fiber's anchor.
            double u, v;
            state.shape[fiber].at(state.shapeValue[fiber].data(), 0.0, u, v, nullptr, nullptr);
            result.u[fiber] += u;
            result.v[fiber] += v;
        } else {
            result.rotation[fiber] = state.shapeValue[fiber][0];
        }
    }
    const Widths widths(state.raw);
    result.widths = widths.width;
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}

} // namespace vc::fiber_tracer
