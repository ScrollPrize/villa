#include "vc/lasagna/LineViewBuilder.hpp"
#include "vc/fiber_tracer/FiberDisplay.hpp"

#include "vc/core/util/PlaneSurface.hpp"
#include "vc/core/util/QuadSurface.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace vc::lasagna {
namespace {

constexpr double kEpsilon = 1.0e-12;
constexpr double kRollSmoothness = 4.0;
constexpr int kRollSmoothIterations = 80;
constexpr double kMaxFrameRollDelta = 0.78539816339744830962;
constexpr double kSampledAxisContinuityIssueDot = 0.5;
constexpr double kMeshToSampledAxisIssueDot = 0.5;
constexpr double kDisplayUpContinuityIssueDot = 0.0;
constexpr double kMaxDisplayUpRollDelta = 1.57079632679489661923;

bool finite(const cv::Vec3d& v)
{
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

double norm(const cv::Vec3d& v)
{
    return std::sqrt(v.dot(v));
}

cv::Vec3d normalizedOrZero(const cv::Vec3d& v)
{
    if (!finite(v)) {
        return {0.0, 0.0, 0.0};
    }
    const double n = norm(v);
    if (n <= kEpsilon) {
        return {0.0, 0.0, 0.0};
    }
    return v * (1.0 / n);
}

bool validDirection(const cv::Vec3d& v)
{
    return finite(v) && norm(v) > kEpsilon;
}

cv::Vec3d axisFallbackLeastAlignedWith(const cv::Vec3d& reference)
{
    const cv::Vec3d r = normalizedOrZero(reference);
    const cv::Vec3d axes[] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    const cv::Vec3d* best = &axes[0];
    double bestAbsDot = std::abs(r.dot(*best));
    for (const auto& axis : axes) {
        const double absDot = std::abs(r.dot(axis));
        if (absDot < bestAbsDot) {
            best = &axis;
            bestAbsDot = absDot;
        }
    }
    return *best;
}

cv::Vec3f toVec3f(const cv::Vec3d& v)
{
    return {static_cast<float>(v[0]),
            static_cast<float>(v[1]),
            static_cast<float>(v[2])};
}

std::vector<double> crossOffsets()
{
    std::vector<double> offsets;
    offsets.reserve(kLineViewCrossSampleCount);
    const int center = kLineViewCrossSampleCount / 2;
    for (int i = 0; i < kLineViewCrossSampleCount; ++i) {
        offsets.push_back(
            static_cast<double>(i - center) * kLineViewCrossRowSpacingBaseVoxels);
    }
    return offsets;
}

std::vector<SegmentNormalSample> lineSamples(const LineModel& line)
{
    std::vector<SegmentNormalSample> samples;
    samples.reserve(line.points.size());
    for (const auto& point : line.points) {
        samples.push_back({0.0, point.position, point.sampledNormal});
    }
    return samples;
}

double arclengthAtLinePosition(const std::vector<double>& arclengths,
                               double linePosition)
{
    linePosition = std::clamp(
        linePosition, 0.0, static_cast<double>(arclengths.size() - 1));
    const size_t first = static_cast<size_t>(std::floor(linePosition));
    const size_t second = std::min(first + 1, arclengths.size() - 1);
    const double t = linePosition - static_cast<double>(first);
    return arclengths[first] * (1.0 - t) + arclengths[second] * t;
}

std::vector<double> resamplingSupportPositions(
    size_t linePointCount,
    const std::vector<double>& controlPointLinePositions)
{
    const double lastPosition = static_cast<double>(linePointCount - 1);
    if (controlPointLinePositions.empty()) {
        std::vector<double> positions;
        positions.reserve(linePointCount);
        for (size_t index = 0; index < linePointCount; ++index) {
            positions.push_back(static_cast<double>(index));
        }
        return positions;
    }
    std::vector<double> positions{0.0, lastPosition};
    positions.reserve(controlPointLinePositions.size() + 2);
    for (const double position : controlPointLinePositions) {
        if (std::isfinite(position)) {
            positions.push_back(std::clamp(position, 0.0, lastPosition));
        }
    }
    std::sort(positions.begin(), positions.end());
    positions.erase(
        std::unique(positions.begin(), positions.end(), [](double lhs, double rhs) {
            return std::abs(lhs - rhs) <= kEpsilon;
        }),
        positions.end());
    return positions;
}

LineStripPositionMap buildPositionMap(const std::vector<SegmentNormalSample>& samples,
                                      double targetSpacingBaseVoxels,
                                      const std::vector<double>& controlPointLinePositions)
{
    LineStripPositionMap map;
    map.originalArclengths.resize(samples.size(), 0.0);
    for (size_t i = 1; i < samples.size(); ++i) {
        const double segmentLength = norm(samples[i].position - samples[i - 1].position);
        if (!std::isfinite(segmentLength)) {
            throw std::invalid_argument("LineModel contains a non-finite segment");
        }
        map.originalArclengths[i] = map.originalArclengths[i - 1] + segmentLength;
    }
    map.totalArclength = map.originalArclengths.empty() ? 0.0 : map.originalArclengths.back();
    if (!(map.totalArclength > kEpsilon)) {
        throw std::invalid_argument("Cannot build line annotation views for a zero-length LineModel");
    }

    const std::vector<double> supportPositions = resamplingSupportPositions(
        samples.size(), controlPointLinePositions);
    std::vector<double> supportArclengths;
    supportArclengths.reserve(supportPositions.size());
    for (const double position : supportPositions) {
        supportArclengths.push_back(
            arclengthAtLinePosition(map.originalArclengths, position));
    }

    map.stripGridArclengths.push_back(0.0);
    for (size_t i = 1; i < supportArclengths.size(); ++i) {
        const double spanStart = supportArclengths[i - 1];
        const double spanEnd = supportArclengths[i];
        const double spanLength = spanEnd - spanStart;
        if (spanLength <= kEpsilon) {
            continue;
        }

        const double idealIntervals = spanLength / targetSpacingBaseVoxels;
        const size_t lowerIntervals = std::max<size_t>(
            1, static_cast<size_t>(std::floor(idealIntervals)));
        const size_t upperIntervals = lowerIntervals + 1;
        const double lowerError = std::abs(
            spanLength / static_cast<double>(lowerIntervals) - targetSpacingBaseVoxels);
        const double upperError = std::abs(
            spanLength / static_cast<double>(upperIntervals) - targetSpacingBaseVoxels);
        const size_t intervalCount = upperError < lowerError
            ? upperIntervals
            : lowerIntervals;

        for (size_t interval = 1; interval <= intervalCount; ++interval) {
            const double arclength = interval == intervalCount
                ? spanEnd
                : spanStart + spanLength *
                    static_cast<double>(interval) / static_cast<double>(intervalCount);
            map.stripGridArclengths.push_back(arclength);
        }
    }

    map.stripGridColumnCount = map.stripGridArclengths.size();
    map.stripGridSpacingBaseVoxels = targetSpacingBaseVoxels;
    return map;
}

NormalSample interpolatedNormal(const NormalSample& a, const NormalSample& b, double t)
{
    if (a.valid && b.valid) {
        cv::Vec3d bNormal = b.normal;
        if (a.normal.dot(bNormal) < 0.0) {
            bNormal *= -1.0;
        }
        const cv::Vec3d normal = normalizedOrZero(a.normal * (1.0 - t) + bNormal * t);
        return {normal, validDirection(normal)};
    }
    if (a.valid) {
        return a;
    }
    return b;
}

std::vector<SegmentNormalSample> resampleLine(
    const std::vector<SegmentNormalSample>& samples,
    const LineStripPositionMap& map)
{
    std::vector<SegmentNormalSample> result;
    result.reserve(map.stripGridColumnCount);
    for (const double arclength : map.stripGridArclengths) {
        auto upper = std::upper_bound(map.originalArclengths.begin(),
                                      map.originalArclengths.end(), arclength);
        size_t second = upper == map.originalArclengths.end()
            ? samples.size() - 1
            : static_cast<size_t>(upper - map.originalArclengths.begin());
        size_t first = second == 0 ? 0 : second - 1;
        while (second < samples.size() &&
               map.originalArclengths[second] - map.originalArclengths[first] <= kEpsilon) {
            ++second;
        }
        if (second >= samples.size()) {
            second = samples.size() - 1;
            first = second == 0 ? 0 : second - 1;
            while (first > 0 &&
                   map.originalArclengths[second] - map.originalArclengths[first] <= kEpsilon) {
                --first;
            }
        }
        const double span = map.originalArclengths[second] - map.originalArclengths[first];
        const double t = span > kEpsilon
            ? std::clamp((arclength - map.originalArclengths[first]) / span, 0.0, 1.0)
            : 0.0;
        SegmentNormalSample sample;
        sample.position = samples[first].position * (1.0 - t) + samples[second].position * t;
        sample.sampledNormal = interpolatedNormal(samples[first].sampledNormal,
                                                  samples[second].sampledNormal, t);
        result.push_back(sample);
    }
    return result;
}

std::vector<cv::Vec3d> resolvedNormals(const std::vector<SegmentNormalSample>& samples)
{
    std::vector<cv::Vec3d> normals(samples.size(), {0.0, 0.0, 0.0});
    std::vector<int> validIndices;
    validIndices.reserve(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        const cv::Vec3d normal = normalizedOrZero(samples[i].sampledNormal.normal);
        if (samples[i].sampledNormal.valid && validDirection(normal)) {
            normals[i] = normal;
            validIndices.push_back(static_cast<int>(i));
        }
    }

    if (validIndices.empty()) {
        std::fill(normals.begin(), normals.end(), cv::Vec3d{0.0, 0.0, 1.0});
        return normals;
    }

    for (size_t i = 0; i < samples.size(); ++i) {
        if (validDirection(normals[i])) {
            continue;
        }
        int nearest = validIndices.front();
        int bestDistance = std::abs(static_cast<int>(i) - nearest);
        for (const int index : validIndices) {
            const int distance = std::abs(static_cast<int>(i) - index);
            if (distance < bestDistance) {
                nearest = index;
                bestDistance = distance;
            }
        }
        normals[i] = normals[static_cast<size_t>(nearest)];
    }
    return normals;
}

cv::Vec3d tangentAt(const std::vector<SegmentNormalSample>& samples, size_t row)
{
    return vc::geometry::lineTangent(samples.size(), row,
        [&](size_t i) { return samples[i].position; });
}

cv::Vec3d sideDirection(const cv::Vec3d& normal, const cv::Vec3d& tangent)
{
    cv::Vec3d side = normalizedOrZero(normal.cross(tangent));
    if (validDirection(side)) {
        return side;
    }

    side = normalizedOrZero(axisFallbackLeastAlignedWith(tangent).cross(tangent));
    if (validDirection(side)) {
        return side;
    }
    return {0.0, 1.0, 0.0};
}

cv::Vec3d projectToTangentPlane(const cv::Vec3d& vector, const cv::Vec3d& tangent)
{
    const cv::Vec3d projected = vector - tangent * vector.dot(tangent);
    return normalizedOrZero(projected);
}

double clamped(double value, double minValue, double maxValue)
{
    return std::max(minValue, std::min(maxValue, value));
}

cv::Vec3d rotateAroundAxis(const cv::Vec3d& vector, const cv::Vec3d& axis, double angle)
{
    const cv::Vec3d unitAxis = normalizedOrZero(axis);
    if (!validDirection(unitAxis)) {
        return vector;
    }
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    return vector * c + unitAxis.cross(vector) * s + unitAxis * (unitAxis.dot(vector) * (1.0 - c));
}

cv::Vec3d transportNormal(const cv::Vec3d& previousNormal,
                          const cv::Vec3d& previousTangent,
                          const cv::Vec3d& tangent)
{
    cv::Vec3d transported = vc::geometry::transportFrameNormal(
        previousNormal, previousTangent, tangent);
    if (validDirection(transported)) {
        return transported;
    }

    const cv::Vec3d side = sideDirection(axisFallbackLeastAlignedWith(tangent), tangent);
    transported = normalizedOrZero(tangent.cross(side));
    if (validDirection(transported)) {
        return transported;
    }
    return {0.0, 0.0, 1.0};
}

size_t displayFrameAnchorIndex(const LineModel& line, size_t sampleCount)
{
    if (sampleCount == 0) {
        return 0;
    }
    if (line.displayFrameAnchorIndex >= 0 &&
        line.displayFrameAnchorIndex < static_cast<int>(sampleCount)) {
        return static_cast<size_t>(line.displayFrameAnchorIndex);
    }
    return sampleCount / 2;
}

cv::Vec3d requiredDisplayAnchorUp(const std::vector<SegmentNormalSample>& samples,
                                  const std::vector<cv::Vec3d>& tangents,
                                  size_t anchor)
{
    const NormalSample& sample = samples[anchor].sampledNormal;
    const cv::Vec3d normal = normalizedOrZero(sample.normal);
    if (!sample.valid || !validDirection(normal)) {
        throw std::runtime_error("Line view display frame anchor normal is invalid");
    }

    const cv::Vec3d up = projectToTangentPlane(normal, tangents[anchor]);
    if (!validDirection(up)) {
        throw std::runtime_error("Line view display frame anchor normal is parallel to the line tangent");
    }
    return up;
}

double unwrapAxisNear(double angle, double reference)
{
    constexpr double pi = 3.14159265358979323846;
    while (angle - reference > 0.5 * pi) {
        angle -= pi;
    }
    while (angle - reference < -0.5 * pi) {
        angle += pi;
    }
    return angle;
}

// `pinned`, when given, marks rows whose angle is their target and does not
// move: the smoothing runs around them.
std::vector<double> smoothRollAngles(const std::vector<double>& targets, const std::vector<char>& pinned = {})
{
    std::vector<double> angles = targets;
    if (angles.size() < 2) {
        return angles;
    }

    for (int iteration = 0; iteration < kRollSmoothIterations; ++iteration) {
        for (size_t i = 0; i < angles.size(); ++i) {
            if (i < pinned.size() && pinned[i]) continue;
            double neighborSum = 0.0;
            double neighborCount = 0.0;
            if (i > 0) {
                neighborSum += angles[i - 1];
                neighborCount += 1.0;
            }
            if (i + 1 < angles.size()) {
                neighborSum += angles[i + 1];
                neighborCount += 1.0;
            }
            angles[i] = (targets[i] + kRollSmoothness * neighborSum) /
                        (1.0 + kRollSmoothness * neighborCount);
        }
    }
    return angles;
}

struct LineFrame {
    cv::Vec3d side;
    cv::Vec3d meshNormal;
};

cv::Vec3d fallbackMeshNormalForTangent(const cv::Vec3d& tangent)
{
    const cv::Vec3d side = sideDirection(axisFallbackLeastAlignedWith(tangent), tangent);
    cv::Vec3d normal = normalizedOrZero(tangent.cross(side));
    if (validDirection(normal)) {
        return normal;
    }
    normal = projectToTangentPlane({0.0, 0.0, 1.0}, tangent);
    if (validDirection(normal)) {
        return normal;
    }
    return {0.0, 1.0, 0.0};
}

LineFrame frameFromMeshNormal(cv::Vec3d meshNormal, const cv::Vec3d& tangent)
{
    meshNormal = projectToTangentPlane(meshNormal, tangent);
    if (!validDirection(meshNormal)) {
        meshNormal = fallbackMeshNormalForTangent(tangent);
    }
    cv::Vec3d side = normalizedOrZero(meshNormal.cross(tangent));
    if (!validDirection(side)) {
        side = sideDirection(axisFallbackLeastAlignedWith(tangent), tangent);
        meshNormal = normalizedOrZero(tangent.cross(side));
    }
    return {side, meshNormal};
}

std::vector<LineFrame> buildFrames(const std::vector<SegmentNormalSample>& samples,
                                   const std::vector<cv::Vec3d>& normals,
                                   const std::vector<char>& pinnedRows = {})
{
    std::vector<LineFrame> frames(samples.size());
    if (samples.empty()) {
        return frames;
    }

    std::vector<cv::Vec3d> tangents;
    tangents.reserve(samples.size());
    for (size_t row = 0; row < samples.size(); ++row) {
        tangents.push_back(tangentAt(samples, row));
    }

    const size_t anchor = samples.size() / 2;
    std::vector<cv::Vec3d> baseNormals(samples.size(), {0.0, 0.0, 0.0});
    baseNormals[anchor] = projectToTangentPlane(normalizedOrZero(normals[anchor]), tangents[anchor]);
    if (!validDirection(baseNormals[anchor])) {
        baseNormals[anchor] = fallbackMeshNormalForTangent(tangents[anchor]);
    }

    for (size_t row = anchor + 1; row < samples.size(); ++row) {
        baseNormals[row] = transportNormal(baseNormals[row - 1], tangents[row - 1], tangents[row]);
    }
    for (size_t row = anchor; row > 0; --row) {
        baseNormals[row - 1] = transportNormal(baseNormals[row], tangents[row], tangents[row - 1]);
    }

    auto targetAxisAngle = [&](size_t row) -> std::optional<double> {
        const cv::Vec3d axis = projectToTangentPlane(normalizedOrZero(normals[row]), tangents[row]);
        if (!validDirection(axis)) {
            return std::nullopt;
        }
        const cv::Vec3d binormal = normalizedOrZero(tangents[row].cross(baseNormals[row]));
        if (!validDirection(binormal)) {
            return std::nullopt;
        }
        return std::atan2(axis.dot(binormal), axis.dot(baseNormals[row]));
    };

    std::vector<double> rollTargets(samples.size(), 0.0);
    if (const auto angle = targetAxisAngle(anchor)) {
        rollTargets[anchor] = unwrapAxisNear(*angle, 0.0);
    }
    for (size_t row = anchor + 1; row < samples.size(); ++row) {
        if (const auto angle = targetAxisAngle(row)) {
            rollTargets[row] = unwrapAxisNear(*angle, rollTargets[row - 1]);
        } else {
            rollTargets[row] = rollTargets[row - 1];
        }
    }
    for (size_t row = anchor; row > 0; --row) {
        if (const auto angle = targetAxisAngle(row - 1)) {
            rollTargets[row - 1] = unwrapAxisNear(*angle, rollTargets[row]);
        } else {
            rollTargets[row - 1] = rollTargets[row];
        }
    }

    const std::vector<double> rollAngles = smoothRollAngles(rollTargets, pinnedRows);
    frames[anchor] = frameFromMeshNormal(rotateAroundAxis(baseNormals[anchor],
                                                          tangents[anchor],
                                                          rollAngles[anchor]),
                                         tangents[anchor]);
    for (size_t row = anchor + 1; row < samples.size(); ++row) {
        cv::Vec3d meshNormal = rotateAroundAxis(baseNormals[row], tangents[row], rollAngles[row]);
        const cv::Vec3d transported = transportNormal(frames[row - 1].meshNormal,
                                                      tangents[row - 1],
                                                      tangents[row]);
        if (validDirection(transported) && meshNormal.dot(transported) < 0.0) {
            meshNormal *= -1.0;
        }
        frames[row] = frameFromMeshNormal(meshNormal, tangents[row]);
    }
    for (size_t row = anchor; row > 0; --row) {
        cv::Vec3d meshNormal = rotateAroundAxis(baseNormals[row - 1],
                                                tangents[row - 1],
                                                rollAngles[row - 1]);
        const cv::Vec3d transported = transportNormal(frames[row].meshNormal,
                                                      tangents[row],
                                                      tangents[row - 1]);
        if (validDirection(transported) && meshNormal.dot(transported) < 0.0) {
            meshNormal *= -1.0;
        }
        frames[row - 1] = frameFromMeshNormal(meshNormal, tangents[row - 1]);
    }
    return frames;
}

std::vector<cv::Vec3d> buildTransportedUpVectors(const std::vector<SegmentNormalSample>& samples,
                                                 size_t anchor)
{
    std::vector<cv::Vec3d> upVectors(samples.size(), {0.0, 0.0, 0.0});
    if (samples.empty()) {
        return upVectors;
    }

    std::vector<cv::Vec3d> tangents;
    tangents.reserve(samples.size());
    for (size_t row = 0; row < samples.size(); ++row) {
        tangents.push_back(tangentAt(samples, row));
    }

    upVectors[anchor] = requiredDisplayAnchorUp(samples, tangents, anchor);
    for (size_t row = anchor + 1; row < samples.size(); ++row) {
        upVectors[row] = transportNormal(upVectors[row - 1], tangents[row - 1], tangents[row]);
    }
    for (size_t row = anchor; row > 0; --row) {
        upVectors[row - 1] = transportNormal(upVectors[row], tangents[row], tangents[row - 1]);
    }
    return upVectors;
}

std::shared_ptr<QuadSurface> buildRibbon(const std::vector<SegmentNormalSample>& samples,
                                         const std::vector<double>& offsets,
                                         const std::vector<LineFrame>& frames,
                                         double alongSpacing,
                                         double crossSpacing,
                                         bool useSide)
{
    cv::Mat_<cv::Vec3f> points(static_cast<int>(offsets.size()),
                               static_cast<int>(samples.size()));
    for (int col = 0; col < points.cols; ++col) {
        const auto& frame = frames[static_cast<size_t>(col)];
        const cv::Vec3d direction = useSide ? frame.side : frame.meshNormal;
        for (int row = 0; row < points.rows; ++row) {
            points(row, col) = toVec3f(samples[static_cast<size_t>(col)].position
                                     + direction * offsets[static_cast<size_t>(row)]);
        }
    }
    auto surface = std::make_shared<QuadSurface>(
        points,
        cv::Vec2f{static_cast<float>(1.0 / alongSpacing),
                  static_cast<float>(1.0 / crossSpacing)});
    // The strips are built along the line's polyline: linear patches keep the line on
    // them between support columns (bicubic would bow it off the line).
    surface->setInterpolation(vcr::grid::Interpolation::Linear);
    return surface;
}

// Only entries where both the hint and the direction are usable contribute, so
// sparse invalid hints dilute the vote instead of deciding it, and hints
// orthogonal to the direction contribute ~nothing.
double orientationAgreementScore(const std::vector<cv::Vec3f>& hints,
                                 const std::vector<cv::Vec3d>& directions)
{
    double score = 0.0;
    const size_t count = std::min(hints.size(), directions.size());
    for (size_t i = 0; i < count; ++i) {
        const cv::Vec3d hint = normalizedOrZero({static_cast<double>(hints[i][0]),
                                                 static_cast<double>(hints[i][1]),
                                                 static_cast<double>(hints[i][2])});
        const cv::Vec3d direction = normalizedOrZero(directions[i]);
        if (!validDirection(hint) || !validDirection(direction)) {
            continue;
        }
        score += hint.dot(direction);
    }
    return score;
}

bool usableOrientationHints(const std::vector<cv::Vec3f>& hints, size_t sampleCount)
{
    if (hints.size() != sampleCount) {
        return false;
    }
    for (const auto& hint : hints) {
        if (validDirection({static_cast<double>(hint[0]),
                            static_cast<double>(hint[1]),
                            static_cast<double>(hint[2])})) {
            return true;
        }
    }
    return false;
}

struct LineViewFrameData {
    std::vector<SegmentNormalSample> samples;
    std::vector<cv::Vec3d> normals;
    std::vector<cv::Vec3d> tangents;
    std::vector<LineFrame> frames;
    std::vector<cv::Vec3d> transportedUpVectors;
};

LineViewFrameData buildLineFrameData(const LineModel& line,
                                     const std::vector<cv::Vec3f>& orientedPointNormals)
{
    LineViewFrameData data;
    data.samples = lineSamples(line);
    if (data.samples.empty()) {
        return data;
    }

    data.normals = resolvedNormals(data.samples);
    data.frames = buildFrames(data.samples, data.normals);
    data.transportedUpVectors = buildTransportedUpVectors(
        data.samples,
        displayFrameAnchorIndex(line, data.samples.size()));

    // Frames and display ups are each already sign-chained along the line, so
    // the only remaining freedom is one global sign per set -- inherited from an
    // unoriented manifest normal at an anchor that moves as the line grows.
    // A whole-line vote against the caller's oriented normals pins both signs;
    // flipping per frame instead would mirror the strips mid-line.
    if (usableOrientationHints(orientedPointNormals, data.samples.size())) {
        std::vector<cv::Vec3d> meshNormals;
        meshNormals.reserve(data.frames.size());
        for (const auto& frame : data.frames) {
            meshNormals.push_back(frame.meshNormal);
        }
        if (orientationAgreementScore(orientedPointNormals, meshNormals) < 0.0) {
            for (auto& frame : data.frames) {
                // Negating both keeps side == meshNormal x tangent.
                frame.meshNormal *= -1.0;
                frame.side *= -1.0;
            }
        }
        if (orientationAgreementScore(orientedPointNormals, data.transportedUpVectors) < 0.0) {
            for (auto& up : data.transportedUpVectors) {
                up *= -1.0;
            }
        }
    }

    data.tangents.reserve(data.samples.size());
    for (size_t row = 0; row < data.samples.size(); ++row) {
        data.tangents.push_back(tangentAt(data.samples, row));
    }
    return data;
}

cv::Vec3d pointTangent(const LineModel& line, size_t index)
{
    return vc::geometry::lineTangent(line.points.size(), index,
        [&](size_t i) { return line.points[i].position; });
}

} // namespace

LineModel lineModelForInspection(const std::vector<cv::Vec3d>& points)
{
    if (points.empty())
        throw std::invalid_argument("Cannot inspect an empty line");
    LineModel line;
    line.points.reserve(points.size());
    for (const auto& point : points) {
        if (!finite(point))
            throw std::invalid_argument("Cannot inspect a non-finite line");
        line.points.push_back({point, {}, true});
    }
    const size_t anchor = points.size() / 2;
    line.displayFrameAnchorIndex = static_cast<int>(anchor);
    const auto tangent = pointTangent(line, anchor);
    line.points[anchor].sampledNormal = {
        projectToTangentPlane(axisFallbackLeastAlignedWith(tangent), tangent),
        true, "display frame only"};
    auto transport = [&](size_t from, size_t to) {
        line.points[to].sampledNormal = {
            transportNormal(line.points[from].sampledNormal.normal,
                            pointTangent(line, from), pointTangent(line, to)),
            true, "display frame only"};
    };
    for (size_t i = anchor + 1; i < points.size(); ++i)
        transport(i - 1, i);
    for (size_t i = anchor; i > 0; --i)
        transport(i, i - 1);
    return line;
}

bool LineStripPositionMap::valid() const
{
    return originalArclengths.size() >= 2 && totalArclength > kEpsilon &&
           stripGridSpacingBaseVoxels > kEpsilon && stripGridColumnCount >= 2 &&
           stripGridArclengths.size() == stripGridColumnCount;
}

double LineStripPositionMap::originalPositionToStripGridColumn(double originalPosition) const
{
    if (!valid() || !std::isfinite(originalPosition)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    originalPosition = std::clamp(originalPosition, 0.0,
                                  static_cast<double>(originalArclengths.size() - 1));
    const size_t first = static_cast<size_t>(std::floor(originalPosition));
    const size_t second = std::min(first + 1, originalArclengths.size() - 1);
    const double t = originalPosition - static_cast<double>(first);
    const double arclength = originalArclengths[first] * (1.0 - t) +
                             originalArclengths[second] * t;
    const auto exact = std::lower_bound(stripGridArclengths.begin(),
                                        stripGridArclengths.end(), arclength);
    if (exact == stripGridArclengths.end()) {
        return static_cast<double>(stripGridColumnCount - 1);
    }
    const size_t upperColumn = static_cast<size_t>(exact - stripGridArclengths.begin());
    if (std::abs(*exact - arclength) <= kEpsilon || upperColumn == 0) {
        return static_cast<double>(upperColumn);
    }
    const size_t lowerColumn = upperColumn - 1;
    const double span = stripGridArclengths[upperColumn] -
                        stripGridArclengths[lowerColumn];
    return static_cast<double>(lowerColumn) +
           (arclength - stripGridArclengths[lowerColumn]) / span;
}

double LineStripPositionMap::stripGridColumnToOriginalPosition(double stripGridColumn) const
{
    if (!valid() || !std::isfinite(stripGridColumn)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    stripGridColumn = std::clamp(stripGridColumn, 0.0,
                                 static_cast<double>(stripGridColumnCount - 1));
    const size_t lowerColumn = static_cast<size_t>(std::floor(stripGridColumn));
    const size_t upperColumn = std::min(lowerColumn + 1, stripGridColumnCount - 1);
    const double gridT = stripGridColumn - static_cast<double>(lowerColumn);
    const double arclength = stripGridArclengths[lowerColumn] * (1.0 - gridT) +
                             stripGridArclengths[upperColumn] * gridT;
    const auto exact = std::lower_bound(originalArclengths.begin(),
                                        originalArclengths.end(), arclength);
    if (exact == originalArclengths.end()) {
        return static_cast<double>(originalArclengths.size() - 1);
    }
    const size_t second = static_cast<size_t>(exact - originalArclengths.begin());
    if (std::abs(*exact - arclength) <= kEpsilon || second == 0) {
        return static_cast<double>(second);
    }
    size_t first = second - 1;
    while (first > 0 && originalArclengths[second] - originalArclengths[first] <= kEpsilon) {
        --first;
    }
    const double span = originalArclengths[second] - originalArclengths[first];
    if (span <= kEpsilon) {
        return static_cast<double>(first);
    }
    return static_cast<double>(first) +
           (arclength - originalArclengths[first]) / span *
               static_cast<double>(second - first);
}

LineModel lineModelFromSampledPoints(
    const std::vector<cv::Vec3d>& points,
    const vc::lasagna::NormalSampler* normalSampler)
{
    if (points.empty()) {
        throw std::runtime_error("Fiber has no line points");
    }
    if (!normalSampler) {
        throw std::runtime_error("No Lasagna normal sampler is available for this fiber");
    }

    std::vector<vc::lasagna::NormalSampleWithDerivative> samples;
    const vc::lasagna::NormalBatchReport batchReport =
        normalSampler->sampleNormalBatch(points, false, samples);
    (void)batchReport;
    if (samples.size() != points.size()) {
        throw std::runtime_error("Normal sampler returned the wrong number of samples");
    }

    vc::lasagna::LineModel model;
    model.points.reserve(points.size());
    int bestAnchor = -1;
    double bestAnchorDistance = std::numeric_limits<double>::infinity();
    const double center = static_cast<double>(points.size() - 1) * 0.5;
    for (size_t i = 0; i < points.size(); ++i) {
        vc::lasagna::LinePoint linePoint;
        linePoint.position = points[i];
        linePoint.sampledNormal = samples[i].sample;
        linePoint.sampledNormal.normal = normalizedOrZero(linePoint.sampledNormal.normal);
        linePoint.sampledNormal.valid =
            linePoint.sampledNormal.valid &&
            validDirection(linePoint.sampledNormal.normal);
        linePoint.valid = linePoint.sampledNormal.valid;
        if (linePoint.valid) {
            const double distance = std::abs(static_cast<double>(i) - center);
            if (distance < bestAnchorDistance) {
                bestAnchorDistance = distance;
                bestAnchor = static_cast<int>(i);
            }
        }
        model.points.push_back(std::move(linePoint));
    }
    if (bestAnchor < 0) {
        throw std::runtime_error("Fiber line points have no valid sampled normals");
    }
    model.displayFrameAnchorIndex = bestAnchor;
    return model;
}


std::vector<cv::Vec3f> orientedLineNormals(
    const LineModel& line, const std::function<cv::Vec3f(const cv::Vec3f&)>& centerReference)
{
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    std::vector<cv::Vec3f> normals;
    normals.reserve(line.points.size());
    // Pass 1: chain signs along the line. Each valid normal is aligned to
    // the previous valid one, so a local sign flip -- whether from the field
    // itself or from any per-point orientation test -- is structurally
    // impossible, and the displayed frame cannot mirror mid-line.
    cv::Vec3f previousNormal{kNan, kNan, kNan};
    for (const auto& point : line.points) {
        const cv::Vec3d sampled = normalizedOrZero(point.sampledNormal.normal);
        if (!point.sampledNormal.valid || !validDirection(sampled)) {
            normals.push_back({kNan, kNan, kNan});
            continue;
        }
        cv::Vec3f normal = toVec3f(sampled);
        if (std::isfinite(previousNormal[0]) &&
            normal.dot(previousNormal) < 0.0f) {
            normal = -normal;
        }
        previousNormal = normal;
        normals.push_back(normal);
    }

    // Pass 2: one global majority vote decides the whole line's sign, so a
    // noisy or imperfect center reference cannot flip individual stretches.
    // The reference only needs to get the hemisphere right on balance; its z
    // component is zeroed because orientation is radial-only (z is the
    // scroll axis).
    // Sign convention: normals point away from the scroll center. The dialog
    // uses them directly as the cut view's up hint, and the viewer's scene y
    // renders downward, so this puts the fiber's center-facing surface at
    // the top of the view.
    double awayScore = 0.0;
    for (size_t index = 0; index < normals.size(); ++index) {
        if (!std::isfinite(normals[index][0])) {
            continue;
        }
        const cv::Vec3f position =
            toVec3f(line.points[index].position);
        cv::Vec3f towardCenter = centerReference ? centerReference(position)
            : cv::Vec3f{kNan, kNan, kNan};
        if (!std::isfinite(towardCenter[0])) {
            continue;
        }
        // Cosine-weighted vote: normalize the reference so each point's
        // influence reflects only how well its normal aligns with the radial
        // direction, not its distance from the center -- a few large-radius
        // points must not outvote the rest of the line.
        towardCenter[2] = 0.0f;
        const float towardNorm = cv::norm(towardCenter);
        if (!(towardNorm > 1.0e-3f)) {
            continue;
        }
        awayScore -= static_cast<double>(
            normals[index].dot(towardCenter) / towardNorm);
    }
    if (awayScore < 0.0) {
        for (cv::Vec3f& normal : normals) {
            if (std::isfinite(normal[0])) {
                normal = -normal;
            }
        }
    }
    return normals;
}

LineViewSurfaces buildLineViewSurfaces(const LineModel& line, const LineViewConfig& config)
{
    if (!std::isfinite(config.targetSpacingBaseVoxels) ||
        config.targetSpacingBaseVoxels <= 0.0) {
        throw std::invalid_argument(
            "LineViewConfig::targetSpacingBaseVoxels must be finite and positive");
    }
    // Corrections are input normals, not a second rotation of finished frames.
    auto displayLine = line;
    if (config.displayPointNormals.size() == line.points.size()) {
        for (size_t i=0; i<line.points.size(); ++i) {
            displayLine.points[i].sampledNormal.normal = cv::Vec3d(config.displayPointNormals[i]);
            displayLine.points[i].sampledNormal.valid = validDirection(
                displayLine.points[i].sampledNormal.normal);
        }
    }
    const auto& orientation = config.displayPointNormals.size() == line.points.size()
        ? config.displayPointNormals : config.orientedPointNormals;
    const auto frameData = buildLineFrameData(displayLine, orientation);
    if (frameData.samples.empty()) {
        throw std::invalid_argument("Cannot build line annotation views for an empty LineModel");
    }

    const LineStripPositionMap positionMap =
        buildPositionMap(frameData.samples,
                         config.targetSpacingBaseVoxels,
                         config.controlPointLinePositions);
    const auto ribbonSamples = resampleLine(frameData.samples, positionMap);
    const auto ribbonNormals = resolvedNormals(ribbonSamples);
    // A normal set by hand holds its strip column.
    std::vector<char> pinnedRows;
    if (!config.pinnedNormalLinePositions.empty() && config.displayPointNormals.size() == line.points.size()) {
        pinnedRows.assign(ribbonSamples.size(), 0);
        for (const double position : config.pinnedNormalLinePositions) {
            if (!std::isfinite(position) || ribbonSamples.empty()) continue;
            const double column = std::clamp(positionMap.originalPositionToStripGridColumn(position), 0.0,
                                             static_cast<double>(ribbonSamples.size() - 1));
            pinnedRows[static_cast<size_t>(std::llround(column))] = 1;
        }
    }
    auto ribbonFrames = buildFrames(ribbonSamples, ribbonNormals, pinnedRows);
    // Original line-point frames own the persistent orientation decision (including
    // the caller's whole-line hint vote). Pin the derived ribbon to that same
    // global sign without changing the original cut-plane frames.
    double frameAgreement = 0.0;
    for (size_t i = 0; i < frameData.frames.size(); ++i) {
        const double column = positionMap.originalPositionToStripGridColumn(
            static_cast<double>(i));
        const size_t ribbonIndex = std::min(
            static_cast<size_t>(std::llround(column)), ribbonFrames.size() - 1);
        frameAgreement += frameData.frames[i].meshNormal.dot(
            ribbonFrames[ribbonIndex].meshNormal);
    }
    if (frameAgreement < 0.0) {
        for (auto& frame : ribbonFrames) {
            frame.meshNormal *= -1.0;
            frame.side *= -1.0;
        }
    }

    const auto fixedCrossOffsets = crossOffsets();

    LineViewSurfaces surfaces;
    surfaces.lineSurface = buildRibbon(ribbonSamples,
                                       fixedCrossOffsets,
                                       ribbonFrames,
                                       positionMap.stripGridSpacingBaseVoxels,
                                       kLineViewCrossRowSpacingBaseVoxels,
                                       true);
    surfaces.lineSideSlice = buildRibbon(ribbonSamples,
                                         fixedCrossOffsets,
                                         ribbonFrames,
                                         positionMap.stripGridSpacingBaseVoxels,
                                         kLineViewCrossRowSpacingBaseVoxels,
                                         false);
    surfaces.stripPositionMap = positionMap;

    if (config.buildLineZSlices) {
        surfaces.lineZSlices.reserve(line.points.size());
    }
    // The cut plane's up at a line point is the strip's own normal there: the
    // normal of the ribbon that is drawn, read at the point's strip column.
    // Nothing else orients a cut view, so the strip and its cuts cannot
    // disagree.
    const auto stripNormalAt = [&](size_t i) {
        const double column = std::clamp(positionMap.originalPositionToStripGridColumn(static_cast<double>(i)),
                                         0.0, static_cast<double>(ribbonFrames.size() - 1));
        const size_t low = std::min(static_cast<size_t>(column), ribbonFrames.size() - 1);
        const size_t high = std::min(low + 1, ribbonFrames.size() - 1);
        const double t = column - static_cast<double>(low);
        const cv::Vec3d blended = ribbonFrames[low].meshNormal * (1.0 - t) + ribbonFrames[high].meshNormal * t;
        const cv::Vec3d inPlane = projectToTangentPlane(blended, pointTangent(line, i));
        const double length = cv::norm(inPlane);
        // A tangent that happens to lie along the blended normal leaves nothing
        // to project: the nearer ribbon normal is the strip's normal there.
        return length > 1e-9 ? cv::Vec3d(inPlane / length) : ribbonFrames[t < 0.5 ? low : high].meshNormal;
    };
    surfaces.lineUpVectors.reserve(line.points.size());
    for (size_t i = 0; i < line.points.size(); ++i) {
        const cv::Vec3f up = toVec3f(stripNormalAt(i));
        if (config.buildLineZSlices) {
            const cv::Vec3f origin = toVec3f(line.points[i].position);
            const cv::Vec3f tangent = toVec3f(pointTangent(line, i));
            auto plane = std::make_shared<PlaneSurface>();
            plane->setFromNormalAndUp(origin, tangent, up);
            surfaces.lineZSlices.push_back(std::move(plane));
        }
        surfaces.lineUpVectors.push_back(up);
    }
    return surfaces;
}

LineViewFrameDiagnostics diagnoseLineViewFrames(const LineModel& line, const LineViewConfig& config)
{
    const auto frameData = buildLineFrameData(line, config.orientedPointNormals);
    LineViewFrameDiagnostics diagnostics;
    diagnostics.frameCount = frameData.frames.size();
    if (frameData.frames.size() < 2) {
        return diagnostics;
    }

    for (size_t i = 1; i < frameData.frames.size(); ++i) {
        const auto& prevFrame = frameData.frames[i - 1];
        const auto& frame = frameData.frames[i];
        const cv::Vec3d tangent = frameData.tangents[i];
        const cv::Vec3d transportedNormal = transportNormal(prevFrame.meshNormal,
                                                            frameData.tangents[i - 1],
                                                            tangent);
        const cv::Vec3d transportedSide = transportNormal(prevFrame.side,
                                                          frameData.tangents[i - 1],
                                                          tangent);
        const cv::Vec3d prevSampledNormal = projectToTangentPlane(frameData.normals[i - 1],
                                                                  frameData.tangents[i - 1]);
        const cv::Vec3d transportedSampledNormal = transportNormal(prevSampledNormal,
                                                                   frameData.tangents[i - 1],
                                                                   tangent);
        const cv::Vec3d sampledNormal = projectToTangentPlane(frameData.normals[i], tangent);
        const cv::Vec3d transportedDisplayUp = transportNormal(frameData.transportedUpVectors[i - 1],
                                                               frameData.tangents[i - 1],
                                                               tangent);
        const cv::Vec3d displayUp = projectToTangentPlane(frameData.transportedUpVectors[i], tangent);

        const double normalDot = validDirection(transportedNormal)
            ? frame.meshNormal.dot(transportedNormal)
            : 1.0;
        const double sideDot = validDirection(transportedSide)
            ? frame.side.dot(transportedSide)
            : 1.0;
        const double sampledAxisDot = validDirection(transportedSampledNormal) && validDirection(sampledNormal)
            ? std::abs(sampledNormal.dot(transportedSampledNormal))
            : 1.0;
        const double meshToSampledAxisDot = validDirection(sampledNormal)
            ? std::abs(frame.meshNormal.dot(sampledNormal))
            : 1.0;
        const double displayUpDot = validDirection(transportedDisplayUp) && validDirection(displayUp)
            ? displayUp.dot(transportedDisplayUp)
            : 1.0;

        double rollDelta = 0.0;
        if (validDirection(transportedNormal)) {
            const cv::Vec3d binormal = normalizedOrZero(tangent.cross(transportedNormal));
            if (validDirection(binormal)) {
                rollDelta = std::atan2(frame.meshNormal.dot(binormal),
                                       frame.meshNormal.dot(transportedNormal));
            }
        }
        double displayUpRollDelta = 0.0;
        if (validDirection(transportedDisplayUp) && validDirection(displayUp)) {
            const cv::Vec3d binormal = normalizedOrZero(tangent.cross(transportedDisplayUp));
            if (validDirection(binormal)) {
                displayUpRollDelta = std::atan2(displayUp.dot(binormal),
                                                displayUp.dot(transportedDisplayUp));
            }
        }

        diagnostics.maxAbsRollDeltaRadians = std::max(diagnostics.maxAbsRollDeltaRadians,
                                                      std::abs(rollDelta));
        diagnostics.minNormalContinuityDot = std::min(diagnostics.minNormalContinuityDot,
                                                      normalDot);
        diagnostics.minSideContinuityDot = std::min(diagnostics.minSideContinuityDot,
                                                    sideDot);
        diagnostics.minSampledAxisContinuityDot = std::min(diagnostics.minSampledAxisContinuityDot,
                                                           sampledAxisDot);
        diagnostics.minMeshToSampledAxisDot = std::min(diagnostics.minMeshToSampledAxisDot,
                                                       meshToSampledAxisDot);
        diagnostics.maxAbsDisplayUpRollDeltaRadians =
            std::max(diagnostics.maxAbsDisplayUpRollDeltaRadians,
                     std::abs(displayUpRollDelta));
        diagnostics.minDisplayUpContinuityDot = std::min(diagnostics.minDisplayUpContinuityDot,
                                                         displayUpDot);

        std::string reason;
        if (normalDot < 0.0 || sideDot < 0.0) {
            reason = "generated_frame_flip";
        } else if (std::abs(rollDelta) > 1.57079632679489661923) {
            reason = "large_generated_roll_jump";
        } else if (displayUpDot < kDisplayUpContinuityIssueDot) {
            reason = "display_frame_flip";
        } else if (std::abs(displayUpRollDelta) > kMaxDisplayUpRollDelta) {
            reason = "large_display_frame_roll_jump";
        } else if (sampledAxisDot < kSampledAxisContinuityIssueDot) {
            reason = "sampled_normal_axis_jump";
        } else if (meshToSampledAxisDot < kMeshToSampledAxisIssueDot) {
            reason = "mesh_normal_drift_from_sampled_axis";
        }

        if (!reason.empty()) {
            LineViewFrameIssue issue;
            issue.index = i;
            issue.rollDeltaRadians = rollDelta;
            issue.normalContinuityDot = normalDot;
            issue.sideContinuityDot = sideDot;
            issue.sampledAxisContinuityDot = sampledAxisDot;
            issue.meshToSampledAxisDot = meshToSampledAxisDot;
            issue.displayUpRollDeltaRadians = displayUpRollDelta;
            issue.displayUpContinuityDot = displayUpDot;
            issue.reason = std::move(reason);
            diagnostics.issues.push_back(std::move(issue));
        }
    }
    return diagnostics;
}

JoinedLineViews joinLineViewParts(const std::vector<LineViewPart>& parts, double gapBaseVoxels)
{
    if (parts.empty()) throw std::invalid_argument("joinLineViewParts: no parts");
    if (!(gapBaseVoxels > 0.0)) throw std::invalid_argument("joinLineViewParts: the gap needs a length");
    const cv::Vec3f blank{-1.f, -1.f, -1.f};
    JoinedLineViews joined;
    auto& map = joined.views.stripPositionMap;
    // Per ribbon (surface, side slice): the columns of every part and gap.
    std::array<std::vector<cv::Mat_<cv::Vec3f>>, 2> columns;
    std::array<cv::Vec2f, 2> scale;
    std::array<int, 2> rows{0, 0};
    double offset = 0.0;
    for (size_t k = 0; k < parts.size(); ++k) {
        const auto& part = parts[k];
        if (!part.views || !part.views->lineSurface || !part.views->lineSideSlice ||
            !part.views->stripPositionMap.valid())
            throw std::invalid_argument("joinLineViewParts: a part has no views");
        const auto& source = part.views->stripPositionMap;
        if (part.lastPoint <= part.firstPoint || part.lastPoint >= source.originalArclengths.size() ||
            part.views->lineUpVectors.size() != source.originalArclengths.size())
            throw std::invalid_argument("joinLineViewParts: a part's points are not on its line");
        const std::array<QuadSurface*, 2> ribbons{part.views->lineSurface.get(), part.views->lineSideSlice.get()};
        const double start = source.originalArclengths[part.firstPoint];
        const double end = source.originalArclengths[part.lastPoint];
        if (!(end - start > kEpsilon)) throw std::invalid_argument("joinLineViewParts: a part has no length");
        if (k > 0) {
            // The gap: blank columns at the strips' spacing, strictly inside it.
            const int count = std::max(1, static_cast<int>(std::lround(gapBaseVoxels / map.stripGridSpacingBaseVoxels)) - 1);
            for (int column = 1; column <= count; ++column) {
                map.stripGridArclengths.push_back(offset - gapBaseVoxels + gapBaseVoxels * column / (count + 1));
                for (size_t ribbon = 0; ribbon < 2; ++ribbon)
                    columns[ribbon].emplace_back(rows[ribbon], 1, blank);
            }
        } else {
            map.stripGridSpacingBaseVoxels = source.stripGridSpacingBaseVoxels;
        }
        if (std::abs(source.stripGridSpacingBaseVoxels - map.stripGridSpacingBaseVoxels) > kEpsilon)
            throw std::invalid_argument("joinLineViewParts: the parts' strips differ in spacing");
        for (size_t ribbon = 0; ribbon < 2; ++ribbon) {
            const auto* points = ribbons[ribbon]->rawPointsPtr();
            if (!points || points->cols != static_cast<int>(source.stripGridColumnCount))
                throw std::invalid_argument("joinLineViewParts: a part's strip does not match its position map");
            if (k == 0) {
                rows[ribbon] = points->rows;
                scale[ribbon] = ribbons[ribbon]->scale();
            } else if (points->rows != rows[ribbon] || cv::norm(ribbons[ribbon]->scale() - scale[ribbon]) > 1.0e-6) {
                throw std::invalid_argument("joinLineViewParts: the parts' strips differ in rows or scale");
            }
        }
        // The part's own columns: the ones on its stretch.
        for (size_t column = 0; column < source.stripGridColumnCount; ++column) {
            const double arclength = source.stripGridArclengths[column];
            if (arclength < start - kEpsilon || arclength > end + kEpsilon) continue;
            map.stripGridArclengths.push_back(offset + arclength - start);
            for (size_t ribbon = 0; ribbon < 2; ++ribbon)
                columns[ribbon].push_back(ribbons[ribbon]->rawPointsPtr()->col(static_cast<int>(column)).clone());
        }
        joined.partOffsets.push_back(map.originalArclengths.size());
        for (size_t point = part.firstPoint; point <= part.lastPoint; ++point) {
            map.originalArclengths.push_back(offset + source.originalArclengths[point] - start);
            joined.views.lineUpVectors.push_back(part.views->lineUpVectors[point]);
        }
        offset += end - start + gapBaseVoxels;
    }
    map.totalArclength = map.originalArclengths.back();
    map.stripGridColumnCount = map.stripGridArclengths.size();
    if (!map.valid()) throw std::invalid_argument("joinLineViewParts: the parts have no strip columns");
    const auto ribbonOf = [&](size_t ribbon) {
        cv::Mat_<cv::Vec3f> points(rows[ribbon], static_cast<int>(columns[ribbon].size()));
        for (int column = 0; column < points.cols; ++column)
            columns[ribbon][static_cast<size_t>(column)].copyTo(points.col(column));
        auto surface = std::make_shared<QuadSurface>(points, scale[ribbon]);
        surface->setInterpolation(vcr::grid::Interpolation::Linear);
        return surface;
    };
    joined.views.lineSurface = ribbonOf(0);
    joined.views.lineSideSlice = ribbonOf(1);
    return joined;
}

} // namespace vc::lasagna
