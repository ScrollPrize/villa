#include "vc_object_store/geometry/Geometry.hpp"
#include "vc_object_store/geometry/ArrayBytes.hpp"
#include "geometry/ArrayLayout.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <limits>
#include <set>

namespace vc::geometry {
namespace {
template<class T> void finite(const std::vector<std::array<T, 3>>& points)
{
    for (const auto& p : points)
        for (auto v : p)
            if (!std::isfinite(v)) throw std::invalid_argument("geometry requires finite coordinates");
}
template<class T> double length(std::span<const std::array<T, 3>> points)
{
    double result = 0;
    for (size_t i = 1; i < points.size(); ++i) {
        double squared = 0;
        for (int axis = 0; axis < 3; ++axis) {
            const double delta = double(points[i][axis]) - double(points[i-1][axis]);
            squared += delta * delta;
        }
        result += std::sqrt(squared);
    }
    if (!std::isfinite(result)) throw std::invalid_argument("non-finite polyline length");
    return result;
}
const objects::GeometryArray& require(const objects::GeometryData& data,
    const char* name, const char* dtype, size_t rank)
{
    const auto it = std::find_if(data.arrays.begin(), data.arrays.end(),
        [&](const auto& a) { return a.name == name; });
    if (it == data.arrays.end() || it->dtype != dtype || it->shape.size() != rank)
        throw std::invalid_argument(std::string("invalid geometry array: ") + name);
    objects::detail::requireArrayLayout({it->name, it->dtype, it->shape, int64_t(it->bytes.size())}, dtype, rank);
    return *it;
}
}

double polylineLength(std::span<const Point> points) { return length(points); }
double polylineLength(std::span<const TrackPoint> points) { return length(points); }
std::vector<uint8_t> validityFromMask(std::span<const double> mask, int64_t maskRows, int64_t maskColumns,
                                      int64_t rows, int64_t columns)
{
    if (rows <= 0 || columns <= 0 || maskRows < rows || maskColumns < columns || maskRows % rows ||
        maskColumns % columns || mask.size() != size_t(maskRows) * size_t(maskColumns))
        throw std::invalid_argument("a mask must be a whole multiple of the points grid");
    const int64_t sy = maskRows / rows, sx = maskColumns / columns;
    std::vector<uint8_t> valid(size_t(rows) * size_t(columns), 255);
    for (int64_t r = 0; r < maskRows; ++r)
        for (int64_t c = 0; c < maskColumns; ++c)
            if (!(mask[size_t(r * maskColumns + c)] >= 255)) valid[size_t((r / sy) * columns + c / sx)] = 0;
    return valid;
}
void PointCollection::validate() const
{
    if (ids.size() != points.size()) throw std::invalid_argument("point IDs and coordinates differ in length");
    std::set<PointId> seen;
    for (auto id : ids)
        if (id < 0 || !seen.insert(id).second) throw std::invalid_argument("point IDs must be nonnegative and unique");
    finite(points);
}
std::optional<size_t> PointCollection::indexOf(PointId id) const
{
    std::optional<size_t> result;
    for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == id) {
        if (result) throw std::invalid_argument("ambiguous point ID");
        result = i;
    }
    return result;
}
std::optional<Point> PointCollection::point(PointId id) const
{
    const auto i = indexOf(id);
    return i ? std::optional<Point>(points.at(*i)) : std::nullopt;
}
void Fiber::validate() const {
    finite(controlPoints); finite(linePoints);
    if (!controlPointIds.empty()) PointCollection{controlPointIds,controlPoints}.validate();
}
double Fiber::length() const
{
    validate();
    return linePoints.empty() ? polylineLength(controlPoints) : polylineLength(annotatedLine());
}
AnnotatedLineRange annotatedLineRange(std::span<const Point> controlPoints, std::span<const Point> linePoints)
{
    if (linePoints.empty()) return {0, 0};
    const auto distance = [](const Point& a, const Point& b) {
        const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
        return dx * dx + dy * dy + dz * dz;
    };
    // Each finite control's nearest line vertex (an exact control vertex, the
    // writer's convention, is at distance zero); ties take the outermost one.
    size_t first = linePoints.size(), last = 0, finite = 0;
    for (const auto& control : controlPoints) {
        if (!std::isfinite(control[0]) || !std::isfinite(control[1]) || !std::isfinite(control[2])) continue;
        ++finite;
        double best = std::numeric_limits<double>::infinity();
        size_t low = 0, high = 0;
        for (size_t i = 0; i < linePoints.size(); ++i) {
            const double d = distance(linePoints[i], control);
            if (d < best) { best = d; low = high = i; }
            else if (d == best) high = i;
        }
        first = std::min(first, low);
        last = std::max(last, high);
    }
    if (finite < 2) return {0, linePoints.size()};
    return {first, last + 1};
}
std::span<const Point> annotatedLine(std::span<const Point> controlPoints, std::span<const Point> linePoints)
{
    const auto range = annotatedLineRange(controlPoints, linePoints);
    return linePoints.subspan(range.begin, range.size());
}
void Track::validate() const {}
void Umbilicus::validate() const
{
    if (points.empty()) throw std::invalid_argument("umbilicus requires at least one point");
    finite(points);
}
double Track::length() const { return polylineLength(points); }
void validateSurfacePoints(std::span<const SurfacePoint> points, std::span<const uint8_t> presence)
{
    if (!presence.empty() && presence.size() != points.size())
        throw std::invalid_argument("surface coordinate presence must have one byte per vertex");
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& p = points[i];
        if (!presence.empty() && presence[i]) {
            for (const auto v : p)
                if (!std::isfinite(v)) throw std::invalid_argument("surface vertices must be finite");
        } else if (p != SurfacePoint{-1, -1, -1} && (!presence.empty() || !validSurfacePoint(p))) {
            throw std::invalid_argument("missing surface vertices must use (-1,-1,-1)");
        }
    }
}
void Surface::validate() const
{
    if (!coordinatePresence.empty())
        throw std::invalid_argument("convert display-frame drafts to canonical geometry before storing them");
    validateDraft();
}
void Surface::validateDraft() const
{
    if (rows < 0 || columns < 0 || (columns && rows > INT64_MAX / columns) ||
        uint64_t(rows) * uint64_t(columns) != points.size())
        throw std::invalid_argument("surface dimensions do not match vertices");
    for (auto v : scale)
        if (!(v > 0) || !std::isfinite(v)) throw std::invalid_argument("surface scale must be positive and finite");
    validateSurfacePoints(points, coordinatePresence);
    if (!validity.empty() && validity.size() != points.size())
        throw std::invalid_argument("surface validity must have one byte per vertex");
    std::set<std::string> names;
    for (const auto& channel : channels) {
        if (channel.name == "points" || channel.name == objects::detail::surfaceValidChannel || !names.insert(channel.name).second)
            throw std::invalid_argument("invalid/duplicate surface channel name: " + channel.name);
        objects::detail::validateSurfaceChannel(channel, {rows, columns});
    }
}
const SurfacePoint& Surface::vertex(int64_t row, int64_t column) const
{
    if (row < 0 || column < 0 || row >= rows || column >= columns ||
        (columns && row > (INT64_MAX - column) / columns))
        throw std::out_of_range("surface vertex out of bounds");
    return points.at(static_cast<size_t>(row * columns + column));
}
bool Surface::valid(int64_t row, int64_t column) const
{
    const auto& point = vertex(row, column);
    const auto i = size_t(row * columns + column);
    const bool present = coordinatePresence.empty() ? validSurfacePoint(point) : coordinatePresence.at(i) != 0;
    return present && (validity.empty() || validity.at(i));
}

objects::GeometryData encode(const Geometry& geometry)
{
    using namespace objects::detail;
    return std::visit([](const auto& g) {
        using T = std::decay_t<decltype(g)>;
        g.validate();
        objects::GeometryData data;
        if constexpr (std::is_same_v<T, PointCollection>) {
            data.kind = "point_collection";
            data.arrays = {xyzArray<double>("points", "<f8", {int64_t(g.points.size()), 3}, g.points),
                scalarArray<int64_t>("point_ids", "<i8", {int64_t(g.ids.size())}, g.ids)};
        } else if constexpr (std::is_same_v<T, Fiber>) {
            data.kind = "fiber";
            data.arrays = {xyzArray<double>("control_points", "<f8", {int64_t(g.controlPoints.size()), 3}, g.controlPoints),
                xyzArray<double>("line_points", "<f8", {int64_t(g.linePoints.size()), 3}, g.linePoints)};
            auto ids = g.controlPointIds;
            if (ids.empty()) {
                ids.resize(g.controlPoints.size());
                for (size_t i = 0; i < ids.size(); ++i) ids[i] = int64_t(i);
            }
            data.arrays.push_back(scalarArray<int64_t>("control_point_ids", "<i8", {int64_t(ids.size())}, ids));
        } else if constexpr (std::is_same_v<T, Track>) {
            data.kind = "track";
            data.arrays = {xyzArray<int32_t>("points", "<i4", {int64_t(g.points.size()), 3}, g.points)};
        } else if constexpr (std::is_same_v<T, Umbilicus>) {
            data.kind = "umbilicus";
            data.arrays = {xyzArray<double>("points", "<f8", {int64_t(g.points.size()), 3}, g.points)};
        } else {
            data.kind = "surface";
            data.attributes = nlohmann::json{{"scale", g.scale}}.dump();
            data.arrays = {xyzArray<float>("points", "<f4", {g.rows, g.columns, 3}, g.points)};
            if (!g.validity.empty())
                data.arrays.push_back({surfaceValidChannel, "|u1", {g.rows, g.columns}, g.validity});
            data.arrays.insert(data.arrays.end(), g.channels.begin(), g.channels.end());
        }
        return data;
    }, geometry);
}

Geometry decode(const objects::GeometryData& data)
{
    using namespace objects::detail;
    if (data.formatVersion != 1 || data.coordinateSystem != "source_xyz")
        throw std::invalid_argument("unsupported geometry version or coordinate system");
    // Do not silently discard auxiliary geometry when converting to owned types.
    std::set<std::string> names;
    for (const auto& a : data.arrays)
        if (!names.insert(a.name).second) throw std::invalid_argument("duplicate geometry array");
    auto expected = data.kind == "fiber" ? std::set<std::string>{"control_points", "line_points", "control_point_ids"} :
        data.kind == "point_collection" ? std::set<std::string>{"points", "point_ids"} : std::set<std::string>{"points"};
    // Surfaces carry their channels; other kinds have exactly their native arrays.
    if (data.kind == "surface" ? !names.contains("points") : names != expected)
        throw std::invalid_argument("typed geometry requires exactly its native arrays");
    const auto attributes = nlohmann::json::parse(data.attributes);
    if (!attributes.is_object() || attributes.size() != (data.kind == "surface" ? 1 : 0))
        throw std::invalid_argument("typed geometry cannot discard extra geometry attributes");
    Geometry result;
    if (data.kind == "point_collection") {
        PointCollection g;
        g.points = xyzValues<double>(require(data, "points", "<f8", 2).bytes);
        const auto& ids = require(data, "point_ids", "<i8", 1);
        g.ids.resize(ids.bytes.size() / 8);
        copyScalars<int64_t>(ids.bytes, g.ids);
        result = std::move(g);
    } else if (data.kind == "fiber") {
        result = Fiber{xyzValues<double>(require(data, "control_points", "<f8", 2).bytes),
            xyzValues<double>(require(data, "line_points", "<f8", 2).bytes)};
        auto& fiber = std::get<Fiber>(result);
        const auto& ids = require(data, "control_point_ids", "<i8", 1);
        fiber.controlPointIds.resize(ids.bytes.size() / 8);
        copyScalars<int64_t>(ids.bytes, fiber.controlPointIds);
        PointCollection{fiber.controlPointIds, fiber.controlPoints}.validate();
    } else if (data.kind == "track") {
        result = Track{xyzValues<int32_t>(require(data, "points", "<i4", 2).bytes)};
    } else if (data.kind == "umbilicus") {
        result = Umbilicus{xyzValues<double>(require(data, "points", "<f8", 2).bytes)};
    } else if (data.kind == "surface") {
        const auto& a = require(data, "points", "<f4", 3);
        Surface g{a.shape[0], a.shape[1], attributes.at("scale").get<std::array<double, 2>>(), xyzValues<float>(a.bytes)};
        for (const auto& channel : data.arrays) {
            if (channel.name == "points") continue;
            if (channel.name != surfaceValidChannel) g.channels.push_back(channel);
            else {
                validateSurfaceChannel(channel, {g.rows, g.columns});
                g.validity = channel.bytes;
            }
        }
        result = std::move(g);
    } else throw std::invalid_argument("unsupported geometry kind");
    std::visit([](const auto& g) { g.validate(); }, result);
    return result;
}
} // namespace vc::geometry
