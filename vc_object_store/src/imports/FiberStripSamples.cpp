#include "vc_object_store/objects/FiberStripSamples.hpp"
#include "vc_object_store/objects/ObjectCollection.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace vc::objects {
namespace {
constexpr int16_t kNone = -32768;
constexpr int64_t kCellBits = 21, kCellOffset = int64_t(1) << (kCellBits - 1), kCellMask = (int64_t(1) << kCellBits) - 1;

template <class T>
std::vector<uint8_t> bytes(const std::vector<T>& values)
{
    std::vector<uint8_t> out(values.size() * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), values.data(), out.size());
    return out;
}
template <class T>
std::vector<T> values(const ExtensionValue& cell, size_t count, const char* name)
{
    const auto& raw = std::get<std::vector<uint8_t>>(cell);
    if (raw.size() != count * sizeof(T)) throw std::invalid_argument(std::string("strip samples: bad ") + name + " size");
    std::vector<T> out(count);
    if (count) std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}
double sign(double v) { return v < 0. ? -1. : 1.; }
int16_t quantize(double v) { return int16_t(std::lround(std::clamp(v, -1., 1.) * 32767.)); }
StripFiberUuid uuidOf(const ExtensionValue& value)
{
    const auto& raw = std::get<std::vector<uint8_t>>(value);
    if (raw.size() != 16) throw std::invalid_argument("strip samples: invalid fiber UUID");
    StripFiberUuid out;
    std::copy(raw.begin(), raw.end(), out.begin());
    return out;
}
ExtensionValue uuidValue(const StripFiberUuid& uuid) { return std::vector<uint8_t>(uuid.begin(), uuid.end()); }
std::array<int64_t, 3> cellOf(const std::array<double, 3>& p, double size)
{
    std::array<int64_t, 3> c{};
    for (int k = 0; k < 3; ++k) {
        c[k] = int64_t(std::floor(p[k] / size));
        if (c[k] < -kCellOffset || c[k] >= kCellOffset) throw std::invalid_argument("strip samples: point outside the cell range");
    }
    return c;
}
int64_t pack(const std::array<int64_t, 3>& c)
{
    return ((c[0] + kCellOffset) << (2 * kCellBits)) | ((c[1] + kCellOffset) << kCellBits) | (c[2] + kCellOffset);
}
void requireTable(const ObjectCollection& store, const CollectionTxn& txn, FiberGraphTable kind)
{
    const auto expected = fiberGraphSolveTable(kind);
    for (const auto& table : store.extensionTables(txn))
        if (table.name == expected.name) {
            if (table.extension != expected.extension || table.formatVersion != expected.formatVersion ||
                table.columns != expected.columns || table.primaryKey != expected.primaryKey || table.versioned)
                throw std::invalid_argument("strip samples: unsupported " + expected.name + " layout");
            return;
        }
    throw std::invalid_argument("strip samples: no " + expected.name + " table");
}
}  // namespace

std::array<int16_t, 2> encodeStripDirection(const std::array<double, 3>& v)
{
    const double l1 = std::abs(v[0]) + std::abs(v[1]) + std::abs(v[2]);
    if (!(l1 > 0.) || !std::isfinite(l1)) return {kNone, kNone};
    double x = v[0] / l1, y = v[1] / l1;
    if (v[2] < 0.) {
        const double ox = x, oy = y;
        x = (1. - std::abs(oy)) * sign(ox);
        y = (1. - std::abs(ox)) * sign(oy);
    }
    return {quantize(x), quantize(y)};
}

std::array<double, 3> decodeStripDirection(std::array<int16_t, 2> e)
{
    if (e[0] == kNone && e[1] == kNone) return {0., 0., 0.};
    double x = e[0] / 32767., y = e[1] / 32767.;
    const double z = 1. - std::abs(x) - std::abs(y);
    if (z < 0.) {
        const double ox = x, oy = y;
        x = (1. - std::abs(oy)) * sign(ox);
        y = (1. - std::abs(ox)) * sign(oy);
    }
    const double n = std::sqrt(x * x + y * y + z * z);
    return {x / n, y / n, z / n};
}

int64_t stripCellKey(const std::array<double, 3>& point, double cellSize)
{
    if (!(cellSize > 0.)) throw std::invalid_argument("strip samples: cell size must be positive");
    return pack(cellOf(point, cellSize));
}

std::array<int64_t, 3> stripCellIndices(int64_t key)
{
    return {((key >> (2 * kCellBits)) & kCellMask) - kCellOffset, ((key >> kCellBits) & kCellMask) - kCellOffset,
            (key & kCellMask) - kCellOffset};
}

ExtensionRow stripSampleRow(const std::string& runUuid, const StripFiberSamples& fiber)
{
    const auto n = fiber.samples.size();
    if (!(fiber.spacing > 0.)) throw std::invalid_argument("strip samples: spacing must be positive");
    if (!fiber.weights.empty() && fiber.weights.size() != n) throw std::invalid_argument("strip samples: one weight per sample");
    std::vector<float> arcs(n), points(3 * n);
    std::vector<int16_t> normals(2 * n), predictions(2 * n);
    for (size_t i = 0; i < n; ++i) {
        const auto& s = fiber.samples[i];
        if (i && !(s.arc > fiber.samples[i - 1].arc)) throw std::invalid_argument("strip samples: arcs must ascend");
        arcs[i] = float(s.arc);
        for (int k = 0; k < 3; ++k) points[3 * i + k] = float(s.point[k]);
        const auto normal = encodeStripDirection(s.normal);
        if (normal[0] == kNone) throw std::invalid_argument("strip samples: a stored sample needs a normal");
        const auto prediction = encodeStripDirection(s.prediction);
        normals[2 * i] = normal[0], normals[2 * i + 1] = normal[1];
        predictions[2 * i] = prediction[0], predictions[2 * i + 1] = prediction[1];
    }
    return {uuidValue(fiber.fiber), extensionUuid(runUuid), fiber.spacing, int64_t(n), bytes(arcs), bytes(points),
            bytes(normals), bytes(predictions),
            fiber.weights.empty() ? ExtensionValue{} : ExtensionValue{bytes(fiber.weights)}};
}

StripFiberSamples decodeStripSampleRow(const ExtensionRow& row)
{
    if (row.size() != 9) throw std::invalid_argument("strip samples: row has the wrong column count");
    StripFiberSamples fiber;
    fiber.fiber = uuidOf(row[0]);
    fiber.spacing = std::get<double>(row[2]);
    const auto n = size_t(std::get<int64_t>(row[3]));
    const auto arcs = values<float>(row[4], n, "arcs");
    const auto points = values<float>(row[5], 3 * n, "points");
    const auto normals = values<int16_t>(row[6], 2 * n, "normals");
    const auto predictions = values<int16_t>(row[7], 2 * n, "predictions");
    if (!std::holds_alternative<std::monostate>(row[8])) fiber.weights = values<float>(row[8], n, "weights");
    fiber.samples.resize(n);
    for (size_t i = 0; i < n; ++i) {
        auto& s = fiber.samples[i];
        s.arc = arcs[i];
        s.point = {points[3 * i], points[3 * i + 1], points[3 * i + 2]};
        s.normal = decodeStripDirection({normals[2 * i], normals[2 * i + 1]});
        s.prediction = decodeStripDirection({predictions[2 * i], predictions[2 * i + 1]});
    }
    return fiber;
}

StripIndexRows stripIndexRows(const std::string& runUuid, double cellSize, std::span<const StripFiberSamples> fibers)
{
    if (!(cellSize > 0.)) throw std::invalid_argument("strip samples: cell size must be positive");
    std::vector<size_t> order(fibers.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fibers[a].fiber < fibers[b].fiber; });
    StripIndexRows rows;
    const auto run = extensionUuid(runUuid);
    std::map<int64_t, std::vector<uint32_t>> cells;
    for (uint32_t ordinal = 0; ordinal < order.size(); ++ordinal) {
        const auto& fiber = fibers[order[ordinal]];
        if (ordinal && fiber.fiber == fibers[order[ordinal - 1]].fiber) throw std::invalid_argument("strip samples: fiber listed twice");
        rows.fibers.push_back({run, int64_t(ordinal), uuidValue(fiber.fiber)});
        for (size_t i = 0; i < fiber.samples.size();) {
            const auto key = stripCellKey(fiber.samples[i].point, cellSize);
            size_t j = i + 1;
            while (j < fiber.samples.size() && stripCellKey(fiber.samples[j].point, cellSize) == key) ++j;
            auto& entries = cells[key];
            entries.insert(entries.end(), {ordinal, uint32_t(i), uint32_t(j - i)});
            i = j;
        }
    }
    for (auto& [key, entries] : cells) rows.cells.push_back({run, key, cellSize, bytes(entries)});
    return rows;
}

StripSampleReader::StripSampleReader(const ObjectCollection& store, const CollectionTxn& txn, const std::string& runUuid)
    : store_(store), txn_(txn), run_(extensionUuid(extensionUuid(runUuid)))
{
    for (auto kind : {FiberGraphTable::Strips, FiberGraphTable::StripFibers, FiberGraphTable::StripCells}) requireTable(store, txn, kind);
    const std::vector<ExtensionValue> prefix{extensionUuid(run_)};
    store.scanExtensionRows(txn, fiberGraphSolveTable(FiberGraphTable::StripFibers).name, [&](const ExtensionRow& row) {
        if (std::get<int64_t>(row[1]) != int64_t(fibers_.size())) throw std::invalid_argument("strip samples: fiber ordinals not dense");
        fibers_.push_back(uuidOf(row[2]));
        return true;
    }, prefix);
    store.scanExtensionRows(txn, fiberGraphSolveTable(FiberGraphTable::StripCells).name, [&](const ExtensionRow& row) {
        const double size = std::get<double>(row[2]);
        if (cellSize_ == 0.) cellSize_ = size;
        else if (size != cellSize_) throw std::invalid_argument("strip samples: cells of one run differ in size");
        const auto& raw = std::get<std::vector<uint8_t>>(row[3]);
        if (raw.size() % 12) throw std::invalid_argument("strip samples: bad cell entries");
        std::vector<uint32_t> entries(raw.size() / 4);
        std::memcpy(entries.data(), raw.data(), raw.size());
        auto& ordinals = cells_[std::get<int64_t>(row[1])];
        for (size_t e = 0; e < entries.size(); e += 3) {
            if (entries[e] >= fibers_.size()) throw std::invalid_argument("strip samples: cell names an unknown fiber");
            if (ordinals.empty() || ordinals.back() != entries[e]) ordinals.push_back(entries[e]);
        }
        std::sort(ordinals.begin(), ordinals.end());
        ordinals.erase(std::unique(ordinals.begin(), ordinals.end()), ordinals.end());
        return true;
    }, prefix);
    if (fibers_.empty()) throw std::invalid_argument("strip samples: run " + run_ + " has no strip samples");
}

std::optional<uint32_t> StripSampleReader::ordinal(const StripFiberUuid& fiber) const
{
    const auto found = std::lower_bound(fibers_.begin(), fibers_.end(), fiber);
    if (found == fibers_.end() || *found != fiber) return std::nullopt;
    return uint32_t(found - fibers_.begin());
}

void StripSampleReader::preload()
{
    if (!rows_.empty()) return;
    std::vector<ExtensionRow> rows(fibers_.size());
    store_.scanExtensionRows(txn_, fiberGraphSolveTable(FiberGraphTable::Strips).name, [&](const ExtensionRow& row) {
        const auto o = ordinal(uuidOf(row[0]));
        if (!o) throw std::invalid_argument("strip samples: a row names a fiber the run does not list");
        rows[*o] = row;
        return true;
    }, {}, {{"run_uuid", extensionUuid(run_)}});
    rows_ = std::move(rows);
}

std::optional<StripFiberSamples> StripSampleReader::samples(uint32_t ordinal) const
{
    if (ordinal >= fibers_.size()) throw std::invalid_argument("strip samples: ordinal out of range");
    if (rows_.empty()) return samples(fibers_[ordinal]);
    if (rows_[ordinal].empty()) return std::nullopt;
    return decodeStripSampleRow(rows_[ordinal]);
}

std::optional<StripFiberSamples> StripSampleReader::samples(const StripFiberUuid& fiber) const
{
    if (!rows_.empty()) {
        const auto o = ordinal(fiber);
        if (!o) return std::nullopt;
        return samples(*o);
    }
    std::optional<StripFiberSamples> out;
    const std::vector<ExtensionValue> key{uuidValue(fiber), extensionUuid(run_)};
    store_.scanExtensionRows(txn_, fiberGraphSolveTable(FiberGraphTable::Strips).name, [&](const ExtensionRow& row) {
        out = decodeStripSampleRow(row);
        return false;
    }, key);
    return out;
}

std::vector<uint32_t> StripSampleReader::fibersNear(std::span<const std::array<double, 3>> points, double radius) const
{
    if (!(radius >= 0.)) throw std::invalid_argument("strip samples: radius must be non-negative");
    const auto reach = int64_t(std::ceil(radius / cellSize_));
    std::vector<int64_t> keys;
    for (const auto& p : points) {
        const auto c = cellOf(p, cellSize_);
        for (int64_t dx = -reach; dx <= reach; ++dx)
            for (int64_t dy = -reach; dy <= reach; ++dy)
                for (int64_t dz = -reach; dz <= reach; ++dz) keys.push_back(pack({c[0] + dx, c[1] + dy, c[2] + dz}));
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::vector<uint32_t> out;
    for (const auto key : keys)
        if (const auto found = cells_.find(key); found != cells_.end()) out.insert(out.end(), found->second.begin(), found->second.end());
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

}  // namespace vc::objects
