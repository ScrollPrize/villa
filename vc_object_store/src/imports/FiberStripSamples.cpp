#include "vc_object_store/objects/FiberStripSamples.hpp"
#include "vc_object_store/objects/ObjectCollection.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

namespace vc::objects {
namespace {
constexpr int16_t kNone = -32768;
constexpr int64_t kCellBits = 21, kCellOffset = int64_t(1) << (kCellBits - 1);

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
uint64_t spread(uint64_t v)
{
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffull;
    v = (v | v << 16) & 0x1f0000ff0000ffull;
    v = (v | v << 8) & 0x100f00f00f00f00full;
    v = (v | v << 4) & 0x10c30c30c30c30c3ull;
    v = (v | v << 2) & 0x1249249249249249ull;
    return v;
}
uint64_t gather(uint64_t v)
{
    v &= 0x1249249249249249ull;
    v = (v ^ (v >> 2)) & 0x10c30c30c30c30c3ull;
    v = (v ^ (v >> 4)) & 0x100f00f00f00f00full;
    v = (v ^ (v >> 8)) & 0x1f0000ff0000ffull;
    v = (v ^ (v >> 16)) & 0x1f00000000ffffull;
    v = (v ^ (v >> 32)) & 0x1fffff;
    return v;
}
// Morton order: cells close in space are close in key order, so a region is few key ranges.
int64_t pack(const std::array<int64_t, 3>& c)
{
    for (const auto v : c)
        if (v < -kCellOffset || v >= kCellOffset) throw std::invalid_argument("strip samples: cell outside the cell range");
    return int64_t(spread(uint64_t(c[0] + kCellOffset)) << 2 | spread(uint64_t(c[1] + kCellOffset)) << 1 |
                   spread(uint64_t(c[2] + kCellOffset)));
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
    const auto k = uint64_t(key);
    return {int64_t(gather(k >> 2)) - kCellOffset, int64_t(gather(k >> 1)) - kCellOffset, int64_t(gather(k)) - kCellOffset};
}

struct StripStretch {
    uint32_t ordinal = 0, first = 0;
    std::vector<StripSample> samples;
    std::vector<float> weights;
};

namespace {
constexpr size_t kStretchBytes = 12;  // cell int64, first uint32

// One stretch row: samples [first, first + n) of the fiber with this ordinal.
ExtensionRow stretchRow(const ExtensionValue& run, int64_t cell, uint32_t ordinal, uint32_t first,
                        std::span<const StripSample> samples, std::span<const float> weights)
{
    const auto n = samples.size();
    std::vector<float> arcs(n), points(3 * n);
    std::vector<int16_t> normals(2 * n), predictions(2 * n);
    for (size_t i = 0; i < n; ++i) {
        const auto& s = samples[i];
        arcs[i] = float(s.arc);
        for (int k = 0; k < 3; ++k) points[3 * i + k] = float(s.point[k]);
        const auto normal = encodeStripDirection(s.normal);
        if (normal[0] == kNone) throw std::invalid_argument("strip samples: a stored sample needs a normal");
        const auto prediction = encodeStripDirection(s.prediction);
        normals[2 * i] = normal[0], normals[2 * i + 1] = normal[1];
        predictions[2 * i] = prediction[0], predictions[2 * i + 1] = prediction[1];
    }
    return {run, cell, int64_t(ordinal), int64_t(first), int64_t(n), bytes(arcs), bytes(points), bytes(normals),
            bytes(predictions),
            weights.empty() ? ExtensionValue{} : ExtensionValue{bytes(std::vector<float>(weights.begin(), weights.end()))}};
}


// Decodes into `out`, reusing its buffers.
void decodeStretchInto(const ExtensionRow& row, StripStretch& out)
{
    if (row.size() != 10) throw std::invalid_argument("strip samples: row has the wrong column count");
    out.ordinal = uint32_t(std::get<int64_t>(row[2]));
    out.first = uint32_t(std::get<int64_t>(row[3]));
    const auto n = size_t(std::get<int64_t>(row[4]));
    // The columns in place: element i of a little-endian array.
    const auto column = [&](size_t c, size_t count, size_t width, const char* name) {
        const auto& raw = std::get<std::vector<uint8_t>>(row[c]);
        if (raw.size() != count * width) throw std::invalid_argument(std::string("strip samples: bad ") + name + " size");
        return raw.data();
    };
    const auto* arcs = column(5, n, 4, "arcs");
    const auto* points = column(6, 3 * n, 4, "points");
    const auto* normals = column(7, 2 * n, 2, "normals");
    const auto* predictions = column(8, 2 * n, 2, "predictions");
    const auto at = [](const uint8_t* data, size_t i, auto value) { std::memcpy(&value, data + i * sizeof value, sizeof value); return value; };
    out.weights.clear();
    if (!std::holds_alternative<std::monostate>(row[9])) {
        const auto* w = column(9, n, 4, "weights");
        out.weights.resize(n);
        for (size_t i = 0; i < n; ++i) out.weights[i] = at(w, i, float{});
    }
    out.samples.resize(n);
    for (size_t i = 0; i < n; ++i) {
        auto& s = out.samples[i];
        s.arc = at(arcs, i, float{});
        s.point = {at(points, 3 * i, float{}), at(points, 3 * i + 1, float{}), at(points, 3 * i + 2, float{})};
        s.normal = decodeStripDirection({at(normals, 2 * i, int16_t{}), at(normals, 2 * i + 1, int16_t{})});
        s.prediction = decodeStripDirection({at(predictions, 2 * i, int16_t{}), at(predictions, 2 * i + 1, int16_t{})});
    }
}

StripStretch decodeStretch(const ExtensionRow& row)
{
    StripStretch out;
    decodeStretchInto(row, out);
    return out;
}

// Stretches of one fiber in `first` order -> its samples; they must tile it.
StripFiberSamples assemble(const StripFiberUuid& fiber, double spacing, size_t count, std::vector<StripStretch> stretches)
{
    std::sort(stretches.begin(), stretches.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    StripFiberSamples out;
    out.fiber = fiber;
    out.spacing = spacing;
    out.samples.reserve(count);
    const bool weighted = !stretches.empty() && !stretches.front().weights.empty();
    for (auto& s : stretches) {
        if (s.first != out.samples.size() || s.weights.empty() == weighted)
            throw std::invalid_argument("strip samples: the stretches of a fiber do not tile it");
        out.samples.insert(out.samples.end(), s.samples.begin(), s.samples.end());
        out.weights.insert(out.weights.end(), s.weights.begin(), s.weights.end());
    }
    if (out.samples.size() != count) throw std::invalid_argument("strip samples: a fiber's stretches miss samples");
    return out;
}

struct FiberRow {
    StripFiberUuid fiber{};
    double spacing = 0., cellSize = 0.;
    size_t count = 0;
    std::vector<std::pair<int64_t, uint32_t>> stretches;  // (cell, first)
};
FiberRow decodeFiberRow(const ExtensionRow& row)
{
    FiberRow out;
    out.fiber = uuidOf(row[2]);
    out.spacing = std::get<double>(row[3]);
    out.count = size_t(std::get<int64_t>(row[4]));
    out.cellSize = std::get<double>(row[5]);
    const auto& raw = std::get<std::vector<uint8_t>>(row[6]);
    if (raw.size() % kStretchBytes) throw std::invalid_argument("strip samples: bad stretch list");
    for (size_t at = 0; at < raw.size(); at += kStretchBytes) {
        int64_t cell;
        uint32_t first;
        std::memcpy(&cell, raw.data() + at, 8);
        std::memcpy(&first, raw.data() + at + 8, 4);
        out.stretches.emplace_back(cell, first);
    }
    return out;
}
}  // namespace

StripShardRows stripShardRows(const std::string& runUuid, double cellSize, std::span<const StripFiberSamples> fibers,
                              size_t shards, size_t workers)
{
    if (!(cellSize > 0.)) throw std::invalid_argument("strip samples: cell size must be positive");
    if (!shards || !workers) throw std::invalid_argument("strip samples: shards and workers must be positive");
    std::vector<size_t> order(fibers.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fibers[a].fiber < fibers[b].fiber; });
    for (size_t k = 1; k < order.size(); ++k)
        if (fibers[order[k]].fiber == fibers[order[k - 1]].fiber) throw std::invalid_argument("strip samples: fiber listed twice");
    const auto run = extensionUuid(runUuid);
    // Per fiber (ordinal = position in UUID order) its row and its stretch rows with their cells, in parallel.
    StripShardRows rows;
    rows.fibers.resize(order.size());
    std::vector<std::vector<std::pair<int64_t, ExtensionRow>>> stretches(order.size());
    parallelFor(order.size(), workers, [&](size_t ordinal) {
        const auto& fiber = fibers[order[ordinal]];
        if (!(fiber.spacing > 0.)) throw std::invalid_argument("strip samples: spacing must be positive");
        const auto n = fiber.samples.size();
        if (!fiber.weights.empty() && fiber.weights.size() != n) throw std::invalid_argument("strip samples: one weight per sample");
        for (size_t i = 1; i < n; ++i)
            if (!(fiber.samples[i].arc > fiber.samples[i - 1].arc)) throw std::invalid_argument("strip samples: arcs must ascend");
        std::vector<uint8_t> list;
        auto& out = stretches[ordinal];
        for (size_t i = 0; i < n;) {
            const auto cell = stripCellKey(fiber.samples[i].point, cellSize);
            size_t j = i + 1;
            while (j < n && stripCellKey(fiber.samples[j].point, cellSize) == cell) ++j;
            const auto first = uint32_t(i);
            const auto at = list.size();
            list.resize(at + kStretchBytes);
            std::memcpy(list.data() + at, &cell, 8);
            std::memcpy(list.data() + at + 8, &first, 4);
            out.emplace_back(cell, stretchRow(run, cell, uint32_t(ordinal), first, std::span(fiber.samples).subspan(i, j - i),
                fiber.weights.empty() ? std::span<const float>{} : std::span(fiber.weights).subspan(i, j - i)));
            i = j;
        }
        rows.fibers[ordinal] = {run, int64_t(ordinal), uuidValue(fiber.fiber), fiber.spacing, int64_t(n), cellSize, std::move(list)};
    });
    // Shard bounds: the cells at equal quantiles of the stretch rows.
    std::vector<int64_t> cells;
    for (const auto& list : stretches) for (const auto& [cell, row] : list) cells.push_back(cell);
    std::vector<int64_t> bounds;  // shard s holds cells in [bounds[s - 1], bounds[s]) (open ends)
    if (shards > 1 && !cells.empty()) {
        std::sort(cells.begin(), cells.end());
        for (size_t s = 1; s < shards; ++s) bounds.push_back(cells[cells.size() * s / shards]);
    }
    std::vector<int64_t>().swap(cells);
    const auto shardOf = [&](int64_t cell) { return size_t(std::upper_bound(bounds.begin(), bounds.end(), cell) - bounds.begin()); };
    // Each shard collects its rows (disjoint) and sorts them by key, in parallel.
    rows.strips.resize(shards);
    parallelFor(shards, workers, [&](size_t shard) {
        struct Key { int64_t cell; uint32_t ordinal, first; ExtensionRow* row; };
        std::vector<Key> keys;
        for (size_t ordinal = 0; ordinal < stretches.size(); ++ordinal)
            for (auto& [cell, row] : stretches[ordinal])
                if (shardOf(cell) == shard) keys.push_back({cell, uint32_t(ordinal), uint32_t(std::get<int64_t>(row[3])), &row});
        std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) {
            return std::tie(a.cell, a.ordinal, a.first) < std::tie(b.cell, b.ordinal, b.first);
        });
        auto& out = rows.strips[shard];
        out.reserve(keys.size());
        for (const auto& key : keys) out.push_back(std::move(*key.row));
    });
    return rows;
}

StripRows stripRows(const std::string& runUuid, double cellSize, std::span<const StripFiberSamples> fibers)
{
    auto sharded = stripShardRows(runUuid, cellSize, fibers, 1, 1);
    return {std::move(sharded.fibers), std::move(sharded.strips.front())};
}

StripSampleReader::StripSampleReader(const ObjectCollection& store, const CollectionTxn& txn, const std::string& runUuid)
    : store_(store), txn_(txn), run_(extensionUuid(extensionUuid(runUuid)))
{
    for (auto kind : {FiberGraphTable::Strips, FiberGraphTable::StripFibers}) requireTable(store, txn, kind);
    // Every fiber row of a run states the same cell size: one row tells it.
    const std::vector<ExtensionValue> prefix{extensionUuid(run_)};
    store.scanExtensionRows(txn, fiberGraphSolveTable(FiberGraphTable::StripFibers).name, [&](const ExtensionRow& row) {
        cellSize_ = std::get<double>(row[5]);
        return false;
    }, prefix);
    if (!(cellSize_ > 0.)) throw std::invalid_argument("strip samples: run " + run_ + " has no strip samples");
}

const std::vector<StripFiberUuid>& StripSampleReader::fibers() const
{
    if (!fibers_.empty()) return fibers_;
    const std::vector<ExtensionValue> prefix{extensionUuid(run_)};
    store_.scanExtensionRows(txn_, fiberGraphSolveTable(FiberGraphTable::StripFibers).name, [&](const ExtensionRow& row) {
        if (std::get<int64_t>(row[1]) != int64_t(fibers_.size())) throw std::invalid_argument("strip samples: fiber ordinals not dense");
        fibers_.push_back(uuidOf(row[2]));
        return true;
    }, prefix);
    return fibers_;
}

std::optional<uint32_t> StripSampleReader::ordinal(const StripFiberUuid& fiber) const
{
    const auto& all = fibers();
    const auto found = std::lower_bound(all.begin(), all.end(), fiber);
    if (found == all.end() || *found != fiber) return std::nullopt;
    return uint32_t(found - all.begin());
}

namespace {
std::vector<FiberRow> fiberRows(const ObjectCollection& store, const CollectionTxn& txn, const std::string& run,
                                std::span<const uint32_t> ordinals)
{
    std::vector<std::vector<ExtensionValue>> prefixes;
    prefixes.reserve(ordinals.size());
    for (const auto o : ordinals) prefixes.push_back({extensionUuid(run), int64_t(o)});
    std::vector<FiberRow> out(ordinals.size());
    std::vector<char> found(ordinals.size(), 0);
    store.lookupExtensionRows(txn, fiberGraphSolveTable(FiberGraphTable::StripFibers).name, prefixes,
        [&](size_t p, const ExtensionRow& row) {
            out[p] = decodeFiberRow(row);
            found[p] = 1;
            return true;
        });
    if (std::find(found.begin(), found.end(), 0) != found.end()) throw std::invalid_argument("strip samples: ordinal out of range");
    return out;
}
}  // namespace

std::vector<StripFiberUuid> StripSampleReader::fiberUuids(std::span<const uint32_t> ordinals) const
{
    std::vector<StripFiberUuid> out(ordinals.size());
    if (!fibers_.empty()) {
        for (size_t i = 0; i < ordinals.size(); ++i) {
            if (ordinals[i] >= fibers_.size()) throw std::invalid_argument("strip samples: ordinal out of range");
            out[i] = fibers_[ordinals[i]];
        }
        return out;
    }
    const auto rows = fiberRows(store_, txn_, run_, ordinals);
    for (size_t i = 0; i < rows.size(); ++i) out[i] = rows[i].fiber;
    return out;
}

void StripSampleReader::preload()
{
    if (!rows_.empty()) return;
    const auto count = fibers().size();
    std::vector<std::vector<ExtensionRow>> rows(count);
    std::unordered_map<int64_t, std::vector<uint32_t>> cells;
    const std::vector<ExtensionValue> prefix{extensionUuid(run_)};
    store_.scanExtensionRows(txn_, fiberGraphSolveTable(FiberGraphTable::Strips).name, [&](const ExtensionRow& row) {
        const auto o = uint32_t(std::get<int64_t>(row[2]));
        if (o >= count) throw std::invalid_argument("strip samples: a row names a fiber the run does not list");
        auto& in = cells[std::get<int64_t>(row[1])];
        if (in.empty() || in.back() != o) in.push_back(o);
        rows[o].push_back(row);
        return true;
    }, prefix);
    for (auto& list : rows)
        std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) { return std::get<int64_t>(a[3]) < std::get<int64_t>(b[3]); });
    for (auto& [cell, ordinals] : cells) {
        std::sort(ordinals.begin(), ordinals.end());
        ordinals.erase(std::unique(ordinals.begin(), ordinals.end()), ordinals.end());
    }
    // The spacing per fiber is on its fiber row.
    spacing_.assign(count, 0.);
    store_.scanExtensionRows(txn_, fiberGraphSolveTable(FiberGraphTable::StripFibers).name, [&](const ExtensionRow& row) {
        spacing_[size_t(std::get<int64_t>(row[1]))] = std::get<double>(row[3]);
        return true;
    }, prefix);
    rows_ = std::move(rows);
    cells_ = std::move(cells);
}

const std::unordered_map<int64_t, std::vector<uint32_t>>& StripSampleReader::cells() const
{
    if (rows_.empty()) throw std::logic_error("strip samples: cells() needs preload()");
    return cells_;
}

std::optional<StripFiberSamples> StripSampleReader::samples(uint32_t ordinal) const
{
    if (!rows_.empty()) {
        if (ordinal >= rows_.size()) throw std::invalid_argument("strip samples: ordinal out of range");
        if (rows_[ordinal].empty()) return std::nullopt;
        std::vector<StripStretch> stretches;
        size_t count = 0;
        for (const auto& row : rows_[ordinal]) {
            stretches.push_back(decodeStretch(row));
            count += stretches.back().samples.size();
        }
        return assemble(fibers_[ordinal], spacing_[ordinal], count, std::move(stretches));
    }
    const auto uuid = fiberUuids(std::span(&ordinal, 1)).front();
    return samples(uuid);
}

std::optional<StripFiberSamples> StripSampleReader::samples(const StripFiberUuid& fiber) const
{
    return std::move(samples(std::span(&fiber, 1)).front());
}

std::vector<std::optional<StripFiberSamples>> StripSampleReader::samples(std::span<const StripFiberUuid> fibers) const
{
    std::vector<std::optional<StripFiberSamples>> out(fibers.size());
    std::vector<uint32_t> ordinals;
    std::vector<size_t> asked;
    for (size_t i = 0; i < fibers.size(); ++i)
        if (const auto o = ordinal(fibers[i])) {
            if (!rows_.empty()) out[i] = samples(*o);
            else {
                ordinals.push_back(*o);
                asked.push_back(i);
            }
        }
    if (ordinals.empty()) return out;
    const auto rows = fiberRows(store_, txn_, run_, ordinals);
    std::vector<std::vector<ExtensionValue>> prefixes;
    std::vector<size_t> owner;
    for (size_t k = 0; k < rows.size(); ++k)
        for (const auto& [cell, first] : rows[k].stretches) {
            prefixes.push_back({extensionUuid(run_), cell, int64_t(ordinals[k]), int64_t(first)});
            owner.push_back(k);
        }
    std::vector<std::vector<StripStretch>> stretches(rows.size());
    store_.lookupExtensionRows(txn_, fiberGraphSolveTable(FiberGraphTable::Strips).name, prefixes,
        [&](size_t p, const ExtensionRow& row) {
            stretches[owner[p]].push_back(decodeStretch(row));
            return true;
        });
    for (size_t k = 0; k < rows.size(); ++k)
        out[asked[k]] = assemble(rows[k].fiber, rows[k].spacing, rows[k].count, std::move(stretches[k]));
    return out;
}

std::vector<std::pair<int64_t, int64_t>> StripSampleReader::cellRanges(std::span<const std::array<double, 3>> points,
                                                                          double radius) const
{
    if (!(radius >= 0.)) throw std::invalid_argument("strip samples: radius must be non-negative");
    const auto reach = int64_t(std::ceil(radius / cellSize_));
    // The distinct cells of the points first: a dense polyline repeats each many times.
    std::vector<int64_t> base;
    base.reserve(points.size());
    for (const auto& p : points) base.push_back(pack(cellOf(p, cellSize_)));
    std::sort(base.begin(), base.end());
    base.erase(std::unique(base.begin(), base.end()), base.end());
    std::vector<int64_t> keys;
    for (const auto key : base) {
        const auto c = stripCellIndices(key);
        for (int64_t dx = -reach; dx <= reach; ++dx)
            for (int64_t dy = -reach; dy <= reach; ++dy)
                for (int64_t dz = -reach; dz <= reach; ++dz) keys.push_back(pack({c[0] + dx, c[1] + dy, c[2] + dz}));
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::vector<std::pair<int64_t, int64_t>> ranges;
    for (const auto key : keys) {
        if (!ranges.empty() && ranges.back().second + 1 == key) ranges.back().second = key;
        else ranges.emplace_back(key, key);
    }
    return ranges;
}

namespace {
// Stretches (in lists, any order) -> pieces in (ordinal, first) order, consecutive stretches of a fiber joined.
// The fiber rows are `known` (one per ordinal of the run), or looked up for the ordinals present.
std::vector<StripPiece> assemblePieces(const ObjectCollection& store, const CollectionTxn& txn, const std::string& run,
                                       std::vector<std::vector<StripStretch>> lists, const std::vector<FiberRow>* known,
                                       size_t workers)
{
    std::vector<uint32_t> ordinals;
    if (!known) {
        for (const auto& list : lists) for (const auto& s : list) ordinals.push_back(s.ordinal);
        std::sort(ordinals.begin(), ordinals.end());
        ordinals.erase(std::unique(ordinals.begin(), ordinals.end()), ordinals.end());
    }
    const auto looked = known ? std::vector<FiberRow>{} : fiberRows(store, txn, run, ordinals);
    const auto& rows = known ? *known : looked;
    const auto indexOf = [&](uint32_t ordinal) {
        if (known) {
            if (ordinal >= rows.size()) throw std::invalid_argument("strip samples: a row names a fiber the run does not list");
            return size_t(ordinal);
        }
        return size_t(std::lower_bound(ordinals.begin(), ordinals.end(), ordinal) - ordinals.begin());
    };
    // The stretches of each fiber, by counting.
    const size_t fibers = rows.size();
    std::vector<size_t> offset(fibers + 1, 0);
    for (const auto& list : lists) for (const auto& s : list) ++offset[indexOf(s.ordinal) + 1];
    for (size_t k = 0; k < fibers; ++k) offset[k + 1] += offset[k];
    std::vector<StripStretch*> of(offset.back());
    {
        auto cursor = offset;
        for (auto& list : lists) for (auto& s : list) of[cursor[indexOf(s.ordinal)]++] = &s;
    }
    std::vector<std::vector<StripPiece>> perFiber(fibers);
    parallelFor(fibers, workers, [&](size_t k) {
        const auto first = of.begin() + std::ptrdiff_t(offset[k]), last = of.begin() + std::ptrdiff_t(offset[k + 1]);
        std::sort(first, last, [](const StripStretch* a, const StripStretch* b) { return a->first < b->first; });
        auto& out = perFiber[k];
        for (auto i = first; i != last;) {
            // A run of stretches that follow each other: one piece.
            auto j = i + 1;
            size_t count = (*i)->samples.size();
            while (j != last && (*j)->first == (*i)->first + count) count += (*j++)->samples.size();
            StripPiece piece;
            piece.ordinal = (*i)->ordinal;
            piece.first = (*i)->first;
            piece.samples.fiber = rows[k].fiber;
            piece.samples.spacing = rows[k].spacing;
            if (j == i + 1) {
                piece.samples.samples = std::move((*i)->samples);
                piece.samples.weights = std::move((*i)->weights);
            } else {
                piece.samples.samples.reserve(count);
                for (auto p = i; p != j; ++p) {
                    piece.samples.samples.insert(piece.samples.samples.end(), (*p)->samples.begin(), (*p)->samples.end());
                    piece.samples.weights.insert(piece.samples.weights.end(), (*p)->weights.begin(), (*p)->weights.end());
                    std::vector<StripSample>().swap((*p)->samples);
                }
            }
            out.push_back(std::move(piece));
            i = j;
        }
    });
    size_t total = 0;
    for (const auto& list : perFiber) total += list.size();
    std::vector<StripPiece> pieces;
    pieces.reserve(total);
    for (auto& list : perFiber) for (auto& piece : list) pieces.push_back(std::move(piece));
    return pieces;
}
}  // namespace

namespace {
// The stretches in the cell-key `ranges` (one list per range) on `workers` connections pinned at `txn` (one worker:
// the reader's own). With `rows`, also every fiber row of the run, read by ordinal chunks in the same pool.
std::vector<std::vector<StripStretch>> scanStretches(const ObjectCollection& store, const CollectionTxn& txn,
    const std::string& run, std::span<const std::pair<int64_t, int64_t>> ranges, size_t workers,
    std::vector<FiberRow>* rows = nullptr, size_t fiberCount = 0)
{
    const std::vector<ExtensionValue> prefix{extensionUuid(run)};
    constexpr int64_t kRowChunk = 65536;
    const size_t rowChunks = rows ? size_t(int64_t(fiberCount) / kRowChunk + 1) : 0;
    std::vector<std::vector<FiberRow>> rowParts(rowChunks);
    std::vector<std::vector<StripStretch>> found(ranges.size());
    const auto task = [&](const ObjectCollection& on, const CollectionTxn& snapshot, size_t t) {
        if (t < rowChunks) {
            const std::pair<int64_t, int64_t> range{int64_t(t) * kRowChunk,
                t + 1 == rowChunks ? std::numeric_limits<int64_t>::max() : int64_t(t + 1) * kRowChunk - 1};
            on.scanExtensionRanges(snapshot, fiberGraphSolveTable(FiberGraphTable::StripFibers).name, prefix,
                std::span(&range, 1), [&](const ExtensionRow& row) {
                    rowParts[t].push_back(decodeFiberRow(row));
                    return true;
                });
            return;
        }
        auto& list = found[t - rowChunks];
        on.scanExtensionRanges(snapshot, fiberGraphSolveTable(FiberGraphTable::Strips).name, prefix,
            ranges.subspan(t - rowChunks, 1), [&](const ExtensionRow& row) {
                list.push_back(decodeStretch(row));
                return true;
            });
    };
    const size_t tasks = rowChunks + ranges.size();
    workers = std::max<size_t>(1, std::min(workers, tasks));
    if (workers == 1) {
        for (size_t t = 0; t < tasks; ++t) task(store, txn, t);
    } else {
        auto readers = store.openReaders(txn, workers);
        std::atomic<size_t> next{0};
        parallelFor(workers, workers, [&](size_t) {
            const auto snapshot = readers.read();
            for (size_t t; (t = next++) < tasks;) task(readers, snapshot, t);
        });
    }
    if (rows) {
        rows->reserve(fiberCount);
        for (auto& part : rowParts) for (auto& row : part) rows->push_back(std::move(row));
    }
    return found;
}
}  // namespace

std::vector<StripPiece> StripSampleReader::region(std::span<const std::array<double, 3>> points, double radius,
                                                  size_t workers) const
{
    const auto ranges = cellRanges(points, radius);
    return assemblePieces(store_, txn_, run_, scanStretches(store_, txn_, run_, ranges, workers), nullptr, workers);
}

std::vector<std::pair<int64_t, int64_t>> StripSampleReader::wholeRanges(size_t workers) const
{
    const std::pair<int64_t, int64_t> everything{std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};
    std::vector<std::pair<int64_t, int64_t>> ranges;
    if (workers <= 1) ranges.push_back(everything);
    else {
        // Ranges of cell keys: the Morton keys of cells within kWholeExtent voxels of the origin in equal parts (cells
        // close in space are close in key order, so these are octree blocks), and below and above them the rest.
        const int64_t extent = std::max<int64_t>(1, int64_t(std::ceil(kWholeExtent / cellSize_)));
        const int64_t low = pack({0, 0, 0}), high = pack({extent - 1, extent - 1, extent - 1});
        const std::size_t parts = 256 * workers;
        ranges.emplace_back(everything.first, low - 1);
        const auto span = uint64_t(high - low) + 1;
        for (std::size_t p = 0; p < parts; ++p) {
            const int64_t first = low + int64_t(span / parts * p), last = p + 1 == parts ? high : low + int64_t(span / parts * (p + 1)) - 1;
            if (first <= last) ranges.emplace_back(first, last);
        }
        ranges.emplace_back(high + 1, everything.second);
    }
    return ranges;
}

std::vector<StripPiece> StripSampleReader::all(size_t workers) const
{
    const auto ranges = wholeRanges(workers);
    std::vector<FiberRow> rows;
    auto found = scanStretches(store_, txn_, run_, ranges, workers, &rows, fibers().size());
    if (rows.size() != fibers().size()) throw std::invalid_argument("strip samples: fiber ordinals not dense");
    return assemblePieces(store_, txn_, run_, std::move(found), &rows, workers);
}

size_t StripSampleReader::fiberCount() const
{
    if (!fibers_.empty()) return fibers_.size();
    // Ordinals are dense: the count is the first ordinal without a row (doubling, then bisection).
    const auto has = [&](uint64_t o) {
        const std::vector<std::vector<ExtensionValue>> prefix{{extensionUuid(run_), int64_t(o)}};
        bool found = false;
        store_.lookupExtensionRows(txn_, fiberGraphSolveTable(FiberGraphTable::StripFibers).name, prefix,
            [&](size_t, const ExtensionRow&) { found = true; return false; });
        return found;
    };
    if (!has(0)) return 0;
    uint64_t lo = 0, hi = 1;  // has(lo); hi unknown
    while (has(hi)) { lo = hi; hi *= 2; }
    while (hi - lo > 1) {
        const auto mid = lo + (hi - lo) / 2;
        (has(mid) ? lo : hi) = mid;
    }
    return size_t(hi);
}

std::vector<StripFiberIndex> StripSampleReader::index(size_t workers) const
{
    const auto count = fiberCount();
    std::vector<FiberRow> rows;
    scanStretches(store_, txn_, run_, {}, workers, &rows, count);
    if (rows.size() != count) throw std::invalid_argument("strip samples: fiber ordinals not dense");
    std::vector<StripFiberIndex> out(count);
    for (size_t o = 0; o < count; ++o) out[o] = {rows[o].fiber, rows[o].spacing, rows[o].count};
    if (fibers_.empty()) {
        fibers_.resize(count);
        for (size_t o = 0; o < count; ++o) fibers_[o] = rows[o].fiber;
    }
    return out;
}

void StripSampleReader::forEachStretch(size_t workers, const StretchSink& sink) const
{
    const auto ranges = wholeRanges(workers);
    const std::vector<ExtensionValue> prefix{extensionUuid(run_)};
    const auto table = fiberGraphSolveTable(FiberGraphTable::Strips).name;
    const auto scan = [&](const ObjectCollection& on, const CollectionTxn& snapshot, std::span<const std::pair<int64_t, int64_t>> part) {
        StripStretch buffer;
        on.scanExtensionRanges(snapshot, table, prefix, part, [&](const ExtensionRow& row) {
            decodeStretchInto(row, buffer);
            sink(buffer.ordinal, buffer.first, buffer.samples, buffer.weights);
            return true;
        });
    };
    workers = std::max<size_t>(1, std::min(workers, ranges.size()));
    if (workers == 1) {
        scan(store_, txn_, ranges);
        return;
    }
    auto readers = store_.openReaders(txn_, workers);
    std::atomic<size_t> next{0};
    parallelFor(workers, workers, [&](size_t) {
        const auto snapshot = readers.read();
        for (size_t t; (t = next++) < ranges.size();) scan(readers, snapshot, std::span(ranges).subspan(t, 1));
    });
}

std::vector<uint32_t> StripSampleReader::fibersNear(std::span<const std::array<double, 3>> points, double radius) const
{
    std::vector<uint32_t> out;
    if (!rows_.empty()) {
        for (const auto& [lo, hi] : cellRanges(points, radius))
            for (auto key = lo; key <= hi; ++key)
                if (const auto found = cells_.find(key); found != cells_.end())
                    out.insert(out.end(), found->second.begin(), found->second.end());
    } else {
        const std::vector<ExtensionValue> prefix{extensionUuid(run_)};
        store_.scanExtensionRanges(txn_, fiberGraphSolveTable(FiberGraphTable::Strips).name, prefix,
            cellRanges(points, radius), [&](const ExtensionRow& row) {
                out.push_back(uint32_t(std::get<int64_t>(row[2])));
                return true;
            });
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

}  // namespace vc::objects
