#include "vc_object_store/objects/FiberStripSamples.hpp"
#include "vc_object_store/objects/ObjectCollection.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstring>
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


StripStretch decodeStretch(const ExtensionRow& row)
{
    if (row.size() != 10) throw std::invalid_argument("strip samples: row has the wrong column count");
    StripStretch out;
    out.ordinal = uint32_t(std::get<int64_t>(row[2]));
    out.first = uint32_t(std::get<int64_t>(row[3]));
    const auto n = size_t(std::get<int64_t>(row[4]));
    const auto arcs = values<float>(row[5], n, "arcs");
    const auto points = values<float>(row[6], 3 * n, "points");
    const auto normals = values<int16_t>(row[7], 2 * n, "normals");
    const auto predictions = values<int16_t>(row[8], 2 * n, "predictions");
    if (!std::holds_alternative<std::monostate>(row[9])) out.weights = values<float>(row[9], n, "weights");
    out.samples.resize(n);
    for (size_t i = 0; i < n; ++i) {
        auto& s = out.samples[i];
        s.arc = arcs[i];
        s.point = {points[3 * i], points[3 * i + 1], points[3 * i + 2]};
        s.normal = decodeStripDirection({normals[2 * i], normals[2 * i + 1]});
        s.prediction = decodeStripDirection({predictions[2 * i], predictions[2 * i + 1]});
    }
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

StripRows stripRows(const std::string& runUuid, double cellSize, std::span<const StripFiberSamples> fibers)
{
    if (!(cellSize > 0.)) throw std::invalid_argument("strip samples: cell size must be positive");
    std::vector<size_t> order(fibers.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fibers[a].fiber < fibers[b].fiber; });
    StripRows rows;
    const auto run = extensionUuid(runUuid);
    struct Key { int64_t cell; uint32_t ordinal, first; size_t row; };
    std::vector<Key> keys;
    std::vector<ExtensionRow> strips;
    for (uint32_t ordinal = 0; ordinal < order.size(); ++ordinal) {
        const auto& fiber = fibers[order[ordinal]];
        if (ordinal && fiber.fiber == fibers[order[ordinal - 1]].fiber) throw std::invalid_argument("strip samples: fiber listed twice");
        if (!(fiber.spacing > 0.)) throw std::invalid_argument("strip samples: spacing must be positive");
        const auto n = fiber.samples.size();
        if (!fiber.weights.empty() && fiber.weights.size() != n) throw std::invalid_argument("strip samples: one weight per sample");
        for (size_t i = 1; i < n; ++i)
            if (!(fiber.samples[i].arc > fiber.samples[i - 1].arc)) throw std::invalid_argument("strip samples: arcs must ascend");
        std::vector<uint8_t> stretches;
        for (size_t i = 0; i < n;) {
            const auto cell = stripCellKey(fiber.samples[i].point, cellSize);
            size_t j = i + 1;
            while (j < n && stripCellKey(fiber.samples[j].point, cellSize) == cell) ++j;
            const auto first = uint32_t(i);
            const auto at = stretches.size();
            stretches.resize(at + kStretchBytes);
            std::memcpy(stretches.data() + at, &cell, 8);
            std::memcpy(stretches.data() + at + 8, &first, 4);
            keys.push_back({cell, ordinal, first, strips.size()});
            strips.push_back(stretchRow(run, cell, ordinal, first, std::span(fiber.samples).subspan(i, j - i),
                fiber.weights.empty() ? std::span<const float>{} : std::span(fiber.weights).subspan(i, j - i)));
            i = j;
        }
        rows.fibers.push_back({run, int64_t(ordinal), uuidValue(fiber.fiber), fiber.spacing, int64_t(n), cellSize,
                               std::move(stretches)});
    }
    std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) {
        return std::tie(a.cell, a.ordinal, a.first) < std::tie(b.cell, b.ordinal, b.first);
    });
    rows.strips.reserve(keys.size());
    for (const auto& key : keys) rows.strips.push_back(std::move(strips[key.row]));
    return rows;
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

std::vector<StripPiece> StripSampleReader::region(std::span<const std::array<double, 3>> points, double radius) const
{
    const auto ranges = cellRanges(points, radius);
    std::vector<StripStretch> stretches;
    const std::vector<ExtensionValue> prefix{extensionUuid(run_)};
    store_.scanExtensionRanges(txn_, fiberGraphSolveTable(FiberGraphTable::Strips).name, prefix, ranges,
        [&](const ExtensionRow& row) {
            stretches.push_back(decodeStretch(row));
            return true;
        });
    return pieces(std::move(stretches));
}

std::vector<StripPiece> StripSampleReader::region(std::span<const std::array<double, 3>> points, double radius,
                                                  const std::filesystem::path& store, size_t workers) const
{
    const auto ranges = cellRanges(points, radius);
    workers = std::max<size_t>(1, std::min(workers, ranges.size()));
    // Contiguous shares of the ranges, several per worker so a dense part of the volume does not hold one up.
    const size_t shares = std::min(ranges.size(), workers * 8);
    std::vector<std::vector<StripStretch>> found(shares);
    std::atomic<size_t> next{0};
    const std::vector<ExtensionValue> prefix{extensionUuid(run_)};
    const auto table = fiberGraphSolveTable(FiberGraphTable::Strips).name;
    parallelFor(workers, workers, [&](size_t) {
        OpenOptions options;
        options.readOnly = true;
        auto collection = ObjectCollection::open(store, options);
        const auto txn = collection.read();
        for (size_t share; (share = next.fetch_add(1)) < shares;) {
            const auto first = ranges.size() * share / shares, last = ranges.size() * (share + 1) / shares;
            collection.scanExtensionRanges(txn, table, prefix,
                std::span(ranges).subspan(first, last - first), [&](const ExtensionRow& row) {
                    found[share].push_back(decodeStretch(row));
                    return true;
                });
        }
    });
    std::vector<StripStretch> stretches;
    for (auto& part : found) {
        stretches.insert(stretches.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
        part = {};
    }
    return pieces(std::move(stretches));
}

std::vector<StripPiece> StripSampleReader::pieces(std::vector<StripStretch> stretches) const
{
    std::sort(stretches.begin(), stretches.end(),
              [](const auto& a, const auto& b) { return std::tie(a.ordinal, a.first) < std::tie(b.ordinal, b.first); });
    std::vector<uint32_t> ordinals;
    for (const auto& s : stretches)
        if (ordinals.empty() || ordinals.back() != s.ordinal) ordinals.push_back(s.ordinal);
    const auto rows = fiberRows(store_, txn_, run_, ordinals);
    std::vector<StripPiece> pieces;
    size_t fiber = 0;
    for (auto& s : stretches) {
        while (ordinals[fiber] != s.ordinal) ++fiber;
        auto* last = pieces.empty() ? nullptr : &pieces.back();
        if (last && last->ordinal == s.ordinal && last->first + last->samples.samples.size() == s.first) {
            last->samples.samples.insert(last->samples.samples.end(), s.samples.begin(), s.samples.end());
            last->samples.weights.insert(last->samples.weights.end(), s.weights.begin(), s.weights.end());
            continue;
        }
        StripPiece piece;
        piece.ordinal = s.ordinal;
        piece.first = s.first;
        piece.samples.fiber = rows[fiber].fiber;
        piece.samples.spacing = rows[fiber].spacing;
        piece.samples.samples = std::move(s.samples);
        piece.samples.weights = std::move(s.weights);
        pieces.push_back(std::move(piece));
    }
    return pieces;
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
