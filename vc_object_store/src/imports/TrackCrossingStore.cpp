#include "vc_object_store/objects/TrackCrossingStore.hpp"
#include "EdgeTableStore.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "vc_object_store/Uuid.hpp"
#include "internal/CollectionReads.hpp"
#include "internal/Sqlite.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>

namespace vc::objects {
namespace {
using Json = nlohmann::json;
// Fixed namespace of crossing-cache edge UUIDs. Never change it: the reader
// checks every edge against the name UUID of its endpoints.
constexpr TrackCrossingUuid kEdgeNamespace{0x6b,0x1f,0x0c,0x52,0x8e,0x0d,0x4c,0x1b,0x9a,0x37,0x2d,0x64,0xf1,0x5a,0x90,0xc3};
constexpr size_t kTaskRows = 65536;

TrackCrossingUuid uuidAt(std::span<const uint8_t> bytes, size_t row)
{
    TrackCrossingUuid value;
    std::memcpy(value.data(), bytes.data() + 16 * row, 16);
    return value;
}
bool storable(double value) { return std::isfinite(value) && !std::signbit(value); }

void requireShape(const ExtensionTableInfo& info)
{
    const auto expected = trackCrossingExtension({});
    if (info.extension != expected.extension || info.formatVersion != kTrackCrossingFormat || info.columns != expected.columns
        || info.primaryKey != expected.primaryKey || info.keySpace != expected.keySpace || info.versioned)
        throw std::invalid_argument("unsupported track crossing table format");
}
TrackCrossingStoreInfo infoOf(const ExtensionTableInfo& table)
{
    const auto provisioning = Json::parse(table.provisioning);
    TrackCrossingStoreInfo info;
    info.algorithm = provisioning.at("algorithm").get<std::string>();
    info.parameters = provisioning.at("parameters").dump();
    info.key = provisioning.at("key").get<std::string>();
    info.checksum = provisioning.at("checksum").get<std::string>();
    info.tracks = provisioning.at("tracks").get<int64_t>();
    info.crossings = provisioning.at("crossings").get<int64_t>();
    info.basedOn = table.basedOn;
    return info;
}

// The data shards' table descriptors, in partition order (nullopt: the manifest-only root of a multi-shard
// store). Rejects every collection that is not exactly one crossing cache.
std::vector<std::optional<ExtensionTableInfo>> cacheShape(const ObjectCollection& store, const CollectionTxn& txn,
    const std::vector<detail::CollectionScanPartition>& parts)
{
    auto tables = detail::edgeTableShape(store, txn, parts, kTrackCrossingTable, "track crossing", requireShape);
    for (const auto& table : tables) if (table) { infoOf(*table); break; } // a malformed provisioning is rejected here
    return tables;
}
} // namespace

ExtensionTable trackCrossingExtension(const TrackCrossingStoreInfo& info)
{
    auto parameters = Json::parse(info.parameters.empty() ? std::string("{}") : info.parameters);
    if (!parameters.is_object()) throw std::invalid_argument("track crossing parameters must be a JSON object");
    ExtensionTable table;
    table.name = kTrackCrossingTable;
    table.extension = kTrackCrossingExtension;
    table.formatVersion = kTrackCrossingFormat;
    // Explicit small descriptor: identity, interpretation and counts only.
    table.provisioning = Json{{"algorithm", info.algorithm}, {"parameters", std::move(parameters)},
        {"units", "stored_voxels"}, {"key", info.key}, {"checksum", info.checksum},
        {"tracks", info.tracks}, {"crossings", info.crossings}}.dump();
    table.basedOn = info.basedOn;
    table.columns = {{"edge_uuid", ExtensionType::Blob}, {"local_a", ExtensionType::Integer},
        {"local_b", ExtensionType::Integer}, {"position_a", ExtensionType::Real},
        {"position_b", ExtensionType::Real}, {"clearance", ExtensionType::Real}};
    table.primaryKey = {"edge_uuid"};
    table.keySpace = "edges";
    return table;
}

std::string trackCrossingEdgeUuid(const TrackCrossingUuid& a, const TrackCrossingUuid& b)
{
    const bool ordered = a < b;
    char name[32];
    std::memcpy(name, (ordered ? a : b).data(), 16);
    std::memcpy(name + 16, (ordered ? b : a).data(), 16);
    return util::nameUuid(kEdgeNamespace, std::string_view(name, sizeof name));
}

InitialImportResult writeTrackCrossingStore(const std::filesystem::path& destination,
    const TrackCrossingColumnsView& view, TrackCrossingStoreInfo info, const TrackCrossingWriteOptions& write)
{
    const size_t rows = view.rows;
    if (view.a.size() != 16 * rows || view.b.size() != 16 * rows || view.localA.size() != rows || view.localB.size() != rows
        || view.positionA.size() != rows || view.positionB.size() != rows || view.clearance.size() != rows)
        throw std::invalid_argument("track crossing columns do not hold one value per row");
    if (!write.workers || write.workers > 32) throw std::invalid_argument("track crossing workers must be in 1..32");
    if (info.algorithm.empty() || info.key.empty()) throw std::invalid_argument("track crossing store needs an algorithm and a key");
    if (rows > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("too many track crossings for one store");
    const size_t tasks = (rows + kTaskRows - 1) / kTaskRows;
    // Reject bad input before anything is created, and name every pair's edge.
    std::vector<TrackCrossingUuid> ids(rows);
    parallelFor(tasks, write.workers, [&](size_t task) {
        for (size_t i = task * kTaskRows; i < std::min(rows, (task + 1) * kTaskRows); ++i) {
            if (!std::memcmp(view.a.data() + 16 * i, view.b.data() + 16 * i, 16))
                throw std::invalid_argument("track crossing has one track at both ends");
            if (view.localA[i] < 0 || view.localB[i] < 0)
                throw std::invalid_argument("track crossing point index is negative");
            if (!storable(view.positionA[i]) || !storable(view.positionB[i]) || !storable(view.clearance[i]))
                throw std::invalid_argument("track crossing position or clearance is negative or not finite");
            ids[i] = detail::parseUuid(trackCrossingEdgeUuid(uuidAt(view.a, i), uuidAt(view.b, i)));
        }
    });
    info.crossings = int64_t(rows);
    detail::EdgeTableWriteOptions options;
    options.workers = write.workers;
    options.sqlBatchRows = write.sqlBatchRows;
    options.memoryFirst = write.memoryFirst;
    options.residentBytes = write.residentBytes;
    options.author = "track-crossings";
    options.kind = "crossing";
    // The pair is kept with a < b; the other order swaps the endpoints' values too.
    const auto ordered = [&](size_t i) { return uuidAt(view.a, i) < uuidAt(view.b, i); };
    return detail::writeEdgeTableStore(destination, ids, trackCrossingExtension(info),
        [&](size_t i) {
            auto a = uuidAt(view.a, i), b = uuidAt(view.b, i);
            if (!(a < b)) std::swap(a, b);
            return std::pair{a, b};
        },
        [&](size_t i) {
            const bool keep = ordered(i);
            return ExtensionRow{std::vector<uint8_t>(ids[i].begin(), ids[i].end()),
                int64_t(keep ? view.localA[i] : view.localB[i]), int64_t(keep ? view.localB[i] : view.localA[i]),
                keep ? view.positionA[i] : view.positionB[i], keep ? view.positionB[i] : view.positionA[i],
                view.clearance[i]};
        },
        options);
}

TrackCrossingStoreInfo trackCrossingStoreInfo(const ObjectCollection& store, const CollectionTxn& txn)
{
    const auto parts = detail::CollectionScanAccess::partitions(store, txn);
    for (const auto& table : cacheShape(store, txn, parts)) if (table) return infoOf(*table);
    throw std::invalid_argument("store has no track crossing table");
}

TrackCrossingColumns readTrackCrossingColumns(const ObjectCollection& store, const CollectionTxn& txn, size_t workers,
    const std::function<void(const char*,size_t,size_t)>& progress)
{
    using detail::Statement;
    const auto parts = detail::CollectionScanAccess::partitions(store, txn);
    const auto tables = cacheShape(store, txn, parts);
    std::vector<TrackCrossingColumns> data(parts.size());
    std::mutex progressMutex;
    std::atomic<size_t> read{0};
    const auto local = [](const Statement& row, int column) {
        if (sqlite3_column_type(row.value, column) != SQLITE_INTEGER)
            throw std::invalid_argument("track crossing point index is not an integer");
        const auto value = row.i64(column);
        if (value < 0 || value > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument("track crossing point index is out of range");
        return int32_t(value);
    };
    const auto real = [](const Statement& row, int column) {
        // SQLite may keep an integral REAL as an integer; NULL and text are refused.
        const auto type = sqlite3_column_type(row.value, column);
        if (type != SQLITE_FLOAT && type != SQLITE_INTEGER)
            throw std::invalid_argument("track crossing position or clearance is not a number");
        const auto value = row.f64(column);
        if (!storable(value)) throw std::invalid_argument("track crossing position or clearance is negative or not finite");
        return value;
    };
    detail::readEdgeTableRows(store, txn, parts, tables, kTrackCrossingTable,
        "edge_uuid,local_a,local_b,position_a,position_b,clearance", "crossing", "track crossing", workers,
        [&](size_t n, size_t expected) {
            auto& out = data[n];
            out.a.reserve(16 * expected); out.b.reserve(16 * expected);
            for (auto* column : {&out.localA, &out.localB}) column->reserve(expected);
            for (auto* column : {&out.positionA, &out.positionB, &out.clearance}) column->reserve(expected);
        },
        [&](size_t n, const Statement& edges, const Statement& rows) {
            auto& out = data[n];
            const auto id = detail::edgeUuidAt(edges, 0, "track crossing");
            const auto a = detail::edgeUuidAt(edges, 1, "track crossing"), b = detail::edgeUuidAt(edges, 2, "track crossing");
            if (!(a < b) || detail::parseUuid(trackCrossingEdgeUuid(a, b)) != id)
                throw std::invalid_argument("track crossing edge does not identify its pair");
            out.a.insert(out.a.end(), a.begin(), a.end());
            out.b.insert(out.b.end(), b.begin(), b.end());
            out.localA.push_back(local(rows, 1)); out.localB.push_back(local(rows, 2));
            out.positionA.push_back(real(rows, 3)); out.positionB.push_back(real(rows, 4));
            out.clearance.push_back(real(rows, 5));
        });
    for (size_t n = 0; n < data.size(); ++n) {
        data[n].rows = data[n].localA.size();
        if (progress && tables[n]) { std::lock_guard lock(progressMutex); progress("crossings", read.fetch_add(data[n].rows) + data[n].rows, n); }
    }
    TrackCrossingColumns result;
    for (const auto& part : data) result.rows += part.rows;
    for (const auto& table : tables)
        if (table && infoOf(*table).crossings != int64_t(result.rows))
            throw std::invalid_argument("track crossing store does not hold the rows it declares");
    result.a.reserve(16 * result.rows); result.b.reserve(16 * result.rows);
    for (auto* column : {&result.localA, &result.localB}) column->reserve(result.rows);
    for (auto* column : {&result.positionA, &result.positionB, &result.clearance}) column->reserve(result.rows);
    for (auto& part : data) {
        result.a.insert(result.a.end(), part.a.begin(), part.a.end());
        result.b.insert(result.b.end(), part.b.begin(), part.b.end());
        result.localA.insert(result.localA.end(), part.localA.begin(), part.localA.end());
        result.localB.insert(result.localB.end(), part.localB.begin(), part.localB.end());
        result.positionA.insert(result.positionA.end(), part.positionA.begin(), part.positionA.end());
        result.positionB.insert(result.positionB.end(), part.positionB.begin(), part.positionB.end());
        result.clearance.insert(result.clearance.end(), part.clearance.begin(), part.clearance.end());
        part = {};
    }
    return result;
}
} // namespace vc::objects
