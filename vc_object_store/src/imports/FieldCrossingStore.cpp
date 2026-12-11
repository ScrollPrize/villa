#include "vc_object_store/objects/FieldCrossingStore.hpp"
#include "EdgeTableStore.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "internal/CollectionReads.hpp"
#include "internal/Extensions.hpp"

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace vc::objects {
namespace {
using Json = nlohmann::json;
using Type = ExtensionType;
const char* const kWhat = "field crossing";
constexpr const char* kColumns = "crossing_uuid,scaffold_fiber,traced_fiber,scaffold_version,scaffold_family,traced_family,arc_scaffold,arc_traced,"
                                 "scaffold_x,scaffold_y,scaffold_z,traced_x,traced_y,traced_z,sign,transport,filtered,"
                                 "parallel,distance,closest_distance";

void requireShape(const ExtensionTableInfo& info)
{
    const auto expected = fieldCrossingExtension({});
    if (info.extension != expected.extension || info.formatVersion != kFieldCrossingFormat || info.columns != expected.columns
        || info.primaryKey != expected.primaryKey || info.keySpace != expected.keySpace || info.versioned)
        throw std::invalid_argument("unsupported field crossing table format");
}
FieldCrossingStoreInfo infoOf(const ExtensionTableInfo& table)
{
    const auto provisioning = Json::parse(table.provisioning);
    FieldCrossingStoreInfo info;
    info.inputs = provisioning.at("inputs").dump();
    info.crossings = provisioning.at("crossings").get<int64_t>();
    return info;
}
ExtensionValue realOrNull(double value) { return std::isnan(value) ? ExtensionValue{std::monostate{}} : ExtensionValue{value}; }
} // namespace

ExtensionTable fieldCrossingExtension(const FieldCrossingStoreInfo& info)
{
    auto inputs = Json::parse(info.inputs.empty() ? std::string("{}") : info.inputs);
    if (!inputs.is_object()) throw std::invalid_argument("field crossing inputs must be a JSON object");
    ExtensionTable table;
    table.name = kFieldCrossingTable;
    table.extension = kFieldCrossingExtension;
    table.formatVersion = kFieldCrossingFormat;
    table.provisioning = Json{{"inputs", std::move(inputs)}, {"units", "level-0 voxels"}, {"crossings", info.crossings},
                              {"sides", "a: scaffold fiber, b: traced fiber"}}.dump();
    // The two fibers again as columns: an edge's endpoints are an unordered pair.
    table.columns = {{"crossing_uuid", Type::Blob},  {"scaffold_fiber", Type::Blob}, {"traced_fiber", Type::Blob},
                     {"scaffold_version", Type::Integer},
                     {"scaffold_family", Type::Integer}, {"traced_family", Type::Integer},
                     {"arc_scaffold", Type::Real},   {"arc_traced", Type::Real},
                     {"scaffold_x", Type::Real}, {"scaffold_y", Type::Real}, {"scaffold_z", Type::Real},
                     {"traced_x", Type::Real},   {"traced_y", Type::Real},   {"traced_z", Type::Real},
                     {"sign", Type::Integer},        {"transport", Type::Integer, true},
                     {"filtered", Type::Integer},    {"parallel", Type::Integer},
                     {"distance", Type::Real, true}, {"closest_distance", Type::Real}};
    table.primaryKey = {"crossing_uuid"};
    table.keySpace = "edges";
    return table;
}

InitialImportResult writeFieldCrossingStore(const std::filesystem::path& destination, std::span<const FieldCrossingRow> rows,
                                            FieldCrossingStoreInfo info, const size_t workers)
{
    std::vector<detail::EdgeUuid> ids(rows.size());
    std::vector<std::pair<detail::EdgeUuid, detail::EdgeUuid>> ends(rows.size());
    parallelFor(rows.size(), workers, [&](size_t i) {
        const auto& row = rows[i];
        ids[i] = detail::parseUuid(row.crossing);
        ends[i] = {detail::parseUuid(row.scaffoldFiber), detail::parseUuid(row.tracedFiber)};
        if (ends[i].first == ends[i].second) throw std::invalid_argument("field crossing has one fiber at both ends");
        if (row.sign < -1 || row.sign > 1) throw std::invalid_argument("field crossing sign must be -1, 0 or +1");
    });
    info.crossings = int64_t(rows.size());
    detail::EdgeTableWriteOptions options;
    options.workers = workers;
    options.author = "field-crossings";
    options.kind = "crossing";
    return detail::writeEdgeTableStore(destination, ids, fieldCrossingExtension(info),
        [&](size_t i) { return ends[i]; },
        [&](size_t i) {
            const auto& r = rows[i];
            return ExtensionRow{std::vector<uint8_t>(ids[i].begin(), ids[i].end()),
                std::vector<uint8_t>(ends[i].first.begin(), ends[i].first.end()),
                std::vector<uint8_t>(ends[i].second.begin(), ends[i].second.end()), r.scaffoldVersion,
                r.scaffoldFamily, r.tracedFamily, r.arcScaffold, r.arcTraced,
                r.pointScaffold[0], r.pointScaffold[1], r.pointScaffold[2], r.pointTraced[0], r.pointTraced[1], r.pointTraced[2],
                r.sign, r.hasTransport ? ExtensionValue{r.transport} : ExtensionValue{std::monostate{}},
                int64_t(r.filtered), int64_t(r.parallel), realOrNull(r.distance), r.closestDistance};
        },
        options);
}

FieldCrossingStoreInfo fieldCrossingStoreInfo(const ObjectCollection& store, const CollectionTxn& txn)
{
    const auto parts = detail::CollectionScanAccess::partitions(store, txn);
    for (const auto& table : detail::edgeTableShape(store, txn, parts, kFieldCrossingTable, kWhat, requireShape))
        if (table) return infoOf(*table);
    throw std::invalid_argument("store has no field crossing table");
}

FieldCrossingColumns readFieldCrossingColumns(const ObjectCollection& store, const CollectionTxn& txn, const size_t workers)
{
    using detail::Statement;
    const auto parts = detail::CollectionScanAccess::partitions(store, txn);
    const auto tables = detail::edgeTableShape(store, txn, parts, kFieldCrossingTable, kWhat, requireShape);
    std::vector<FieldCrossingColumns> data(parts.size());
    const auto integer = [](const Statement& row, int column) {
        if (sqlite3_column_type(row.value, column) != SQLITE_INTEGER) throw std::invalid_argument("field crossing integer column is not one");
        return row.i64(column);
    };
    const auto real = [](const Statement& row, int column) {
        const auto type = sqlite3_column_type(row.value, column);
        if (type == SQLITE_NULL) return std::numeric_limits<double>::quiet_NaN();
        if (type != SQLITE_FLOAT && type != SQLITE_INTEGER) throw std::invalid_argument("field crossing real column is not a number");
        return row.f64(column);
    };
    detail::readEdgeTableRows(store, txn, parts, tables, kFieldCrossingTable, kColumns, "crossing", kWhat, workers,
        [&](size_t, size_t) {},
        [&](size_t n, const Statement& edges, const Statement& rows) {
            auto& out = data[n];
            const auto id = detail::edgeUuidAt(rows, 0, kWhat), scaffold = detail::edgeUuidAt(rows, 1, kWhat),
                       traced = detail::edgeUuidAt(rows, 2, kWhat);
            const auto a = detail::edgeUuidAt(edges, 1, kWhat), b = detail::edgeUuidAt(edges, 2, kWhat);
            if (!((a == scaffold && b == traced) || (a == traced && b == scaffold)))
                throw std::invalid_argument("field crossing edge does not join its row's fibers");
            out.crossing.insert(out.crossing.end(), id.begin(), id.end());
            out.scaffoldFiber.insert(out.scaffoldFiber.end(), scaffold.begin(), scaffold.end());
            out.tracedFiber.insert(out.tracedFiber.end(), traced.begin(), traced.end());
            out.scaffoldVersion.push_back(integer(rows, 3));
            out.scaffoldFamily.push_back(integer(rows, 4));
            out.tracedFamily.push_back(integer(rows, 5));
            out.arcScaffold.push_back(real(rows, 6));
            out.arcTraced.push_back(real(rows, 7));
            for (int k = 0; k < 3; ++k) out.pointScaffold.push_back(real(rows, 8 + k));
            for (int k = 0; k < 3; ++k) out.pointTraced.push_back(real(rows, 11 + k));
            out.sign.push_back(integer(rows, 14));
            const bool transport = sqlite3_column_type(rows.value, 15) != SQLITE_NULL;
            out.hasTransport.push_back(transport);
            out.transport.push_back(transport ? integer(rows, 15) : 0);
            out.filtered.push_back(uint8_t(integer(rows, 16) != 0));
            out.parallel.push_back(uint8_t(integer(rows, 17) != 0));
            out.distance.push_back(real(rows, 18));
            out.closestDistance.push_back(real(rows, 19));
            ++out.rows;
        });
    FieldCrossingColumns result;
    for (const auto& part : data) result.rows += part.rows;
    for (const auto& table : tables)
        if (table && infoOf(*table).crossings != int64_t(result.rows))
            throw std::invalid_argument("field crossing store does not hold the rows it declares");
    const auto append = [](auto& to, auto& from) { to.insert(to.end(), from.begin(), from.end()); from = {}; };
    for (auto& part : data) {
        append(result.crossing, part.crossing); append(result.scaffoldFiber, part.scaffoldFiber);
        append(result.tracedFiber, part.tracedFiber); append(result.scaffoldVersion, part.scaffoldVersion);
        append(result.scaffoldFamily, part.scaffoldFamily); append(result.tracedFamily, part.tracedFamily);
        append(result.sign, part.sign); append(result.transport, part.transport);
        append(result.hasTransport, part.hasTransport); append(result.filtered, part.filtered);
        append(result.parallel, part.parallel); append(result.arcScaffold, part.arcScaffold);
        append(result.arcTraced, part.arcTraced); append(result.pointScaffold, part.pointScaffold);
        append(result.pointTraced, part.pointTraced); append(result.distance, part.distance);
        append(result.closestDistance, part.closestDistance);
    }
    return result;
}
} // namespace vc::objects
