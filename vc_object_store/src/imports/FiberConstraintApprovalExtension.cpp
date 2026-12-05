#include "vc_object_store/objects/FiberConstraintApprovalExtension.hpp"

#include "vc_object_store/Uuid.hpp"
#include "vc_object_store/objects/ObjectStore.hpp"
#include "vc_object_store/objects/StoreReader.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace vc::objects {
namespace {
using Type = ExtensionType;
ExtensionColumn required(const char* name, Type type) { return {name, type, false}; }
ExtensionColumn optional(const char* name, Type type) { return {name, type, true}; }

int64_t integer(const ExtensionValue& value, const char* what)
{
    const auto* number = std::get_if<int64_t>(&value);
    if (!number) throw std::invalid_argument(std::string("fiber constraint approval: invalid ") + what);
    return *number;
}
std::string text(const ExtensionValue& value, const char* what)
{
    const auto* string = std::get_if<std::string>(&value);
    if (!string) throw std::invalid_argument(std::string("fiber constraint approval: invalid ") + what);
    return *string;
}
std::optional<std::string> optionalText(const ExtensionValue& value, const char* what)
{
    if (std::holds_alternative<std::monostate>(value)) return std::nullopt;
    return text(value, what);
}
std::string blobText(const ExtensionValue& value, const char* what)
{
    if (std::holds_alternative<std::monostate>(value))
        throw std::invalid_argument(std::string("fiber constraint approval: missing ") + what);
    return extensionUuid(value);
}
std::optional<std::string> optionalBlobText(const ExtensionValue& value, const char* what)
{
    if (std::holds_alternative<std::monostate>(value)) return std::nullopt;
    return blobText(value, what);
}
ExtensionValue optionalUuid(const std::optional<std::string>& value)
{
    if (!value) return std::monostate{};
    return extensionUuid(*value);
}
ExtensionValue optionalString(const std::optional<std::string>& value)
{
    if (!value) return std::monostate{};
    return *value;
}
void validateApproval(const FiberConstraintApproval& row)
{
    if (row.state != FiberConstraintApprovalState::Approved && row.state != FiberConstraintApprovalState::Revoked)
        throw std::invalid_argument("fiber constraint approval: invalid state");
    if (row.distance != FiberConstraintDistance::Direct && row.distance != FiberConstraintDistance::Distant)
        throw std::invalid_argument("fiber constraint approval: invalid distance");
    if (row.crossingUuid.empty()) throw std::invalid_argument("fiber constraint approval: the crossing is required");
    if (row.rowUuid.empty() || row.approvalUuid.empty())
        throw std::invalid_argument("fiber constraint approval: row and approval identities are required");
    if (row.author.empty() || row.approvedAt.empty())
        throw std::invalid_argument("fiber constraint approval: author and time required");
    if (row.state == FiberConstraintApprovalState::Revoked && !row.supersedes)
        throw std::invalid_argument("fiber constraint approval: revocation must supersede a row");
    if (row.supersedes && *row.supersedes == row.rowUuid)
        throw std::invalid_argument("fiber constraint approval: row supersedes itself");
}

} // namespace

ExtensionTable fiberConstraintApprovalTable()
{
    ExtensionTable table;
    table.name = kFiberConstraintApprovalTable;
    table.extension = kFiberConstraintApprovalExtension;
    table.formatVersion = kFiberConstraintApprovalFormat;
    table.provisioning = R"({"crossing":"ext_fiber_pair_crossings.crossing_uuid",)"
                         R"("states":{"approved":1,"revoked":2},"distances":{"direct":1,"distant":2}})";
    table.keySpace = "objects";
    table.versioned = false;
    table.columns = {required("crossing_uuid", Type::Blob), required("row_uuid", Type::Blob),
                     required("approval_uuid", Type::Blob), required("state", Type::Integer),
                     required("distance", Type::Integer),   optional("supersedes", Type::Blob),
                     required("author", Type::Text),        required("approved_at", Type::Text),
                     required("host", Type::Text),          optional("changed_by", Type::Text),
                     optional("changed_at", Type::Text)};
    table.primaryKey = {"crossing_uuid", "row_uuid"};
    table.indexes = {{{"approval_uuid"}, false}};
    return table;
}

ExtensionRow fiberConstraintApprovalRow(const FiberConstraintApproval& row)
{
    validateApproval(row);
    return {extensionUuid(row.crossingUuid),
            extensionUuid(row.rowUuid),
            extensionUuid(row.approvalUuid),
            int64_t(row.state),
            int64_t(row.distance),
            optionalUuid(row.supersedes),
            row.author,
            row.approvedAt,
            row.host,
            optionalString(row.changedBy),
            optionalString(row.changedAt)};
}

FiberConstraintApproval decodeFiberConstraintApprovalRow(const ExtensionRow& values)
{
    if (values.size() != fiberConstraintApprovalTable().columns.size())
        throw std::invalid_argument("fiber constraint approval: unexpected column count");
    FiberConstraintApproval row;
    row.crossingUuid = blobText(values[0], "crossing uuid");
    row.rowUuid = blobText(values[1], "row uuid");
    row.approvalUuid = blobText(values[2], "approval uuid");
    row.state = FiberConstraintApprovalState(integer(values[3], "state"));
    row.distance = FiberConstraintDistance(integer(values[4], "distance"));
    row.supersedes = optionalBlobText(values[5], "supersedes");
    row.author = text(values[6], "author");
    row.approvedAt = text(values[7], "approved_at");
    row.host = text(values[8], "host");
    row.changedBy = optionalText(values[9], "changed_by");
    row.changedAt = optionalText(values[10], "changed_at");
    validateApproval(row);
    return row;
}

FiberConstraintApproval approveFiberConstraint(const std::string& crossingUuid, FiberConstraintDistance distance,
                                               const std::string& author, const std::string& approvedAt,
                                               const std::string& host)
{
    FiberConstraintApproval row;
    row.crossingUuid = crossingUuid;
    row.rowUuid = util::newUuid();
    row.approvalUuid = row.rowUuid;
    row.state = FiberConstraintApprovalState::Approved;
    row.distance = distance;
    row.author = author;
    row.approvedAt = approvedAt;
    row.host = host;
    validateApproval(row);
    return row;
}

FiberConstraintApproval revokeFiberConstraintApproval(const FiberConstraintApproval& live,
                                                      const std::string& changedBy, const std::string& now)
{
    FiberConstraintApproval row = live;
    row.rowUuid = util::newUuid();
    row.state = FiberConstraintApprovalState::Revoked;
    row.supersedes = live.rowUuid;
    row.changedBy = changedBy;
    row.changedAt = now;
    validateApproval(row);
    return row;
}

std::vector<FiberConstraintApproval> liveFiberConstraintApprovals(std::span<const FiberConstraintApproval> rows)
{
    std::set<std::string> superseded;
    for (const auto& row : rows)
        if (row.supersedes) superseded.insert(*row.supersedes);
    std::vector<FiberConstraintApproval> live;
    for (const auto& row : rows)
        if (row.state == FiberConstraintApprovalState::Approved && !superseded.count(row.rowUuid))
            live.push_back(row);
    std::sort(live.begin(), live.end(), [](const auto& a, const auto& b) { return a.rowUuid < b.rowUuid; });
    return live;
}

std::vector<FiberConstraintApproval> readFiberConstraintApprovals(const StoreReader& reader)
{
    std::vector<FiberConstraintApproval> rows;
    if (!reader.status().extensionsPresent) return rows;
    try {
        reader.scanExtensionRows(kFiberConstraintApprovalTable, [&](const ExtensionRow& row) {
            rows.push_back(decodeFiberConstraintApprovalRow(row));
            return true;
        });
    } catch (const std::invalid_argument&) {
        // No such table in this store: nothing approved.
        rows.clear();
    }
    return rows;
}

} // namespace vc::objects
