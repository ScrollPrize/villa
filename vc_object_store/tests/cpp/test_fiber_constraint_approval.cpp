// Approval of a measured crossing: its rows name the crossing by its identity
// and nothing else of it, and a later row supersedes (revokes) an earlier one.
#include "TestSupport.hpp"
#include "vc_object_store/objects/FiberConstraintApprovalExtension.hpp"
#include "vc_object_store/objects/ObjectStore.hpp"

#include <algorithm>
#include <array>
#include <iostream>

using namespace vc::objects;
namespace {
using State = FiberConstraintApprovalState;

const std::string crossing = "50000000-0000-4000-8000-000000000001";
const std::string otherCrossing = "50000000-0000-4000-8000-000000000002";

void rowsAndValidation()
{
    const auto row = approveFiberConstraint(crossing, FiberConstraintDistance::Direct, "alice",
                                            "2026-11-17T10:00:00Z", "host-a");
    require(row.crossingUuid == crossing, "an approval names its crossing");
    require(row.state == State::Approved && !row.supersedes, "a fresh approval supersedes nothing");
    require(row.approvalUuid == row.rowUuid, "the first row of an approval names the event");

    const auto encoded = fiberConstraintApprovalRow(row);
    require(encoded.size() == fiberConstraintApprovalTable().columns.size(), "a row fills every column");
    require(decodeFiberConstraintApprovalRow(encoded) == row, "a row round-trips through the table");

    const auto revoked = revokeFiberConstraintApproval(row, "bob", "2026-11-17T11:00:00Z");
    require(revoked.state == State::Revoked && revoked.supersedes == row.rowUuid, "a revocation supersedes its row");
    require(revoked.approvalUuid == row.approvalUuid, "a revocation keeps the approval event");
    require(revoked.crossingUuid == crossing, "a revocation names the same crossing");
    require(decodeFiberConstraintApprovalRow(fiberConstraintApprovalRow(revoked)) == revoked,
            "a revocation round-trips through the table");

    // The live set: the approval until it is revoked, then nothing.
    const std::array<FiberConstraintApproval, 1> one{row};
    require(liveFiberConstraintApprovals(one).size() == 1, "an unrevoked approval is live");
    const std::array<FiberConstraintApproval, 2> both{row, revoked};
    require(liveFiberConstraintApprovals(both).empty(), "a revoked approval is not live");

    auto broken = row;
    broken.crossingUuid.clear();
    mustFail([&] { fiberConstraintApprovalRow(broken); });
    broken = row;
    broken.author.clear();
    mustFail([&] { fiberConstraintApprovalRow(broken); });
    broken = row;
    broken.distance = FiberConstraintDistance(0);
    mustFail([&] { fiberConstraintApprovalRow(broken); });
    broken = revoked;
    broken.supersedes.reset();
    mustFail([&] { fiberConstraintApprovalRow(broken); });
    mustFail([&] { approveFiberConstraint("", FiberConstraintDistance::Direct, "alice", "2026-11-17T10:00:00Z", "h"); });
}

void storeRoundTrip()
{
    TemporaryDirectory directory;
    const auto path = (directory.path / "constraints.vcobj").string();
    const auto row = approveFiberConstraint(crossing, FiberConstraintDistance::Distant, "alice",
                                            "2026-11-17T10:00:00Z", "host-a");
    const auto revoked = revokeFiberConstraintApproval(row, "bob", "2026-11-17T11:00:00Z");
    const auto other = approveFiberConstraint(otherCrossing, FiberConstraintDistance::Direct, "alice",
                                              "2026-11-17T10:00:00Z", "host-a");
    {
        OpenOptions options;
        options.author = "test";
        auto store = ObjectStore::create(path, options);
        auto txn = store.write();
        store.createExtensionTable(txn, fiberConstraintApprovalTable());
        const std::array<ExtensionRow, 3> rows{fiberConstraintApprovalRow(row), fiberConstraintApprovalRow(revoked),
                                               fiberConstraintApprovalRow(other)};
        store.appendExtensionRows(txn, kFiberConstraintApprovalTable, rows);
        txn.commit();
    }
    OpenOptions options;
    options.readOnly = true;
    auto store = ObjectStore::open(path, options);
    const auto txn = store.read();
    const LocalStoreReader reader(store, txn);
    const auto read = readFiberConstraintApprovals(reader);
    require(read.size() == 3, "every row comes back");
    require(std::any_of(read.begin(), read.end(), [&](const auto& entry) { return entry == row; }),
            "the approval row round-trips through the store");
    const auto live = liveFiberConstraintApprovals(read);
    require(live.size() == 1 && live.front() == other, "the revocation wins after a reread; the other crossing stays");
}
} // namespace

int main() try
{
    rowsAndValidation();
    storeRoundTrip();
    std::cout << "fiber constraint approval tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
