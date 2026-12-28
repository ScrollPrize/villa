#pragma once
// Approval of one measured crossing (docs/extensions.md).
//
// A link between two fibers carries its own approval state on the edge
// record. A *measured* constraint - a crossing the extraction found, not an
// annotation - has no record of its own to carry one, so its approval lives
// here: an immutable row naming the crossing by its identity, the crossing
// row's `crossing_uuid` (FiberScaffoldCacheExtension.hpp), and what the
// reviewer stated. Nothing of the crossing is copied: where it lies is the
// crossing row's. Revoking appends a superseding row; live rows of one
// crossing never overlap.
//
// A crossing belongs to the fiber versions it was extracted from. An edit of
// either fiber extracts the pair again, as new crossings with identities of
// their own, so an approval applies exactly while the crossing it names is
// the one the fibers have.
#include "vc_object_store/objects/Extensions.hpp"

#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vc::objects {
class StoreReader;

inline constexpr const char* kFiberConstraintApprovalTable = "ext_fiber_constraint_approval";
inline constexpr const char* kFiberConstraintApprovalExtension = "fiber-constraint-approval";
inline constexpr int64_t kFiberConstraintApprovalFormat = 3;

enum class FiberConstraintApprovalState : int64_t { Approved = 1, Revoked = 2 };
// What an approval of a crossing states about its two fibers: they lie on
// neighbouring sheets (half a winding apart, the smallest separation an H and
// a V fiber can have), or farther apart than that. It says nothing about
// which of the two lies outside: that is the normals' statement.
enum class FiberConstraintDistance : int64_t { Direct = 1, Distant = 2 };

struct FiberConstraintApproval {
    // The crossing approved (ext_fiber_pair_crossings.crossing_uuid).
    std::string crossingUuid;
    // `approvalUuid` names the approval event and is shared by the rows
    // derived from it; `rowUuid` is unique per row.
    std::string rowUuid, approvalUuid;
    FiberConstraintApprovalState state = FiberConstraintApprovalState::Approved;
    FiberConstraintDistance distance = FiberConstraintDistance::Direct;
    std::optional<std::string> supersedes;
    std::string author, approvedAt, host;
    std::optional<std::string> changedBy, changedAt;
    bool operator==(const FiberConstraintApproval&) const = default;
};

ExtensionTable fiberConstraintApprovalTable();
ExtensionRow fiberConstraintApprovalRow(const FiberConstraintApproval&);
FiberConstraintApproval decodeFiberConstraintApprovalRow(const ExtensionRow&);

// A fresh approval row for one crossing.
FiberConstraintApproval approveFiberConstraint(const std::string& crossingUuid, FiberConstraintDistance,
                                               const std::string& author, const std::string& approvedAt,
                                               const std::string& host);
FiberConstraintApproval revokeFiberConstraintApproval(const FiberConstraintApproval& live,
                                                      const std::string& changedBy, const std::string& now);

// Approved rows that no later row supersedes.
std::vector<FiberConstraintApproval> liveFiberConstraintApprovals(std::span<const FiberConstraintApproval>);

// Every row of the table, in primary-key order. A store without the table
// yields nothing.
std::vector<FiberConstraintApproval> readFiberConstraintApprovals(const StoreReader&);
} // namespace vc::objects
