#pragma once
#include "vc_object_store/objects/FiberImportExtension.hpp"
#include <map>
#include <array>
#include <optional>
#include <span>
#include <string>

namespace vc::objects {
class ObjectCollection;
class CollectionTxn;

// All are optional: requesting a definition does not create tables. Importers
// create only sources/constraints; solve writers create the tables they use.
enum class FiberGraphTable {
    Runs, Inputs, FiberResults, Samples, Hypotheses, Widths, Positions,
    ConstraintResults, Metrics,
    // One row per violated constraint of a winding run, and the fiber
    // stretches its shortest cycle runs along. Written by scaffold solves so
    // every reader, Python included, gets the same ranking.
    Residuals, ResidualPieces,
    // Every constraint a winding run was asked to satisfy, with what the run
    // made of it: enough to analyse the run's relations afterwards without
    // assembling them again.
    RunConstraints,
    // Strip samples of a run, their fiber ordinals and spatial cell index
    // (FiberStripSamples.hpp).
    Strips, StripFibers
};
enum class FiberGraphLayer : int64_t { Shared = 0, Intermediate = 1, Final = 2, Refined = 3 };

ExtensionTable fiberGraphSolveTable(FiberGraphTable);
// One field's shared admission rules, also used by native typed-column
// writers which already know the table/column layout and avoid row maps.
void validateFiberGraphField(const ExtensionColumn&,const ExtensionValue&);

// UUID-ordered numeric projection of one immutable run. NULL is represented
// by a validity byte, never by inventing an enabled/sign/winding value.
struct FiberGraphResultColumns {
    static constexpr std::array<const char*,5> names{
        "family","enabled","normal_sign","selected_winding","component"};
    std::vector<std::array<unsigned char,16>> fiberUuids;
    std::vector<std::array<int64_t,5>> integers;
    std::vector<std::array<uint8_t,5>> valid;
};
FiberGraphResultColumns readFiberGraphResultColumns(const ObjectCollection&,const CollectionTxn&,
                                                   const std::string& runUuid);
// The same projection for `fibers` only (a batched key lookup, for sparse readers);
// fibers the run has no row for are absent.
FiberGraphResultColumns readFiberGraphResultColumns(const ObjectCollection&,const CollectionTxn&,
                                                   const std::string& runUuid,
                                                   std::span<const std::array<unsigned char,16>> fibers);
// The one run of `stage` in the store, or `selected` after checking it is a run
// of that stage. Never picks the latest of several: throws std::invalid_argument
// when the choice is missing or ambiguous.
std::string selectFiberGraphRun(const ObjectCollection&,const CollectionTxn&,const std::string& stage,
                                const std::optional<std::string>& selected={});

// Named construction for workflow writers, using the same typed SQL values as
// the batch API. Missing nullable fields become NULL; unknown fields fail.
// For hot bulk paths, the declared column order can be used directly instead.
InitialExtensionRow fiberGraphSolveRow(FiberGraphTable,
    const std::map<std::string, ExtensionValue>& fields);

// Only explicit scalar settings, never a source report or JSON configuration
// tree. Algorithm identifiers go in method; file locations are not stored.
using FiberGraphSetting = std::variant<bool, int64_t, double>;
InitialExtensionRow fiberGraphRunRow(const std::string& runUuid,
    const std::string& stage, const std::string& method,
    const std::map<std::string, FiberGraphSetting>& settings = {});

// A run can use several input stores and earlier runs. Input references are
// typed rows, not lists copied into each physical table's provisioning.
InitialExtensionRow fiberGraphInputRow(const std::string& runUuid,
    const std::string& role, const ExtensionSource& input,
    const std::optional<std::string>& inputRunUuid = {});
} // namespace vc::objects
