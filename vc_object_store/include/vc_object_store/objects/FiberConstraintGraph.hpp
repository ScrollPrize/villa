#pragma once
#include "vc_object_store/objects/ObjectCollection.hpp"
#include "vc_object_store/objects/FiberImportExtension.hpp"
#include <optional>
#include <span>

namespace vc::objects {
using FiberGraphUuid = std::array<unsigned char,16>;
struct CompactFiberConstraint {
    FiberGraphUuid uuid{},a{},b{};
    size_t runtimeIndex=0;
    std::array<double,3> normalA{},normalB{},connector{};
    double arcA=0,arcB=0,windingDistance=0;
    bool parallel=false,validA=false,validB=false,validConnector=false;
    size_t measurementPartition=0;
};
struct FiberGraphNodeColumn {
    FiberGraphUuid uuid{};
    double length=0;
};
struct FiberGraphColumns {
    std::string volume;
    size_t nodes=0,events=0;
    std::unique_ptr<FiberGraphUuid[]> fiberUuids,edgeUuids;
    std::unique_ptr<double[]> lengths;
    std::unique_ptr<int64_t[]> eventIds;
    std::unique_ptr<std::array<int64_t,2>[]> endpoints;
    std::unique_ptr<std::array<double,2>[]> arcs;
    std::unique_ptr<std::array<double,3>[]> normalA,normalB,connector;
    std::unique_ptr<double[]> distance;
    std::unique_ptr<uint8_t[]> parallel,validA,validB,validConnector;
};
// Numeric projection only. Output is UUID ordered and gets dense runtime indices;
// source indices/endpoint XYZ are not part of the compact persisted format.
std::vector<CompactFiberConstraint> readCompactFiberConstraintGraph(
    const ObjectCollection&,const CollectionTxn&,size_t workers=32,
    const std::function<void(const char*,size_t,size_t)>& progress={});
// One coherent numeric snapshot, including the extraction-selected fibers and
// their lengths in the measurement frame. UUID joins and all corpus loops are
// native; endpoints are dense indices, never repeated UUID text columns.
FiberGraphColumns readFiberGraphColumns(const ObjectCollection&,const CollectionTxn&,size_t workers=32,
    const std::function<void(const char*,size_t,size_t)>& progress={});
// Edge UUIDs [from, to); no `to` is unbounded above.
struct FiberGraphUuidRange {FiberGraphUuid from{};std::optional<FiberGraphUuid> to;};
// readFiberGraphColumns one edge-UUID range at a time, so a caller that
// consumes the events range by range holds one range's rows, not the graph's:
// `fibers` first receives the graph's fibers (nodes, fiberUuids, lengths,
// volume; no events), then `events` each range's events in turn (UUID order,
// eventIds continuing those of the ranges before, endpoints indexing the
// fibers; no fiber columns). The ranges must be ordered and disjoint, only the
// last unbounded; together they cover what the caller wants read. Without
// `lengths` the fibers' lengths are NaN (their geometry is not read).
void readFiberGraphColumnRanges(const ObjectCollection&,const CollectionTxn&,std::span<const FiberGraphUuidRange> ranges,
    bool lengths,size_t workers,const std::function<void(FiberGraphColumns&&)>& fibers,
    const std::function<void(FiberGraphColumns&&)>& events,
    const std::function<void(const char*,size_t,size_t)>& progress={});
// Stream original rows only when a caller needs to publish modified measurements.
// Visitor calls are concurrent, batches bounded, and winning overlay rows only.
using FiberMeasurementBatch = std::vector<std::pair<size_t,ExtensionRow>>;
std::function<void()> prepareFiberConstraintMeasurementScan(const ObjectCollection&,const CollectionTxn&,
    std::span<const CompactFiberConstraint>,size_t workers,
    const std::function<void(FiberMeasurementBatch&&)>&);
FiberGraphUuid fiberGraphUuid(const std::string&);
std::string fiberGraphUuid(const FiberGraphUuid&);
std::unique_ptr<uint8_t[]> fiberGraphUuidAscii(std::span<const FiberGraphUuid>,size_t workers=32);
// A measured constraint in canonical core-edge endpoint order.
struct FiberConstraintRecord {
    EdgeRecord edge;
    InitialExtensionRow measurement;
    size_t runtimeIndex=0;
    std::string a,b;
    std::array<double,3> normalA{},normalB{},connector{};
    bool parallel=false,validA=false,validB=false,validConnector=false;
    double arcA=0,arcB=0,windingDistance=0;
};
// Bulk scans each core edge kind once, then joins typed measurements in memory.
// No SQLite file assumptions, per-endpoint database queries or JSON parsing.
std::vector<FiberConstraintRecord> readFiberConstraintGraph(
    const ObjectCollection&,const CollectionTxn&);
} // namespace vc::objects
