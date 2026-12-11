#pragma once
// A sealed, history-off store of edges that each carry one row of one extension table, written by the sharded
// streaming initial importer and read back per shard in parallel: what TrackCrossingStore and FieldCrossingStore
// are made of (private to vc_object_store).
//
// Every edge has a caller-chosen identity (16 bytes, uniform: a name UUID), names two endpoints of another store
// (trusted construction resolves nothing) and is routed to its shard by that identity. Rows are written in
// identity order, so every shard appends near the end of its B-trees.
#include "vc_object_store/objects/InitialImport.hpp"
#include "internal/CollectionReads.hpp"
#include "internal/Sqlite.hpp"

#include <array>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vc::objects::detail {

using EdgeUuid = std::array<unsigned char, 16>;

struct EdgeTableWriteOptions {
    size_t workers = 8;        // destination shards and writers (1..32)
    size_t sqlBatchRows = 1;   // core-edge rows per INSERT statement
    bool memoryFirst = false;  // keep the output in memory until publication (`residentBytes` a hard budget)
    size_t residentBytes = size_t(4) << 30;
    std::string author;        // the store's author
    std::string kind;          // every edge's kind
};

// Writes `ids.size()` edges with their rows of `table` into a new store at `destination` and publishes it
// atomically (nothing when it fails). `endpoints(i)` gives edge i's two endpoints, `row(i)` its table row (the
// first column is the edge's identity). Both are called from the import's reader threads.
InitialImportResult writeEdgeTableStore(const std::filesystem::path& destination, std::span<const EdgeUuid> ids,
    const ExtensionTable& table, const std::function<std::pair<EdgeUuid, EdgeUuid>(size_t)>& endpoints,
    const std::function<ExtensionRow(size_t)>& row, const EdgeTableWriteOptions&);

// The data shards' descriptors of `table`, in partition order (nullopt: the manifest-only root of a multi-shard
// store). Rejects every collection that is not exactly one such store; `check` rejects a descriptor of another
// format. `what` names the store kind in the errors.
std::vector<std::optional<ExtensionTableInfo>> edgeTableShape(const ObjectCollection&, const CollectionTxn&,
    const std::vector<CollectionScanPartition>&, const std::string& table, const std::string& what,
    const std::function<void(const ExtensionTableInfo&)>& check);

// Walks every data shard's edges and its rows of `table` together, in identity order, on up to `workers`
// threads (one per shard): `visit(shard, edges, rows)` for each edge, after checking that every edge has its row
// and the other way round, that it is an active edge of `kind` and that it lies in the shard its identity routes
// to. `edges` selects uuid, a_uuid, b_uuid; `rows` selects `columns` of the table (the identity first). `expected`
// is called once per shard with its edge count, before the walk.
void readEdgeTableRows(const ObjectCollection&, const CollectionTxn&, const std::vector<CollectionScanPartition>&,
    const std::vector<std::optional<ExtensionTableInfo>>& tables, const std::string& table, const std::string& columns,
    const std::string& kind, const std::string& what, size_t workers,
    const std::function<void(size_t shard, size_t edges)>& expected,
    const std::function<void(size_t shard, const Statement& edges, const Statement& rows)>& visit);

// A 16-byte identity of a row's column, refused unless it is one.
EdgeUuid edgeUuidAt(const Statement&, int column, const std::string& what);

} // namespace vc::objects::detail
