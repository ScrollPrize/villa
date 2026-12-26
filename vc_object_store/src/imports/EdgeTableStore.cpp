#include "EdgeTableStore.hpp"

#include "vc_object_store/objects/EdgeKinds.hpp"
#include "vc_object_store/objects/imports/ParallelImportStream.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "vc_object_store/Uuid.hpp"
#include "internal/EdgeLayout.hpp"
#include "internal/Extensions.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>

namespace vc::objects::detail {
namespace {
constexpr size_t kTaskRows = 65536;
}

EdgeUuid edgeUuidAt(const Statement& row, int column, const std::string& what)
{
    if (sqlite3_column_type(row.value, column) != SQLITE_BLOB || sqlite3_column_bytes(row.value, column) != 16)
        throw std::invalid_argument(what + " store holds an invalid UUID");
    return row.blob16(column);
}

InitialImportResult writeEdgeTableStore(const std::filesystem::path& destination, std::span<const EdgeUuid> ids,
    const ExtensionTable& table, const std::function<std::pair<EdgeUuid, EdgeUuid>(size_t)>& endpoints,
    const std::function<ExtensionRow(size_t)>& row, const EdgeTableWriteOptions& write)
{
    const size_t rows = ids.size();
    if (!write.workers || write.workers > 32) throw std::invalid_argument("edge table store workers must be in 1..32");
    if (rows > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("too many edges for one store");
    const size_t tasks = (rows + kTaskRows - 1) / kTaskRows;
    // Rows are emitted in identity order. Both tables are keyed by it, so every shard's writer appends near the
    // end of its B-trees instead of inserting at random pages (name UUIDs are uniform).
    std::vector<uint32_t> order(rows);
    {
        std::array<size_t, 257> bucket{};
        for (const auto& id : ids) ++bucket[size_t(id[0]) + 1];
        for (size_t i = 0; i < 256; ++i) bucket[i + 1] += bucket[i];
        auto next = bucket;
        for (size_t i = 0; i < rows; ++i) order[next[ids[i][0]]++] = uint32_t(i);
        parallelFor(256, write.workers, [&](size_t byte) {
            std::sort(order.begin() + bucket[byte], order.begin() + bucket[byte + 1],
                      [&](uint32_t left, uint32_t right) { return ids[left] < ids[right]; });
        });
    }
    for (size_t i = 1; i < rows; ++i)
        if (ids[order[i]] == ids[order[i - 1]]) throw std::invalid_argument("edge table store: two edges share an identity");

    InitialImportOptions options;
    options.store.author = write.author;
    options.store.edgeColumns = std::vector<std::string>{}; // slim: uuid, endpoints, kind
    options.store.edgeAdjacencyIndex = false;
    options.shards.resize(write.workers);
    // No objects are stored, but shards still need disjoint ID reservations.
    const auto stride = std::numeric_limits<int64_t>::max() / int64_t(write.workers);
    for (size_t i = 0; i < write.workers; ++i) options.shards[i].objectIds = {1 + int64_t(i) * stride, int64_t(i + 1) * stride};
    options.extensions = {table};
    options.edges.sqlBatchRows = std::max<size_t>(1, write.sqlBatchRows);
    PackedStoreOptions packed;
    if (write.memoryFirst) {
        packed.disposableBulk = true; packed.memoryFirst = true; packed.backgroundFlush = false;
        packed.residentBytes = write.residentBytes;
    }
    options.packed = packed;

    imports::ParallelImportOptions queues;
    queues.shards = write.workers;
    queues.readers = write.workers;
    queues.batchRows = 4096;
    imports::ParallelImportStream stream(queues);
    std::atomic<size_t> emitted{0};
    stream.start(0, tasks, {}, [&](size_t, size_t task, imports::EdgeEmitter& emitter) {
        const size_t begin = task * kTaskRows, end = std::min(rows, begin + kTaskRows);
        for (size_t slot = begin; slot < end; ++slot) {
            const size_t i = order[slot];
            const auto [a, b] = endpoints(i);
            InitialCollectionEdge edge;
            edge.record.uuid = formatUuid(ids[i]);
            edge.record.kind = write.kind;
            edge.record.aUuid = formatUuid(a);
            edge.record.bUuid = formatUuid(b);
            edge.a = {"", edge.record.aUuid};
            edge.b = {"", edge.record.bUuid};
            edge.extensions.push_back({table.name, row(i), {}});
            const auto bytes = sizeof(InitialCollectionEdge) + edge.record.uuid.size() + edge.record.aUuid.size() * 2
                + edge.record.bUuid.size() * 2 + extensionPayloadBytes(edge.extensions);
            const auto uuid = edge.record.uuid;
            emitter.emit(std::move(edge), bytes, uuid);
        }
        emitted.fetch_add(end - begin);
    });
    options.beforePublish = [&] {
        stream.finish();
        if (emitted.load() != rows) throw std::runtime_error("edge table store import lost rows");
    };
    try {
        return importInitialCollection(destination, options, [](size_t, InitialShardImport&) {},
            [&](size_t shard, InitialShardImport& writer) {
                writer.importEdges([&](std::vector<InitialCollectionEdge>& batch) {
                    return stream.popEdges(shard, batch, [&] { writer.checkCancelled(); });
                });
            });
    } catch (...) {
        stream.fail(std::current_exception());
        throw;
    }
}

std::vector<std::optional<ExtensionTableInfo>> edgeTableShape(const ObjectCollection& store, const CollectionTxn& txn,
    const std::vector<CollectionScanPartition>& parts, const std::string& table, const std::string& what,
    const std::function<void(const ExtensionTableInfo&)>& check)
{
    if (!store.supportsTrustedGeometryReads(txn)) throw std::invalid_argument(what + " store must be sealed and history-off");
    const auto members = store.members();
    size_t roots = 0;
    for (const auto& member : members) {
        if (member.storeUuid != members.front().storeUuid)
            throw std::invalid_argument(what + " store must not reference other stores");
        roots += !member.partition;
    }
    if (roots != 1 || parts.size() != members.size())
        throw std::invalid_argument(what + " store must be one root with its own partitions");
    // A store of several shards has a manifest-only root, which holds no table and no rows; a store of one shard
    // is its own root. Every data shard carries the table, and in a store of several each owns exactly the edges
    // whose UUID hashes to it: the importer's routing, which is what makes an edge found in its shard the only
    // one of that UUID.
    const size_t shards = parts.size() == 1 ? 1 : parts.size() - 1;
    std::vector<std::optional<ExtensionTableInfo>> tables(parts.size());
    const ExtensionTableInfo* first = nullptr;
    std::vector<unsigned char> owned(shards, 0);
    for (size_t n = 0; n < parts.size(); ++n) {
        tables[n] = extensionTable(parts[n].db, table);
        if (parts.size() > 1 && !parts[n].member.partition) {
            Statement count(parts[n].db, "SELECT count(*) FROM edges");
            count.row();
            if (tables[n] || count.i64(0) != 0)
                throw std::invalid_argument(what + " store of several shards must have a manifest-only root");
            continue;
        }
        if (!tables[n]) throw std::invalid_argument("store has no " + what + " table in every data shard");
        check(*tables[n]);
        if (parts.size() > 1) {
            const KeyRoute* route = nullptr;
            size_t routes = 0;
            for (const auto& candidate : parts[n].uuidRoutes)
                if (candidate.keySpace == "edges.uuid") { route = &candidate; ++routes; }
            if (routes != 1 || route->divisor != shards || route->remainder >= shards || owned[route->remainder]++)
                throw std::invalid_argument(what + " shards must be routed by edge UUID, each owning one residue");
        }
        if (first && (first->provisioning != tables[n]->provisioning || first->basedOn != tables[n]->basedOn))
            throw std::invalid_argument(what + " shards disagree on their provisioning");
        if (!first) first = &*tables[n];
    }
    if (!first) throw std::invalid_argument("store has no " + what + " table");
    return tables;
}

void readEdgeTableRows(const ObjectCollection&, const CollectionTxn&, const std::vector<CollectionScanPartition>& parts,
    const std::vector<std::optional<ExtensionTableInfo>>& tables, const std::string& table, const std::string& columns,
    const std::string& kind, const std::string& what, size_t workers,
    const std::function<void(size_t shard, size_t edges)>& expected,
    const std::function<void(size_t shard, const Statement& edges, const Statement& rows)>& visit)
{
    if (!workers) throw std::invalid_argument(what + " read workers must be positive");
    const auto code = edgeKindCode(kind);
    // One worker per pinned connection; nothing else uses the collection meanwhile.
    parallelFor(parts.size(), workers, [&](size_t n) {
        if (!tables[n]) return;
        auto* db = parts[n].db;
        Statement count(db, "SELECT count(*) FROM edges");
        count.row();
        expected(n, size_t(count.i64(0)));
        // Both tables are keyed by the edge UUID: walk them together, so a row missing on either side is seen
        // (a join would hide it).
        Statement edges(db, "SELECT uuid,a_uuid,b_uuid,kind," + edgeReadColumn(db, "state") + " FROM edges ORDER BY uuid");
        const auto key = columns.substr(0, columns.find(','));
        Statement rows(db, "SELECT " + columns + " FROM " + table + " ORDER BY " + key);
        for (;;) {
            const bool edge = edges.row(), row = rows.row();
            if (edge != row) throw std::invalid_argument(what + " edges and rows do not correspond");
            if (!edge) break;
            const auto id = edgeUuidAt(edges, 0, what);
            if (edgeUuidAt(rows, 0, what) != id) throw std::invalid_argument(what + " edges and rows do not correspond");
            if (sqlite3_column_type(edges.value, 3) != SQLITE_INTEGER || edges.i64(3) != code || edges.i64(4) != 0)
                throw std::invalid_argument(what + " store holds an edge that is no active " + kind);
            const auto hash = util::uuidHash64(id);
            for (const auto& route : parts[n].uuidRoutes)
                if (route.keySpace == "edges.uuid" && hash % route.divisor != route.remainder)
                    throw std::invalid_argument(what + " edge is in another shard than its UUID routes to");
            visit(n, edges, rows);
        }
    });
}

} // namespace vc::objects::detail
