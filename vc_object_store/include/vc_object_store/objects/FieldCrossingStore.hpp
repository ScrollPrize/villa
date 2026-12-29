#pragma once
// The crossings between a scaffold's fibers and the fibers of a traced volume, as a store of their own: one edge
// per crossing (scaffold fiber -> traced fiber, its identity the crossing's) with one measurement row, built with
// the sharded streaming initial importer and read back per shard in parallel as columns - the same machinery as
// TrackCrossingStore.hpp.
//
// A scaffold solve's field comparison finds them (vc/fiber_graph/ScaffoldFieldComparison.hpp,
// `field_comparison.crossings_store`); a classifier reads them from here, and an override names them by identity.
// The store holds NO objects: its edges name fibers of the scaffold and the traced stores by UUID. `inputs` states
// what decided them (the scaffold snapshot, the traced sign store, the search); it is provenance.
//
// `sign` +1 puts the scaffold fiber inside (the crossing's signed order under the scaffold run's normals and signs
// and the volume's signed strip normals); `transport` is the whole-fiber transport of the scaffold -> traced step;
// `distance` is the separation as measured (NaN: none), which a classifier solve does not read.
#include "vc_object_store/objects/InitialImport.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace vc::objects {
inline constexpr const char* kFieldCrossingExtension = "field-crossings";
inline constexpr const char* kFieldCrossingTable = "ext_field_crossings";
inline constexpr int kFieldCrossingFormat = 1;

using FieldCrossingUuid = std::array<unsigned char, 16>;

struct FieldCrossingRow {
    std::string crossing, scaffoldFiber, tracedFiber;  // UUIDs
    int64_t scaffoldVersion = 0;
    int64_t scaffoldFamily = 0, tracedFamily = 0;  // 0 H, 1 V
    double arcScaffold = 0, arcTraced = 0;
    std::array<double, 3> pointScaffold{}, pointTraced{};
    int64_t sign = 0;
    bool hasTransport = false;
    int64_t transport = 0;
    bool filtered = false, parallel = false;
    double distance = 0, closestDistance = 0;
};

// Owned result of a read, in partition then crossing-identity order; UUIDs as 16 bytes per row, points as x, y, z.
struct FieldCrossingColumns {
    size_t rows = 0;
    std::vector<uint8_t> crossing, scaffoldFiber, tracedFiber;
    std::vector<int64_t> scaffoldVersion, scaffoldFamily, tracedFamily, sign, transport;
    std::vector<uint8_t> hasTransport, filtered, parallel;
    std::vector<double> arcScaffold, arcTraced, pointScaffold, pointTraced, distance, closestDistance;
};

struct FieldCrossingStoreInfo {
    std::string inputs = "{}";   // small JSON object: what decided the crossings
    int64_t crossings = 0;       // rows; set by the writer
    bool operator==(const FieldCrossingStoreInfo&) const = default;
};

ExtensionTable fieldCrossingExtension(const FieldCrossingStoreInfo&);

// Builds the sealed, history-off, packed collection at `destination` and publishes it atomically. Throws when the
// destination exists (nothing is overwritten), on an invalid row and on any import failure; nothing is published
// then. `workers`: destination shards and writers (1..32).
InitialImportResult writeFieldCrossingStore(const std::filesystem::path& destination, std::span<const FieldCrossingRow>,
                                            FieldCrossingStoreInfo, size_t workers = 32);

// Reads ONLY a store writeFieldCrossingStore made; anything else is rejected rather than interpreted.
FieldCrossingColumns readFieldCrossingColumns(const ObjectCollection&, const CollectionTxn&, size_t workers = 32);
FieldCrossingStoreInfo fieldCrossingStoreInfo(const ObjectCollection&, const CollectionTxn&);
} // namespace vc::objects
