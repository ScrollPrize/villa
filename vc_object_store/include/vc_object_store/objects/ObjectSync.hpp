#pragma once
// Keep objects of one store in step with another store's (docs/sync.md).
//
// The source's fibres or point collections, with their non-automatic
// relationships, are brought into the destination under the same UUIDs: an
// absent object is created, a changed one becomes a new version, one the source
// retired or deleted is retired. Everything the sync writes or adopts carries
// meta.synced_from, which names the source store; only those records are
// retired or removed later. Nothing is deleted. An object whose change would
// lose destination data (a hand-made or reviewed relationship, deleted point
// IDs, a different geometry layout) is refused and reported, and the rest of
// the run goes on.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace vc::objects {
struct ObjectSyncOptions {
    // Object kinds to sync: "fiber" and/or "point_collection" (required).
    std::vector<std::string> kinds;
    // Only source objects with this tag. Such a sync retires nothing and touches
    // no relationship that has an end outside the selection.
    std::optional<std::string> sourceTag;
    // Tags added to every synced destination object.
    std::vector<std::string> addTags;
    // Records per transaction when creating, marking or relinking.
    std::size_t batch = 256;
    // Plan and report, write nothing.
    bool dryRun = false;
    // Leave a destination fibre as it is when it is the source's fibre plus
    // control points the destination added (docs/sync.md "Kept").
    bool keepAddedControlPoints = false;
    // Called before each destination transaction is submitted (progress
    // reporting; tests use it to make a concurrent edit).
    std::function<void()> beforeWrite;
};

struct ObjectSyncEntry {
    // Objects: create, mark, update, restore, retire, unchanged, kept.
    // Relationships: link-add, link-readd, link-remove, link-unchanged.
    // Problems: refused, skipped, failed (refused and failed make the run unclean).
    std::string action;
    std::string kind; // object or relationship kind
    std::string uuid;
    std::string detail;
};

struct ObjectSyncReport {
    std::string sourceStore, destinationStore;
    // One entry per action taken (or planned, in a dry run) and per problem, in order.
    std::vector<ObjectSyncEntry> entries;
    // "<kind> <action>" -> count.
    std::map<std::string, int64_t> counts;
    bool clean() const;
};

// `source` and `destination` are local store files that reference no other
// stores. The source is read in one read transaction; the destination is
// written through checked transactions by `author`. Throws when either store
// cannot be used at all (hosted, referencing, extensions, same store, bad
// options); per-object problems are reported instead.
ObjectSyncReport syncObjects(const std::filesystem::path& source, const std::filesystem::path& destination,
                             const std::string& author, const ObjectSyncOptions&);
}
