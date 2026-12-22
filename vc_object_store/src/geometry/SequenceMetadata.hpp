#pragma once
#include "geometry/SharedGeometry.hpp"

namespace vc::objects::detail {
// A flat, immutable index of 128-entry metadata buckets. Structural edits
// write a new index; coordinate deltas share the entire metadata snapshot.
class MetadataCacheScope {
    bool owner_;
public:
    MetadataCacheScope();
    ~MetadataCacheScope();
    MetadataCacheScope(const MetadataCacheScope&)=delete;
    MetadataCacheScope& operator=(const MetadataCacheScope&)=delete;
};
class MetadataSnapshot {
    sqlite3* db_;
    SharedJson buckets_;
    std::map<int64_t,SharedJson> dirty_;
    SharedJson bucket(int64_t) const;
public:
    explicit MetadataSnapshot(sqlite3*, const SharedJson& root=nullptr);
    SharedJson get(int64_t) const;
    void put(int64_t,const SharedJson&);
    void entries(const std::function<void(int64_t,const SharedJson&)>&) const;
    void mergeAllocated(const MetadataSnapshot&);
    SharedJson save();
};
// Union the allocation facts retained for this logical object throughout its
// pinned scope. Restores and inherited edits must not recycle earlier IDs.
void mergeRetainedAllocations(sqlite3*,const std::string& object,const std::string& array,MetadataSnapshot&);
SharedJson identityGet(sqlite3*,const SharedJson&,int64_t);
SharedJson packAnnotation(sqlite3*,const SharedJson&);
SharedJson unpackAnnotation(sqlite3*,const SharedJson&);
bool annotationDirectional(const SharedJson&);
// The sequence descriptors of a full geometry write. Consumes from `source`
// (the object's meta.source) the per-point annotations and, per array with
// stable point IDs, "<array>_allocated_ids": IDs that stay allocated besides
// the live ones. Any other key ending in "_allocated_ids" is refused.
SharedJson initialSequences(sqlite3*, const GeometryData&, SharedJson& source);
std::string allocatedIdsKey(const std::string& array);
// Whether a meta.source names allocated IDs: any key ending in "_allocated_ids".
bool hasAllocatedIdsKey(const SharedJson& source);
// The IDs a sequence descriptor records as allocated, ascending.
std::vector<int64_t> allocatedIds(sqlite3*, const SharedJson& sequence);
// Verified payloads of a metadata snapshot, dependencies before what refers to them.
void metadataPayloads(sqlite3* source,const SharedJson&,const std::function<void(const std::vector<uint8_t>&)>&);
}
