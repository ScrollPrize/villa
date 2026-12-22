#include "geometry/SequenceMetadata.hpp"
#include <cmath>
#include "internal/ReferenceResolver.hpp"
#include "internal/JsonFields.hpp"
#include "geometry/SequenceIdentity.hpp"
#include "vc_object_store/geometry/ArrayBytes.hpp"

namespace vc::objects::detail {
void mergeRetainedAllocations(sqlite3* db,const std::string& object,const std::string& array,MetadataSnapshot& into)
{
    std::set<std::string> seen;
    const auto merge=[&](sqlite3* source,const std::string& text){
        const auto manifest=SharedJson::parse(text);
        if(!manifest.contains("sequences")||!manifest.at("sequences").contains(array))return;
        const auto& sequence=manifest.at("sequences").at(array);
        if(!sequence.contains("allocated"))return;
        const auto& allocated=sequence.at("allocated");
        if(seen.insert(allocated.dump()).second)into.mergeAllocated(MetadataSnapshot(source,allocated));
    };
    resolveReference(db,[&](sqlite3* source){
        Statement current(source,"SELECT geometry_manifest FROM objects WHERE uuid=? AND geometry_manifest IS NOT NULL",parseUuid(object));
        if(current.row())merge(source,current.text(0));
        if(historyEnabled(source)){
            Statement rows(source,"SELECT DISTINCT json_extract(manifest,'$.sequences') FROM geometry_revisions WHERE object_uuid=?",parseUuid(object));
            while(rows.row())if(!rows.isNull(0))merge(source,SharedJson{{"sequences",SharedJson::parse(rows.text(0))}}.dump());
        }
        return false;
    });
}
namespace {
using Json=nlohmann::json;
struct Cached {Json value;size_t bytes;};
thread_local std::unique_ptr<std::map<std::pair<sqlite3*,std::string>,Cached>> cache;
thread_local size_t cacheBytes=0;
Json load(sqlite3* db,const std::string& hash) {
    GeometryPhase phase("metadataSnapshotRead");
    if(cache) {
        const auto found=cache->find({db,hash});
        if(found!=cache->end()) {requestBytes(found->second.bytes,&RegionStats::cacheBytes);return found->second.value;}
    }
    const auto bytes=readSharedPayload(db,"@metadata",hash);
    auto value=Json::parse(bytes);const auto charge=bytes.size()*16+256;
    if(cache && charge<=8*1024*1024) {
        if(cacheBytes+charge>8*1024*1024) {cache->clear();cacheBytes=0;}
        cache->emplace(std::pair{db,hash},Cached{value,bytes.size()});cacheBytes+=charge;
    }
    return value;
}
Json saveJson(sqlite3* db,const Json& value) {
    const auto text=value.dump();
    return storeSharedPayload(db,"@metadata",std::span(reinterpret_cast<const uint8_t*>(text.data()),text.size()));
}
}
MetadataCacheScope::MetadataCacheScope():owner_(!cache) {if(owner_){cache=std::make_unique<std::map<std::pair<sqlite3*,std::string>,Cached>>();cacheBytes=0;}}
MetadataCacheScope::~MetadataCacheScope(){if(owner_)cache.reset();}
MetadataSnapshot::MetadataSnapshot(sqlite3* db,const SharedJson& root):db_(db),buckets_(root.is_null()?SharedJson::object():load(db,root.get<std::string>())) {
    if(!buckets_.is_object())throw std::runtime_error("invalid metadata snapshot");
}
SharedJson MetadataSnapshot::bucket(int64_t index) const {
    if(const auto it=dirty_.find(index);it!=dirty_.end())return it->second;
    const auto key=std::to_string(index);
    auto result=buckets_.contains(key)?load(db_,buckets_.at(key)):SharedJson::object();
    if(!result.is_object())throw std::runtime_error("invalid metadata bucket");
    return result;
}
SharedJson MetadataSnapshot::get(int64_t id) const {
    if(geometryWork)++geometryWork->identityRows;
    if(id<0)return nullptr;
    return bucket(id/128).value(std::to_string(id%128),SharedJson());
}
void MetadataSnapshot::put(int64_t id,const SharedJson& value) {
    if(id<0)throw std::invalid_argument("negative metadata ID");
    auto [it,inserted]=dirty_.try_emplace(id/128);
    if(inserted) {
        const auto key=std::to_string(id/128);
        it->second=buckets_.contains(key)?load(db_,buckets_.at(key)):SharedJson::object();
    }
    if(value.is_null())it->second.erase(std::to_string(id%128));else it->second[std::to_string(id%128)]=value;
}
void MetadataSnapshot::entries(const std::function<void(int64_t,const SharedJson&)>& visit) const {
    std::set<int64_t> indices;
    for(const auto& [key,value]:buckets_.items())indices.insert(std::stoll(key));
    for(const auto& [index,value]:dirty_)indices.insert(index);
    for(auto index:indices) {
        const auto values=bucket(index);
        for(const auto& [slot,value]:values.items()) {
            const auto offset=std::stoll(slot);
            if(index<0||index>INT64_MAX/128||offset<0||offset>127)throw std::runtime_error("invalid metadata key");
            visit(index*128+offset,value);
        }
    }
}
void MetadataSnapshot::mergeAllocated(const MetadataSnapshot& other) {
    other.entries([&](int64_t id,const auto& value){if(value!=true)throw std::runtime_error("invalid allocated ID");put(id,true);});
}
SharedJson MetadataSnapshot::save() {
    for(const auto& [index,value]:dirty_) {
        const auto key=std::to_string(index);
        if(value.empty())buckets_.erase(key);else buckets_[key]=saveJson(db_,value);
    }
    dirty_.clear();return buckets_.empty()?SharedJson():saveJson(db_,buckets_);
}
SharedJson identityGet(sqlite3* db,const SharedJson& root,int64_t id) {return MetadataSnapshot(db,root).get(id);}
std::string allocatedIdsKey(const std::string& array) { return array + "_allocated_ids"; }
bool hasAllocatedIdsKey(const SharedJson& source) {
    if (!source.is_object()) return false;
    for (const auto& [key, value] : source.items()) if (key.ends_with("_allocated_ids")) return true;
    return false;
}
SharedJson initialSequences(sqlite3* db, const GeometryData& data, SharedJson& source) {
    GeometryPhase phase("initial.geometry.sequences");
    auto sequences = SharedJson::object();
    if (data.kind == "surface") return sequences;
    for (const auto& array : data.arrays) {
        if (array.name != "points" && array.name != "control_points" && array.name != "line_points") continue;
        const auto count = array.shape.at(0);
        const auto key = data.kind == "point_collection" ? "point_attributes" : array.name + "_attributes";
        const auto attrs = source.value(key, SharedJson());
        if (!attrs.is_null() && (!attrs.is_array() || attrs.size() != size_t(count))) throw std::invalid_argument("point annotations must match rows");
        const auto idsName = sequenceIdArray(data.kind, array.name);
        std::vector<int64_t> ids;
        if (!idsName.empty()) {
            const auto idArray = std::find_if(data.arrays.begin(), data.arrays.end(), [&](const auto& a) { return a.name == idsName; });
            if (idArray == data.arrays.end()) throw std::invalid_argument("sequence requires stable IDs: " + idsName);
            ids.resize(count); copyScalars<int64_t>(idArray->bytes, ids);
        }
        MetadataSnapshot metadata(db), allocated(db);
        // No identities and no annotations means an empty descriptor, not one
        // temporary JSON object per line point. Preserve null/empty semantics.
        for (int64_t row = 0; row < ((!idsName.empty()||!attrs.is_null())?count:0); ++row) {
            const auto attr = attrs.is_null() ? SharedJson::object() : attrs.at(row);
            if (!attr.is_object() && !attr.is_null()) throw std::invalid_argument("invalid point annotation");
            if (idsName.empty()) {
                if (!attr.is_object() || !attr.empty()) metadata.put(row, packAnnotation(db, attr));
            } else {
                if (ids[row] < 0 || !allocated.get(ids[row]).is_null()) throw std::invalid_argument("duplicate or negative point ID");
                metadata.put(ids[row], SharedJson{{"row",row},{"annotation",packAnnotation(db,attr)}});
                allocated.put(ids[row], true);
            }
        }
        // IDs given out before and since deleted, carried from the store this
        // geometry is copied from: they stay allocated here too.
        if (const auto key = allocatedIdsKey(array.name); !idsName.empty() && source.contains(key)) {
            const auto& carried = source.at(key);
            if (!carried.is_array()) throw std::invalid_argument("allocated point IDs must be an array");
            for (const auto& id : carried) {
                // Metadata compares numbers by value, so 300.0 cannot be corrected
                // to 300 afterwards: a float holding a whole number is that ID.
                // Only below 2^53, where no other integer compares equal to the double.
                const bool whole = id.is_number_float() && id.get<double>() >= 0 && id.get<double>() < 9007199254740992.0 &&
                                   id.get<double>() == std::floor(id.get<double>());
                if (!whole && (!id.is_number_integer() || (id.is_number_unsigned() ? id.get<uint64_t>() > uint64_t(INT64_MAX) : id.get<int64_t>() < 0)))
                    throw std::invalid_argument("allocated point IDs must be nonnegative 64-bit integers");
                allocated.put(whole ? int64_t(id.get<double>()) : id.get<int64_t>(), true);
            }
            source.erase(key);
        }
        sequences[array.name] = idsName.empty() ? SharedJson{{"annotations",metadata.save()}}
            : SharedJson{{"identities",metadata.save()},{"allocated",allocated.save()}};
        source.erase(key);
    }
    if (hasAllocatedIdsKey(source)) throw std::invalid_argument("allocated point IDs given for an array without stable point IDs");
    return sequences;
}
std::vector<int64_t> allocatedIds(sqlite3* db, const SharedJson& sequence) {
    std::vector<int64_t> ids;
    MetadataSnapshot(db, sequence.value("allocated", SharedJson())).entries([&](int64_t id, const auto& value) {
        if (value != true) throw std::runtime_error("invalid allocated ID");
        ids.push_back(id);
    });
    std::sort(ids.begin(), ids.end());
    return ids;
}
bool annotationDirectional(const SharedJson& value) {
    if(value.is_object())for(const auto& [key,item]:value.items())
        if(key=="segment_to_next"||key.find("direction")!=std::string::npos||key.find("tangent")!=std::string::npos||annotationDirectional(item))return true;
    if(value.is_array())for(const auto& item:value)if(annotationDirectional(item))return true;
    return false;
}
SharedJson packAnnotation(sqlite3* db,const SharedJson& value) {
    const auto text=value.dump();
    if(text.size()<=1024)return SharedJson{{"inline",value}};
    auto chunks=SharedJson::array();
    for(size_t offset=0;offset<text.size();offset+=65536)
        chunks.push_back(storeSharedPayload(db,"@annotations",std::span(reinterpret_cast<const uint8_t*>(text.data()+offset),std::min<size_t>(65536,text.size()-offset))));
    return {{"annotation_chunks",chunks},{"byte_length",text.size()}};
}
SharedJson unpackAnnotation(sqlite3* db,const SharedJson& value) {
    if(value.contains("inline"))return value.at("inline");
    std::vector<uint8_t> bytes;
    for(const auto& hash:jsonArrayField(value,"annotation_chunks")) {const auto part=readSharedPayload(db,"@annotations",hash);bytes.insert(bytes.end(),part.begin(),part.end());}
    if(bytes.size()!=value.at("byte_length").get<size_t>())throw std::runtime_error("invalid annotation length");
    return SharedJson::parse(bytes);
}
void metadataPayloads(sqlite3* source,const SharedJson& root,const std::function<void(const std::vector<uint8_t>&)>& visit) {
    if(root.is_null())return;
    const auto transfer=[&](const std::string& hash){visit(readSharedPayload(source,"@metadata",hash));};
    const auto buckets=load(source,root);
    for(const auto& hash:buckets) {
        const auto bucket=load(source,hash);
        for(const auto& value:bucket) {
            const auto& annotation=value.is_object()&&value.contains("annotation")?value.at("annotation"):value;
            if(annotation.is_object()&&annotation.contains("annotation_chunks"))for(const auto& chunk:jsonArrayField(annotation,"annotation_chunks"))transfer(chunk);
        }
        transfer(hash);
    }
    transfer(root);
}
}
