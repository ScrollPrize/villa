#pragma once
#include <nanobind/stl/optional.h>
#include "vc_object_store/objects/InitialImport.hpp"
#include "vc_object_store/objects/PackedStore.hpp"
#include "vc_object_store/objects/imports/ParallelImportStream.hpp"
#include "vc_object_store/objects/FiberConstraintGraph.hpp"
#include "vc_object_store/objects/FiberGraphRegion.hpp"
#include "vc_object_store/objects/FieldCrossingStore.hpp"
#include "vc_object_store/objects/TrackCrossingStore.hpp"
#include "vc_object_store/objects/VolumeTransforms.hpp"
#include "vc_object_store/geometry/ArrayBytes.hpp"
#include "FiberResultBindings.hpp"
#include "FiberGraphBindings.hpp"
#include "ObjectReadBindings.hpp"
#include "internal/ObjectVersionJson.hpp"
#include "internal/Publication.hpp"
#include <nanobind/stl/unique_ptr.h>
#include <iostream>
#include <chrono>

namespace {
// One pinned composed-store snapshot; no connection is shared between processes.
struct PyCollectionReader {
    std::unique_ptr<vo::ObjectCollection> collection;
    std::unique_ptr<vo::CollectionTxn> txn;
    PyCollectionReader(const std::filesystem::path& path,const std::vector<std::filesystem::path>& files,
                       const std::vector<std::filesystem::path>& directories,const std::optional<nb::dict>& position) {
        vo::OpenOptions options;options.readOnly=true;
        options.readPosition=vc::python::storePositionFromPy(position);
        options.storeReferenceFiles=files;options.storeReferenceDirectories=directories;
        nb::gil_scoped_release release;
        collection=std::make_unique<vo::ObjectCollection>(vo::ObjectCollection::open(path,options));
        txn=std::make_unique<vo::CollectionTxn>(collection->read());
    }
    void check() const {if(!txn)throw std::runtime_error("collection reader is closed");}
    void close(){txn.reset();collection.reset();}
};

std::vector<vo::InitialExtensionRow> initialExtensions(const nb::dict& row) {
    std::vector<vo::InitialExtensionRow> result;
    if(has(row,"extensions"))for(const auto input:nb::cast<nb::sequence>(row["extensions"])) {
        const auto value=nb::cast<nb::dict>(input);
        result.push_back({getStr(value,"table"),extensionRowFromPy(value["values"])});
    }
    return result;
}
}

namespace {
nb::dict trackCrossingInfoToPy(const vo::TrackCrossingStoreInfo& info) {
    nb::dict result;result["algorithm"]=info.algorithm;result["parameters"]=jsonLoads(info.parameters);
    result["key"]=info.key;result["checksum"]=info.checksum;result["tracks"]=info.tracks;
    result["crossings"]=info.crossings;result["based_on"]=jsonLoads(vo::extensionSourcesJson(info.basedOn));
    return result;
}
vo::TrackCrossingStoreInfo trackCrossingInfoFromPy(const nb::dict& input) {
    vo::TrackCrossingStoreInfo info;
    info.algorithm=getStr(input,"algorithm");info.key=getStr(input,"key");
    if(has(input,"parameters"))info.parameters=jsonDumps(input["parameters"]);
    if(has(input,"checksum"))info.checksum=getStr(input,"checksum");
    if(has(input,"tracks"))info.tracks=nb::cast<int64_t>(input["tracks"]);
    if(has(input,"based_on"))info.basedOn=vo::extensionSourcesFromJson(jsonDumps(input["based_on"]));
    return info;
}
// Owned NumPy columns; UUID bytes stay binary (uint8[N,16]).
nb::dict trackCrossingColumnsToPy(vo::TrackCrossingColumns columns) {
    auto* raw=new vo::TrackCrossingColumns(std::move(columns));
    nb::capsule owner(raw,[](void* p)noexcept{delete static_cast<vo::TrackCrossingColumns*>(p);});
    const size_t rows=raw->rows;nb::dict result;
    result["a"]=nb::ndarray<const uint8_t,nb::numpy,nb::ndim<2>>(raw->a.data(),{rows,size_t(16)},owner);
    result["b"]=nb::ndarray<const uint8_t,nb::numpy,nb::ndim<2>>(raw->b.data(),{rows,size_t(16)},owner);
    result["local_a"]=nb::ndarray<const int32_t,nb::numpy,nb::ndim<1>>(raw->localA.data(),{rows},owner);
    result["local_b"]=nb::ndarray<const int32_t,nb::numpy,nb::ndim<1>>(raw->localB.data(),{rows},owner);
    result["position_a"]=nb::ndarray<const double,nb::numpy,nb::ndim<1>>(raw->positionA.data(),{rows},owner);
    result["position_b"]=nb::ndarray<const double,nb::numpy,nb::ndim<1>>(raw->positionB.data(),{rows},owner);
    result["clearance"]=nb::ndarray<const double,nb::numpy,nb::ndim<1>>(raw->clearance.data(),{rows},owner);
    return result;
}
}

inline void bindCollectionApi(nb::module_& module) {
    using namespace nb::literals;
    nb::class_<PyCollectionReader>(module,"CollectionReader",
        "Read one logical snapshot across plain, packed, sharded and referenced stores.")
    .def(nb::init<const std::filesystem::path&,const std::vector<std::filesystem::path>&,
                 const std::vector<std::filesystem::path>&,const std::optional<nb::dict>&>(),"path"_a,
         "store_reference_files"_a=std::vector<std::filesystem::path>{},
         "store_reference_directories"_a=std::vector<std::filesystem::path>{},"position"_a=std::nullopt)
    .def("close",&PyCollectionReader::close)
    .def("__enter__",[](PyCollectionReader& self)->PyCollectionReader&{self.check();return self;},nb::rv_policy::reference_internal)
    .def("__exit__",[](PyCollectionReader& self,nb::args){self.close();})
    .def("resolve_store_position",[](PyCollectionReader& self,const nb::dict& input){
        self.check();
        auto position=nlohmann::json::parse(jsonDumps(input));
        if(position.contains("store")) {
            if(position.contains("store_uuid"))throw std::invalid_argument("store position has two store keys");
            position["store_uuid"]=position.at("store");position.erase("store");
        }
        const auto source=vo::extensionSourcesFromJson(nlohmann::json::array({position}).dump()).at(0);
        nb::gil_scoped_release release;
        return vo::resolveStorePosition(*self.collection,*self.txn,source).string();
    },"position"_a,"Resolve an exact provisioned source snapshot to its public root locator.")
    .def_prop_ro("source",[](PyCollectionReader& self){
        self.check();const auto p=self.collection->provisioning(*self.txn);
        nb::dict result;result["store_uuid"]=self.collection->uuid(*self.txn);
        result["generation"]=p.generation;result["commit_sequence"]=p.commitSequence;return result;
    })
    .def_prop_ro("supports_trusted_geometry_reads",[](PyCollectionReader& self){
        self.check();return self.collection->supportsTrustedGeometryReads(*self.txn);
    },"Whether the complete pinned scope is sealed and history-off.")
    .def_prop_ro("members",[](PyCollectionReader& self){
        self.check();nb::list result;
        for(const auto& member:self.collection->members()) {
            nb::dict row;row["database_uuid"]=member.databaseUuid;row["store_uuid"]=member.storeUuid;
            row["generation"]=member.generation;row["commit_sequence"]=member.commitSequence;
            row["locator"]=member.locator.string();row["partition"]=member.partition;
            row["container"]=vo::isPackedDatabasePath(member.locator)?vo::packedContainerPath(member.locator).string():member.locator.string();
            result.append(row);
        }
        return result;
    },"Resolved read-only physical members and their snapshot pins; no object directory is created.")
    .def("objects",[](PyCollectionReader& self,const std::optional<std::string>& kind){
        self.check();std::vector<vo::ObjectRecord> records;
        self.collection->scanObjects(*self.txn,[&](const auto& row){records.push_back(row.record);return true;},kind);
        std::sort(records.begin(),records.end(),[](const auto& a,const auto& b){return a.uuid<b.uuid;});
        nb::list result;for(const auto& row:records)result.append(recordToPy(row));return result;
    },"kind"_a=nb::none())
    .def("object",[](PyCollectionReader& self,const std::string& uuid)->nb::object{
        self.check();const auto row=self.collection->object(*self.txn,{"",uuid});
        return row?nb::object(recordToPy(row->record)):nb::object(nb::none());
    },"uuid"_a)
    .def("geometry_arrays",[](PyCollectionReader& self,const std::vector<std::string>& uuids,const std::string& name,
                              const std::optional<std::string>& volume){
        self.check();std::vector<std::vector<uint8_t>> bytes;std::vector<vo::GeometryRevision> descriptors;
        const auto transforms=volume?std::optional(self.collection->volumeTransforms(*self.txn)):std::nullopt;
        {for(const auto& uuid:uuids){
            auto geometry=self.collection->currentGeometry(*self.txn,{"",uuid});
            if(!geometry)throw std::invalid_argument("object has no geometry: "+uuid);
            bytes.push_back(self.collection->readGeometryArray(*self.txn,{"",uuid},name));
            if(volume){
                const auto object=self.collection->object(*self.txn,{"",uuid});
                const auto mapping=object?transforms->toVolume(nlohmann::json::parse(object->record.meta),*volume):std::nullopt;
                if(!mapping)throw std::invalid_argument("object has no unambiguous mapping to target volume: "+uuid);
                const auto array=std::find_if(geometry->arrays.begin(),geometry->arrays.end(),[&](const auto& a){return a.name==name;});
                if(array==geometry->arrays.end()||array->dtype!="<f8"||array->shape.size()!=2||array->shape[1]!=3)
                    throw std::invalid_argument("mapped geometry requires float64 XYZ points");
                auto points=vo::xyzFromBytes<double>(bytes.back());
                for(auto& point:points)point=mapping->apply(point);
                bytes.back()=vo::detail::xyzArray<double>(name,"<f8",array->shape,points).bytes;
            }
            descriptors.push_back(std::move(*geometry));
        }}
        nb::list result;for(size_t i=0;i<uuids.size();++i){
            const auto& arrays=descriptors[i].arrays;
            const auto found=std::find_if(arrays.begin(),arrays.end(),[&](const auto& a){return a.name==name;});
            if(found==arrays.end())throw std::invalid_argument("missing geometry array: "+name);
            nb::dict row;row["uuid"]=uuids[i];row["dtype"]=found->dtype;row["shape"]=found->shape;
            row["data"]=nb::bytes(reinterpret_cast<const char*>(bytes[i].data()),bytes[i].size());result.append(row);
        }return result;
    },"uuids"_a,"array"_a,"volume"_a=nb::none())
    .def("geometry_array_columns",[](PyCollectionReader& self,
        nb::ndarray<const uint8_t,nb::ndim<2>,nb::c_contig,nb::device::cpu> uuids,
        const std::string& name,const std::optional<std::string>& kind,const std::optional<std::string>& volume,
        const std::optional<nb::dict>& expected,size_t workers,bool profile,bool trustedImmutable,bool includeTails){
        self.check();
        if(uuids.shape(1)!=16)throw std::invalid_argument("geometry object UUIDs must be a uint8 [N,16] column");
        const auto position=vc::python::storePositionFromPy(expected);
        auto columns=std::make_unique<vo::ObjectCollection::GeometryArrayColumns>();
        std::unique_ptr<uint8_t[]> text;
        {nb::gil_scoped_release release;
            // ndarray byte storage does not contain live std::array objects.
            // Copy the 16-byte keys into real UUID objects before passing a
            // typed span; never reinterpret the input buffer as C++ objects.
            std::vector<std::array<unsigned char,16>> keys(uuids.shape(0));
            vo::parallelFor((keys.size()+4095)/4096,workers,[&](size_t block){
                for(size_t i=block*4096;i<std::min(keys.size(),(block+1)*4096);++i)
                    std::copy_n(uuids.data()+i*16,16,keys[i].data());
            });
            *columns=self.collection->readGeometryArrayColumns(*self.txn,
                keys,name,kind,volume,position,workers,profile,trustedImmutable,includeTails);
            text=vo::fiberGraphUuidAscii(columns->objectUuids,workers);
        }
        auto* raw=columns.release();
        nb::capsule owner(raw,[](void* p)noexcept{delete static_cast<vo::ObjectCollection::GeometryArrayColumns*>(p);});
        auto* chars=text.release();
        nb::capsule textOwner(chars,[](void* p)noexcept{delete[] static_cast<uint8_t*>(p);});
        nb::dict result;
        result["object_uuid"]=nb::ndarray<const uint8_t,nb::numpy,nb::ndim<2>>(
            reinterpret_cast<const uint8_t*>(raw->objectUuids.data()),{raw->objectUuids.size(),size_t(16)},owner);
        result["uuid_ascii"]=nb::ndarray<const uint8_t,nb::numpy,nb::ndim<2>>(
            chars,{raw->objectUuids.size(),size_t(36)},textOwner);
        result["geometry"]=nb::cast(PyPackedGeometryArray{std::make_shared<vo::PackedGeometryArray>(std::move(raw->geometry))});
        nb::dict source;source["store_uuid"]=raw->source.storeUuid;source["generation"]=raw->source.generation;
        source["commit_sequence"]=raw->source.commitSequence;result["source"]=source;
        nb::dict timings;for(const auto& [name,value]:raw->timings)timings[nb::str(name.c_str())]=value;
        result["timings"]=timings;
        return result;
    },"object_uuid"_a,"array_name"_a,"object_kind"_a=nb::none(),"volume"_a=nb::none(),
       "expected_position"_a=nb::none(),"workers"_a=32,"profile"_a=false,"trusted_immutable"_a=false,"include_tails"_a=false,
       "Owned packed geometry and UUID columns; parallel sealed-store reads share one native routing topology. "
       "Fiber line_points are the annotated lines (no tails) unless include_tails=True.")
    .def("edges",[](PyCollectionReader& self,const std::string& kind){
        self.check();std::vector<vo::CollectionEdge> edges;
        edges=self.collection->edgesByKind(*self.txn,kind);
        nb::list result;for(const auto& edge:edges)result.append(recordToPy(edge.record));return result;
    },"kind"_a)
    .def("edge",[](PyCollectionReader& self,const std::string& uuid)->nb::object{
        self.check();const auto edge=self.collection->edge(*self.txn,{"",uuid});
        return edge?nb::object(recordToPy(edge->record)):nb::object(nb::none());
    },"uuid"_a)
    .def("fiber_graph_columns",[](PyCollectionReader& self,size_t workers,bool progress,
            std::optional<nb::ndarray<const uint8_t,nb::ndim<2>,nb::c_contig,nb::device::cpu>> fibers){
        self.check();vo::FiberGraphColumns columns;
        std::optional<std::vector<vo::FiberGraphUuid>> filter;
        if(fibers){
            if(fibers->shape(1)!=16)throw std::invalid_argument("fibers must be [N,16] uint8 UUIDs");
            const auto* u=reinterpret_cast<const vo::FiberGraphUuid*>(fibers->data());filter.emplace(u,u+fibers->shape(0));
            std::sort(filter->begin(),filter->end());
        }
        std::function<void(const char*,size_t,size_t)> report;
        const auto started=std::chrono::steady_clock::now();
        if(progress)report=[started](const char* stage,size_t rows,size_t partition){
            std::clog<<"{\"stage\":\"fiber_graph_"<<stage<<"\",\"rows\":"<<rows
                     <<",\"partition\":"<<partition<<",\"seconds\":"
                     <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"}\n"<<std::flush;
        };
        {nb::gil_scoped_release release;columns=vo::readFiberGraphColumns(*self.collection,*self.txn,workers,report,filter?&*filter:nullptr);}
        return fiberGraphColumnsToPy(std::move(columns),workers);
    },"workers"_a=32,"progress"_a=false,"fibers"_a=nb::none(),
      "One native parallel numeric graph snapshot; dense endpoints, binary edge UUIDs and selected node lengths. "
      "`fibers` ([N,16] uint8 UUIDs): the graph of those fibers only (readFiberGraphColumns).")
    .def("strip_fibers_in_box",[](PyCollectionReader& self,const std::array<double,6>& box){
        self.check();auto out=std::make_unique<std::vector<vo::FiberGraphUuid>>();
        {nb::gil_scoped_release release;
            *out=vo::stripFibersInBox(*self.collection,*self.txn,vo::FiberBox{{box[0],box[1],box[2]},{box[3],box[4],box[5]}});}
        auto* raw=out.release();const size_t n=raw->size();
        nb::capsule owner(raw,[](void* q)noexcept{delete static_cast<std::vector<vo::FiberGraphUuid>*>(q);});
        return nb::ndarray<uint8_t,nb::numpy,nb::ndim<2>>(reinterpret_cast<uint8_t*>(raw->data()),{n,size_t(16)},owner);
    },"box"_a,"The fibers (sorted [N,16] uint8 UUIDs) with extraction strip samples near the box [x0,y0,z0,x1,y1,z1].")
    .def("crossing_strip_points",[](PyCollectionReader& self,
            nb::ndarray<const uint8_t,nb::ndim<2>,nb::c_contig,nb::device::cpu> fibers,
            nb::ndarray<const int64_t,nb::ndim<2>,nb::c_contig,nb::device::cpu> endpoints,
            nb::ndarray<const double,nb::ndim<2>,nb::c_contig,nb::device::cpu> arcs,
            const std::optional<std::array<double,6>>& box,size_t workers){
        self.check();
        if(fibers.shape(1)!=16||endpoints.shape(1)!=2||arcs.shape(1)!=2||endpoints.shape(0)!=arcs.shape(0))
            throw std::invalid_argument("crossing_strip_points needs fibers [N,16] uint8, endpoints [M,2] int64, arcs [M,2] float64");
        auto out=std::make_unique<std::vector<std::array<double,6>>>();
        std::optional<vo::FiberBox> region;
        if(box)region=vo::FiberBox{{(*box)[0],(*box)[1],(*box)[2]},{(*box)[3],(*box)[4],(*box)[5]}};
        {nb::gil_scoped_release release;
            *out=vo::crossingStripPoints(*self.collection,*self.txn,
                std::span(reinterpret_cast<const vo::FiberGraphUuid*>(fibers.data()),fibers.shape(0)),
                std::span(reinterpret_cast<const std::array<int64_t,2>*>(endpoints.data()),endpoints.shape(0)),
                std::span(reinterpret_cast<const std::array<double,2>*>(arcs.data()),arcs.shape(0)),
                region?&*region:nullptr,workers);}
        auto* raw=out.release();const size_t m=raw->size();
        nb::capsule owner(raw,[](void* q)noexcept{delete static_cast<std::vector<std::array<double,6>>*>(q);});
        return nb::ndarray<double,nb::numpy,nb::ndim<3>>(raw->data()->data(),{m,size_t(2),size_t(3)},owner);
    },"fibers"_a,"endpoints"_a,"arcs"_a,"box"_a=nb::none(),"workers"_a=32,
      "Per crossing its two points [M,2,3] (xyz, NaN without strip samples): the extraction strip samples of each "
      "fiber at the crossing's arc, read in the box [x0,y0,z0,x1,y1,z1], or with box None every strip sample of the fibers.")
    .def("fiber_constraints",[](PyCollectionReader& self){
        self.check();std::vector<vo::CompactFiberConstraint> records;
        {nb::gil_scoped_release release;records=vo::readCompactFiberConstraintGraph(*self.collection,*self.txn);}
        std::vector<int64_t> ids;std::vector<double> values;ids.reserve(records.size());values.reserve(records.size()*16);
        nb::list uuids,a,b;
        for(const auto& r:records){ids.push_back(int64_t(r.runtimeIndex));uuids.append(vo::fiberGraphUuid(r.uuid));a.append(vo::fiberGraphUuid(r.a));b.append(vo::fiberGraphUuid(r.b));
            values.push_back(r.arcA);values.push_back(r.arcB);
            values.insert(values.end(),r.normalA.begin(),r.normalA.end());values.insert(values.end(),r.normalB.begin(),r.normalB.end());
            values.insert(values.end(),r.connector.begin(),r.connector.end());
            values.push_back(r.windingDistance);values.push_back(r.parallel);
            values.push_back(r.validA);values.push_back(r.validB);values.push_back(r.validConnector);}
        nb::dict result;result["edge_uuid"]=uuids;result["fiber_a"]=a;result["fiber_b"]=b;
        result["ids"]=nb::bytes(reinterpret_cast<const char*>(ids.data()),ids.size()*sizeof(int64_t));
        result["values"]=nb::bytes(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(double));
        return result;
    },"Bulk UUID-ordered compact graph buffers (host int64 runtime indices/float64 decoded values). No stored endpoint XYZ.")
    .def("track_crossing_columns",[](PyCollectionReader& self,size_t workers){
        self.check();vo::TrackCrossingColumns columns;
        {nb::gil_scoped_release release;columns=vo::readTrackCrossingColumns(*self.collection,*self.txn,workers);}
        return trackCrossingColumnsToPy(std::move(columns));
    },"workers"_a=8,"The crossings of a track-crossing cache store as owned NumPy columns (pairs with a < b by binary UUID).")
    .def("track_crossing_info",[](PyCollectionReader& self){
        self.check();return trackCrossingInfoToPy(vo::trackCrossingStoreInfo(*self.collection,*self.txn));
    },"What a track-crossing cache store was computed with and from.")
    .def("extension_tables",[](PyCollectionReader& self){
        self.check();nb::list result;for(const auto& table:self.collection->extensionTables(*self.txn))result.append(extensionTableToPy(table));return result;
    })
    .def("fiber_result_columns",[](PyCollectionReader& self,const std::string& run){
        self.check();vo::FiberGraphResultColumns columns;
        {nb::gil_scoped_release release;columns=vo::readFiberGraphResultColumns(*self.collection,*self.txn,run);}
        return fiberResultColumnsToPy(std::move(columns));
    },"run_uuid"_a,"Owned UUID-ordered NumPy numeric columns for one run, with explicit NULL masks.")
    .def("extension_rows",[](PyCollectionReader& self,const std::string& name,const nb::sequence& key,const nb::dict& filter){
        self.check();const auto prefix=extensionRowFromPy(key);const auto selection=extensionKeyFilterFromPy(filter);nb::list result;
        self.collection->scanExtensionRows(*self.txn,name,[&](const auto& row){result.append(extensionRowToPy(row));return true;},prefix,selection);return result;
    },"table"_a,"key_prefix"_a=nb::tuple(),"key_filter"_a=nb::dict());

    // These records are already decoded/prepared. Native source imports use
    // the same InitialImport and ParallelImportStream, not another SQL writer.
    module.def("read_field_crossing_columns",[](const std::filesystem::path& path,size_t workers){
        vo::FieldCrossingColumns c;vo::FieldCrossingStoreInfo info;
        {nb::gil_scoped_release release;
            vo::OpenOptions options;options.readOnly=true;
            auto store=vo::ObjectCollection::open(path,options);const auto txn=store.read();
            info=vo::fieldCrossingStoreInfo(store,txn);c=vo::readFieldCrossingColumns(store,txn,workers);}
        const auto n=c.rows;
        const auto owned=[](auto&& values,std::initializer_list<size_t> shape){
            using T=typename std::decay_t<decltype(values)>::value_type;
            auto held=std::make_unique<std::vector<T>>(std::move(values));T* data=held->data();
            nb::capsule owner(held.release(),[](void* q)noexcept{delete static_cast<std::vector<T>*>(q);});
            return nb::ndarray<nb::numpy,T>(data,shape.size(),shape.begin(),owner);
        };
        nb::dict out;
        out["inputs"]=nb::str(info.inputs.c_str());
        out["crossing"]=owned(std::move(c.crossing),{n,size_t(16)});out["scaffold_fiber"]=owned(std::move(c.scaffoldFiber),{n,size_t(16)});
        out["traced_fiber"]=owned(std::move(c.tracedFiber),{n,size_t(16)});
        out["scaffold_version"]=owned(std::move(c.scaffoldVersion),{n});out["scaffold_family"]=owned(std::move(c.scaffoldFamily),{n});
        out["traced_family"]=owned(std::move(c.tracedFamily),{n});out["sign"]=owned(std::move(c.sign),{n});
        out["transport"]=owned(std::move(c.transport),{n});out["has_transport"]=owned(std::move(c.hasTransport),{n});
        out["filtered"]=owned(std::move(c.filtered),{n});out["parallel"]=owned(std::move(c.parallel),{n});
        out["arc_scaffold"]=owned(std::move(c.arcScaffold),{n});out["arc_traced"]=owned(std::move(c.arcTraced),{n});
        out["point_scaffold"]=owned(std::move(c.pointScaffold),{n,size_t(3)});out["point_traced"]=owned(std::move(c.pointTraced),{n,size_t(3)});
        out["distance"]=owned(std::move(c.distance),{n});out["closest_distance"]=owned(std::move(c.closestDistance),{n});
        return out;
    },"path"_a,"workers"_a=32,"A field crossing store (FieldCrossingStore.hpp) as columns: UUIDs as 16 bytes per row, its inputs statement.");
    module.def("pack_collection",[](const std::filesystem::path& source,const std::filesystem::path& destination){
        nb::gil_scoped_release release;vo::packObjectCollection(source,destination);
    },"source"_a,"destination"_a,
      "Package a sealed collection and its complete dependency closure into one new, portable container "
      "(packObjectCollection): store identities, lineage and commit sequences are kept, only physical locators change.");
    module.def("import_initial_records",[](const std::filesystem::path& destination,const nb::sequence& objects,
            const nb::sequence& edges,const nb::sequence& definitions,const std::vector<std::filesystem::path>& dependencies,
            size_t workers,bool packed,bool edgeAdjacencyIndex,
            const std::optional<std::vector<std::string>>& edgeColumns,const nb::sequence& dependencyPins){
        if(!workers||workers>1024)throw std::invalid_argument("workers must be in 1..1024");
        std::vector<vo::InitialObjectRecord> records;records.reserve(nb::len(objects));
        for(const auto input:objects){const auto row=nb::cast<nb::dict>(input);vo::InitialObjectRecord record;
            record.record=objectFromPy(nb::cast<nb::dict>(row["record"]));
            if(has(row,"geometry"))record.geometry=geometryFromPy(nb::cast<nb::dict>(row["geometry"]));
            record.extensions=initialExtensions(row);records.push_back(std::move(record));}
        std::vector<vo::InitialCollectionEdge> relations;relations.reserve(nb::len(edges));
        for(const auto input:edges){const auto row=nb::cast<nb::dict>(input);vo::InitialCollectionEdge edge;
            edge.record=edgeFromPy(nb::cast<nb::dict>(row["record"]));edge.a={"",edge.record.aUuid};edge.b={"",edge.record.bUuid};
            edge.extensions=initialExtensions(row);relations.push_back(std::move(edge));}
        vo::InitialImportOptions options;options.shards.resize(workers);options.dependencies=dependencies;
        options.dependencyPins=vo::extensionSourcesFromJson(jsonDumps(dependencyPins));
        const auto stride=INT64_MAX/static_cast<int64_t>(workers);
        for(size_t i=0;i<workers;++i){const std::array<int64_t,2> range{
            1+static_cast<int64_t>(i)*stride,static_cast<int64_t>(i+1)*stride};
            options.shards[i].objectIds=range;}
        options.store.edgeAdjacencyIndex=edgeAdjacencyIndex;options.store.edgeColumns=edgeColumns;
        options.store.author="fiber-workflow";if(packed)options.packed=vo::PackedStoreOptions{};
        for(const auto input:definitions)options.extensions.push_back(extensionTableFromPy(nb::cast<nb::dict>(input)));
        vo::InitialImportResult result;
        {nb::gil_scoped_release release;
            vo::imports::ParallelImportOptions queues;queues.shards=workers;queues.readers=std::min(workers,size_t(8));
            vo::imports::ParallelImportStream stream(queues);
            const size_t batch=1024;
            stream.start((records.size()+batch-1)/batch,(relations.size()+batch-1)/batch,
                [&](size_t,size_t task,auto& emitter){for(size_t i=task*batch;i<std::min(records.size(),(task+1)*batch);++i)
                    emitter.emit(vo::imports::ImportObject{&records[i]},sizeof(vo::InitialObjectRecord),records[i].record.uuid);},
                [&](size_t,size_t task,auto& emitter){for(size_t i=task*batch;i<std::min(relations.size(),(task+1)*batch);++i){
                    const auto uuid=relations[i].record.uuid;emitter.emit(std::move(relations[i]),sizeof(vo::InitialCollectionEdge),uuid);}});
            options.beforePublish=[&]{stream.finish();};
            try{result=vo::importInitialCollection(destination,options,[&](size_t shard,auto& writer){
                std::vector<vo::imports::ImportObject> batch;
                while(stream.popObjects(shard,batch,[&]{writer.checkCancelled();})){
                    std::vector<const vo::InitialObjectRecord*> refs;for(const auto& row:batch)refs.push_back(&row.get());writer.appendObjectRefs(refs);}
            },[&](size_t shard,auto& writer){writer.importEdges([&](auto& batch){return stream.popEdges(shard,batch,[&]{writer.checkCancelled();});});});}
            catch(...){stream.fail(std::current_exception());throw;}
        }
        nb::dict out;out["path"]=result.path.string();out["store_uuid"]=result.storeUuid;
        out["ingestion_seconds"]=result.ingestionSeconds;out["persistence_seconds"]=result.persistenceSeconds;return out;
    },"destination"_a,"objects"_a,"edges"_a=nb::list(),"extensions"_a=nb::list(),
      "dependencies"_a=std::vector<std::filesystem::path>{},"workers"_a=1,"packed"_a=false,
      "edge_adjacency_index"_a=true,"edge_columns"_a=std::nullopt,"dependency_pins"_a=nb::list());

    module.def("write_track_crossing_store",[](const std::filesystem::path& destination,
            nb::ndarray<const uint8_t,nb::ndim<2>,nb::c_contig,nb::device::cpu> a,
            nb::ndarray<const uint8_t,nb::ndim<2>,nb::c_contig,nb::device::cpu> b,
            nb::ndarray<const int32_t,nb::ndim<1>,nb::c_contig,nb::device::cpu> localA,
            nb::ndarray<const int32_t,nb::ndim<1>,nb::c_contig,nb::device::cpu> localB,
            nb::ndarray<const double,nb::ndim<1>,nb::c_contig,nb::device::cpu> positionA,
            nb::ndarray<const double,nb::ndim<1>,nb::c_contig,nb::device::cpu> positionB,
            nb::ndarray<const double,nb::ndim<1>,nb::c_contig,nb::device::cpu> clearance,
            const nb::dict& info,size_t workers,size_t sqlBatchRows,bool memoryFirst){
        if(a.shape(1)!=16||b.shape(1)!=16)throw std::invalid_argument("track UUID columns must be uint8[N,16]");
        // The arrays are borrowed for the call; they stay referenced by its arguments.
        vo::TrackCrossingColumnsView view;view.rows=a.shape(0);
        view.a={a.data(),a.shape(0)*16};view.b={b.data(),b.shape(0)*16};
        view.localA={localA.data(),localA.shape(0)};view.localB={localB.data(),localB.shape(0)};
        view.positionA={positionA.data(),positionA.shape(0)};view.positionB={positionB.data(),positionB.shape(0)};
        view.clearance={clearance.data(),clearance.shape(0)};
        const auto description=trackCrossingInfoFromPy(info);
        vo::TrackCrossingWriteOptions options;options.workers=workers;options.sqlBatchRows=sqlBatchRows;options.memoryFirst=memoryFirst;
        vo::InitialImportResult result;
        {nb::gil_scoped_release release;result=vo::writeTrackCrossingStore(destination,view,description,options);}
        nb::dict out;out["path"]=result.path.string();out["store_uuid"]=result.storeUuid;
        out["ingestion_seconds"]=result.ingestionSeconds;out["persistence_seconds"]=result.persistenceSeconds;
        out["total_seconds"]=result.totalSeconds;
        // Per shard writer: native edge construction, and time spent waiting for rows.
        std::vector<double> construction,waiting;
        for(const auto& shard:result.shards){construction.push_back(shard.edgeSeconds);waiting.push_back(shard.producerSeconds);}
        out["shard_edge_seconds"]=construction;out["shard_wait_seconds"]=waiting;return out;
    },"destination"_a,"a"_a,"b"_a,"local_a"_a,"local_b"_a,"position_a"_a,"position_b"_a,"clearance"_a,"info"_a,
      "workers"_a=8,"sql_batch_rows"_a=1,"memory_first"_a=false,
      "Build a sealed track-crossing cache store with the sharded streaming importer; never overwrites.");

    module.def("write_extension_store",[](const std::filesystem::path& path,
            const std::vector<std::filesystem::path>& bases,const nb::sequence& definitions,const nb::dict& payload){
        vo::OpenOptions options;options.history=vo::HistoryMode::Off;options.spatialIndex=false;options.author="fiber-workflow";
        vo::detail::StagedDatabase staging(path,false);
        {
            auto store=vo::ObjectCollection::create(staging.path,bases,options);auto txn=store.write();
            for(const auto table:definitions)store.createExtensionTable(txn,extensionTableFromPy(nb::cast<nb::dict>(table)));
            for(const auto [name,input]:payload){const auto rows=extensionRowsFromPy(nb::cast<nb::sequence>(input));
                store.appendExtensionRows(txn,nb::cast<std::string>(name),rows);}
            store.seal(txn);txn.commit();store.checkpoint();
        }
        staging.publish();
    },"destination"_a,"dependencies"_a,"definitions"_a,"rows"_a);
}
